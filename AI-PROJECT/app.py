import os
import cv2
import time
import queue
import threading
import warnings
import numpy as np

import torch
import onnxruntime as ort
import win32com.client
import pythoncom

from PIL import Image
from transformers import AutoProcessor, AutoModelForCausalLM
from transformers.dynamic_module_utils import get_imports
from unittest.mock import patch

# =========================================================
# PATHS & CONFIG
# =========================================================
BASE_DIR = r"D:\AI-PROJECT"
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["HF_HOME"] = MODELS_DIR
os.environ["HUGGINGFACE_HUB_CACHE"] = os.path.join(MODELS_DIR, "hub")
os.environ["TRANSFORMERS_CACHE"] = os.path.join(MODELS_DIR, "transformers")
os.environ["TORCH_HOME"] = os.path.join(MODELS_DIR, "torch")

warnings.filterwarnings("ignore")

YOLO_MODEL = os.path.join(BASE_DIR, "yolo11l.onnx")
FLORENCE_SNAPSHOTS = os.path.join(
    MODELS_DIR,
    "huggingface",
    "models--microsoft--Florence-2-base-ft",
    "snapshots"
)

CAMERA_INDEX = 0
IMG_SIZE = 640
CONF_THRES = 0.45
IOU_THRES = 0.45

YOLO_INTERVAL = 0.08
FLORENCE_INTERVAL = 3.0
MAIN_LOOP_INTERVAL = 0.10
REPEAT_COOLDOWN = 5.0  # لا يعيد نفس الجملة بسرعة

PERSON_CLASS_ID = 0

# أضفنا 100 كـ gun
DANGER_CLASS_IDS = {2, 3, 5, 7, 43, 100}  # car, motorcycle, bus, truck, knife, gun

COCO_NAMES = {
    0: "person",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
    43: "knife",
    100: "gun"
}

# =========================================================
# DEVICE
# =========================================================
device = "cuda" if torch.cuda.is_available() else "cpu"
torch_dtype = torch.float16 if device == "cuda" else torch.float32

print(f"Device: {device}")
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

# =========================================================
# FLORENCE LOADER
# =========================================================
def fixed_get_imports(filename):
    imports = get_imports(filename)
    if "flash_attn" in imports:
        imports.remove("flash_attn")
    return imports

def get_florence_path():
    if os.path.isdir(FLORENCE_SNAPSHOTS):
        subs = sorted([
            os.path.join(FLORENCE_SNAPSHOTS, d)
            for d in os.listdir(FLORENCE_SNAPSHOTS)
            if os.path.isdir(os.path.join(FLORENCE_SNAPSHOTS, d))
        ])
        if subs:
            return subs[-1]
    return "microsoft/Florence-2-base-ft"

FLORENCE_ID = get_florence_path()

print("Loading Florence-2 Brain...")
with patch("transformers.dynamic_module_utils.get_imports", fixed_get_imports):
    florence_processor = AutoProcessor.from_pretrained(
        FLORENCE_ID,
        trust_remote_code=True
    )
    florence_model = AutoModelForCausalLM.from_pretrained(
        FLORENCE_ID,
        torch_dtype=torch_dtype,
        trust_remote_code=True
    ).to(device)

florence_model.eval()
print("Florence ready ✓")

# =========================================================
# YOLO HELPERS
# =========================================================
if not os.path.exists(YOLO_MODEL):
    raise FileNotFoundError(f"YOLO model not found: {YOLO_MODEL}")

available_providers = ort.get_available_providers()
providers = ["CPUExecutionProvider"]
if "CUDAExecutionProvider" in available_providers:
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

print("ONNX providers:", providers)
ort_session = ort.InferenceSession(YOLO_MODEL, providers=providers)
input_name = ort_session.get_inputs()[0].name
print("YOLO ready ✓")

def letterbox(image, new_shape=(640, 640)):
    shape = image.shape[:2]
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])

    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))
    dw = (new_shape[1] - new_unpad[0]) / 2
    dh = (new_shape[0] - new_unpad[1]) / 2

    image = cv2.resize(image, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))

    image = cv2.copyMakeBorder(
        image, top, bottom, left, right,
        cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    return image, r, (left, top)

def parse_yolo(preds, frame_shape, ratio, pad):
    preds = preds[0][0].T if preds[0].ndim == 3 else preds[0].T
    boxes, scores, class_ids = [], [], []

    h_frame, w_frame = frame_shape[:2]

    for det in preds:
        score = float(np.max(det[4:]))
        if score > CONF_THRES:
            cls_id = int(np.argmax(det[4:]))

            if cls_id == PERSON_CLASS_ID or cls_id in DANGER_CLASS_IDS:
                x, y, w, h = det[:4]
                x1 = (x - w / 2 - pad[0]) / ratio
                y1 = (y - h / 2 - pad[1]) / ratio
                x2 = (x + w / 2 - pad[0]) / ratio
                y2 = (y + h / 2 - pad[1]) / ratio

                x1 = max(0, min(int(x1), w_frame - 1))
                y1 = max(0, min(int(y1), h_frame - 1))
                x2 = max(0, min(int(x2), w_frame - 1))
                y2 = max(0, min(int(y2), h_frame - 1))

                bw = max(0, x2 - x1)
                bh = max(0, y2 - y1)

                if bw > 1 and bh > 1:
                    boxes.append([x1, y1, bw, bh])
                    scores.append(score)
                    class_ids.append(cls_id)

    if not boxes:
        return []

    indices = cv2.dnn.NMSBoxes(boxes, scores, CONF_THRES, IOU_THRES)
    if len(indices) == 0:
        return []

    indices = np.array(indices).reshape(-1)
    results = []

    for i in indices:
        x, y, w, h = boxes[i]

        label = COCO_NAMES.get(class_ids[i], f"class_{class_ids[i]}")

        results.append({
            "class_id": class_ids[i],
            "label": label,
            "box": [x, y, x + w, y + h],
            "score": scores[i]
        })

    return results

def safe_crop(frame, box, pad=10):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box

    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(w, x2 + pad)
    y2 = min(h, y2 + pad)

    if x2 <= x1 or y2 <= y1:
        return None

    return frame[y1:y2, x1:x2].copy()

def clean_text(text):
    if not text:
        return ""

    text = text.strip().lower()

    bad = [
        "the image shows",
        "this image shows",
        "there is",
        "there are",
        "a photo of",
        "an image of",
        "unanswerable",
        "answerable"
    ]
    for b in bad:
        text = text.replace(b, "").strip()

    text = " ".join(text.split())
    if len(text.split()) < 2:
        return ""

    return text

def get_position_text(box, frame_width):
    cx = (box[0] + box[2]) / 2
    if cx < frame_width * 0.38:
        return "left"
    if cx > frame_width * 0.62:
        return "right"
    return "center"

def box_area(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])

def get_distance_text(box, frame_shape):
    area = box_area(box)
    frame_area = frame_shape[0] * frame_shape[1]
    ratio = area / max(1, frame_area)

    if ratio > 0.20:
        return "very close"
    elif ratio > 0.10:
        return "close"
    elif ratio > 0.04:
        return "nearby"
    else:
        return "far"

def format_person_message(desc, pos, dist, total_people):
    base = ""

    if desc:
        if pos == "left":
            base = f"{desc} on the left"
        elif pos == "right":
            base = f"{desc} on the right"
        else:
            base = desc
    else:
        if dist == "very close":
            base = "person very close"
        elif dist == "close":
            base = "person close"
        elif dist == "nearby":
            base = "person nearby"
        else:
            base = "person detected"

        if pos == "left":
            base += " on the left"
        elif pos == "right":
            base += " on the right"

    if total_people > 1:
        base += ", others nearby"

    return base

# =========================================================
# VOICE - WINDOWS SAPI
# =========================================================
speech_queue = queue.Queue()
running = True
last_spoken_text = ""
last_spoken_time = 0.0

def speak(text):
    global last_spoken_text, last_spoken_time

    if not text:
        return

    now = time.time()

    if text == last_spoken_text and (now - last_spoken_time) < REPEAT_COOLDOWN:
        return

    while not speech_queue.empty():
        try:
            speech_queue.get_nowait()
        except Exception:
            break

    speech_queue.put(text)
    last_spoken_text = text
    last_spoken_time = now

def speech_worker():
    pythoncom.CoInitialize()
    speaker = win32com.client.Dispatch("SAPI.SpVoice")
    print("Audio system ready ✓")

    try:
        speaker.Speak("System active")
    except Exception as e:
        print("Initial speech error:", e)

    while running:
        try:
            text = speech_queue.get(timeout=0.5)
            print("[SPEAK]", text)
            speaker.Speak(text)
        except queue.Empty:
            continue
        except Exception as e:
            print("Speech error:", e)
            try:
                pythoncom.CoInitialize()
                speaker = win32com.client.Dispatch("SAPI.SpVoice")
            except Exception as inner_e:
                print("Speech re-init error:", inner_e)

# =========================================================
# SHARED STATE
# =========================================================
shared_state = {
    "danger_text": "",
    "person_box": None,
    "desc": "",
    "last_f": 0.0,
    "p_count": 0,
    "person_pos": "center",
    "person_dist": ""
}

frame_lock = threading.Lock()
state_lock = threading.Lock()
latest_frame = None

# =========================================================
# CAMERA THREAD
# =========================================================
def camera_thread():
    global latest_frame, running

    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        print("ERROR: Camera not opened")
        running = False
        return

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    while running:
        ret, frame = cap.read()
        if ret:
            with frame_lock:
                latest_frame = frame.copy()
        time.sleep(0.01)

    cap.release()

# =========================================================
# BRAIN THREAD
# =========================================================
def brain_thread():
    while running:
        with frame_lock:
            frame = latest_frame.copy() if latest_frame is not None else None

        if frame is None:
            time.sleep(0.02)
            continue

        try:
            img, ratio, pad = letterbox(frame)
            blob = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            blob = np.expand_dims(blob, 0).transpose(0, 3, 1, 2)

            raw = ort_session.run(None, {input_name: blob})
            dets = parse_yolo(raw, frame.shape, ratio, pad)

            dangers = [d for d in dets if d["class_id"] in DANGER_CLASS_IDS]
            persons = [d for d in dets if d["class_id"] == PERSON_CLASS_ID]

            danger_msg = ""
            if dangers:
                d = max(dangers, key=lambda x: x["score"])
                pos = get_position_text(d["box"], frame.shape[1])

                if d["label"] == "gun":
                    if pos == "center":
                        danger_msg = "Danger, gun in front"
                    else:
                        danger_msg = f"Danger, gun on the {pos}"
                else:
                    if pos == "center":
                        danger_msg = f"Warning, {d['label']} in front"
                    else:
                        danger_msg = f"Warning, {d['label']} on the {pos}"

            best_person = max(persons, key=lambda x: box_area(x["box"])) if persons else None

            with state_lock:
                shared_state["danger_text"] = danger_msg
                shared_state["p_count"] = len(persons)

                if best_person:
                    shared_state["person_box"] = best_person["box"]
                    shared_state["person_pos"] = get_position_text(best_person["box"], frame.shape[1])
                    shared_state["person_dist"] = get_distance_text(best_person["box"], frame.shape)
                else:
                    shared_state["person_box"] = None
                    shared_state["person_pos"] = "center"
                    shared_state["person_dist"] = ""
                    shared_state["desc"] = ""

            now = time.time()
            with state_lock:
                person_box = shared_state["person_box"]
                last_f = shared_state["last_f"]

            if not danger_msg and person_box is not None and (now - last_f > FLORENCE_INTERVAL):
                crop = safe_crop(frame, person_box, pad=12)

                if crop is not None and crop.size > 0:
                    prompt = "<CAPTION>"
                    image = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))

                    inputs = florence_processor(
                        text=prompt,
                        images=image,
                        return_tensors="pt"
                    )
                    inputs = {
                        k: v.to(device) if hasattr(v, "to") else v
                        for k, v in inputs.items()
                    }

                    with torch.no_grad():
                        out = florence_model.generate(
                            input_ids=inputs["input_ids"],
                            pixel_values=inputs["pixel_values"].to(device=device, dtype=torch_dtype),
                            max_new_tokens=30,
                            num_beams=2,
                            do_sample=False
                        )

                    text = florence_processor.batch_decode(
                        out,
                        skip_special_tokens=True
                    )[0]

                    text = clean_text(text)

                    with state_lock:
                        shared_state["desc"] = text
                        shared_state["last_f"] = now

        except Exception as e:
            print("Brain error:", e)

        time.sleep(YOLO_INTERVAL)

# =========================================================
# START THREADS
# =========================================================
threading.Thread(target=speech_worker, daemon=True).start()
threading.Thread(target=camera_thread, daemon=True).start()
threading.Thread(target=brain_thread, daemon=True).start()

# =========================================================
# MAIN LOOP
# =========================================================
try:
    while running:
        with state_lock:
            d_txt = shared_state["danger_text"]
            p_cnt = shared_state["p_count"]
            desc = shared_state["desc"]
            person_box = shared_state["person_box"]
            person_pos = shared_state["person_pos"]
            person_dist = shared_state["person_dist"]

        current_msg = ""

        if d_txt:
            current_msg = d_txt
        elif person_box is not None:
            current_msg = format_person_message(desc, person_pos, person_dist, p_cnt)

        if current_msg:
            speak(current_msg)

        time.sleep(MAIN_LOOP_INTERVAL)

except KeyboardInterrupt:
    print("\nStopping...")
    running = False
    time.sleep(1.0)