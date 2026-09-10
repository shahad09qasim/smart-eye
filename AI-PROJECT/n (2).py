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
from deep_sort_realtime.deepsort_tracker import DeepSort

# =========================================================
# PERSON ReID IMPORT (torchreid==0.2.5 COMPATIBLE)
# ---------------------------------------------------------
# torchreid 0.2.5 على PyPI لا يحتوي torchreid.utils.FeatureExtractor
# (هذا الـ wrapper موجود فقط بنسخة GitHub الأحدث من deep-person-reid).
# لذلك نستدعي المعمارية مباشرة عبر torchreid.models.build_model()
# ونشغّل استخراج الـ embedding يدوياً بدون الحاجة لـ FeatureExtractor.
# =========================================================
try:
    import torchreid
    TORCHREID_AVAILABLE = True
except Exception as _reid_import_error:
    torchreid = None
    TORCHREID_AVAILABLE = False
    print("WARNING: torchreid not available, using fallback color memory:", _reid_import_error)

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

CAMERA_INDEX = "http://192.168.100.209:81/stream"
IMG_SIZE = 640
CONF_THRES = 0.45
IOU_THRES = 0.45

YOLO_INTERVAL = 0.08
FLORENCE_INTERVAL = 3.0
MAIN_LOOP_INTERVAL = 0.10
REPEAT_COOLDOWN = 5.0  # لا يعيد نفس الجملة بسرعة
DESCRIPTION_GAP = 10.0  # أقل وقت بين وصف شخص وشخص ثاني
MEMORY_IOU_THRESHOLD = 0.25  # يمنع إعادة وصف نفس الشخص إذا تبدل الـ ID
MAX_DESCRIBED_MEMORY = 500  # ذاكرة الأشخاص تبقى طول تشغيل النظام

# threshold التعرف على الشخص (cosine similarity). كلما زاد يقل احتمال
# اعتبار شخصين مختلفين نفس الشخص. قيمة معقولة بين 0.75 و0.80، وقابلة للتعديل.
REID_SIM_THRESHOLD = 0.30
REID_MIN_GAP = 1.5
DEBUG_DETECTION = True
DEBUG_EVERY = 1.0
_last_debug_print = 0.0

PERSON_CLASS_ID = 0
DANGER_CLASS_IDS = {2, 3, 5, 7, 43}  # car, motorcycle, bus, truck, knife

COCO_NAMES = {
    0: "person",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
    43: "knife"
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

tracker = DeepSort(
    max_age=150,
    n_init=3
)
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
        results.append({
            "class_id": class_ids[i],
            "label": COCO_NAMES[class_ids[i]],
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


# =========================================================
# PERSON MEMORY - ReID (torchreid 0.2.5 compatible)
# =========================================================
REID_IMG_HEIGHT = 256
REID_IMG_WIDTH = 128
REID_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
REID_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def l2_normalize(vec):
    vec = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = np.linalg.norm(vec)
    if norm < 1e-8:
        return None
    return vec / norm

def cosine_similarity(a, b):
    if a is None or b is None:
        return -1.0
    return float(np.dot(a, b))

class PersonMemory:
    """
    ذاكرة الأشخاص خلال تشغيل البرنامج فقط.
    كل شخص جديد يوصف مرة واحدة عبر Florence، وإذا رجع لاحقاً أمام الكاميرا
    (حتى لو أعطاه DeepSORT track_id جديد) لا يُعاد وصفه أبداً طالما البرنامج
    شغّال. عند إغلاق البرنامج تنمسح الذاكرة تلقائياً لأنها موجودة بالـ RAM فقط.

    الاعتماد الأساسي: OSNet (عبر torchreid.models.build_model) لاستخراج
    embedding حقيقي للشخص ومقارنته بـ cosine similarity مقابل REID_SIM_THRESHOLD.
    fallback الألوان (color histogram) يُستخدم فقط كحل أخير إذا فشل تحميل
    أو تشغيل موديل الـ ReID، مع تحذير واضح بكل مرة.
    """

    def __init__(self, device_name, threshold=REID_SIM_THRESHOLD):
        self.threshold = threshold
        self.people = []  # كل عنصر: {"emb": np.array, "time": float}
        self.model = None
        self.use_torchreid = False
        self.device = device_name

        if TORCHREID_AVAILABLE:
            try:
                # osnet_x0_25 خفيف وسريع ومناسب لتشغيل حي على كاميرا.
                # torchreid==0.2.5 يدعم build_model مباشرة بدون FeatureExtractor.
                self.model = torchreid.models.build_model(
                    name="osnet_x0_25",
                    num_classes=1000,   # قيمة اعتباطية، لسنا نستخدم الـ classifier
                    loss="softmax",
                    pretrained=True
                )
                self.model.eval()
                self.model.to(self.device)
                self.use_torchreid = True
                print("Person ReID (torchreid OSNet x0_25) ready ✓")
            except Exception as e:
                print("WARNING: torchreid OSNet failed to load, using fallback color memory:", e)
                self.model = None
                self.use_torchreid = False
        else:
            print("WARNING: torchreid missing -> using fallback color memory. "
                  "Re-identification accuracy will be reduced and people may be "
                  "re-described more often than expected.")

    # -----------------------------------------------------
    # Fallback: color histogram embedding (last resort only)
    # -----------------------------------------------------
    def _color_embedding(self, crop):
        try:
            if crop is None or crop.size == 0:
                return None
            crop = cv2.resize(crop, (96, 192))
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1, 2], None, [16, 8, 8], [0, 180, 0, 256, 0, 256])
            hist = cv2.normalize(hist, hist).flatten()
            return l2_normalize(hist)
        except Exception:
            return None

    # -----------------------------------------------------
    # Real ReID: manual OSNet preprocessing + forward pass
    # (compatible with torchreid==0.2.5, no FeatureExtractor needed)
    # -----------------------------------------------------
    def _preprocess(self, crop):
        img = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (REID_IMG_WIDTH, REID_IMG_HEIGHT), interpolation=cv2.INTER_LINEAR)
        img = img.astype(np.float32) / 255.0
        img = (img - REID_MEAN) / REID_STD
        img = img.transpose(2, 0, 1)  # HWC -> CHW
        tensor = torch.from_numpy(img).unsqueeze(0).float()
        return tensor

    def _torchreid_embedding(self, crop):
        try:
            tensor = self._preprocess(crop).to(self.device)
            with torch.no_grad():
                # بوضع eval، موديلات OSNet بمكتبة torchreid ترجع مباشرة
                # feature vector (بدون classifier logits) عندما لا نمرر
                # return_featuremaps=True. هذا سلوك ثابت بمعمارية osnet.py
                # الأساسية الموجودة بكل إصدارات المكتبة، بما فيها 0.2.5.
                feat = self.model(tensor)
                if isinstance(feat, (tuple, list)):
                    feat = feat[0]
                feat = feat.detach().cpu().numpy()[0]
            return l2_normalize(feat)
        except Exception as e:
            print("ReID feature error, falling back to color memory:", e)
            return None

    def get_embedding(self, crop):
        if crop is None or crop.size == 0:
            return None

        if self.use_torchreid and self.model is not None:
            emb = self._torchreid_embedding(crop)
            if emb is not None:
                return emb
            print("WARNING: using fallback color memory for this crop (ReID inference failed).")

        return self._color_embedding(crop)

    def is_known(self, emb):
        if emb is None:
            return False, -1.0
        best_sim = -1.0
        for item in self.people:
            sim = cosine_similarity(emb, item["emb"])
            if sim > best_sim:
                best_sim = sim
            if sim >= self.threshold:
                return True, best_sim
        return False, best_sim

    def remember(self, emb):
        if emb is None:
            return
        self.people.append({"emb": emb, "time": time.time()})
        if len(self.people) > MAX_DESCRIBED_MEMORY:
            self.people = self.people[-MAX_DESCRIBED_MEMORY:]

person_memory = PersonMemory(device)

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

def box_iou(boxA, boxB):
    ax1, ay1, ax2, ay2 = boxA
    bx1, by1, bx2, by2 = boxB

    x1 = max(ax1, bx1)
    y1 = max(ay1, by1)
    x2 = min(ax2, bx2)
    y2 = min(ay2, by2)

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    areaA = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    areaB = max(0, bx2 - bx1) * max(0, by2 - by1)

    return inter / max(1, areaA + areaB - inter)

def is_box_already_described(box, described_boxes, threshold=0.45):
    for old_box in described_boxes:
        if box_iou(box, old_box) > threshold:
            return True
    return False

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
    "last_f": 0.0,
    "p_count": 0,
    "pending_text": "",
    "last_person_id": None
}
frame_lock = threading.Lock()
state_lock = threading.Lock()
latest_frame = None

# =========================================================
# CAMERA THREAD
# =========================================================
def camera_thread():
    global latest_frame, running

    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_FFMPEG)

    if not cap.isOpened():
        print("ERROR: Camera not opened")
        running = False
        return

    print("Camera opened ✓")

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    while running:
        ret, frame = cap.read()

        if not ret or frame is None:
            time.sleep(0.05)
            continue

        with frame_lock:
            latest_frame = frame.copy()

        # عرض بث الكامرة
        cv2.imshow("SHIN Camera", frame)

        # اضغطي q حتى تغلقين البرنامج
        if cv2.waitKey(1) & 0xFF == ord("q"):
            running = False
            break

        time.sleep(0.01)

    cap.release()
    cv2.destroyAllWindows()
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

            global _last_debug_print
            debug_now = time.time()
            do_debug = DEBUG_DETECTION and (debug_now - _last_debug_print > DEBUG_EVERY)
            if do_debug:
                _last_debug_print = debug_now
                print("YOLO persons:", len(persons), "dangers:", len(dangers))

            # -----------------------------
            # Danger has priority
            # -----------------------------
            danger_msg = ""
            if dangers:
                d = max(dangers, key=lambda x: x["score"])
                pos = get_position_text(d["box"], frame.shape[1])
                if pos == "center":
                    danger_msg = f"Warning, {d['label']} in front"
                else:
                    danger_msg = f"Warning, {d['label']} on the {pos}"

            # -----------------------------
            # DeepSORT tracking for persons
            # -----------------------------
            deep_dets = []
            for d in persons:
                x1, y1, x2, y2 = d["box"]
                deep_dets.append(([x1, y1, x2 - x1, y2 - y1], d["score"], "person"))

            tracks = tracker.update_tracks(deep_dets, frame=frame)
            if do_debug:
                print("DeepSORT tracks:", len(tracks))

            confirmed_people = []
            for tr in tracks:
                if not tr.is_confirmed():
                    continue

                track_id = tr.track_id
                l, t, r, b = tr.to_ltrb()
                box = [int(l), int(t), int(r), int(b)]

                if box_area(box) <= 300:
                    continue

                confirmed_people.append({
                    "track_id": track_id,
                    "box": box,
                    "area": box_area(box)
                })

            if do_debug:
                print("Confirmed:", len(confirmed_people))

            now = time.time()

            with state_lock:
                last_f = shared_state["last_f"]
                shared_state["danger_text"] = danger_msg
                shared_state["p_count"] = len(confirmed_people) if confirmed_people else len(persons)

            # إذا أكو خطر، لا نصف الأشخاص حتى لا نزعج المستخدم بوصف غير مهم
            if danger_msg:
                time.sleep(YOLO_INTERVAL)
                continue

            # لا نشغل Florence بسرعة عالية. إذا أكو أكثر من شخص، ينتقل للثاني بعد gap.
            if now - last_f < DESCRIPTION_GAP:
                time.sleep(YOLO_INTERVAL)
                continue

            # نرتب من الأقرب للأبعد. كل شخص جديد فقط يتوصف.
            confirmed_people.sort(key=lambda x: x["area"], reverse=True)

            selected_person = None
            selected_embedding = None
            selected_similarity = -1.0

            for p in confirmed_people:
                box = p["box"]
                crop_for_reid = safe_crop(frame, box, pad=6)
                if crop_for_reid is None or crop_for_reid.size == 0:
                    continue

                emb = person_memory.get_embedding(crop_for_reid)
                if emb is None:
                    continue

                known, sim = person_memory.is_known(emb)

                # إذا الشخص معروف بالذاكرة، لا يوصف مهما تغير Track ID
                if known:
                    if do_debug:
                        print("Known person skipped. sim=", round(sim, 3))
                    continue

                # نحفظه فوراً قبل تشغيل Florence حتى لا يتكرر أثناء تأخير الوصف
                person_memory.remember(emb)
                if do_debug:
                    print("NEW person selected for description. track=", p["track_id"], "sim=", round(sim, 3))

                selected_person = p
                selected_embedding = emb
                break

            # كل الأشخاص الموجودين معروفين مسبقاً؛ اسكت
            if selected_person is None:
                if do_debug and confirmed_people:
                    print("No new person to describe: all known or embedding failed")
                time.sleep(YOLO_INTERVAL)
                continue

            person_box = selected_person["box"]
            current_person_id = selected_person["track_id"]
            crop = safe_crop(frame, person_box, pad=8)

            if crop is None or crop.size == 0:
                time.sleep(YOLO_INTERVAL)
                continue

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
                    max_new_tokens=22,
                    num_beams=2,
                    do_sample=False
                )

            text = florence_processor.batch_decode(out, skip_special_tokens=True)[0]
            text = clean_text(text)
            if not text:
                text = "person detected"

            pos = get_position_text(person_box, frame.shape[1])
            dist = get_distance_text(person_box, frame.shape)
            msg = format_person_message(text, pos, dist, len(confirmed_people))

            with state_lock:
                shared_state["pending_text"] = msg
                shared_state["last_f"] = now
                shared_state["last_person_id"] = current_person_id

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
            pending_text = shared_state["pending_text"]
            shared_state["pending_text"] = ""

        if d_txt:
            speak(d_txt)
        elif pending_text:
            speak(pending_text)

        time.sleep(MAIN_LOOP_INTERVAL)

except KeyboardInterrupt:
    print("\nStopping...")
    running = False
    time.sleep(1.0)