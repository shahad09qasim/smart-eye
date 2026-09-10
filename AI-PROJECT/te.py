import os
import warnings
import cv2
import torch
import time
import threading
from collections import deque
from PIL import Image
import pyttsx3
from transformers import AutoProcessor, AutoModelForCausalLM, pipeline
from ultralytics import YOLO
import mediapipe as mp

# =========================
# إعداد المسارات (قرص D)
# =========================
MODELS_PATH = r"D:\AI-PROJECT\models"
os.makedirs(MODELS_PATH, exist_ok=True)
os.environ["HF_HOME"] = MODELS_PATH
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

# =========================
# نظام الصوت المطور (حل مشكلة الصمت)
# =========================
speech_queue = deque(maxlen=3)  # طابور قصير لضمان الحداثة
is_speaking = False


def speech_worker():
    global is_speaking
    # تعريف المحرك داخل الـ Thread لضمان الاستقرار
    try:
        engine = pyttsx3.init("sapi5")
    except:
        engine = pyttsx3.init()

    engine.setProperty("rate", 180)
    engine.setProperty("volume", 1.0)

    while True:
        if speech_queue:
            text = speech_queue.popleft()
            try:
                is_speaking = True
                print(f"🔊 جاري النطق: {text}")
                engine.say(text)
                engine.runAndWait()
            except Exception as e:
                print(f"Speech Error: {e}")
            finally:
                is_speaking = False
        time.sleep(0.1)


threading.Thread(target=speech_worker, daemon=True).start()


def speak(text, interrupt=False):
    if not text: return
    if interrupt:
        speech_queue.clear()
    if len(speech_queue) < 2:
        speech_queue.append(text)


# =========================
# تحميل الموديلات (GIT + YOLO + Emotion)
# =========================
print("--- Loading Models on GPU ---")
# 1. GIT for Description
processor = AutoProcessor.from_pretrained("microsoft/git-base", cache_dir=MODELS_PATH)
git_model = AutoModelForCausalLM.from_pretrained("microsoft/git-base", torch_dtype=dtype, cache_dir=MODELS_PATH).to(
    device)
git_model.eval()

# 2. YOLO for Danger
yolo_model = YOLO("yolov8n.pt")

# 3. ViT for Emotion
emotion_pipe = pipeline("image-classification", model="trpakov/vit-face-expression",
                        device=0 if device == "cuda" else -1, model_kwargs={"cache_dir": MODELS_PATH})

# 4. MediaPipe for Hands (Waving)
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.5)
hand_history = deque(maxlen=10)

print("✅ All Models Loaded Successfully")


# =========================
# دوال التحليل
# =========================
def detect_wave(frame_rgb):
    results = hands.process(frame_rgb)
    if results.multi_hand_landmarks:
        wrist_x = results.multi_hand_landmarks[0].landmark[0].x
        hand_history.append(wrist_x)
        if len(hand_history) == 10:
            movement = max(hand_history) - min(hand_history)
            if movement > 0.15:  # حساسية الحركة
                hand_history.clear()
                return "جاي يسلّم"
    return ""


def get_analysis(frame):
    # 1. الخطر (YOLO)
    y_res = yolo_model(frame, verbose=False, conf=0.5)[0]
    labels = [yolo_model.names[int(b.cls)] for b in y_res.boxes]

    if "knife" in labels: return "ديري بالج، اكو سكين"
    if any(x in labels for x in ["car", "bus", "truck"]): return "انتبهي، اكو سيارة"

    # 2. الوصف (GIT)
    img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    inputs = processor(images=img_pil, return_tensors="pt").to(device)
    if device == "cuda": inputs = {k: v.to(dtype=dtype) if v.dtype == torch.float32 else v for k, v in inputs.items()}

    with torch.no_grad():
        out = git_model.generate(**inputs, max_new_tokens=15)
    desc = processor.batch_decode(out, skip_special_tokens=True)[0].lower()

    # 3. المشاعر (ViT)
    emo_res = emotion_pipe(img_pil)[0]['label'].lower()
    emo_map = {"happy": "وهو يضحك", "angry": "ومعصب", "sad": "وحزين", "surprise": "ومتفاجئ"}
    emo_txt = emo_map.get(emo_res, "")

    # 4. السلام (MediaPipe)
    wave_txt = detect_wave(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    # تحويل للعربي
    if "person" in desc or "man" in desc or "woman" in desc:
        res = "اكو شخص قدامك"
        if wave_txt: res = "اكو شخص جاي يسلم عليج"
        return f"{res} {emo_txt}"

    if "laptop" in desc: return "اكو لابتوب قدامك"
    if "phone" in desc: return "بيده موبايل"

    return desc


# =========================
# اللوب الرئيسي
# =========================
cap = cv2.VideoCapture(0)
last_analysis = 0

print("🚀 System Started...")
speak("النظام اشتغل وجاهز")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    now = time.time()
    if now - last_analysis > 4 and not is_speaking:
        result = get_analysis(frame)
        speak(result)
        last_analysis = now

    cv2.imshow("Smart Eye - Combined", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()