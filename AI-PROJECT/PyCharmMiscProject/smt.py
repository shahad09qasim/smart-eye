import cv2
import torch
import time
from PIL import Image
import pyttsx3
from transformers import AutoProcessor, AutoModelForVision2Seq

# 1. إعداد الصوت
try:
    engine = pyttsx3.init("sapi5")
except:
    engine = pyttsx3.init()

engine.setProperty("rate", 180)
engine.setProperty("volume", 1.0)

def speak(text):
    if text:
        print(f"👁️ Eye Observation: {text}")
        engine.say(text)
        engine.runAndWait()

# رسالة بداية
speak("Smart eye system is starting. Loading vision brain.")

# 2. إعداد المودل
model_id = "microsoft/git-base"
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"--- Running on: {device} ---")

processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForVision2Seq.from_pretrained(
    model_id,
    torch_dtype=torch.float16 if device == "cuda" else torch.float32
).to(device)

speak("Vision is ready. I can see everything now.")

# 3. إعداد الكامرة
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

last_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("Camera error")
        break

    cv2.imshow("Smart Eye - Real Time Vision", frame)

    # تحليل كل 4 ثواني
    if time.time() - last_time > 4:
        last_time = time.time()

        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        inputs = processor(images=image, return_tensors="pt")
        inputs = {
            k: (v.to(device=device, dtype=torch.float16) if v.dtype.is_floating_point else v.to(device))
            for k, v in inputs.items()
        }

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=35,
                num_beams=5,
                repetition_penalty=1.2
            )

        description = processor.batch_decode(output_ids, skip_special_tokens=True)[0].strip()

        if description:
            speak(description)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        speak("Closing vision system. Goodbye.")
        break

cap.release()
cv2.destroyAllWindows()