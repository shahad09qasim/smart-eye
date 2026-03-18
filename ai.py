import cv2
import time
import math
import threading
import torch
import pyttsx3
import mediapipe as mp
from ultralytics import YOLO


# ================= VOICE =================
class Voice:
    def __init__(self):
        self.engine = pyttsx3.init()
        self.engine.setProperty("rate", 170)
        self.last = ""
        self.time = 0
        self.busy = False

    def speak_worker(self, text):
        self.busy = True
        self.engine.say(text)
        self.engine.runAndWait()
        self.last = text
        self.time = time.time()
        self.busy = False

    def speak(self, text):
        if not text or self.busy: return
        if text == self.last and time.time() - self.time < 3.5: return
        threading.Thread(target=self.speak_worker, args=(text,), daemon=True).start()


# ================= DETECTOR =================
class Detector:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = YOLO("yolov8n.pt").to(self.device)

    def detect(self, frame):
        results = self.model(frame, imgsz=320, conf=0.4, verbose=False)
        out = []
        for r in results:
            for b in r.boxes:
                name = self.model.names[int(b.cls[0])]
                box = list(map(int, b.xyxy[0]))
                out.append({"name": name, "box": box})
        return out


# ================= BRAIN (العقل الاستنتاجي المطور) =================
class Brain:
    def __init__(self):
        self.w, self.h = 640, 480
        # إضافة مستشعر الوضعيات
        self.mp_pose = mp.solutions.pose.Pose(min_detection_confidence=0.5)

    def analyze(self, detections, frame):
        if not detections: return "path is clear"

        persons = [d for d in detections if d["name"] == "person"]
        items = [d for d in detections if d["name"] != "person"]

        # تحليل الوضعية لكل شخص
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pose_res = self.mp_pose.process(rgb)

        report = []

        for i, p in enumerate(persons):
            p_box = p["box"]
            p_w, p_h = p_box[2] - p_box[0], p_box[3] - p_box[1]
            status = "standing"

            # 1. كشف النوم والجلوس
            if p_w > p_h * 1.3:
                status = "lying down"
            elif p_h < 250:
                status = "sitting"

            # 2. كشف الحركات الدقيقة (بوسة، سلام)
            if pose_res.pose_landmarks:
                lm = pose_res.pose_landmarks.landmark
                # رفع اليد فوق مستوى الأنف = سلام
                #
                if lm[15].y < lm[0].y or lm[16].y < lm[0].y:
                    status = "waving or greeting"

                # كف اليد قريب جداً من الفم = بوسة
                dist_kiss = math.hypot(lm[15].x - lm[0].x, lm[15].y - lm[0].y)
                if dist_kiss < 0.08:
                    status = "giving a kiss"

            # 3. كشف التفاعل مع الأشياء (تلفون، أكل)
            for itm in items:
                # إذا كان الشيء قريب من مركز الشخص
                p_cx, p_cy = (p_box[0] + p_box[2]) / 2, (p_box[1] + p_box[3]) / 2
                i_cx, i_cy = (itm["box"][0] + itm["box"][2]) / 2, (itm["box"][1] + itm["box"][3]) / 2
                if math.hypot(p_cx - i_cx, p_cy - i_cy) < 150:
                    if itm["name"] == "cell phone": status = "using a phone"
                    if itm["name"] in ["apple", "sandwich"]: status = "eating"
                    if itm["name"] in ["bottle", "cup"]: status = "drinking"

            report.append(f"person {i + 1} is {status}")

        if not persons and items:
            report.append(f"I see a {items[0]['name']}")

        return " and ".join(report)


# ================= MAIN =================
class EyeAI:
    def __init__(self):
        self.voice = Voice()
        self.det = Detector()
        self.brain = Brain()

    def run(self):
        cap = cv2.VideoCapture(0)
        while True:
            ret, frame = cap.read()
            if not ret: break
            frame = cv2.flip(frame, 1)
            self.brain.w, self.brain.h = frame.shape[1], frame.shape[0]

            det = self.det.detect(frame)
            text = self.brain.analyze(det, frame)  # مررنا الـ frame للتحليل

            self.voice.speak(text)

            for d in det:
                b = d["box"]
                cv2.rectangle(frame, (b[0], b[1]), (b[2], b[3]), (0, 255, 0), 2)
                cv2.putText(frame, d["name"], (b[0], b[1] - 10), 1, 1, (0, 255, 0), 1)

            cv2.imshow("Smart Eye AI", frame)
            if cv2.waitKey(1) == 27: break
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    EyeAI().run()
