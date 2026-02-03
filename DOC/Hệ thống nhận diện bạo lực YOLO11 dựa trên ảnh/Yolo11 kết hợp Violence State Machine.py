
import cv2
import numpy as np
from ultralytics import YOLO
from collections import deque
import time
import threading
import queue
import csv
import subprocess

# ================= CONFIG =================
VIDEO_PATH = r"D:\Capstone project\Model\test_videos\realpredict2.mp4"

PERSON_MODEL = "yolo11s.pt"
VIOLENCE_MODEL = r"D:\Capstone project\Yolo\bestYOLO11m.engine"

CONF_PERSON = 0.5
CONF_VIOLENCE = 0.5

DIST_THRESHOLD = 10
MIN_GROUP_SIZE = 2
GROUP_STABLE_FRAMES = 30

ALERT_TIMEOUT = 1.0  # seconds
# =========================================


# ================= VIOLENCE STATE MACHINE =================
class ViolenceStateMachine:
    def __init__(self,
                 on_score_threshold=10,
                 off_strip_threshold=50,
                 v_reward=2,
                 nv_penalty=1):
        self.is_violence = False
        self.score = 0
        self.nv_strip_count = 0

        self.ON_SCORE_THRESHOLD = on_score_threshold
        self.OFF_STRIP_THRESHOLD = off_strip_threshold
        self.V_REWARD = v_reward
        self.NV_PENALTY = nv_penalty

    def update(self, frame_label):
        if not self.is_violence:
            if frame_label == "V":
                self.score += self.V_REWARD
            else:
                self.score = max(0, self.score - self.NV_PENALTY)

            if self.score >= self.ON_SCORE_THRESHOLD:
                self.is_violence = True
                self.score = 0
                self.nv_strip_count = 0
        else:
            if frame_label == "NV":
                self.nv_strip_count += 1
                if self.nv_strip_count >= self.OFF_STRIP_THRESHOLD:
                    self.is_violence = False
                    self.score = 0
                    self.nv_strip_count = 0
            else:
                self.nv_strip_count = 0

        return self.is_violence


# ================= UTILS =================
def box_distance(b1, b2):
    x11, y11, x12, y12 = b1
    x21, y21, x22, y22 = b2
    dx = max(x21 - x12, x11 - x22, 0)
    dy = max(y21 - y12, y11 - y22, 0)
    return np.sqrt(dx * dx + dy * dy)


def build_groups(boxes):
    n = len(boxes)
    visited = [False] * n
    groups = []

    for i in range(n):
        if visited[i]:
            continue

        q = deque([i])
        visited[i] = True
        group = [boxes[i]]

        while q:
            u = q.popleft()
            for v in range(n):
                if not visited[v]:
                    if box_distance(boxes[u], boxes[v]) < DIST_THRESHOLD:
                        visited[v] = True
                        q.append(v)
                        group.append(boxes[v])

        groups.append(group)
    return groups


def merge_boxes(group):
    xs1 = [b[0] for b in group]
    ys1 = [b[1] for b in group]
    xs2 = [b[2] for b in group]
    ys2 = [b[3] for b in group]
    return min(xs1), min(ys1), max(xs2), max(ys2)


# ================= LOAD MODELS =================
print("[INFO] Loading models...")
person_model = YOLO(PERSON_MODEL)
violence_model = YOLO(VIOLENCE_MODEL)

dummy = np.zeros((640, 640, 3), dtype=np.uint8)
violence_model(dummy, verbose=False)
print("[INFO] Models loaded")


# ================= OPEN VIDEO & FPS =================
cap = cv2.VideoCapture(VIDEO_PATH)

original_fps = cap.get(cv2.CAP_PROP_FPS)
if original_fps <= 0 or original_fps > 120:
    original_fps = 25
frame_time = 1.0 / original_fps

print(f"[INFO] Video FPS: {original_fps:.2f}")


# ================= THREAD =================
roi_queue = queue.Queue(maxsize=1)
result_lock = threading.Lock()
violence_result = None
stop_flag = False


def violence_worker():
    global violence_result
    while not stop_flag:
        item = roi_queue.get()
        if item is None:
            break

        roi, bbox = item

        results = violence_model(
            roi, conf=CONF_VIOLENCE,
            imgsz=640, half=True, verbose=False
        )

        violence = False
        max_conf = 0.0
        if results and results[0].boxes is not None:
            for box in results[0].boxes:
                violence = True
                max_conf = max(max_conf, float(box.conf.item()))

        with result_lock:
            violence_result = {
                "violence": violence,
                "conf": max_conf,
                "bbox": bbox,
                "time": time.time()
            }

        roi_queue.task_done()


threading.Thread(target=violence_worker, daemon=True).start()


# ================= CSV =================
log_file = open("frame_violence_log.csv", "w", newline="", encoding="utf-8")
csv_writer = csv.writer(log_file)
csv_writer.writerow(["frame_id", "label"])


# ================= MAIN LOOP =================
group_counter = 0
frame_id = 0
violence_fsm = ViolenceStateMachine()
alert_sent = False  # <<< THÊM

prev_time = time.time()

print("[INFO] Start processing...")

while cap.isOpened():
    frame_start_time = time.time()
    frame_id += 1

    ret, frame = cap.read()
    if not ret:
        break

    # ===== PERSON DETECTION =====
    results = person_model(frame, conf=CONF_PERSON, classes=[0], verbose=False)
    person_boxes = []
    for r in results:
        if r.boxes is not None:
            for box in r.boxes.xyxy.cpu().numpy():
                person_boxes.append(tuple(map(int, box)))

    # ===== GROUPING =====
    groups = build_groups(person_boxes)
    valid_groups = [g for g in groups if len(g) >= MIN_GROUP_SIZE]

    if valid_groups:
        group_counter += 1
    else:
        group_counter = 0
        with result_lock:
            violence_result = None

    # ===== SEND ROI =====
    if group_counter >= GROUP_STABLE_FRAMES:
        gx1, gy1, gx2, gy2 = merge_boxes(valid_groups[0])
        roi = frame[gy1:gy2, gx1:gx2]
        if roi.size > 0 and roi_queue.empty():
            roi_queue.put((roi.copy(), (gx1, gy1, gx2, gy2)))

    # ===== LABEL =====
    raw_label = "NV"
    conf_display = 0.0
    with result_lock:
        if violence_result and time.time() - violence_result["time"] < ALERT_TIMEOUT:
            conf_display = violence_result["conf"]
            if violence_result["violence"]:
                raw_label = "V"

    stable_label = "V" if violence_fsm.update(raw_label) else "NV"

    # ===== GỬI ALERT LẦN ĐẦU =====
    if stable_label == "V" and not alert_sent:
        print("\n" + "="*50)
        print("🚨 PHÁT HIỆN VIOLENCE LẦN ĐẦU - GỬI ALERT!")
        print("="*50 + "\n")
        try:
            subprocess.Popen(["python", r"D:\Capstone project\Yolo\Alert.py"])
            alert_sent = True
        except Exception as e:
            print(f"Lỗi khi gọi alert.py: {e}")

    # ===== DRAW =====
    # Chỉ vẽ khi là Violence
    if stable_label == "V" and violence_result:
        x1, y1, x2, y2 = violence_result["bbox"]
        
        color = (0, 0, 255)  # Red for Violence
        label_text = f"Violence {conf_display:.2f}"
        
        # Vẽ bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
        
        # Tính toán kích thước text để vẽ background
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7
        thickness = 2
        (text_width, text_height), baseline = cv2.getTextSize(
            label_text, font, font_scale, thickness
        )
        
        # Vẽ background cho text
        cv2.rectangle(
            frame,
            (x1, y1 - text_height - baseline - 10),
            (x1 + text_width + 10, y1),
            color,
            -1
        )
        
        # Vẽ text
        cv2.putText(
            frame,
            label_text,
            (x1 + 5, y1 - 5),
            font,
            font_scale,
            (255, 255, 255),  # White text
            thickness
        )
        
    print(f"Frame {frame_id}: RAW={raw_label} | STABLE={stable_label}")
    csv_writer.writerow([frame_id, raw_label, stable_label])
    
    # ===== FPS REAL =====
    now = time.time()
    fps_real = 1.0 / max(now - prev_time, 1e-6)
    prev_time = now

    cv2.putText(frame, f"FPS: {fps_real:.1f}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (255, 255, 0), 2)

    cv2.imshow("Violence Detection", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

    # ===== SYNC VIDEO FPS =====
    elapsed = time.time() - frame_start_time
    if elapsed < frame_time:
        time.sleep(frame_time - elapsed)


# ================= CLEANUP =================
stop_flag = True
roi_queue.put(None)

log_file.close()
cap.release()
cv2.destroyAllWindows()

print("[INFO] Done")