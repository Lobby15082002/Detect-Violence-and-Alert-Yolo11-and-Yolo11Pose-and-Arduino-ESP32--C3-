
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
CONF_VIOLENCE = 0.7

DIST_THRESHOLD = 10
MIN_GROUP_SIZE = 2
GROUP_STABLE_FRAMES = 30

ALERT_TIMEOUT = 1.0  # seconds
ALERT_COOLDOWN = 10
# HMM config
CONF_THRESHOLD_MIN = 0.3      # conf < này coi là miss nhiễu khi có ROI
MAX_MISS_TOLERANCE = 3        # cho phép miss liên tiếp tối đa 3 frames
NO_ROI_RESET_FRAMES = 10      # reset nếu không ROI >= 10 frames
# =========================================


# ================= HMM VIOLENCE =================
class HMMViolence:
    def __init__(self, window_size=30):
        self.pi = np.array([0.9, 0.1])  # Bias ban đầu về Non-V (0: Non-V, 1: V)
        self.A = np.array([[0.9, 0.1], [0.2, 0.8]])  # Transition: V bền vững
        self.window_size = window_size
        self.conf_history = []  # Sequence conf chỉ khi có ROI và conf tốt
        self.current_alpha = np.array([0.0, 0.0])  # Alpha cuối cùng
        self.no_roi_count = 0
        self.miss_count = 0  # Đếm miss liên tiếp (conf thấp khi has_roi=True)
        self.last_good_conf = 0.5  # Conf mặc định nếu miss đầu tiên

    def update(self, conf, has_roi):
        if not has_roi:
            self.no_roi_count += 1
            self.miss_count = 0  # Reset miss count vì không có ROI
            if self.no_roi_count >= NO_ROI_RESET_FRAMES:
                self.reset()
            return "NV", self.current_alpha[0], self.current_alpha[1]

        # Có ROI
        self.no_roi_count = 0

        if conf >= CONF_THRESHOLD_MIN:
            # Conf tốt → append và update
            self.conf_history.append(conf)
            self.last_good_conf = conf
            self.miss_count = 0
        else:
            # Conf thấp → miss nhiễu → không append, giữ sequence cũ
            self.miss_count += 1
            print(f"[DEBUG] Miss detection (conf={conf:.2f}), miss_count={self.miss_count}")

            if self.miss_count > MAX_MISS_TOLERANCE:
                # Miss quá giới hạn → coi episode kết thúc → reset
                self.reset()
                return "NV", 0.0, 0.0

            # Không append, giữ alpha cũ (không update mới)
            return "V" if self.current_alpha[1] > self.current_alpha[0] else "NV", \
                   self.current_alpha[0], self.current_alpha[1]

        # Update alpha nếu có append (hoặc sequence mới)
        O = np.array(self.conf_history)
        T = len(O)
        if T == 0:
            return "NV", 0.0, 0.0

        alpha = np.zeros((T, 2))
        alpha[0, 0] = self.pi[0] * (1 - O[0])
        alpha[0, 1] = self.pi[1] * O[0]

        for t in range(1, T):
            for j in range(2):
                emission = O[t] if j == 1 else (1 - O[t])
                alpha[t, j] = emission * np.sum(alpha[t-1, :] * self.A[:, j])

        self.current_alpha = alpha[-1, :]

        stable_label = "V" if alpha[-1, 1] > alpha[-1, 0] else "NV"
        return stable_label, alpha[-1, 0], alpha[-1, 1]

    def reset(self):
        print("[DEBUG] Reset HMM - episode ended")
        self.conf_history = []
        self.current_alpha = np.array([0.9, 0.0])  # Bias mạnh về Non-V
        self.miss_count = 0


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
csv_writer.writerow(["frame_id", "raw_label", "conf", "stable_label", "alpha_v", "alpha_nv"])


# ================= MAIN LOOP =================
group_counter = 0
frame_id = 0
hmm = HMMViolence()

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
    has_roi = False
    if group_counter >= GROUP_STABLE_FRAMES:
        gx1, gy1, gx2, gy2 = merge_boxes(valid_groups[0])
        roi = frame[gy1:gy2, gx1:gx2]
        if roi.size > 0 and roi_queue.empty():
            roi_queue.put((roi.copy(), (gx1, gy1, gx2, gy2)))
            has_roi = True

    # ===== LABEL =====
    raw_label = "NV"
    conf_display = 0.0
    with result_lock:
        if violence_result and time.time() - violence_result["time"] < ALERT_TIMEOUT:
            conf_display = violence_result["conf"]
            if violence_result["violence"]:
                raw_label = "V"

    # ===== HMM UPDATE =====
    stable_label, alpha_nv, alpha_v = hmm.update(conf_display, has_roi)

    # ===== LOG =====
    print(f"Frame {frame_id}: RAW={raw_label} Conf={conf_display:.2f} | STABLE={stable_label} (alpha V = {alpha_v:.2e}, alpha NV = {alpha_nv:.2e})")
    csv_writer.writerow([frame_id, raw_label, conf_display, stable_label, alpha_v, alpha_nv])

    # ===== GỬI ALERT =====
    current_time = time.time()
    # Gửi alert lần đầu hoặc sau khoảng cooldown
    if stable_label == "V" and (not alert_sent or (current_time - last_alert_time) >= ALERT_COOLDOWN):
        print("\n" + "="*50)
        print("🚨 PHÁT HIỆN VIOLENCE - GỬI ALERT!")
        print(f"Frame: {frame_id}, Conf: {conf_display:.2f}")
        print("="*50 + "\n")
        
        try:
            subprocess.Popen(["python", r"D:\Capstone project\Yolo\Alert.py"])
            alert_sent = True
            last_alert_time = current_time
        except Exception as e:
            print(f"❌ Lỗi khi gọi Alert.py: {e}")
    
    # Reset flag khi không còn violence
    if stable_label == "NV":
        alert_sent = False
    # ===== DRAW =====
    if stable_label == "V" and violence_result:
        x1, y1, x2, y2 = violence_result["bbox"]
        
        color = (0, 0, 255)
        label_text = f"Violence {conf_display:.2f}"
        
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
        
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7
        thickness = 2
        (text_width, text_height), baseline = cv2.getTextSize(
            label_text, font, font_scale, thickness
        )
        
        cv2.rectangle(
            frame,
            (x1, y1 - text_height - baseline - 10),
            (x1 + text_width + 10, y1),
            color,
            -1
        )
        
        cv2.putText(
            frame,
            label_text,
            (x1 + 5, y1 - 5),
            font,
            font_scale,
            (255, 255, 255),
            thickness
        )
        
    # ===== FPS =====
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

    # ===== SYNC =====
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