
import threading
import time
from collections import defaultdict, deque
from queue import Empty, Full, Queue
from pathlib import Path
import cv2
import numpy as np
import tensorflow as tf
from dataclasses import dataclass
import subprocess  # ← THÊM IMPORT

from ultralytics import YOLO
from filterpy.kalman import KalmanFilter
from scipy.optimize import linear_sum_assignment


# ─────────────────────────────────────────────────────────────────────
# CONSTANTS & SKELETON
# ─────────────────────────────────────────────────────────────────────

CONF_THRESH         = 0.2
MIN_SCALE           = 1e-2
MAX_RADIUS          = 2.0
FEATURE_CHANNELS    = 7
JOINTS_PER_PERSON   = 17

# ← THÊM CONFIG ALERT
ALERT_COOLDOWN = 10  # seconds - thời gian chờ giữa các lần gửi alert

SKELETON = [
    (0,1), (0,2), (1,3), (2,4), (0,5), (0,6),
    (5,6), (5,7), (7,9), (6,8), (8,10),
    (5,11), (6,12), (11,12), (11,13), (13,15), (12,14), (14,16)
]

SKELETON_COLORS = {
    (0,1): (0, 255, 255), (0,2): (0, 255, 255), (1,3): (0, 255, 255), (2,4): (0, 255, 255),
    (0,5): (255, 0, 255), (0,6): (255, 0, 255), (5,6): (255, 0, 255),
    (5,7): (255, 128, 0), (7,9): (255, 128, 0), (6,8): (255, 128, 0), (8,10): (255, 128, 0),
    (5,11): (0, 0, 255), (6,12): (0, 0, 255), (11,12): (0, 0, 255),
    (11,13): (0, 128, 255), (13,15): (0, 128, 255),
    (12,14): (0, 128, 255), (14,16): (0, 128, 255),
}


# ─────────────────────────────────────────────────────────────────────
# STATE MACHINE - Ổn định đầu ra
# ─────────────────────────────────────────────────────────────────────

class ViolenceStateMachine:
    def __init__(self,
                 on_score_threshold=5,
                 off_strip_threshold=4,
                 v_reward=2,
                 nv_penalty=1):
        self.is_violence = False
        self.score = 0
        self.nv_strip_count = 0
        self.window_count = 0

        self.ON_SCORE_THRESHOLD = on_score_threshold
        self.OFF_STRIP_THRESHOLD = off_strip_threshold
        self.V_REWARD = v_reward
        self.NV_PENALTY = nv_penalty
        
        # ← THÊM BIẾN TRACKING ALERT
        self.alert_sent = False
        self.last_alert_time = 0

    def update(self, frame_label, prob=0.0):
        self.window_count += 1
        
        # Lưu trạng thái cũ để detect transition
        was_violence = self.is_violence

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
                    self.alert_sent = False  # ← Reset flag khi tắt violence
            else:
                self.nv_strip_count = 0

        print(f"Window {self.window_count}: {frame_label} (prob = {prob:.4f}) | State: {'V' if self.is_violence else 'NV'}")

        # ═════ GỬI ALERT ═════
        current_time = time.time()
        
        # Gửi alert khi: bật violence VÀ (chưa gửi HOẶC đã qua cooldown)
        if self.is_violence and (not self.alert_sent or (current_time - self.last_alert_time) >= ALERT_COOLDOWN):
            print("\n" + "="*50)
            print("🚨 PHÁT HIỆN VIOLENCE - GỬI ALERT!")
            print(f"Window: {self.window_count}, Prob: {prob:.4f}")
            print("="*50 + "\n")
            
            try:
                subprocess.Popen(["python", r"D:\Capstone project\Yolo\Alert.py"])
                self.alert_sent = True
                self.last_alert_time = current_time
            except Exception as e:
                print(f"❌ Lỗi khi gọi Alert.py: {e}")

        return self.is_violence


# ─────────────────────────────────────────────────────────────────────
# CLASSES & HELPERS (giữ nguyên)
# ─────────────────────────────────────────────────────────────────────

class PoseEstimator:
    def __init__(self, weights="yolo11m-pose.pt", imgsz=640, conf=0.25, iou=0.5, device="auto", max_det=50):
        self.model = YOLO(weights)
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        self.device = device
        self.max_det = max_det
    
    def _result_to_detections(self, res):
        detections = []
        if res.boxes is None or res.keypoints is None:
            return detections
        boxes = res.boxes.xyxy.cpu().numpy()
        scores = res.boxes.conf.cpu().numpy()
        classes = res.boxes.cls.cpu().numpy()
        keypoints = res.keypoints.data.cpu().numpy()
        for bbox, score, cls, kp in zip(boxes, scores, classes, keypoints):
            if int(cls) != 0: continue
            detections.append((bbox.astype(float), float(score), int(cls), kp[:, :3].astype(float)))
        return detections
    
    def infer(self, frame):
        res = self.model.predict(source=frame, imgsz=self.imgsz, conf=self.conf, iou=self.iou,
                                 device=self.device, max_det=self.max_det, verbose=False)[0]
        return self._result_to_detections(res)


def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0]); yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2]); yB = min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return inter / (areaA + areaB - inter + 1e-6)


class KFTrack:
    count = 0
    def __init__(self, bbox, keypoints):
        self.id = KFTrack.count; KFTrack.count += 1
        self.kf = KalmanFilter(dim_x=8, dim_z=4)
        dt = 1.0
        self.kf.F = np.eye(8)
        for i in range(4): self.kf.F[i, i+4] = dt
        self.kf.H = np.zeros((4,8))
        self.kf.H[0,0] = self.kf.H[1,1] = self.kf.H[2,2] = self.kf.H[3,3] = 1.0
        self.kf.P *= 10.0
        self.kf.R *= 1.0
        self.kf.Q *= 0.01
        self.time_since_update = 0
        self.hits = 1
        self.keypoints = keypoints
        x, y, w, h = self._xyxy_to_xywh(bbox)
        self.kf.x[:4] = np.array([[x],[y],[w],[h]])
    
    def predict(self):
        self.kf.predict()
        self.time_since_update += 1
        return self.get_bbox()
    
    def update(self, bbox, keypoints):
        x, y, w, h = self._xyxy_to_xywh(bbox)
        self.kf.update(np.array([x,y,w,h]))
        self.time_since_update = 0
        self.hits += 1
        self.keypoints = keypoints
    
    def get_bbox(self):
        x,y,w,h = self.kf.x[:4].flatten()
        return self._xywh_to_xyxy([x,y,w,h])
    
    @staticmethod
    def _xyxy_to_xywh(b):
        return ((b[0]+b[2])/2, (b[1]+b[3])/2, b[2]-b[0], b[3]-b[1])
    
    @staticmethod
    def _xywh_to_xyxy(b):
        x,y,w,h = b
        return np.array([x-w/2, y-h/2, x+w/2, y+h/2])


class Tracker:
    def __init__(self, max_age=30, min_hits=5, iou_threshold=0.0):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.tracks = []
    
    def step(self, detections):
        for t in self.tracks:
            t.predict()
        if not detections and not self.tracks:
            return []
        cost = np.ones((len(self.tracks), len(detections))) * 1.0
        for i, t in enumerate(self.tracks):
            for j, d in enumerate(detections):
                cost[i,j] = 1 - iou(t.get_bbox(), d[0])
        if self.tracks and detections:
            r, c = linear_sum_assignment(cost)
            assigned = set()
            for i, j in zip(r, c):
                if cost[i,j] <= (1 - self.iou_threshold):
                    self.tracks[i].update(detections[j][0], detections[j][3])
                    assigned.add(j)
            for j, d in enumerate(detections):
                if j not in assigned:
                    self.tracks.append(KFTrack(d[0], d[3]))
            self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]
        else:
            for d in detections:
                self.tracks.append(KFTrack(d[0], d[3]))
        outputs = [(t.id, t.get_bbox(), t.keypoints) for t in self.tracks if t.hits >= self.min_hits]
        return outputs


class FrameSource:
    def __init__(self, source):
        self.cap = cv2.VideoCapture(source)
    
    def read(self):
        return self.cap.read()
    
    def release(self):
        self.cap.release()


def _normalize_track(track_seq, frame_shape, seq_len):
    H, W = frame_shape
    seq = list(track_seq)[-seq_len:]
    if len(seq) < seq_len:
        pad = np.zeros_like(seq[0]) if seq else np.zeros((17, 3), dtype=np.float32)
        seq += [pad.copy() for _ in range(seq_len - len(seq))]
    
    skeleton = np.stack(seq).astype(np.float32)
    skeleton[..., 0] /= max(W, 1e-6)
    skeleton[..., 1] /= max(H, 1e-6)

    coords = skeleton[..., :2]
    conf = skeleton[..., 2:3]
    low_conf_mask = np.repeat(conf < CONF_THRESH, 2, axis=2)
    coords[low_conf_mask] = 0.0

    hip_center = coords[:, [11,12]].mean(axis=1, keepdims=True)
    coords -= hip_center

    shoulder_dist = np.linalg.norm(coords[:,5] - coords[:,6], axis=-1)
    valid = shoulder_dist > MIN_SCALE
    scale = shoulder_dist[valid].mean() if np.any(valid) else 1.0
    coords /= max(scale, MIN_SCALE)

    radius_mask = np.linalg.norm(coords, axis=-1, keepdims=True) > MAX_RADIUS
    coords[np.repeat(radius_mask, 2, axis=2)] = 0.0

    vel = np.zeros_like(coords)
    vel[1:] = coords[1:] - coords[:-1]
    acc = np.zeros_like(coords)
    acc[2:] = vel[2:] - vel[1:-1]

    return np.concatenate([coords, vel, acc, conf], axis=-1)


def build_bilstm_input_tensor(track_histories, seq_len, frame_shape, max_persons, min_len):
    candidates = []
    for tid, hist in track_histories.items():
        if len(hist) < min_len: continue
        conf_mean = np.mean([kp[:,2].mean() for kp in hist])
        candidates.append((len(hist), conf_mean, tid, hist))
    
    if not candidates:
        return np.zeros((seq_len, max_persons * 17 * 7), dtype=np.float32)
    
    candidates.sort(reverse=True)
    selected = candidates[:max_persons]
    
    tracks_norm = [_normalize_track(hist, frame_shape, seq_len) for _,_,_,hist in selected]
    while len(tracks_norm) < max_persons:
        tracks_norm.append(np.zeros((seq_len, 17, 7), dtype=np.float32))
    
    stack = np.stack(tracks_norm)
    stack = np.transpose(stack, (1,0,2,3))
    return stack.reshape(seq_len, -1).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────
# MODEL & WORKERS
# ─────────────────────────────────────────────────────────────────────

def load_keras_classifier(model_path):
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(str(path))
    model = tf.keras.models.load_model(path)
    print(f"✓ Loaded model: {path}")
    print(f"  Input: {model.input_shape} | Output: {model.output_shape}")
    return model


def inference_worker_tf(work_queue, result_state, lock, model, threshold, state_machine):
    while True:
        item = work_queue.get()
        if item is None: break
        idx, skeleton = item
        pred = model.predict(np.expand_dims(skeleton, 0), verbose=0)[0, 0]
        
        label = "V" if pred >= threshold else "NV"
        
        with lock:
            state_machine.update(label, pred)
            result_state["window_id"] = idx
            result_state["prob"] = float(pred)
        
        work_queue.task_done()


def detection_worker(frame_queue, result_queue, pose, tracker, max_persons):
    while True:
        item = frame_queue.get()
        if item is None: break
        idx, frame = item
        dets = pose.infer(frame)
        dets = sorted(dets, key=lambda x: x[1], reverse=True)[:max_persons]
        tracks = tracker.step(dets)
        result_queue.put((idx, tracks, frame.shape[:2]))
        frame_queue.task_done()


# ─────────────────────────────────────────────────────────────────────
# PROXIMITY CHECK
# ─────────────────────────────────────────────────────────────────────

def box_distance(b1, b2):
    x11, y11, x12, y12 = b1
    x21, y21, x22, y22 = b2
    dx = max(x21 - x12, x11 - x22, 0)
    dy = max(y21 - y12, y11 - y22, 0)
    return np.sqrt(dx**2 + dy**2)


def has_close_pair(tracks, dist_threshold_px):
    if len(tracks) < 2:
        return False
    bboxes = [t[1] for t in tracks]
    for i in range(len(bboxes)):
        for j in range(i+1, len(bboxes)):
            dist = box_distance(bboxes[i], bboxes[j])
            if dist <= dist_threshold_px:
                return True
    return False


# ─────────────────────────────────────────────────────────────────────
# MAIN DEMO FUNCTION
# ─────────────────────────────────────────────────────────────────────

def run_bilstm_demo_live(
    video,
    model_path,
    weights="yolo11m-pose.pt",
    device="cuda",
    seq_len=30,
    stride=15,
    threshold=0.45,
    dist_threshold_px=120,
    queue_size=4,
    det_queue_size=3,
    max_persons=3,
):
    print("="*70)
    print(" VIOLENCE DETECTION - STABLE STATE MACHINE + ALERT".center(70))
    print("="*70)
    
    video_path = Path(video)
    if not video_path.is_file():
        raise FileNotFoundError(str(video_path))
    
    model = load_keras_classifier(model_path)
    fs = FrameSource(video_path)
    pose = PoseEstimator(weights=weights, device=device)
    tracker = Tracker(max_age=30, min_hits=5, iou_threshold=0.0)
    
    original_fps = fs.cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_delay_ms = max(1, int(1000 / original_fps))
    
    width = int(fs.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(fs.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Video: {width}x{height} @ {original_fps:.1f} FPS")
    print(f"Proximity threshold: {dist_threshold_px} pixels")
    print(f"Window size: {seq_len} frames | Stride: {stride} frames")
    print(f"Alert cooldown: {ALERT_COOLDOWN} seconds")
    print("-"*70)
    
    # Khởi tạo state machine với alert
    state_machine = ViolenceStateMachine(
        on_score_threshold=5,
        off_strip_threshold=4,
        v_reward=2,
        nv_penalty=1
    )

    work_queue = Queue(maxsize=queue_size)
    result_state = {"prob": 0.0, "window_id": -1}
    state_lock = threading.Lock()
    
    inference_thread = threading.Thread(
        target=inference_worker_tf,
        args=(work_queue, result_state, state_lock, model, threshold, state_machine),
        daemon=True
    )
    inference_thread.start()
    
    frame_queue = Queue(maxsize=det_queue_size)
    result_queue = Queue(maxsize=det_queue_size * 2)
    det_thread = threading.Thread(
        target=detection_worker,
        args=(frame_queue, result_queue, pose, tracker, max_persons),
        daemon=True
    )
    det_thread.start()
    
    track_histories = defaultdict(lambda: deque(maxlen=seq_len))
    track_last_seen = {}
    frame_idx = 0
    last_infer_idx = -1
    min_len = max(4, seq_len // 2)
    latest_tracks = []
    frame_shape = None
    prev_time = time.time()
    
    cv2.namedWindow("Violence Detection", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Violence Detection", width, height)
    
    try:
        while True:
            ok, frame = fs.read()
            if not ok: break
            frame_idx += 1
            
            try:
                frame_queue.put_nowait((frame_idx, frame.copy()))
            except Full:
                pass
            
            while True:
                try:
                    proc_idx, tracks, det_shape = result_queue.get_nowait()
                except Empty:
                    break
                
                frame_shape = det_shape
                
                for tid, bbox, kp in tracks:
                    track_histories[tid].append(kp.copy())
                    track_last_seen[tid] = proc_idx
                
                stale = [tid for tid, last in track_last_seen.items() if proc_idx - last > seq_len]
                for tid in stale:
                    track_histories.pop(tid, None)
                    track_last_seen.pop(tid, None)
                
                latest_tracks = tracks
                
                close_enough = has_close_pair(latest_tracks, dist_threshold_px)
                
                if frame_shape and proc_idx >= min_len and (proc_idx - min_len) % stride == 0 and proc_idx != last_infer_idx:
                    if close_enough and not work_queue.full():
                        skeleton = build_bilstm_input_tensor(
                            track_histories, seq_len, frame_shape, max_persons, min_len)
                        work_queue.put((proc_idx, skeleton))
                    else:
                        with state_lock:
                            state_machine.update("NV", 0.0)
                            result_state["window_id"] = proc_idx
                            result_state["prob"] = 0.0
                    last_infer_idx = proc_idx
            
            # Lấy trạng thái violence từ state machine
            is_violence = state_machine.is_violence
            
            curr_time = time.time()
            fps_real = 1 / (curr_time - prev_time + 1e-6) if curr_time > prev_time else 0.0
            prev_time = curr_time
            
            # Visualization
            cv2.putText(frame, f"FPS: {fps_real:.1f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            
            for tid, bbox, keypoints in latest_tracks:
                x1,y1,x2,y2 = bbox.astype(int)
                color = (0,0,255) if is_violence else (0,255,0)
                cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
                
                label = f"ID {tid}"
                if is_violence:
                    label += " Violence"
                
                (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                bg = (0,0,255) if is_violence else (0,255,0)
                txt_col = (255,255,255) if is_violence else (0,0,0)
                
                cv2.rectangle(frame, (x1, y1 - lh - 10), (x1 + lw + 8, y1), bg, -1)
                cv2.putText(frame, label, (x1 + 4, y1 - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, txt_col, 2)
                
                for conn, col in SKELETON_COLORS.items():
                    i,j = conn
                    p1, p2 = keypoints[i], keypoints[j]
                    if p1[2] > 0.1 and p2[2] > 0.1:
                        cv2.line(frame, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), col, 2)
                
                for k, (x,y,c) in enumerate(keypoints):
                    if c > 0.1:
                        kp_col = (0,255,255) if k<=4 else (255,128,0) if k<=10 else (0,128,255)
                        cv2.circle(frame, (int(x), int(y)), 4, kp_col, -1)
            
            cv2.imshow("Violence Detection", frame)
            key = cv2.waitKey(frame_delay_ms) & 0xFF
            if key == ord('q'): break
            if key == ord('s'):
                cv2.imwrite(f"screenshot_{frame_idx}.jpg", frame)
                print(f"Saved screenshot_{frame_idx}.jpg")
    
    finally:
        print("\nCleaning up...")
        frame_queue.put(None)
        work_queue.put(None)
        det_thread.join()
        inference_thread.join()
        fs.release()
        cv2.destroyAllWindows()
        print("Done!")


if __name__ == "__main__":
    VIDEO_PATH = r"D:\Capstone project\Model\test_videos\realpredict3.mp4"
    MODEL_PATH = r"D:\Capstone project\Yolo\final_model1.keras"
    POSE_WEIGHTS = r"yolo11m-pose.pt"
    
    DEVICE = "cuda"
    THRESHOLD = 0.45
    DISTANCE_THRESHOLD_PX = 20
    
    run_bilstm_demo_live(
        video=VIDEO_PATH,
        model_path=MODEL_PATH,
        weights=POSE_WEIGHTS,
        device=DEVICE,
        seq_len=30,
        stride=15,
        threshold=THRESHOLD,
        dist_threshold_px=DISTANCE_THRESHOLD_PX,
        queue_size=4,
        det_queue_size=3,
        max_persons=3,
    )