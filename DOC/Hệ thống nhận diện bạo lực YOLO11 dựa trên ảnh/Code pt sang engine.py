from ultralytics import YOLO

# Đường dẫn model .pt
model = YOLO("Best.pt")

# Export sang TensorRT engine
model.export(
    format="engine",      # TensorRT
    imgsz=640,             # kích thước ảnh
    half=True,             # FP16 (nên bật nếu GPU hỗ trợ)
    device=0               # GPU id
)
