from ultralytics import YOLO

model = YOLO('yolov8n.pt')  # load a pretrained YOLOv8n model

model.train(
    data='Vehicles_Detection/data.yaml', 
    epochs=50,
    device='cpu',
    verbose=True
)
