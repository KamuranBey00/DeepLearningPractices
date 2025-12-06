from ultralytics import YOLO

import cv2

model = YOLO("runs/detect/train/weights/best.pt")

image_path = "test1.png"

image = cv2.imread(image_path)

results = model(image)[0]
print("Results:", results)


for box in results.boxes:
    x1, y1, x2, y2 = map(int, box.xyxy[0])
    conf = box.conf[0]
    cls = int(box.cls[0])
    label = model.names[cls]
    
    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(image, f"{label} {conf:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36,255,12), 2)

cv2.imshow("Image", image)
cv2.waitKey(0)
cv2.destroyAllWindows()

cv2.imwrite("output.png", image)


