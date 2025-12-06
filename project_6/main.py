"""

arac takibi  : yolo kullanalim training yapilmayacak yolo icinde deafault model olarak arac takibi yapiyor zaten .


"""

from ultralytics import YOLO
import cv2


#veri seti incele 
#yolo modeli yukle

model = YOLO("yolov8n.pt")# yolov8 s m l da kullanabiliriz


#tracking algoritmasi ve testing

#video giris kaynagi alalim

video_path = "SampleVideo_LowQuality.mp4"
cap = cv2.VideoCapture(video_path)

#cikis videosu icin ayarlar

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
out = cv2.VideoWriter("output.avi", cv2.VideoWriter_fourcc(*"XVID"), fps, (width, height))
SHRINK = 0.7  # 0.7 = %30 küçük kutu

while cap.isOpened():# video bitene kadar devam et 
    success, frame = cap.read() # bir kare oku 
    if not success:
        break
    result = model.track(
        frame,#giris goruntusu
        persist = True,#takip bilgilerini sakla
        conf = 0.3,#guven skoru 0-1 arasi degisir 1 mukemmel, 0 berbat 
        iou = 0.5,#intersection over union , nesne tespiti icin kullanilir
        max_det = 100,#her karede tespit edilecek maksimum nesne sayisi
        tracker = "bytetrack.yaml"#kullanilacak takip algoritmasi konfigürasyonu
        #classes = [2] #sadece arac sinifini takip et (2 araba sinifi ID'si)
    )
    
    #kutulari manuel belirleme
     # Çizim için frame kopyası
    draw = frame.copy()

    if result and result[0].boxes is not None:
        for box in result[0].boxes:
            # bbox verileri
            x1, y1, x2, y2 = box.xyxy[0]

            # kutu küçültme işlemi
            w = x2 - x1
            h = y2 - y1
            cx = x1 + w / 2
            cy = y1 + h / 2

            new_w = w * SHRINK
            new_h = h * SHRINK

            new_x1 = int(cx - new_w / 2)
            new_y1 = int(cy - new_h / 2)
            new_x2 = int(cx + new_w / 2)
            new_y2 = int(cy + new_h / 2)

            # kutu çiz
            cv2.rectangle(draw, (new_x1, new_y1), (new_x2, new_y2), (0, 255, 0), 2)

            # label & ID
            cls = int(box.cls[0])
            label = model.names[cls]
            track_id = int(box.id[0]) if box.id is not None else -1

            cv2.putText(draw,
                        f"{label} ID:{track_id}",
                        (new_x1, new_y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 0), 2)
    
    # kutulari ve id'leri ekrana ciz
    annotated_frame = result[0].plot()#yolo sonuclarini kutular ve idlerle ciz
    
    #goster ve kaydet
    cv2.imshow("YOLO v8 Tracking", annotated_frame)#annotated goruntuyu goster
    out.write(annotated_frame)#annotated goruntuyu cikti olarak videoya yaz
    
    if cv2.waitKey(1) & 0xFF == ord("q"):#q tusuna basilirsa cik
        break
    
cap.release()#video kaynagini kapat
out.release()#video yazicisini kapat
cv2.destroyAllWindows()#tum opencv pencerelerini kapat














