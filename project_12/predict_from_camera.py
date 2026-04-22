#import lib
#model load
#cam start
#with cvv make prediction

import cv2
import numpy as np
from tensorflow.keras.models import load_model # cnn modeli ykle

model = load_model("mnist_cnn_model_v1.h5")

cap = cv2.VideoCapture(0)
    
print("Bir kagida siyah kalemle rakam yaz ve kameraya goster , cikmak icin q tusuna bas")  

while True:
    success,frame = cap.read()
    if not success:
        break
    
    #goruntuyu grayscale hale getir
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    #ROI (region of interest ) ciz (ortada bir kutu)
    h, w = gray.shape
    box_size = 200
    top_left = (w//2 - box_size//2 , h//2 - box_size//2)
    bottom_right = (w//2 + box_size//2 , h//2 + box_size//2)
    cv2.rectangle(frame, top_left, bottom_right, (0, 255, 0), 2)
    
    
    #roiden sayi tahmini yapma 
    
    roi = gray[top_left[1]:bottom_right[1], top_left[0]:bottom_right[0]]

    # 28x28'e indir
    roi = cv2.resize(roi, (28, 28))

    # Normalize
    roi = roi.astype("float32") / 255.0
    roi = roi.reshape(1, 28, 28, 1)
    
    #tahmini yap
    
    pred = model.predict(roi,verbose = 0) #  olasiliksal degerler [0.1, 0.4, 0.03, 0.0002]
    digit = np.argmax(pred)
    
    #tahmin yazdirma
    cv2.putText(frame, f"Tahmin : {digit}", (10,50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 2)
    
    
    cv2.imshow("Tahmin ekrani: ",frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
  
cap.release()
cv2.destroyAllWindows()    
    
    
    
    
    
    