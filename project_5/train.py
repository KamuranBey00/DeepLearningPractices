"""
eo sensor: kamera, trafik kurallari, trafik isaretleri tanimlanmasi,
otonom aracin en temel gorevi cevreyi tanimak: isaretler(trafik levhalari)
    
plan program : veri bulma , veriyi yukleme ,train, test
    
    
    
    
"""

from ultralytics import YOLO

#modeli sec yolov8n nano modeli

model = YOLO("yolov8n.pt")

model.train(data="traffic-sign-detection\data.yaml",#yaml dosyasinda verilerin yolu ve sinif isimleri var.
            epochs=2,#egitim dongu sayisi
            imgsz=640,#gorsel boyutu
            batch=16, #mini batch boyutu donanima bagli
            name="traffic_signs_model", #output folder adi
            lr0=0.01, #baslangictaki ogrenme hizi,
            optimizer="SGD", #optimizasyon yontemi alternatif olarak Adam da kullanilabilir
            weight_decay=0.0005, #agirlik azalma orani, modelin genelleme yetenegini artirmak icin kullanilir overfitting'i onler.
            momentum=0.935, #momentum degeri, optimizasyon surecinde kullanilir.SGD optimizasyon yonteminde onemlidir.
            patience=50, #egitim durdurma sabri, modelin gelismedigi durumlarda egitimi durdurmak icin kullanilir.
            workers =2, #veri yukleme islemi icin kullanilacak is parcacigi sayisi.
            device="cpu", #egitim icin kullanilacak cihaz, cuda:0 birinci GPU'yu ifade eder.
            save = True, #egitim sonrasi modeli kaydet
            save_period=1, #her epoch'tan sonra modeli kaydetme periyodu.
            val = True, # her epoch'tan sonra dogrulama yapilip yapilmamasi
            verbose = True #egitim surecinde ayrintili cikti verilip verilmeyecegi
            
            )

"""
box_loss = 0.1 - 0.3 
cls_loss = 1'in altina inmeli
dfl_loss = 0.5 - 1.0 civari olsa kafi

    
"""












