"""
    import libraries
    
    load data
    
    data augmentation
    
    basic visualization
    
    transfer learning model definition: densenet121
    
    modelin derlenmesi ve callbacks ayarlari
    
    modelin egitilmesi ve sonuclarin degerlendirilmesi

    chest kegel veri seti kullanildi zatürre için 
    
    """
    
from tensorflow.keras.preprocessing.image import ImageDataGenerator#goruntu verisi yukleme ve data augmentation
    
from tensorflow.keras.applications import DenseNet121#transfer learning modeli    

from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout#model katmanlari    
    
from tensorflow.keras.models import Model#model olusturma

from tensorflow.keras.optimizers import Adam#optimizasyon algoritmasi

from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau#callbacks    
    
import matplotlib.pyplot as plt#veri gorsellestirme

import numpy as np#sayisal islemler

import os#dosya islemleri

from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix#model degerlendirme 


# data augmentation

train_datagen = ImageDataGenerator(
    rescale=1./255,#piksel degerlerini 0-1 arasina cekme
    horizontal_flip=True,#yatay cevirme
    rotation_range=10,#döndürme
    brightness_range=[0.8,1.2],#parlaklik degisimi
    validation_split=0.1#egitim ve dogrulama verisi ayirma
)#train data = train + validation

test_datagen = ImageDataGenerator(rescale=1./255)#test verisi icin sadece normalizasyon

DATA_DIR = "chest_xray"
IMG_SIZE = (224, 224)
BATCH_SIZE = 64 #batch size
CLASS_MODE = 'binary' #ikili siniflandirma
train_gen = train_datagen.flow_from_directory(
    os.path.join(DATA_DIR, 'train'),#egitim verisi klasoru
    target_size=IMG_SIZE,#goruntuleri img_size boyutuna getirme
    batch_size=BATCH_SIZE,#batch size
    class_mode=CLASS_MODE, #ikili siniflandirma
    subset='training',# egitim alt kümesi
    shuffle=True,#veri karistirma
)
    
val_gen = train_datagen.flow_from_directory(
    os.path.join(DATA_DIR, 'train'),#egitim verisi klasoru
    target_size=IMG_SIZE,#goruntuleri img_size boyutuna getirme
    batch_size=BATCH_SIZE,#batch size
    class_mode=CLASS_MODE, #ikili siniflandirma
    subset='validation',# dogrulama alt kümesi
    shuffle=False,#validation verisi sirali olmalidir
)

test_gen = test_datagen.flow_from_directory(
    os.path.join(DATA_DIR, 'test'),#test verisi klasoru
    target_size=IMG_SIZE,#goruntuleri img_size boyutuna getirme
    batch_size=BATCH_SIZE,#batch size
    class_mode=CLASS_MODE, #ikili siniflandirma
    shuffle=False,#test verisi sirali olmalidir
)
    
#basic visualization

class_names = list(train_gen.class_indices.keys())#sinif isimleri
images, labels = next(train_gen)#egitim verisinden bir batch goruntu ve etiket al

plt.figure(figsize=(10, 4))#gorsellestirme boyutu
for i in range(4):
    ax = plt.subplot(1, 4, i + 1)
    ax.imshow(images[i])#goruntuyu gorsellestirme
    ax.set_title(class_names[int(labels[i])])#etiketi baslik olarak ayarl
    ax.axis("off")#eksenleri kapatma
plt.tight_layout()
plt.show()
    
#transfer learning model definition: densenet121

base_model = DenseNet121(
    weights='imagenet',#önceden egitilmis agirliklar
    include_top=False, #son siniflandirma katmanlarini dahil etme
    input_shape=(*IMG_SIZE,3)#girdi boyutu
    )#önceden egitilmis densenet121 modeli
    
base_model.trainable = False#önceden egitilmis katmanlari dondur,yani base model train edilmeyecek

x = base_model.output#base modelin ciktilari
x = GlobalAveragePooling2D()(x)#global average pooling katmani ekle
x = Dense(256, activation='relu')(x)#256 nöronlu fully connected katman ekle
x = Dropout(0.5)(x)#dropout katmani ekle
pred = Dense(1, activation='sigmoid')(x)#cikti katmani ekle #ikili siniflandirma icin sigmoid aktivasyon

model = Model(inputs=base_model.input, outputs=pred)#modeli tanimla

#modelin derlenmesi ve callbacks ayarlari

model.compile(
    optimizer=Adam(learning_rate=1e-4),#optimizasyon algoritmasi
    loss='binary_crossentropy',#kayıp fonksiyonu
    metrics =['accuracy']#degerlendirme metriği
)

#callbacks
callbacks = [
    EarlyStopping(monitor='val_loss',patience=3,restore_best_weights=True),#erken durdurma
    ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=2, min_lr=1e-6),#ögrenme oranini azalt
    ModelCheckpoint('best_model.h5', monitor='val_loss', save_best_only=True)#en iyi modeli kaydet
    ]

print("Model Özeti:")
print(model.summary())#model ozeti

#modelin egitilmesi ve sonuclarin degerlendirilmesi

history = model.fit(
    train_gen,#egitim verisi
    epochs=2,#epok sayisi
    validation_data=val_gen,#dogrulama verisi
    callbacks=callbacks,#callbacks
    verbose=1#egitim sirasinda bilgi yazdirma
) 

pred_probs = model.predict(test_gen,verbose = 1 )
pred_labels = (pred_probs >= 0.5).astype(int).ravel()# olasiliklardan etiket uretme orn: 0.7 -> 1, 0.3 -> 0
true_labels = test_gen.classes#gercek etiketler

cm = confusion_matrix(true_labels, pred_labels)#confusion matrix
disp = ConfusionMatrixDisplay(cm, display_labels=class_names)

plt.figure(fig_size=(8,8))
disp.plot(cmap="Blues",colorbar=False)
plt.title("Test seti Confusion Matrix")
plt.show()











    