#import library

from tensorflow_datasets import load
from tensorflow.data import AUTOTUNE
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D,#2d convolution katmani
    MaxPooling2D,#2d max pooling katmani
    Flatten,#çok boyutlu yapiyi tek boyutlu yapiya cevirme
    Dense,#tam baglanti katmani
    Dropout#rastgele nöron kapatma ve overfitting önleme
    )
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping, #erken durdurma
    ReduceLROnPlateau,#ogrenme oranini azaltma
    ModelCheckpoint#model kaydetme
)
import tensorflow as tf
import matplotlib.pyplot as plt




#veri seti yukleme

(ds_train, ds_val),ds_info = load(
    "tf_flowers",
    split = ["train[:80%]",#veri setinin %80'ini egitim icin kullan
             "train[80%:]"],#veri setinin %20'sini test icin kullan
    as_supervised = True, #etiketli veri setinin görsel ve etiket çiftleri olarak yüklenmesini sağlar
    with_info = True #veri seti hakkında ek bilgi döndürülmesini sağlar
)

print(ds_info.features)#veri seti hakkında bilgi yazdırma
print("Number of classes:", ds_info.features["label"].num_classes)#sınıf sayısını yazdırma



#ornekveri  gorsellestirme

fig = plt.figure(figsize=(10,5))#figür boyutunu ayarlama

for i ,(image,label) in enumerate(ds_train.take(3)):#egitim veri setinden 6 örnek alma
    ax = fig.add_subplot(1,3,i+1)#alt grafik ekleme
    ax.imshow(image.numpy().astype("uint8"))#görseli gösterme
    ax.set_title(f"Etiket {label.numpy()}")#etiketi başlık olarak ayarlama
    ax.axis("off")#eksenleri kapatma

plt.tight_layout()#düzeni sıkıştırma
plt.show()#grafiği gösterme



# data augmentation + preprocessing

IMG_SIZE = (180,180)#görsel boyutu

def preprocess_train(image,label):
    """
    resize,random flip,brightness,contrast,crop normalize

    """
    image = tf.image.resize(image,IMG_SIZE)#görseli yeniden boyutlandırma
    image = tf.image.random_flip_left_right(image)#görseli yatay olarak rastgele çevirme
    image = tf.image.random_brightness(image,max_delta=0.2)#görsel parlaklığını rastgele değiştirme
    image = tf.image.random_contrast(image,lower=0.8,upper=1.2)#görsel kontrastını rastgele değiştirme
    image = tf.image.random_crop(image,size =(160,160,3))#görseli rastgele kırpma
    image = tf.image.resize(image,IMG_SIZE)#görseli yeniden boyutlandırma
    image = tf.cast(image,tf.float32) / 255.0 #görseli normalize etme
    return image,label

def preprocess_val(image,label):
    """
    resize + normalize

    """
    image = tf.image.resize(image,IMG_SIZE)#görseli yeniden boyutlandırma
    image = tf.cast(image,tf.float32) / 255.0 #görseli normalize etme
    return image,label

#veri seti hazirlama

ds_train = (
    ds_train
    .map(preprocess_train,num_parallel_calls=AUTOTUNE)#on izleme ve augmentasyon
    .shuffle(buffer_size=1000)#veri setini karistirma
    .batch(32)#batch boyutu
    .prefetch(buffer_size=AUTOTUNE)#veri önbellekleme
)

ds_val = (
    ds_val
    .map(preprocess_val)# on izleme
    .batch(32)#batch boyutu
    .prefetch(AUTOTUNE)# veri setini onceden hazirlamak
)
#CNN model olusturma

model = Sequential([
    
    #Feature Extraction
    Conv2D(32,(3,3),activation="relu",input_shape=(*IMG_SIZE,3)),#32 filtre, 3x3 kernel boyutu, relu aktivasyon fonksiyonu,3 kanal (rgb)
    MaxPooling2D((2,2)),#2x2 max pooling
    
    Conv2D(64,(3,3),activation="relu"),#64 filtre, 3x3 kernel boyutu, relu aktivasyon fonksiyonu
    MaxPooling2D((2,2)),#2x2 max pooling
    
    Conv2D(128,(3,3),activation="relu"),#128 filtre, 3x3 kernel boyutu, relu aktivasyon fonksiyonu
    MaxPooling2D((2,2)),#2x2 max pooling
    
    
    #Classification
    Flatten(),#çok boyutlu yapiyi tek boyutlu yapiya cevirme
    Dense(128,activation="relu"),#128 nöronlu tam baglanti katmani, relu aktivasyon fonksiyonu
    Dropout(0.5),#%50 nöron kapatma
    Dense(ds_info.features["label"].num_classes,activation="softmax")#cikis katmani,sinif sayisi kadar nöron, softmax aktivasyon fonksiyonu
])



#callbacks

callbacks = [
    #eger vall loss 5 epoch boyunca iyilesmezse egitimi durdur ve en iyi agirliklari geri yukle
    EarlyStopping(
        monitor="val_loss",#izlenecek metrik
        patience=5,#erken durdurma sabri
        restore_best_weights=True#en iyi ağırlıkları geri yükleme
    ),
    #vall loss 2 epoch boyunca iyilesmezse ogrenme oranini azalt
    ReduceLROnPlateau(
        monitor="val_loss",#izlenecek metrik
        factor=0.2,#ogrenme oranini azaltma faktoru
        patience=2,#sabr
        min_lr=1e-9#minimum ogrenme orani
    ),
    #her epoch sonunda en iyi modeli kaydet
    ModelCheckpoint(
        "best_model.h5",#modelin kaydedilecegi dosya adi
        save_best_only=True#en iyi modeli kaydet
    )
    
]


#derleme

model.compile(
    optimizer=Adam(learning_rate=0.001),#Adam optimizasyon algoritmasi, ogrenme orani 0.001
    loss="sparse_categorical_crossentropy",#kayıp fonksiyonu
    metrics=["accuracy"]#degerlendirme metriği
)

print(model.summary())#model özetini yazdırma

#training

history = model.fit(
    ds_train,#egitim veri seti
    validation_data=ds_val,#dogrulama veri seti
    epochs=1,#epoch sayisi
    callbacks=callbacks,#callbackler
    verbose=1#egitim ilerleme bilgisi
)
# model evaluation

plt.figure(figsize=(12,5))#figür boyutunu ayarlama

#dogruluk grafigi

plt.subplot(1,2,1)#1 satir 2 sutun 1. grafik
plt.plot(history.history["accuracy"],label="Egitim Dogrulugu")#egitim dogruluk grafigi
plt.plot(history.history["val_accuracy"],label="Dogrulama Dogrulugu")#dogrulama dogruluk grafigi
plt.xlabel("Epoch")#x ekseni etiketi
plt.ylabel("Dogruluk")#y ekseni etiketi
plt.title("Egitim ve Dogrulama Dogrulugu")#grafik basligi
plt.legend()#lejant gösterme

plt.subplot(1,2,2)#1 satir 2 sutun 2. grafik
plt.plot(history.history["loss"],label="Egitim Kaybi")#egitim kaybi grafigi
plt.plot(history.history["val_loss"],label="Dogrulama Kaybi")#dogrulama kaybi grafigi
plt.xlabel("Epoch")#x ekseni etiketi   
plt.ylabel("Kayip")#y ekseni etiketi
plt.title("Egitim ve Dogrulama Kaybi")#grafik basligi
plt.legend()#lejant gösterme

plt.tight_layout()#düzeni sıkıştırma
plt.show()#grafiği gösterme



































