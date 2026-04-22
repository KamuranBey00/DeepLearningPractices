"""
Generative Adversarial Networks (GANs) fashion mnist seti ile moda urun tasarimi

fashion mnist veri seti 10 class iceren 28x28 boyutlarinda gri tonlamali goruntulerden olusur.
T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot.





"""

#import libraries

import tensorflow as tf
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt
import os
from tensorflow.keras.datasets import fashion_mnist


#veri seti yukleme

BUFFER_SIZE=60000
BATCH_SIZE = 128
NOISE_DIM = 100#generator a girdi olarak verilecek rastgele gürültü vektoru boyutu
IMG_SHAPE = (28,28,1)#giris goruntusu boyutu
(train_images,_),(_,_)=fashion_mnist.load_data()#sadece goruntuleri al etiketleri kullanmiyoruz

train_images=train_images.reshape(-1,28,28,1).astype('float32')#sekillendir ve floata cevir
train_images = (train_images - 127.5) / 127.5  #-1 - 1 arasina normalizasyon

train_dataset = tf.data.Dataset.from_tensor_slices(train_images).shuffle(BUFFER_SIZE).batch(BATCH_SIZE)


#generator modeli tanimlama: fake urun goruntusu uretecek

def make_generator_model():
    model = tf.keras.Sequential([
        layers.Dense(7*7*256, use_bias=False, input_shape=(NOISE_DIM,)),#ilk tam bagli katman gurultuyu ozellik katmanina cevirir
        layers.BatchNormalization(),#egitim stabilitesini arttirir
        layers.LeakyReLU(),#aktivasyon fonksiyonu negatif değerleri yumusatarak geçirir

        layers.Reshape((7, 7, 256)),#tek boyutlu vektoru 3d ye donustur.
        layers.Conv2DTranspose(128, (5, 5), strides=(1, 1), padding='same', use_bias=False),
        layers.BatchNormalization(),
        layers.LeakyReLU(),
        
        layers.Conv2DTranspose(64, (5, 5), strides=(2, 2), padding='same', use_bias=False),
        layers.BatchNormalization(),
        layers.LeakyReLU(),

        layers.Conv2DTranspose(1, (5, 5), strides=(2, 2), padding='same', use_bias=False, activation='tanh')
    ])
    return model

#generator = make_generator_model()


#discriminator modeli tanimlama: gercek mi sahte mi diye ayirt edecek

def make_discriminator_model():
    model = tf.keras.Sequential([
        layers.Conv2D(64, (5, 5), strides=(2, 2), padding='same', input_shape=IMG_SHAPE),
        layers.LeakyReLU(),
        layers.Dropout(0.3),

        layers.Conv2D(128, (5, 5), strides=(2, 2), padding='same'),
        layers.LeakyReLU(),
        layers.Dropout(0.3),

        layers.Flatten(),#3d veriyi tek boyutlu vektore cevirir
        layers.Dense(1)# binary siniflandirma icin tek nodelu cikis katmani
    ])
    return model

#discriminator = make_discriminator_model()

#loss function ve optimizer tanimlama

cross_entrophy = tf.keras.losses.BinaryCrossentropy()

def discriminator_loss(real_output, fake_output):
    real_loss = cross_entrophy(tf.ones_like(real_output), real_output)#gercek = 1 etiketine sahip olsun
    fake_loss = cross_entrophy(tf.zeros_like(fake_output), fake_output)#fake = 0 etiketine sahip olsun
    return real_loss + fake_loss


def generator_loss(fake_output):
    return cross_entrophy(tf.ones_like(fake_output), fake_output)#generator fake urunleri gercek olarak siniflandirmaya calisir

generator = make_generator_model()
discriminator = make_discriminator_model()
generator_optimizer = tf.keras.optimizers.Adam(1e-4)
discriminator_optimizer = tf.keras.optimizers.Adam(1e-4)



#yardimci fonksiyonlar 

seed = tf.random.normal([16, NOISE_DIM])#egitim sirasinda uretilen urun goruntulerini izlemek icin sabit gürültü vektoru

def generate_and_save_images(model, epoch, test_input):
    predictions = model(test_input, training=False)#model sadece degerlendirme modunda

    fig = plt.figure(figsize=(4,4))

    for i in range(predictions.shape[0]):
        plt.subplot(4, 4, i+1)
        plt.imshow((predictions[i, :, :, 0] +1)/2, cmap='gray')# goruntuleri 0-1 arasina getir
        plt.axis('off')

    if not os.path.exists('generated_images'):
        os.makedirs('generated_images')
    plt.savefig(f'generated_images/image_at_epoch_{epoch:03d}.png')
    plt.close()


def train(dataset, epochs):
    for epoch in range(epochs):
        gen_loss_total = 0#generator kaybi 0
        disc_loss_total = 0#discriminator kaybi 0
        batch_count = 0
        
        for image_batch in dataset:
            noise = tf.random.normal([BATCH_SIZE, NOISE_DIM])#rastgele gürültü vektoru

            with tf.GradientTape() as gen_tape, tf.GradientTape() as disc_tape:
                generated_images = generator(noise, training=True)#sahte urun goruntusu uret

                real_output = discriminator(image_batch, training=True)#gercek goruntu sonucu
                fake_output = discriminator(generated_images, training=True)#sahte goruntu sonucu

                gen_loss = generator_loss(fake_output)#generator kaybi
                disc_loss = discriminator_loss(real_output, fake_output)#discriminator kaybi

            gradients_of_generator = gen_tape.gradient(gen_loss, generator.trainable_variables)
            gradients_of_discriminator = disc_tape.gradient(disc_loss, discriminator.trainable_variables)

            generator_optimizer.apply_gradients(zip(gradients_of_generator, generator.trainable_variables))#generator parametrelerini guncelle
            discriminator_optimizer.apply_gradients(zip(gradients_of_discriminator, discriminator.trainable_variables))#discriminator parametrelerini guncelle

            gen_loss_total += gen_loss
            disc_loss_total += disc_loss
            batch_count += 1
        print(f"Epoch:{epoch}/{epochs} -- Generator Loss: {gen_loss_total/batch_count:.3f} -- Discriminator Loss: {disc_loss_total/batch_count:.3f}")
        generate_and_save_images(generator, epoch , seed)
train(train_dataset, epochs=100)

