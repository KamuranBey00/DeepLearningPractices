import cv2
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam

(X_train,y_train) , (X_test,y_test)  = mnist.load_data()
print(f"x_train shape: {X_train.shape}")
print(f"y_train shape: {y_train.shape}")
print(f"x_test shape: {X_test.shape}")
print(f"y_test shape: {y_test.shape}")

"""
    x_train shape: (60000, 28, 28)
y_train shape: (60000,)
x_test shape: (10000, 28, 28)
y_test shape: (10000,)

"""

img = X_train[4]

stages = {"original": img}

eq = cv2.equalizeHist(img)
stages["Histogram eşitleme"] = eq

blur = cv2.GaussianBlur(eq, (5,5), 0)

stages["Gaussian Blur"] = blur

edges = cv2.Canny(blur, 50, 150)

stages["Canny Kenarlari"] = edges

fig, axes = plt.subplots(2,2, figsize=(6,6))
axes = axes.flat

for ax,(title,im) in zip(axes, stages.items()):
    ax.imshow(im, cmap='gray')
    ax.set_title(title)
    ax.axis('off')
    
#plt.suptitle("Mnist Görüntü İşleme Aşamaları")
#plt.tight_layout()
#plt.show()


def preprocess_image(img):
    img_eq = cv2.equalizeHist(img)
    img_blur = cv2.GaussianBlur(img_eq, (5,5), 0)
    img_edges = cv2.Canny(img_blur, 50, 150)
    features = img_edges.flatten()/255.0
    return features


X_train_proc = np.array([preprocess_image(img) for img in X_train])
y_train_subset = y_train

X_test = np.array([preprocess_image(img) for img in X_test])
y_test_subset = y_test


model = Sequential([
    Dense(128, activation='relu', input_shape=(784,)),
    Dropout(0.2),
    Dense(64, activation='relu'),
    Dense(10, activation='softmax')
])

model.compile(optimizer=Adam(learning_rate=0.001),
              loss= "sparse_categorical_crossentropy", 
              metrics=['accuracy'])

print(model.summary())

history = model.fit(
    X_train_proc, y_train_subset,
    validation_data=(X_test, y_test_subset),
    epochs=10,
    batch_size=32,
    verbose=2
)

test_loss, test_acc = model.evaluate(X_test, y_test_subset)
print(f"Test loss: {test_loss:.4f}, Test accuracy: {test_acc:.4f}")

plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Loss over Epochs')
plt.xlabel('Epochs')
plt.ylabel('Loss')  
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Accuracy over Epochs')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.tight_layout()
plt.show()



















