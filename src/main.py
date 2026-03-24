import kagglehub
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt

PLOTS_DIR = os.path.join(os.path.dirname(__file__), "..", "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

#  1. DESCARGA DEL DATASET 

path = kagglehub.dataset_download("prasunroy/natural-images")
data_dir = os.path.join(path, "natural_images")

class_names = sorted(os.listdir(data_dir))
print("Clases:", class_names)
print("Número de clases:", len(class_names))

#  2. CARGA DEL DATASET 

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
SEED = 42
EPOCHS = 15

train_ds = tf.keras.utils.image_dataset_from_directory(
    data_dir,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    data_dir,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
)

#  3. VISUALIZACIÓN DE 25 IMÁGENES

sample_images, sample_labels = next(iter(train_ds))

plt.figure(figsize=(10, 10))
for i in range(25):
    plt.subplot(5, 5, i + 1)
    plt.xticks([])
    plt.yticks([])
    plt.grid(False)
    plt.imshow(sample_images[i].numpy().astype("uint8"))
    plt.xlabel(class_names[sample_labels[i].numpy()])
plt.suptitle("Primeras 25 imágenes del conjunto de entrenamiento")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "muestras_entrenamiento.png"))
plt.close()

#  4. ARQUITECTURA CNN

NUM_CLASSES = len(class_names)  # 8

model = models.Sequential([
    # Bloque convolucional 1
    layers.Conv2D(32, (3, 3), activation="relu", input_shape=(128, 128, 3)),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),

    # Bloque convolucional 2
    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),

    # Bloque convolucional 3
    layers.Conv2D(128, (3, 3), activation="relu"),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),

    # Bloque convolucional 4
    layers.Conv2D(128, (3, 3), activation="relu"),
    layers.BatchNormalization(),

    # Clasificador
    layers.Flatten(),
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(NUM_CLASSES),  # sin softmax — from_logits=True en la loss
])

model.summary()

#  5. COMPILACIÓN Y ENTRENAMIENTO

model.compile(
    optimizer="adam",
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy"],
)

history = model.fit(
    train_ds,
    epochs=EPOCHS,
    validation_data=test_ds,
)

# 6. GRÁFICA DE ACCURACY 

plt.figure(figsize=(8, 5))
plt.plot(history.history["accuracy"],     label="accuracy (train)")
plt.plot(history.history["val_accuracy"], label="accuracy (val)")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.ylim([0.0, 1.0])
plt.legend(loc="lower right")
plt.title("Accuracy por epoch")
plt.grid(True)
plt.savefig(os.path.join(PLOTS_DIR, "accuracy.png"))
plt.close()

# 7. EVALUACIÓN FINAL

test_loss, test_acc = model.evaluate(test_ds, verbose=2)
print(f"\nTest accuracy: {test_acc:.4f}")

#  8. PREDICCIONES

probability_model = tf.keras.Sequential([model, layers.Softmax()])

test_images_batch, test_labels_batch = next(iter(test_ds))
predictions = probability_model.predict(test_images_batch)

plt.figure(figsize=(10, 10))
for i in range(9):
    predicted_label = np.argmax(predictions[i])
    true_label      = test_labels_batch[i].numpy()
    color = "green" if predicted_label == true_label else "red"

    plt.subplot(3, 3, i + 1)
    plt.xticks([])
    plt.yticks([])
    plt.grid(False)
    plt.imshow(test_images_batch[i].numpy().astype("uint8"))
    plt.xlabel(
        f"Pred: {class_names[predicted_label]}\nReal: {class_names[true_label]}",
        color=color,
    )
plt.suptitle("Predicciones (verde=correcto, rojo=incorrecto)")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "predicciones.png"))
plt.close()
