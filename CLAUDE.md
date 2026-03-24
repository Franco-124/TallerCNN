# TallerCNN - Implementación CNN con Natural Images Dataset

## Descripción del Proyecto

Implementación de una red neuronal convolucional (CNN) usando TensorFlow/Keras para clasificar imágenes del dataset `prasunroy/natural-images` de Kaggle. El proyecto sigue la estructura del ejemplo de CIFAR-10 adaptado a 8 clases de imágenes naturales.

---

## Dataset

- **Fuente:** Kaggle — `prasunroy/natural-images`
- **Descarga:** via `kagglehub.dataset_download("prasunroy/natural-images")`
- **Ruta local del dataset:** `<kaggle_cache>/natural_images/`
- **Número de clases:** 8
- **Clases:** airplane, car, cat, dog, flower, fruit, motorbike, person
- **Formato de imágenes:** RGB, tamaño variable (se redimensionarán a tamaño fijo)

---

## Especificaciones de Implementación

### 1. Carga y Preprocesamiento del Dataset

- Usar `kagglehub` para descargar el dataset (ya está en `src/main.py`)
- El dataset está organizado en subdirectorios por clase dentro de `natural_images/`
- Cargar imágenes con `tf.keras.utils.image_dataset_from_directory` o manualmente con `os.walk`
- **Redimensionar** todas las imágenes a `(128, 128, 3)` (o `(64, 64, 3)` si se prefiere menos cómputo)
- **Normalizar** valores de píxeles: dividir entre 255.0 para llevarlos al rango [0, 1]
- **Split:** 80% entrenamiento / 20% test (usar `validation_split=0.2`)
- Usar `seed=42` para reproducibilidad

### 2. Visualización Inicial

- Mostrar una grilla de 25 imágenes de muestra del conjunto de entrenamiento (5x5)
- Mostrar el nombre de la clase debajo de cada imagen
- Usar `matplotlib.pyplot`

### 3. Arquitectura del Modelo CNN

Seguir la estructura del ejemplo CIFAR-10, adaptada al nuevo input shape y 8 clases:

```python
model = models.Sequential()

# Bloque convolucional 1
model.add(layers.Conv2D(32, (3, 3), activation='relu', input_shape=(128, 128, 3)))
model.add(layers.MaxPooling2D((2, 2)))

# Bloque convolucional 2
model.add(layers.Conv2D(64, (3, 3), activation='relu'))
model.add(layers.MaxPooling2D((2, 2)))

# Bloque convolucional 3
model.add(layers.Conv2D(64, (3, 3), activation='relu'))

# Clasificador
model.add(layers.Flatten())
model.add(layers.Dense(64, activation='relu'))
model.add(layers.Dense(8))  # 8 clases (no softmax aquí, from_logits=True en la loss)
```

### 4. Compilación y Entrenamiento

- **Optimizer:** `adam`
- **Loss:** `SparseCategoricalCrossentropy(from_logits=True)`
- **Métricas:** `['accuracy']`
- **Epochs:** 10
- **Validation data:** conjunto de test

```python
model.compile(optimizer='adam',
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=['accuracy'])

history = model.fit(train_images, train_labels, epochs=10,
                    validation_data=(test_images, test_labels))
```

### 5. Evaluación y Resultados

- Graficar accuracy de entrenamiento vs validación por epoch (`history.history`)
- Imprimir `test_acc` final
- Crear modelo de predicción con `Softmax` al final para obtener probabilidades

```python
probability_model = tf.keras.Sequential([model, tf.keras.layers.Softmax()])
predictions = probability_model.predict(test_images)
```

---

## Estructura de Archivos

```
TallerCNN/
├── CLAUDE.md           # Este archivo
├── pyproject.toml      # Dependencias del proyecto
├── src/
│   └── main.py         # Código principal de la implementación
└── .venv/              # Entorno virtual
```

---

## Dependencias

Agregar al `pyproject.toml`:

```
tensorflow>=2.x
matplotlib
numpy
kagglehub>=1.0.0
```

O instalar manualmente:
```bash
pip install tensorflow matplotlib numpy
```

---

## Flujo de Ejecución de `src/main.py`

1. Descargar dataset con `kagglehub`
2. Definir `data_dir` apuntando a la carpeta `natural_images/`
3. Imprimir las clases disponibles con `os.listdir(data_dir)`
4. Cargar y preprocesar imágenes (redimensionar, normalizar, split)
5. Visualizar 25 imágenes de muestra
6. Construir la CNN (Sequential con 3 bloques Conv2D + capas Dense)
7. Imprimir `model.summary()`
8. Compilar el modelo
9. Entrenar por 10 epochs con validation
10. Graficar curvas de accuracy
11. Evaluar en test set e imprimir accuracy final
12. Hacer predicciones con el modelo de probabilidad

---

## Notas Importantes

- El dataset tiene **imágenes de tamaño variable**, por lo tanto es obligatorio redimensionarlas antes de pasarlas al modelo
- Las **8 clases** reemplazan las 10 de CIFAR-10; ajustar la capa Dense final a `Dense(8)`
- El `input_shape` del modelo debe coincidir con el tamaño elegido para redimensionar
- Mantener `from_logits=True` en la loss (la capa softmax va solo en el modelo de predicción)
- Usar `seed=42` en todos los pasos aleatorios para reproducibilidad
