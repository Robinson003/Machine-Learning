"""
CLASIFICADOR DE IMÁGENES SÚPER SIMPLE (versión mejorada)
=========================================================
1. Crea carpetas con nombres de clases dentro de 'datos/'
2. Pon fotos en cada carpeta (mínimo 10 por clase)
3. Ejecuta este script (entrena o carga modelo existente)
4. Pon imágenes nuevas en 'nuevas/' y ejecútalo de nuevo
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array

# ============================================
# CONFIGURACIÓN
# ============================================

CARPETA_DATOS = 'datos'           # Carpeta con tus imágenes por clase
CARPETA_PREDICCIONES = 'nuevas'   # Carpeta para imágenes nuevas
TAMAÑO_IMAGEN = 128               # Tamaño de las imágenes
EPOCAS = 20                       # Número de épocas de entrenamiento
BATCH_SIZE = 16                   # Tamaño del batch

MODELO_PATH = 'modelo/mi_clasificador.keras'
CLASES_PATH = 'modelo/clases.txt'

# ============================================
# PASO 1: VERIFICAR CARPETAS
# ============================================

print("\n" + "="*60)
print("🔍 VERIFICANDO ESTRUCTURA DE CARPETAS")
print("="*60)

if not os.path.exists(CARPETA_DATOS):
    print(f"❌ No existe la carpeta '{CARPETA_DATOS}'")
    print("Crea esta estructura:")
    print("datos/")
    print(" ├── gatos/")
    print(" ├── perros/")
    print(" └── pajaros/")
    exit()

clases = [d for d in os.listdir(CARPETA_DATOS) if os.path.isdir(os.path.join(CARPETA_DATOS, d))]

if not clases:
    print("❌ No hay carpetas dentro de 'datos/'")
    exit()

print(f"✅ Clases detectadas: {clases}")

# ============================================
# PASO 2: CARGAR O ENTRENAR MODELO
# ============================================

if os.path.exists(MODELO_PATH) and os.path.exists(CLASES_PATH):
    # Cargar modelo existente
    print("\n🧠 Cargando modelo existente...")
    modelo = keras.models.load_model(MODELO_PATH)
    with open(CLASES_PATH, 'r') as f:
        clases = [line.strip() for line in f.readlines()]
    print(f"✅ Modelo cargado con clases: {clases}")

else:
    # Entrenar modelo nuevo
    print("\n🚀 Entrenando nuevo modelo...")

    datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        horizontal_flip=True,
        validation_split=0.2
    )

    train_data = datagen.flow_from_directory(
        CARPETA_DATOS,
        target_size=(TAMAÑO_IMAGEN, TAMAÑO_IMAGEN),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training'
    )

    val_data = datagen.flow_from_directory(
        CARPETA_DATOS,
        target_size=(TAMAÑO_IMAGEN, TAMAÑO_IMAGEN),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation'
    )

    num_clases = len(clases)

    modelo = keras.Sequential([
        layers.Conv2D(32, 3, activation='relu', input_shape=(TAMAÑO_IMAGEN, TAMAÑO_IMAGEN, 3)),
        layers.MaxPooling2D(2),
        layers.Conv2D(64, 3, activation='relu'),
        layers.MaxPooling2D(2),
        layers.Conv2D(128, 3, activation='relu'),
        layers.MaxPooling2D(2),
        layers.Flatten(),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),
        layers.Dense(num_clases, activation='softmax')
    ])

    modelo.compile(optimizer='adam',
                   loss='categorical_crossentropy',
                   metrics=['accuracy'])

    historial = modelo.fit(
        train_data,
        epochs=EPOCAS,
        validation_data=val_data
    )

    # Guardar modelo y clases
    os.makedirs('modelo', exist_ok=True)
    modelo.save(MODELO_PATH)
    with open(CLASES_PATH, 'w') as f:
        for clase in clases:
            f.write(clase + '\n')

    print(f"\n✅ Modelo guardado en '{MODELO_PATH}'")

    # Gráfica de resultados
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(historial.history['accuracy'], label='Entrenamiento')
    plt.plot(historial.history['val_accuracy'], label='Validación')
    plt.title('Precisión')
    plt.legend()
    plt.grid()

    plt.subplot(1, 2, 2)
    plt.plot(historial.history['loss'], label='Entrenamiento')
    plt.plot(historial.history['val_loss'], label='Validación')
    plt.title('Pérdida')
    plt.legend()
    plt.grid()

    plt.tight_layout()
    plt.savefig('resultados.png', dpi=100)
    print("✅ Gráfica guardada en 'resultados.png'")

# ============================================
# PASO 3: PREDICCIÓN DE NUEVAS IMÁGENES
# ============================================

print("\n" + "="*60)
print("🔮 CLASIFICANDO IMÁGENES NUEVAS")
print("="*60)

if not os.path.exists(CARPETA_PREDICCIONES):
    os.makedirs(CARPETA_PREDICCIONES)
    print(f"\n📁 Carpeta '{CARPETA_PREDICCIONES}' creada.")
    print("   Pon imágenes allí y vuelve a ejecutar este script.")
    exit()

nuevas_imagenes = [f for f in os.listdir(CARPETA_PREDICCIONES)
                   if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

if not nuevas_imagenes:
    print(f"⚠️ No hay imágenes en '{CARPETA_PREDICCIONES}'")
    print("   Coloca imágenes (.jpg, .png) y ejecuta nuevamente.")
    exit()

print(f"📸 Se encontraron {len(nuevas_imagenes)} imágenes para clasificar.\n")

for nombre_img in nuevas_imagenes:
    ruta = os.path.join(CARPETA_PREDICCIONES, nombre_img)

    # Cargar y preparar imagen
    img = load_img(ruta, target_size=(TAMAÑO_IMAGEN, TAMAÑO_IMAGEN))
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predicción
    pred = modelo.predict(img_array, verbose=0)
    clase_idx = np.argmax(pred[0])
    confianza = pred[0][clase_idx]

    print(f"📷 {nombre_img}")
    print(f"   → {clases[clase_idx]} ({confianza:.1%})")

    # Mostrar top 3
    top3 = np.argsort(pred[0])[-3:][::-1]
    for i, idx in enumerate(top3, 1):
        print(f"      {i}. {clases[idx]}: {pred[0][idx]:.1%}")
    print()

print("="*60)
print("✅ PROCESO COMPLETADO")
print("="*60)
print(f"\n🎯 Para clasificar más imágenes:")
print(f"   1. Pon fotos en '{CARPETA_PREDICCIONES}/'")
print("   2. Ejecuta este script nuevamente\n")
