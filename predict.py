
# ==============================================================================
# FILE        : predict.py
# FUNGSI      : Menguji prediksi 1 gambar daun kelapa sawit lewat terminal (CLI)
#               tanpa membuka GUI, memakai model 4 kelas terbaru.
# INPUT       : save_newmodel/best_model.keras, save_newmodel/class_names.json,
#               dan 1 file gambar uji (default: uji_daun2.jpg atau argumen CLI).
# OUTPUT      : Hasil prediksi kelas, Confidence Score, dan probabilitas 4 kelas
#               yang ditampilkan langsung di terminal.
# ==============================================================================

import json
import sys
import numpy as np
import tensorflow as tf

from pathlib import Path
from tensorflow.keras.utils import load_img, img_to_array
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


# ==========================================
# 1. KONFIGURASI
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "save_newmodel" / "best_model.keras"
LABEL_PATH = BASE_DIR / "save_newmodel" / "class_names.json"

IMAGE_SIZE = (224, 224)


# ==========================================
# 2. MEMUAT MODEL DAN LABEL
# ==========================================

print("Memuat model PalmGuard...")

if not MODEL_PATH.exists():
    raise FileNotFoundError("File model tidak ditemukan!")

if not LABEL_PATH.exists():
    raise FileNotFoundError("File class_names.json tidak ditemukan!")

model = tf.keras.models.load_model(MODEL_PATH)

with open(LABEL_PATH, "r", encoding="utf-8") as file:
    class_names = json.load(file)

print("Model berhasil dimuat!")
print("Daftar kelas:", class_names)


# ==========================================
# 3. FUNGSI PREDIKSI GAMBAR
# ==========================================

def predict_image(image_path):

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Gambar tidak ditemukan: {image_path}"
        )

    # Membaca dan mengubah ukuran gambar
    image = load_img(
        image_path,
        target_size=IMAGE_SIZE,
        interpolation="bilinear"
    )

    # Mengubah gambar menjadi array
    image_array = img_to_array(image)

    # Menambahkan dimensi batch
    image_array = np.expand_dims(image_array, axis=0)

    # Preprocessing MobileNetV2
    image_array = preprocess_input(image_array)

    # Melakukan prediksi
    predictions = model.predict(
        image_array,
        verbose=0
    )[0]

    # Mengambil kelas dengan probabilitas tertinggi
    predicted_index = int(np.argmax(predictions))

    predicted_class = class_names[predicted_index]

    confidence = float(predictions[predicted_index]) * 100

    # Menampilkan hasil
    print("\n========== HASIL PREDIKSI PALMGUARD ==========")

    print(f"Nama Gambar : {image_path.name}")
    print(f"Hasil       : {predicted_class}")
    print(f"Confidence  : {confidence:.2f}%")

    print("\nDetail probabilitas setiap kelas:")

    for name, score in zip(class_names, predictions):
        print(f"{name:<15}: {score * 100:.2f}%")

    print("==============================================")

    return predicted_class, confidence


# ==========================================
# 4. MENJALANKAN PREDIKSI
# ==========================================

if __name__ == "__main__":
    if len(sys.argv) >= 2:
        image_path = sys.argv[1]
    else:
        image_path = BASE_DIR / "uji_daun2.jpg"

    predict_image(image_path)
