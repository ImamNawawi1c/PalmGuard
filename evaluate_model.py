
# ==============================================================================
# FILE        : evaluate_model.py
# FUNGSI      : Mengevaluasi performa model terbaik (save_newmodel/best_model.keras)
#               secara objektif terhadap data testing terpisah (24 gambar).
# INPUT       : save_newmodel/best_model.keras dan folder Dataset/test/.
# OUTPUT      : save_newmodel/confusion_matrix.png (grafik Confusion Matrix) dan
#               save_newmodel/classification_report.txt (Precision, Recall, F1).
# ALUR UTAMA  : Muat model -> Muat Dataset/test (shuffle=False) -> Preprocessing
#               PCD identik -> Prediksi -> Hitung Confusion Matrix & Report.
# ==============================================================================

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


# ==========================================
# 1. KONFIGURASI
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

TEST_DIR = BASE_DIR / "Dataset" / "test"
MODEL_PATH = BASE_DIR / "save_newmodel" / "best_model.keras"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16

# Urutan kelas harus sama dengan training
CLASS_NAMES = [
    "bercak_daun",
    "capnodium",
    "hara",
    "normal"
]


# ==========================================
# 2. MEMUAT MODEL
# ==========================================

print("Memuat model PalmGuard...")

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model tidak ditemukan: {MODEL_PATH}"
    )

model = tf.keras.models.load_model(MODEL_PATH)

print("Model berhasil dimuat!")


# ==========================================
# 3. MEMUAT DATA TESTING
# ==========================================

print("\nMemuat dataset testing...")

test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

if test_ds.class_names != CLASS_NAMES:
    raise ValueError(
        f"Urutan kelas tidak sesuai!\n"
        f"Dataset: {test_ds.class_names}\n"
        f"Model: {CLASS_NAMES}"
    )


# ==========================================
# 4. PREPROCESSING
# ==========================================

AUTOTUNE = tf.data.AUTOTUNE

test_ds = test_ds.map(
    lambda images, labels: (
        preprocess_input(images),
        labels
    ),
    num_parallel_calls=AUTOTUNE
)

test_ds = test_ds.prefetch(AUTOTUNE)


# ==========================================
# 5. PREDIKSI DATA TESTING
# ==========================================

print("\nMelakukan prediksi...")

y_true = np.concatenate([
    labels.numpy()
    for _, labels in test_ds
])

predictions = model.predict(test_ds)

y_pred = np.argmax(predictions, axis=1)


# ==========================================
# 6. CLASSIFICATION REPORT
# ==========================================

print("\n===================================")
print("CLASSIFICATION REPORT")
print("===================================")

report = classification_report(
    y_true,
    y_pred,
    labels=[0, 1, 2, 3],
    target_names=CLASS_NAMES,
    zero_division=0
)

print(report)


# ==========================================
# 7. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1, 2, 3]
)

print("\nConfusion Matrix:")
print(cm)


# ==========================================
# 8. VISUALISASI CONFUSION MATRIX
# ==========================================

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=CLASS_NAMES
)

fig, ax = plt.subplots(figsize=(9, 7))

disp.plot(
    cmap="Blues",
    values_format="d",
    ax=ax
)

plt.title("Confusion Matrix - PalmGuard 4 Kelas")
plt.xticks(rotation=30)
plt.tight_layout()

# Simpan gambar hasil evaluasi
OUTPUT_PATH = (
    BASE_DIR / "save_newmodel" / "confusion_matrix.png"
)

plt.savefig(OUTPUT_PATH, dpi=300)

print(f"\nConfusion Matrix disimpan di: {OUTPUT_PATH}")

plt.show()


# ==========================================
# 9. MENYIMPAN CLASSIFICATION REPORT
# ==========================================

REPORT_PATH = (
    BASE_DIR / "save_newmodel" / "classification_report.txt"
)

with open(REPORT_PATH, "w", encoding="utf-8") as file:
    file.write(report)

print(f"Classification Report disimpan di: {REPORT_PATH}")

print("\n===================================")
print("EVALUASI PALMGUARD SELESAI!")
print("===================================")
