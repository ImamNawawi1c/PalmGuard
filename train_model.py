import os
import json
import tensorflow as tf

from pathlib import Path
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau
)


# ==========================================
# 1. KONFIGURASI
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

TRAIN_DIR = BASE_DIR / "Dataset" / "train"
TEST_DIR = BASE_DIR / "Dataset" / "test"

# Folder penyimpanan model baru
MODEL_DIR = BASE_DIR / "save_newmodel"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 20
SEED = 42

EXPECTED_CLASSES = [
    "bercak_daun",
    "capnodium",
    "hara",
    "normal"
]


# ==========================================
# 2. MEMERIKSA DATASET
# ==========================================

print("Memeriksa dataset...")

if not TRAIN_DIR.exists():
    raise FileNotFoundError(
        f"Folder training tidak ditemukan: {TRAIN_DIR}"
    )

if not TEST_DIR.exists():
    raise FileNotFoundError(
        f"Folder testing tidak ditemukan: {TEST_DIR}"
    )


# ==========================================
# 3. MEMUAT DATA TRAINING DAN VALIDATION
# ==========================================

print("\nMemuat dataset training dan validation...")

train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    validation_split=0.2,
    subset="training",
    seed=SEED,
    shuffle=True
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    shuffle=True
)

class_names = train_ds.class_names

print("\nDaftar kelas:")
for index, name in enumerate(class_names):
    print(f"{index}: {name}")

if class_names != EXPECTED_CLASSES:
    raise ValueError(
        f"Urutan kelas tidak sesuai!\n"
        f"Ditemukan: {class_names}\n"
        f"Seharusnya: {EXPECTED_CLASSES}"
    )


# ==========================================
# 4. MEMUAT DATA TESTING
# ==========================================

print("\nMemuat dataset testing...")

test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False
)

if test_ds.class_names != class_names:
    raise ValueError(
        "Urutan kelas training dan testing tidak sama!"
    )


# ==========================================
# 5. MENGHITUNG CLASS WEIGHT
# ==========================================

print("\nMenghitung class weight...")

valid_extensions = (".jpg", ".jpeg", ".png")

class_counts = {}

for index, class_name in enumerate(class_names):

    class_folder = TRAIN_DIR / class_name

    total_images = sum(
        1 for file in class_folder.iterdir()
        if file.is_file()
        and file.suffix.lower() in valid_extensions
    )

    if total_images == 0:
        raise ValueError(
            f"Tidak ada gambar pada kelas {class_name}"
        )

    class_counts[index] = total_images

total_images = sum(class_counts.values())
num_classes = len(class_names)

class_weights = {}

for index, count in class_counts.items():
    class_weights[index] = (
        total_images / (num_classes * count)
    )

print("\nJumlah gambar dan class weight:")

for index, class_name in enumerate(class_names):
    print(
        f"{class_name}: "
        f"{class_counts[index]} gambar | "
        f"Weight: {class_weights[index]:.4f}"
    )


# ==========================================
# 6. PREPROCESSING
# ==========================================

print("\nMelakukan preprocessing...")

AUTOTUNE = tf.data.AUTOTUNE


def preprocess_dataset(images, labels):
    images = preprocess_input(images)
    return images, labels


train_ds = train_ds.map(
    preprocess_dataset,
    num_parallel_calls=AUTOTUNE
)

val_ds = val_ds.map(
    preprocess_dataset,
    num_parallel_calls=AUTOTUNE
)

test_ds = test_ds.map(
    preprocess_dataset,
    num_parallel_calls=AUTOTUNE
)

train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)
test_ds = test_ds.prefetch(AUTOTUNE)


# ==========================================
# 7. MEMBANGUN MODEL MOBILENETV2
# ==========================================

print("\nMemuat MobileNetV2...")

base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

# Membekukan layer MobileNetV2
base_model.trainable = False

model = models.Sequential([
    layers.Input(shape=(224, 224, 3)),

    base_model,

    layers.GlobalAveragePooling2D(),

    layers.Dropout(0.3),

    layers.Dense(
        num_classes,
        activation="softmax"
    )
])


# ==========================================
# 8. COMPILING MODEL
# ==========================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# ==========================================
# 9. CALLBACKS
# ==========================================

callbacks = [

    EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),

    ModelCheckpoint(
        filepath=str(
            MODEL_DIR / "best_model.keras"
        ),
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),

    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.2,
        patience=2,
        min_lr=0.00001,
        verbose=1
    )
]


# ==========================================
# 10. TRAINING MODEL
# ==========================================

print("\n===================================")
print("MEMULAI TRAINING PALMGUARD 4 KELAS")
print("===================================")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
    class_weight=class_weights
)


# ==========================================
# 11. EVALUASI MODEL
# ==========================================

print("\nMengevaluasi model menggunakan data testing...")

test_loss, test_accuracy = model.evaluate(test_ds)

print("\nHasil Evaluasi:")
print(f"Test Loss     : {test_loss:.4f}")
print(f"Test Accuracy : {test_accuracy * 100:.2f}%")


# ==========================================
# 12. MENYIMPAN MODEL DAN LABEL
# ==========================================

print("\nMenyimpan model...")

model.save(
    MODEL_DIR / "palmguard_model.keras"
)

with open(
    MODEL_DIR / "class_names.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        class_names,
        file,
        indent=4,
        ensure_ascii=False
    )


# ==========================================
# 13. SELESAI
# ==========================================

print("\n===================================")
print("PALMGUARD 4 KELAS SELESAI!")
print("===================================")

print(f"Model tersimpan di: {MODEL_DIR}")
print("File model       : palmguard_model.keras")
print("Model terbaik    : best_model.keras")
print("Label kelas      : class_names.json")
