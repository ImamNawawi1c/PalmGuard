# ==============================================================================
# FILE        : check_dataset.py
# FUNGSI      : Mengecek kesiapan dan jumlah gambar dataset pada tiap kelas
#               (bercak_daun, capnodium, hara, normal) di folder train dan test.
# TUJUAN      : Memastikan tidak ada folder kelas yang kosong/hilang dan melihat
#               apakah jumlah data antar-kelas seimbang sebelum training.
# ==============================================================================

import os

# Lokasi folder dataset utama dan daftar 4 kelas PalmGuard
dataset_path = "Dataset"
classes = ["capnodium", "bercak_daun", "hara", "normal"]

# Periksa folder train dan test satu per satu
for bagian in ["train", "test"]:
    print(f"\n===== DATASET {bagian.upper()} =====")

    for kelas in classes:
        folder = os.path.join(dataset_path, bagian, kelas)

        # Peringatan jika folder kelas belum ada
        if not os.path.exists(folder):
            print(f"{kelas}: FOLDER TIDAK DITEMUKAN")
            continue

        # Hitung hanya file gambar (.jpg, .jpeg, .png)
        images = [
            file for file in os.listdir(folder)
            if file.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

        print(f"{kelas}: {len(images)} gambar")