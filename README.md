# 🌴 PalmGuard — Klasifikasi Penyakit Daun Kelapa Sawit (CNN MobileNetV2)

![PalmGuard Thumbnail](Thumbnail_PalmGuard.png)

**PalmGuard** adalah aplikasi desktop berbasis Python (**Tkinter**) untuk mengidentifikasi dan mengklasifikasikan kondisi visual daun kelapa sawit pada tanaman remaja dan dewasa ke dalam **4 kelas** menggunakan pendekatan **Pengolahan Citra Digital (PCD)** dan **Convolutional Neural Network (CNN)** berarsitektur **MobileNetV2**.

🎥 **Video Demo & Pembahasan Lengkap:** [Tonton di YouTube](https://youtu.be/wbLfkjhLEFo)

---

## 👤 Identitas Pembuat
- **Nama:** Imam Nawawi
- **NIM:** 2024573010025
- **Program Studi:** Teknik Informatika — Politeknik Negeri Lhokseumawe
- **Mata Kuliah:** Pengolahan Citra Digital (PCD)

---

## ✨ Fitur Utama Aplikasi
1. **Klasifikasi 4 Kelas Visual Daun Kelapa Sawit:**
   - `bercak_daun` — gejala bercak daun secara umum (gabungan *Cochliobolus*, *Curvularia*, dan *Drechslera*; tidak mengklaim identifikasi spesies patogen spesifik).
   - `capnodium` — karakteristik visual lapisan hitam seperti jelaga pada permukaan daun.
   - `hara` — gejala visual terkait ketidakseimbangan/kekurangan unsur hara secara umum (tidak menentukan jenis unsur hara spesifik).
   - `normal` — tidak tampak gejala penyakit berdasarkan 4 kelas visual PalmGuard.
2. **Transparansi Prediksi:** menampilkan hasil prediksi, *Confidence Score*, serta distribusi probabilitas seluruh 4 kelas.
3. **Visualisasi PCD Interaktif:** popup khusus untuk mengatur parameter **Gamma Correction**, **CLAHE (kanal L pada ruang warna LAB)**, dan **Segmentasi Daun (HSV + Morfologi)** secara *real-time*, menyimpan hasil olahan, maupun langsung menguji klasifikasinya.
4. **Halaman Informasi Penyakit:** jendela 4 tab berisi deskripsi umum, karakteristik gejala, langkah pengamatan awal, dan catatan batasan sistem.

---

## 🧠 Arsitektur Model & Hasil Evaluasi

- **Input Citra:** `224 × 224 × 3` (RGB, resize interpolasi *bilinear*, normalisasi MobileNetV2 `[-1, 1]`)
- **Base Model:** `MobileNetV2` (*pretrained* ImageNet, `include_top=False`, `trainable=False`)
- **Classifier Head:** `GlobalAveragePooling2D` → `Dropout(0.3)` → `Dense(4, activation="softmax")`
- **Training:** `Adam (lr=0.001)`, `categorical_crossentropy`, `batch_size=16`, maks `20 epoch`, menggunakan `class_weight` untuk mengatasi ketidakseimbangan dataset (`710` citra latih split 80/20 + `24` citra uji terpisah).

### Evaluasi Awal pada Data Testing (24 Citra)
- **Test Accuracy:** **83,33%** (20 dari 24 benar)
- **Test Loss:** **0,3930**

![Confusion Matrix PalmGuard](save_newmodel/confusion_matrix.png)

---

## 📁 Struktur Project

```text
PalmGuard/
├── assets/
│   └── palmguard_logo.png
├── save_newmodel/
│   ├── best_model.keras
│   ├── palmguard_model.keras
│   ├── class_names.json
│   ├── confusion_matrix.png
│   └── classification_report.txt
├── check_dataset.py
├── train_model.py
├── evaluate_model.py
├── predict.py
├── main.py
├── requirements.txt
├── uji_daun.jpg
├── uji_daun2.jpg
├── Thumbnail_PalmGuard.png
└── Panduan_Presentasi_PalmGuard.pdf
```

*(Folder `Dataset/` tidak diunggah ke repository karena ukurannya besar. Untuk melatih ulang, siapkan folder `Dataset/train/<kelas>/` dan `Dataset/test/<kelas>/` untuk keempat kelas di atas.)*

---

## 🚀 Cara Menjalankan Aplikasi

1. **Clone repository:**
   ```bash
   git clone https://github.com/ImamNawawi1c/PalmGuard.git
   cd PalmGuard
   ```

2. **Buat virtual environment & install dependensi:**
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Jalankan aplikasi desktop:**
   ```bash
   python main.py
   ```

4. **Atau uji prediksi lewat terminal (CLI):**
   ```bash
   python predict.py uji_daun2.jpg
   ```

---

> **Catatan Batasan:** PalmGuard dirancang sebagai alat bantu *screening* visual awal untuk 4 kelas daun kelapa sawit dan bukan pengganti pemeriksaan laboratorium maupun diagnosis pakar agronomi.
