
# ==============================================================================
# FILE        : main.py
# FUNGSI      : Aplikasi Desktop Utama PALMGUARD berbasis Tkinter (GUI) untuk
#               identifikasi & klasifikasi penyakit daun kelapa sawit (4 kelas).
# INPUT       : save_newmodel/best_model.keras, save_newmodel/class_names.json,
#               assets/palmguard_logo.png, serta foto daun yang dipilih pengguna.
# FITUR UTAMA :
#   1. Memuat model CNN MobileNetV2 4 kelas & menampilkan status model.
#   2. Memilih & menampilkan preview gambar daun kelapa sawit.
#   3. Klasifikasi gambar dengan preprocessing PCD identik (224x224 bilinear +
#      normalisasi [-1, 1]) -> tampil Kelas, Confidence Score & 4 probabilitas.
#   4. Jendela VISUALISASI PCD interaktif (slider Gamma, CLAHE LAB, HSV +
#      Morfologi, simpan gambar hasil, dan uji klasifikasi hasil PCD).
#   5. Jendela INFORMASI PENYAKIT lengkap dengan 4 tab sesuai 4 kelas PalmGuard.
# ==============================================================================

import json
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

from PIL import Image, ImageTk
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


# ==========================================
# 1. KONFIGURASI
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "save_newmodel" / "best_model.keras"
LABEL_PATH = BASE_DIR / "save_newmodel" / "class_names.json"
LOGO_PATH = BASE_DIR / "assets" / "palmguard_logo.png"

IMAGE_SIZE = (224, 224)

PRIMARY_GREEN = "#16803C"
ACCENT_GREEN = "#2E9E5B"
BG_COLOR = "#F3F6F4"
CARD_BG = "#FFFFFF"
BORDER_COLOR = "#DCE5DF"
TEXT_DARK = "#1F2933"
TEXT_MUTED = "#5A6570"

CLASS_DISPLAY_NAMES = {
    "bercak_daun": "Bercak Daun",
    "capnodium": "Capnodium",
    "hara": "Hara",
    "normal": "Normal"
}


def format_class_name(class_name):
    return CLASS_DISPLAY_NAMES.get(
        class_name,
        class_name.replace("_", " ").title()
    )

model = None
class_names = []
selected_image = None
active_pil_image = None
photo_reference = None
logo_reference = None
icon_reference = None
last_predicted_class = None
info_window = None
pcd_window = None
pcd_photo_refs = []


# ==========================================
# 2. MEMUAT MODEL
# ==========================================

def load_model():

    global model, class_names

    try:
        model = tf.keras.models.load_model(MODEL_PATH)

        with open(LABEL_PATH, "r", encoding="utf-8") as file:
            class_names = json.load(file)

        status_label.config(
            text="● Model siap digunakan (4 kelas)",
            fg=PRIMARY_GREEN,
            bg="#E6F4EA"
        )

    except Exception as error:
        status_label.config(
            text="● Gagal memuat model",
            fg="#B42318",
            bg="#FEE4E2"
        )
        messagebox.showerror(
            "Error Model",
            f"Gagal memuat model:\n{error}"
        )


# ==========================================
# 3. MEMILIH GAMBAR
# ==========================================

def set_preview_from_pil(pil_image, display_text):

    global photo_reference

    preview_img = pil_image.convert("RGB")
    max_width = 390
    max_height = 250

    width, height = preview_img.size
    scale = min(max_width / width, max_height / height)

    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))

    preview_img = preview_img.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS
    )

    photo_reference = ImageTk.PhotoImage(preview_img)

    image_label.config(
        image=photo_reference,
        text=""
    )

    file_name_label.config(
        text=display_text,
        fg=TEXT_DARK
    )


def choose_image():

    global selected_image, active_pil_image, last_predicted_class

    file_path = filedialog.askopenfilename(
        title="Pilih Gambar Daun Kelapa Sawit",
        filetypes=[
            ("Image Files", "*.jpg *.jpeg *.png *.bmp")
        ]
    )

    if not file_path:
        return

    selected_image = Path(file_path)
    active_pil_image = None
    last_predicted_class = None

    image = Image.open(selected_image).convert("RGB")
    set_preview_from_pil(image, f"File: {selected_image.name} (Citra Asli)")

    result_label.config(
        text="Belum ada hasil klasifikasi",
        fg=TEXT_MUTED
    )

    confidence_label.config(text="Klik 'KLASIFIKASIKAN GAMBAR' untuk memulai analisis.")

    for widget in detail_frame.winfo_children():
        widget.destroy()

    tk.Label(
        detail_frame,
        text="Probabilitas empat kelas akan tampil di sini setelah klasifikasi.",
        font=("Arial", 10, "italic"),
        fg=TEXT_MUTED,
        bg=CARD_BG
    ).pack(anchor="w", pady=10)

    info_title_label.config(text="Belum ada informasi penyakit")
    info_description_label.config(text="Silakan pilih gambar dan lakukan klasifikasi.")
    info_symptoms_label.config(text="")
    info_note_label.config(text="")


# ==========================================
# 4. KLASIFIKASI GAMBAR
# ==========================================

def classify_image():

    global last_predicted_class

    if model is None:
        messagebox.showwarning(
            "Peringatan",
            "Model belum berhasil dimuat."
        )
        return

    if selected_image is None:
        messagebox.showwarning(
            "Peringatan",
            "Silakan pilih gambar terlebih dahulu."
        )
        return

    try:
        if active_pil_image is not None:
            image = active_pil_image.convert("RGB").resize(
                IMAGE_SIZE,
                Image.Resampling.BILINEAR
            )
        else:
            image = tf.keras.utils.load_img(
                selected_image,
                target_size=IMAGE_SIZE,
                interpolation="bilinear"
            )

        image_array = tf.keras.utils.img_to_array(image)

        image_array = np.expand_dims(
            image_array,
            axis=0
        )

        image_array = preprocess_input(image_array)

        predictions = model.predict(
            image_array,
            verbose=0
        )[0]

        predicted_index = int(np.argmax(predictions))

        predicted_class = class_names[predicted_index]
        last_predicted_class = predicted_class
        display_class = format_class_name(predicted_class)

        confidence = float(
            predictions[predicted_index] * 100
        )

        result_label.config(
            text=f"Hasil: {display_class.upper()}",
            fg=PRIMARY_GREEN
        )

        confidence_label.config(
            text=f"Confidence Score: {confidence:.2f}%"
        )

        # Hapus detail prediksi sebelumnya
        for widget in detail_frame.winfo_children():
            widget.destroy()

        # Menampilkan probabilitas keempat kelas
        for name, score in zip(class_names, predictions):

            percentage = float(score) * 100
            is_top = (name == predicted_class)
            row_font = ("Arial", 10, "bold") if is_top else ("Arial", 10)
            row_color = PRIMARY_GREEN if is_top else TEXT_DARK

            row = tk.Frame(detail_frame, bg=CARD_BG)
            row.pack(fill="x", pady=6)

            class_label = tk.Label(
                row,
                text=format_class_name(name),
                font=row_font,
                fg=row_color,
                bg=CARD_BG,
                width=14,
                anchor="w"
            )
            class_label.pack(side="left")

            progress = ttk.Progressbar(
                row,
                length=240,
                maximum=100,
                value=percentage
            )
            progress.pack(side="left", fill="x", expand=True, padx=10)

            percentage_label = tk.Label(
                row,
                text=f"{percentage:.2f}%",
                font=row_font,
                fg=row_color,
                bg=CARD_BG,
                width=8,
                anchor="e"
            )
            percentage_label.pack(side="left")

        # ==========================================
        # MENAMPILKAN INFORMASI PENYAKIT
        # ==========================================

        info = disease_info.get(predicted_class)

        if info:
            info_title_label.config(
                text=info["name"]
            )

            info_description_label.config(
                text=info["description"]
            )

            symptoms_text = "\n".join(
                f"• {symptom}"
                for symptom in info["symptoms"]
            )

            info_symptoms_label.config(
                text="Karakteristik / Gejala Umum:\n" + symptoms_text
            )

            info_note_label.config(
                text="Catatan: " + info["note"]
            )

        else:
            info_title_label.config(
                text="Informasi penyakit tidak tersedia"
            )

            info_description_label.config(text="")
            info_symptoms_label.config(text="")
            info_note_label.config(text="")


    except Exception as error:
        messagebox.showerror(
            "Error Prediksi",
            f"Gagal melakukan klasifikasi:\n{error}"
        )


# ==========================================
# 4B. HALAMAN INFORMASI PENYAKIT LENGKAP
# ==========================================

def open_disease_info_window():

    global info_window

    # Jika jendela informasi sudah terbuka, cukup tampilkan ke depan
    if info_window is not None and info_window.winfo_exists():
        info_window.deiconify()
        info_window.lift()
        info_window.focus_force()
        if last_predicted_class in info_window.tab_map:
            info_window.notebook.select(info_window.tab_map[last_predicted_class])
        return

    info_window = tk.Toplevel(root)
    info_window.title("PalmGuard - Informasi Penyakit Daun Kelapa Sawit")
    info_window.geometry("860x620")
    info_window.minsize(720, 520)
    info_window.configure(bg="#f5f5f5")

    header_frame = tk.Frame(info_window, bg="#16803C", pady=14, padx=20)
    header_frame.pack(fill="x")

    tk.Label(
        header_frame,
        text="INFORMASI PENYAKIT DAUN KELAPA SAWIT",
        font=("Arial", 16, "bold"),
        fg="white",
        bg="#16803C"
    ).pack(anchor="w")

    tk.Label(
        header_frame,
        text="Informasi umum empat kelas klasifikasi PalmGuard: Bercak Daun, Capnodium, Hara, dan Normal",
        font=("Arial", 10),
        fg="#e8f5e9",
        bg="#16803C"
    ).pack(anchor="w", pady=(4, 0))

    notebook = ttk.Notebook(info_window)
    notebook.pack(fill="both", expand=True, padx=16, pady=(14, 10))

    tab_map = {}
    class_order = ["bercak_daun", "capnodium", "hara", "normal"]

    for class_key in class_order:
        info = disease_info.get(class_key)
        if not info:
            continue

        tab = tk.Frame(notebook, bg="white", padx=20, pady=16)
        notebook.add(tab, text=format_class_name(class_key))
        tab_map[class_key] = tab

        tk.Label(
            tab,
            text=info["name"],
            font=("Arial", 15, "bold"),
            fg="#16803C",
            bg="white",
            anchor="w"
        ).pack(fill="x", pady=(0, 8))

        tk.Label(
            tab,
            text="Deskripsi Umum:",
            font=("Arial", 11, "bold"),
            fg="#222222",
            bg="white",
            anchor="w"
        ).pack(fill="x", pady=(4, 2))

        tk.Label(
            tab,
            text=info["description"],
            font=("Arial", 10),
            fg="#333333",
            bg="white",
            wraplength=760,
            justify="left",
            anchor="w"
        ).pack(fill="x", pady=(0, 10))

        tk.Label(
            tab,
            text="Karakteristik / Gejala Visual Umum:",
            font=("Arial", 11, "bold"),
            fg="#222222",
            bg="white",
            anchor="w"
        ).pack(fill="x", pady=(4, 2))

        symptoms_text = "\n".join(
            f"• {symptom}" for symptom in info["symptoms"]
        )
        tk.Label(
            tab,
            text=symptoms_text,
            font=("Arial", 10),
            fg="#333333",
            bg="white",
            wraplength=760,
            justify="left",
            anchor="w"
        ).pack(fill="x", pady=(0, 10))

        tk.Label(
            tab,
            text="Langkah Pengamatan / Penanganan Awal Umum:",
            font=("Arial", 11, "bold"),
            fg="#222222",
            bg="white",
            anchor="w"
        ).pack(fill="x", pady=(4, 2))

        handling_text = "\n".join(
            f"• {step}" for step in info.get("handling", [])
        )
        tk.Label(
            tab,
            text=handling_text,
            font=("Arial", 10),
            fg="#333333",
            bg="white",
            wraplength=760,
            justify="left",
            anchor="w"
        ).pack(fill="x", pady=(0, 12))

        note_box = tk.Frame(tab, bg="#f4f6f5", padx=12, pady=10, relief="groove", bd=1)
        note_box.pack(fill="x", pady=(4, 0))

        tk.Label(
            note_box,
            text="Catatan Penting:\n" + info["note"],
            font=("Arial", 9, "italic"),
            fg="#555555",
            bg="#f4f6f5",
            wraplength=730,
            justify="left",
            anchor="w"
        ).pack(fill="x")

    info_window.notebook = notebook
    info_window.tab_map = tab_map

    # Otomatis buka tab sesuai hasil klasifikasi terakhir jika ada
    if last_predicted_class in tab_map:
        notebook.select(tab_map[last_predicted_class])

    bottom_frame = tk.Frame(info_window, bg="#f5f5f5", pady=10, padx=16)
    bottom_frame.pack(fill="x")

    tk.Label(
        bottom_frame,
        text="Catatan: Informasi di halaman ini bersifat edukatif umum per kelas dan bukan penjelasan internal keputusan model.",
        font=("Arial", 9, "italic"),
        fg="#666666",
        bg="#f5f5f5"
    ).pack(side="left")

    close_button = tk.Button(
        bottom_frame,
        text="TUTUP",
        font=("Arial", 10, "bold"),
        width=12,
        command=info_window.destroy
    )
    close_button.pack(side="right")


# ==========================================
# 4C. VISUALISASI PENGOLAHAN CITRA (PCD) INTERAKTIF
# ==========================================

def compute_pcd_stages(base_rgb, gamma=1.0, clip_limit=2.0, s_min=40):
    """
    Membuat 4 tahap Pengolahan Citra Digital (PCD) secara interaktif:
    1. Citra Asli (RGB)
    2. Perbaikan Kecerahan & Kontras (Gamma + CLAHE pada kanal L di LAB)
    3. Mask Segmentasi Daun (HSV + Morfologi Opening/Closing + Fill Holes)
    4. Daun Tersegmentasi (Background dihilangkan)
    """
    # 2A. Gamma Correction (kecerahan)
    if abs(gamma - 1.0) > 0.01:
        inv_gamma = 1.0 / max(gamma, 0.1)
        lut = np.array([
            ((i / 255.0) ** inv_gamma) * 255.0
            for i in range(256)
        ], dtype=np.uint8)
        gamma_rgb = cv2.LUT(base_rgb, lut)
    else:
        gamma_rgb = base_rgb

    # 2B. CLAHE pada kanal L di ruang warna LAB
    lab = cv2.cvtColor(gamma_rgb, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=max(0.5, float(clip_limit)), tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_ch)
    enhanced_rgb = cv2.cvtColor(
        cv2.merge([l_enhanced, a_ch, b_ch]),
        cv2.COLOR_LAB2RGB
    )

    # 3. Mask Segmentasi Daun (HSV + Morfologi)
    hsv = cv2.cvtColor(enhanced_rgb, cv2.COLOR_RGB2HSV)
    lower_leaf = np.array([22, int(s_min), 35])
    upper_leaf = np.array([95, 255, 255])
    raw_mask = cv2.inRange(hsv, lower_leaf, upper_leaf)

    kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    kernel_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    opened = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, kernel_small)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel_large)

    contours, _ = cv2.findContours(
        closed,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )
    min_area = 0.02 * closed.shape[0] * closed.shape[1]
    clean_mask = np.zeros_like(closed)
    for contour in contours:
        if cv2.contourArea(contour) >= min_area:
            cv2.drawContours(clean_mask, [contour], -1, 255, thickness=-1)

    # 4. Daun Tersegmentasi (Background dihitamkan)
    segmented_rgb = cv2.bitwise_and(enhanced_rgb, enhanced_rgb, mask=clean_mask)
    leaf_ratio = float(clean_mask.mean() / 255.0 * 100.0)
    mask_rgb = cv2.cvtColor(clean_mask, cv2.COLOR_GRAY2RGB)

    return {
        "original": base_rgb,
        "enhanced": enhanced_rgb,
        "mask": mask_rgb,
        "segmented": segmented_rgb,
        "leaf_ratio": leaf_ratio
    }


def save_rgb_image(rgb_array, default_suffix):
    if selected_image is None:
        return

    default_name = f"{selected_image.stem}_{default_suffix}.png"
    save_path = filedialog.asksaveasfilename(
        title="Simpan Hasil Pengolahan Citra",
        initialfile=default_name,
        defaultextension=".png",
        filetypes=[
            ("PNG Image", "*.png"),
            ("JPEG Image", "*.jpg")
        ]
    )
    if not save_path:
        return

    try:
        Image.fromarray(rgb_array).save(save_path)
        messagebox.showinfo(
            "Berhasil Disimpan",
            f"Gambar hasil PCD berhasil disimpan ke:\n{save_path}"
        )
    except Exception as error:
        messagebox.showerror(
            "Error Simpan",
            f"Gagal menyimpan gambar:\n{error}"
        )


def use_pcd_image_for_classification(rgb_array, mode_label):
    global active_pil_image, last_predicted_class

    active_pil_image = Image.fromarray(rgb_array).convert("RGB")
    last_predicted_class = None

    set_preview_from_pil(
        active_pil_image,
        f"File: {selected_image.name} (Mode PCD: {mode_label})"
    )

    if pcd_window is not None and pcd_window.winfo_exists():
        pcd_window.destroy()

    root.lift()
    root.focus_force()
    classify_image()


def restore_original_image():
    global active_pil_image, last_predicted_class

    if selected_image is None:
        return

    active_pil_image = None
    last_predicted_class = None
    orig_img = Image.open(selected_image).convert("RGB")
    set_preview_from_pil(orig_img, f"File: {selected_image.name} (Citra Asli)")

    if pcd_window is not None and pcd_window.winfo_exists():
        pcd_window.destroy()

    root.lift()
    root.focus_force()
    classify_image()


def open_pcd_visualization_window():

    global pcd_window, pcd_photo_refs

    if selected_image is None:
        messagebox.showwarning(
            "Peringatan",
            "Silakan pilih gambar daun terlebih dahulu sebelum membuka Visualisasi PCD."
        )
        return

    try:
        pil_img = Image.open(selected_image).convert("RGB")
        base_rgb = np.array(pil_img)
        height, width = base_rgb.shape[:2]
        scale = 512 / max(height, width)
        if scale < 1.0:
            base_rgb = cv2.resize(
                base_rgb,
                (int(width * scale), int(height * scale)),
                interpolation=cv2.INTER_AREA
            )
    except Exception as error:
        messagebox.showerror(
            "Error Visualisasi PCD",
            f"Gagal membaca gambar:\n{error}"
        )
        return

    if pcd_window is not None and pcd_window.winfo_exists():
        pcd_window.destroy()

    pcd_window = tk.Toplevel(root)
    pcd_window.title("PalmGuard - Studio Pengolahan Citra Digital (PCD)")
    pcd_window.geometry("980x780")
    pcd_window.minsize(880, 680)
    pcd_window.configure(bg=BG_COLOR)

    header_frame = tk.Frame(pcd_window, bg=PRIMARY_GREEN, pady=12, padx=20)
    header_frame.pack(fill="x")

    tk.Label(
        header_frame,
        text="VISUALISASI & KONTROL PENGOLAHAN CITRA DIGITAL (PCD)",
        font=("Arial", 14, "bold"),
        fg="white",
        bg=PRIMARY_GREEN
    ).pack(anchor="w")

    tk.Label(
        header_frame,
        text=f"File: {selected_image.name}  |  Atur parameter real-time, simpan hasil, atau langsung uji klasifikasi",
        font=("Arial", 9),
        fg="#E6F4EA",
        bg=PRIMARY_GREEN
    ).pack(anchor="w", pady=(2, 0))

    # Panel Slider Kontrol Interaktif
    control_card = tk.Frame(
        pcd_window,
        bg=CARD_BG,
        highlightbackground=BORDER_COLOR,
        highlightthickness=1,
        padx=16,
        pady=10
    )
    control_card.pack(fill="x", padx=18, pady=(12, 0))

    gamma_var = tk.DoubleVar(value=1.0)
    clahe_var = tk.DoubleVar(value=2.0)
    sat_var = tk.IntVar(value=40)

    current_results = {}

    def make_slider(parent, col, label_text, var, frm, to, res):
        box = tk.Frame(parent, bg=CARD_BG)
        box.grid(row=0, column=col, sticky="ew", padx=8)
        tk.Label(
            box,
            text=label_text,
            font=("Arial", 9, "bold"),
            fg=TEXT_DARK,
            bg=CARD_BG
        ).pack(anchor="w")
        slider = tk.Scale(
            box,
            variable=var,
            from_=frm,
            to=to,
            resolution=res,
            orient="horizontal",
            bg=CARD_BG,
            highlightthickness=0,
            length=190,
            command=lambda _val: refresh_pcd()
        )
        slider.pack(fill="x")

    control_card.columnconfigure(0, weight=1)
    control_card.columnconfigure(1, weight=1)
    control_card.columnconfigure(2, weight=1)

    make_slider(control_card, 0, "Gamma (Kecerahan)", gamma_var, 0.5, 2.0, 0.1)
    make_slider(control_card, 1, "CLAHE (Kontras)", clahe_var, 1.0, 5.0, 0.5)
    make_slider(control_card, 2, "Batas Hijau / Saturasi (S min)", sat_var, 10, 130, 5)

    def reset_sliders():
        gamma_var.set(1.0)
        clahe_var.set(2.0)
        sat_var.set(40)
        refresh_pcd()

    tk.Button(
        control_card,
        text="RESET",
        font=("Arial", 9, "bold"),
        fg=PRIMARY_GREEN,
        bg="#E6F4EA",
        relief="flat",
        cursor="hand2",
        padx=14,
        pady=8,
        command=reset_sliders
    ).grid(row=0, column=3, padx=(10, 0), sticky="e")

    # Grid 2x2 Kartu Hasil PCD
    grid_frame = tk.Frame(pcd_window, bg=BG_COLOR, padx=18, pady=10)
    grid_frame.pack(fill="both", expand=True)
    grid_frame.columnconfigure(0, weight=1, uniform="pcd_col")
    grid_frame.columnconfigure(1, weight=1, uniform="pcd_col")
    grid_frame.rowconfigure(0, weight=1, uniform="pcd_row")
    grid_frame.rowconfigure(1, weight=1, uniform="pcd_row")

    card_specs = [
        ("original", "1. Citra Asli (RGB)", "Citra input sebelum enhancement & segmentasi"),
        ("enhanced", "2. Enhancement (Gamma + CLAHE)", "Perbaikan kecerahan & kontras lokal kanal L (LAB)"),
        ("mask", "3. Mask Segmentasi Daun (HSV + Morfologi)", "Deteksi area hijau + Opening, Closing & Fill Holes"),
        ("segmented", "4. Daun Tersegmentasi", "Background dihilangkan, menyisakan area daun terdeteksi")
    ]

    title_labels = {}
    image_labels = {}

    for idx, (key, stitle, sdesc) in enumerate(card_specs):
        r, c = divmod(idx, 2)
        stage_card = tk.Frame(
            grid_frame,
            bg=CARD_BG,
            highlightbackground=BORDER_COLOR,
            highlightthickness=1,
            padx=12,
            pady=8
        )
        stage_card.grid(
            row=r,
            column=c,
            sticky="nsew",
            padx=(0 if c == 0 else 8, 8 if c == 0 else 0),
            pady=(0 if r == 0 else 8, 8 if r == 0 else 0)
        )

        tl = tk.Label(
            stage_card,
            text=stitle,
            font=("Arial", 10, "bold"),
            fg=PRIMARY_GREEN,
            bg=CARD_BG
        )
        tl.pack(anchor="w")
        title_labels[key] = tl

        tk.Label(
            stage_card,
            text=sdesc,
            font=("Arial", 8),
            fg=TEXT_MUTED,
            bg=CARD_BG
        ).pack(anchor="w", pady=(1, 4))

        img_lbl = tk.Label(stage_card, bg="#F8FAF9", relief="flat")
        img_lbl.pack(fill="both", expand=True)
        image_labels[key] = img_lbl

        # Tombol interaktif di bawah kartu Enhancement & Segmentasi
        if key in ("enhanced", "segmented"):
            act_row = tk.Frame(stage_card, bg=CARD_BG)
            act_row.pack(fill="x", pady=(6, 0))
            act_row.columnconfigure(0, weight=1)
            act_row.columnconfigure(1, weight=1)

            suffix = "clahe" if key == "enhanced" else "segmentasi"
            mode_name = "Gamma + CLAHE" if key == "enhanced" else "Segmentasi Daun"

            tk.Button(
                act_row,
                text="Simpan Gambar",
                font=("Arial", 9, "bold"),
                fg=PRIMARY_GREEN,
                bg="#E6F4EA",
                activebackground="#D2ECD9",
                relief="flat",
                cursor="hand2",
                pady=5,
                command=lambda k=key, s=suffix: save_rgb_image(current_results[k], s)
            ).grid(row=0, column=0, sticky="ew", padx=(0, 4))

            tk.Button(
                act_row,
                text="Klasifikasikan Hasil Ini",
                font=("Arial", 9, "bold"),
                fg="white",
                bg=PRIMARY_GREEN,
                activebackground="#116630",
                activeforeground="white",
                relief="flat",
                cursor="hand2",
                pady=5,
                command=lambda k=key, m=mode_name: use_pcd_image_for_classification(current_results[k], m)
            ).grid(row=0, column=1, sticky="ew", padx=(4, 0))

    def refresh_pcd():
        global pcd_photo_refs

        res = compute_pcd_stages(
            base_rgb,
            gamma=gamma_var.get(),
            clip_limit=clahe_var.get(),
            s_min=sat_var.get()
        )
        current_results.clear()
        current_results.update(res)

        title_labels["enhanced"].config(
            text=f"2. Enhancement (Gamma {gamma_var.get():.1f} + CLAHE {clahe_var.get():.1f})"
        )
        title_labels["segmented"].config(
            text=f"4. Daun Tersegmentasi (Area Daun: {res['leaf_ratio']:.1f}%)"
        )

        pcd_photo_refs = []
        max_w, max_h = 370, 155

        for key in ("original", "enhanced", "mask", "segmented"):
            pil_stage = Image.fromarray(res[key])
            w, h = pil_stage.size
            ratio = min(max_w / w, max_h / h)
            pil_resized = pil_stage.resize(
                (max(1, int(w * ratio)), max(1, int(h * ratio))),
                Image.Resampling.LANCZOS
            )
            tk_img = ImageTk.PhotoImage(pil_resized)
            pcd_photo_refs.append(tk_img)
            image_labels[key].config(image=tk_img)

    refresh_pcd()

    bottom_frame = tk.Frame(pcd_window, bg=BG_COLOR, pady=8, padx=18)
    bottom_frame.pack(fill="x")

    tk.Label(
        bottom_frame,
        text="Tips: Geser slider untuk mengatur hasil PCD secara langsung, lalu klik 'Simpan Gambar' atau 'Klasifikasikan Hasil Ini'.",
        font=("Arial", 9, "italic"),
        fg=TEXT_MUTED,
        bg=BG_COLOR
    ).pack(side="left")

    tk.Button(
        bottom_frame,
        text="TUTUP",
        font=("Arial", 9, "bold"),
        width=10,
        command=pcd_window.destroy
    ).pack(side="right")

    tk.Button(
        bottom_frame,
        text="Uji Citra Asli",
        font=("Arial", 9, "bold"),
        fg=PRIMARY_GREEN,
        bg="#E6F4EA",
        relief="flat",
        cursor="hand2",
        padx=10,
        pady=4,
        command=restore_original_image
    ).pack(side="right", padx=(0, 8))



# ==========================================
# 5. TAMPILAN GUI PALMGUARD
# ==========================================

root = tk.Tk()

root.title("PalmGuard - Klasifikasi Penyakit Daun Kelapa Sawit")
root.geometry("1160x820")
root.state("zoomed")
root.resizable(True, True)
root.configure(bg=BG_COLOR)

# Memuat logo untuk ikon jendela & header
if LOGO_PATH.exists():
    try:
        logo_img_raw = Image.open(LOGO_PATH).convert("RGBA")
        icon_reference = ImageTk.PhotoImage(
            logo_img_raw.resize((64, 64), Image.Resampling.LANCZOS)
        )
        root.iconphoto(True, icon_reference)

        logo_reference = ImageTk.PhotoImage(
            logo_img_raw.resize((72, 72), Image.Resampling.LANCZOS)
        )
    except Exception:
        logo_reference = None

# ==========================================
# HALAMAN SCROLLABLE
# ==========================================

main_canvas = tk.Canvas(
    root,
    highlightthickness=0,
    bg=BG_COLOR
)

scrollbar = ttk.Scrollbar(
    root,
    orient="vertical",
    command=main_canvas.yview
)

scrollable_frame = tk.Frame(
    main_canvas,
    bg=BG_COLOR
)

# Membuat halaman di dalam canvas
window_id = main_canvas.create_window(
    (0, 0),
    window=scrollable_frame,
    anchor="nw"
)

# Memperbarui area scroll ketika konten berubah
def update_scroll_region(event):
    main_canvas.configure(
        scrollregion=main_canvas.bbox("all")
    )

scrollable_frame.bind(
    "<Configure>",
    update_scroll_region
)

# Menyesuaikan lebar halaman dengan jendela
def resize_scrollable_frame(event):
    main_canvas.itemconfig(
        window_id,
        width=event.width
    )

main_canvas.bind(
    "<Configure>",
    resize_scrollable_frame
)

# Menghubungkan scrollbar dengan canvas
main_canvas.configure(
    yscrollcommand=scrollbar.set
)

main_canvas.pack(
    side="left",
    fill="both",
    expand=True
)

scrollbar.pack(
    side="right",
    fill="y"
)

# ==========================================
# SCROLL MENGGUNAKAN MOUSE / TOUCHPAD
# ==========================================

def on_mousewheel(event):
    if event.widget.winfo_toplevel() != root:
        return

    if event.delta:
        if abs(event.delta) >= 120:
            movement = int(-event.delta / 120)
        else:
            movement = -1 if event.delta > 0 else 1

        main_canvas.yview_scroll(
            movement,
            "units"
        )

root.bind_all(
    "<MouseWheel>",
    on_mousewheel
)

# ==========================================
# HEADER BAR PALMGUARD
# ==========================================

header_bar = tk.Frame(
    scrollable_frame,
    bg=PRIMARY_GREEN,
    padx=32,
    pady=14
)
header_bar.pack(fill="x")

brand_frame = tk.Frame(header_bar, bg=PRIMARY_GREEN)
brand_frame.pack(side="left")

if logo_reference is not None:
    logo_label = tk.Label(
        brand_frame,
        image=logo_reference,
        bg=PRIMARY_GREEN
    )
    logo_label.pack(side="left", padx=(0, 16))

title_box = tk.Frame(brand_frame, bg=PRIMARY_GREEN)
title_box.pack(side="left")

title_label = tk.Label(
    title_box,
    text="PALMGUARD",
    font=("Arial", 22, "bold"),
    fg="white",
    bg=PRIMARY_GREEN
)
title_label.pack(anchor="w")

subtitle_label = tk.Label(
    title_box,
    text="Sistem Identifikasi dan Klasifikasi Penyakit Daun Kelapa Sawit (MobileNetV2 - 4 Kelas)",
    font=("Arial", 10),
    fg="#E6F4EA",
    bg=PRIMARY_GREEN
)
subtitle_label.pack(anchor="w", pady=(2, 0))

status_label = tk.Label(
    header_bar,
    text="● Memuat model...",
    font=("Arial", 10, "bold"),
    fg=TEXT_DARK,
    bg="#FEF3C7",
    padx=14,
    pady=6
)
status_label.pack(side="right", anchor="center")

# ==========================================
# KONTEN UTAMA (2 KOLOM ATAS + PANEL BAWAH)
# ==========================================

content_frame = tk.Frame(
    scrollable_frame,
    bg=BG_COLOR,
    padx=32,
    pady=20
)
content_frame.pack(fill="both", expand=True)

top_grid = tk.Frame(content_frame, bg=BG_COLOR)
top_grid.pack(fill="x")
top_grid.columnconfigure(0, weight=1, uniform="col")
top_grid.columnconfigure(1, weight=1, uniform="col")

# ---------- KARTU KIRI: PREVIEW & TOMBOL ----------

left_card = tk.Frame(
    top_grid,
    bg=CARD_BG,
    highlightbackground=BORDER_COLOR,
    highlightthickness=1,
    padx=20,
    pady=18
)
left_card.grid(row=0, column=0, sticky="nsew", padx=(0, 12))

tk.Label(
    left_card,
    text="Input & Preview Gambar Daun",
    font=("Arial", 13, "bold"),
    fg=TEXT_DARK,
    bg=CARD_BG
).pack(anchor="w", pady=(0, 12))

preview_frame = tk.Frame(
    left_card,
    width=420,
    height=270,
    bg="#F8FAF9",
    highlightbackground=BORDER_COLOR,
    highlightthickness=1
)
preview_frame.pack(pady=(0, 8))
preview_frame.pack_propagate(False)

image_label = tk.Label(
    preview_frame,
    text="Belum ada gambar dipilih\n\nKlik 'PILIH GAMBAR' untuk memuat foto daun kelapa sawit",
    font=("Arial", 10),
    fg=TEXT_MUTED,
    bg="#F8FAF9",
    anchor="center",
    justify="center"
)
image_label.pack(fill="both", expand=True)

file_name_label = tk.Label(
    left_card,
    text="Belum ada file dipilih",
    font=("Arial", 9),
    fg=TEXT_MUTED,
    bg=CARD_BG
)
file_name_label.pack(pady=(2, 12))

# Tombol aksi utama
button_row = tk.Frame(left_card, bg=CARD_BG)
button_row.pack(fill="x", pady=(0, 8))
button_row.columnconfigure(0, weight=1)
button_row.columnconfigure(1, weight=1)

choose_button = tk.Button(
    button_row,
    text="PILIH GAMBAR",
    font=("Arial", 10, "bold"),
    fg="white",
    bg=ACCENT_GREEN,
    activebackground="#238249",
    activeforeground="white",
    relief="flat",
    cursor="hand2",
    pady=10,
    command=choose_image
)
choose_button.grid(row=0, column=0, sticky="ew", padx=(0, 6))

classify_button = tk.Button(
    button_row,
    text="KLASIFIKASIKAN GAMBAR",
    font=("Arial", 10, "bold"),
    fg="white",
    bg=PRIMARY_GREEN,
    activebackground="#116630",
    activeforeground="white",
    relief="flat",
    cursor="hand2",
    pady=10,
    command=classify_image
)
classify_button.grid(row=0, column=1, sticky="ew", padx=(6, 0))

secondary_button_row = tk.Frame(left_card, bg=CARD_BG)
secondary_button_row.pack(fill="x")
secondary_button_row.columnconfigure(0, weight=1)
secondary_button_row.columnconfigure(1, weight=1)

pcd_button = tk.Button(
    secondary_button_row,
    text="VISUALISASI PCD",
    font=("Arial", 10, "bold"),
    fg=PRIMARY_GREEN,
    bg="#E6F4EA",
    activebackground="#D2ECD9",
    activeforeground=PRIMARY_GREEN,
    relief="flat",
    cursor="hand2",
    pady=9,
    command=open_pcd_visualization_window
)
pcd_button.grid(row=0, column=0, sticky="ew", padx=(0, 6))

info_button = tk.Button(
    secondary_button_row,
    text="INFORMASI PENYAKIT",
    font=("Arial", 10, "bold"),
    fg=PRIMARY_GREEN,
    bg="#E6F4EA",
    activebackground="#D2ECD9",
    activeforeground=PRIMARY_GREEN,
    relief="flat",
    cursor="hand2",
    pady=9,
    command=open_disease_info_window
)
info_button.grid(row=0, column=1, sticky="ew", padx=(6, 0))

# ---------- KARTU KANAN: HASIL & PROBABILITAS ----------

right_card = tk.Frame(
    top_grid,
    bg=CARD_BG,
    highlightbackground=BORDER_COLOR,
    highlightthickness=1,
    padx=22,
    pady=18
)
right_card.grid(row=0, column=1, sticky="nsew", padx=(12, 0))

tk.Label(
    right_card,
    text="Hasil Klasifikasi",
    font=("Arial", 13, "bold"),
    fg=TEXT_DARK,
    bg=CARD_BG
).pack(anchor="w", pady=(0, 12))

result_box = tk.Frame(
    right_card,
    bg="#F4F8F5",
    highlightbackground=BORDER_COLOR,
    highlightthickness=1,
    padx=16,
    pady=16
)
result_box.pack(fill="x", pady=(0, 18))

result_label = tk.Label(
    result_box,
    text="Belum ada hasil klasifikasi",
    font=("Arial", 18, "bold"),
    fg=TEXT_MUTED,
    bg="#F4F8F5"
)
result_label.pack(anchor="w")

confidence_label = tk.Label(
    result_box,
    text="Silakan pilih gambar daun kelapa sawit terlebih dahulu.",
    font=("Arial", 11),
    fg=TEXT_DARK,
    bg="#F4F8F5"
)
confidence_label.pack(anchor="w", pady=(6, 0))

detail_title = tk.Label(
    right_card,
    text="Detail Probabilitas Setiap Kelas",
    font=("Arial", 12, "bold"),
    fg=TEXT_DARK,
    bg=CARD_BG
)
detail_title.pack(anchor="w", pady=(4, 10))

detail_frame = tk.Frame(
    right_card,
    bg=CARD_BG
)
detail_frame.pack(fill="both", expand=True)

tk.Label(
    detail_frame,
    text="Probabilitas empat kelas akan tampil di sini setelah klasifikasi.",
    font=("Arial", 10, "italic"),
    fg=TEXT_MUTED,
    bg=CARD_BG
).pack(anchor="w", pady=10)

# ==========================================
# PANEL INFORMASI PENYAKIT (LEBAR PENUH)
# ==========================================

info_frame = tk.Frame(
    content_frame,
    bg=CARD_BG,
    highlightbackground=BORDER_COLOR,
    highlightthickness=1,
    padx=22,
    pady=18
)
info_frame.pack(fill="x", pady=(18, 0))

tk.Label(
    info_frame,
    text="Informasi Penyakit dan Karakteristik",
    font=("Arial", 13, "bold"),
    fg=TEXT_DARK,
    bg=CARD_BG
).pack(anchor="w", pady=(0, 8))

info_title_label = tk.Label(
    info_frame,
    text="Belum ada informasi penyakit",
    font=("Arial", 13, "bold"),
    fg=PRIMARY_GREEN,
    bg=CARD_BG
)
info_title_label.pack(anchor="w", pady=(2, 6))

info_description_label = tk.Label(
    info_frame,
    text="Silakan pilih gambar dan lakukan klasifikasi.",
    font=("Arial", 10),
    fg=TEXT_DARK,
    bg=CARD_BG,
    wraplength=1040,
    justify="left"
)
info_description_label.pack(anchor="w", pady=(0, 8))

info_symptoms_label = tk.Label(
    info_frame,
    text="",
    font=("Arial", 10),
    fg=TEXT_DARK,
    bg=CARD_BG,
    wraplength=1040,
    justify="left"
)
info_symptoms_label.pack(anchor="w", pady=(0, 8))

info_note_label = tk.Label(
    info_frame,
    text="",
    font=("Arial", 9, "italic"),
    fg=TEXT_MUTED,
    bg=CARD_BG,
    wraplength=1040,
    justify="left"
)
info_note_label.pack(anchor="w", pady=(2, 2))

# ==========================================
# FOOTER
# ==========================================

footer_label = tk.Label(
    scrollable_frame,
    text="PalmGuard | Sistem Klasifikasi Penyakit Daun Kelapa Sawit — Pengolahan Citra Digital",
    font=("Arial", 9),
    fg=TEXT_MUTED,
    bg=BG_COLOR
)
footer_label.pack(pady=(6, 18))



# ==========================================
# INFORMASI KARAKTERISTIK EMPAT KELAS
# ==========================================

disease_info = {

    "bercak_daun": {
        "name": "Bercak Daun",
        "description": (
            "Klasifikasi gejala visual bercak pada daun kelapa sawit "
            "secara umum. Sistem hanya mengklasifikasikan gejala sebagai "
            "Bercak Daun dan tidak mengidentifikasi spesies atau patogen "
            "penyebab secara spesifik."
        ),
        "symptoms": [
            "Muncul bercak kecil hingga sedang berbentuk bulat atau tidak beraturan pada permukaan daun.",
            "Warna bercak dapat bervariasi dari kekuningan, cokelat muda, hingga cokelat gelap.",
            "Sebagian bercak dapat memiliki tepi atau area kekuningan di sekitarnya.",
            "Pada kondisi lanjut, bercak dapat membesar dan menyatu pada helaian daun."
        ],
        "handling": [
            "Lakukan pengamatan langsung pada beberapa pelepah untuk melihat tingkat penyebaran bercak.",
            "Jaga kebersihan area tanam (sanitasi) dan sirkulasi udara di sekitar tanaman.",
            "Pangkas bagian daun yang rusak berat bila diperlukan sesuai standar perawatan kebun.",
            "Konsultasikan dengan petugas agronomi atau uji laboratorium bila perlu mengetahui penyebab spesifik."
        ],
        "note": (
            "Penjelasan ini merupakan informasi umum karakteristik kelas Bercak Daun "
            "pada empat kelas PalmGuard, bukan identifikasi spesies jamur atau patogen tertentu."
        )
    },

    "capnodium": {
        "name": "Capnodium (Embun Jelaga)",
        "description": (
            "Gangguan visual pada daun kelapa sawit yang ditandai oleh "
            "adanya lapisan berwarna hitam seperti jelaga pada permukaan daun."
        ),
        "symptoms": [
            "Permukaan daun memiliki lapisan berwarna hitam.",
            "Lapisan terlihat seperti jelaga, arang halus, atau debu hitam.",
            "Warna hijau alami daun dapat sebagian atau seluruhnya tertutup lapisan hitam.",
            "Lapisan gelap pada permukaan daun dapat mengganggu penerimaan cahaya."
        ],
        "handling": [
            "Periksa keberadaan serangga penghasil embun madu (seperti kutu daun atau kutu perisai) di sekitar daun.",
            "Lakukan perawatan sanitasi kebun dan jaga kelembapan serta pencahayaan tajuk tanaman.",
            "Evaluasi kondisi tanaman secara langsung di lapangan sebelum menentukan tindakan pengendalian."
        ],
        "note": (
            "Penjelasan ini merupakan informasi umum karakteristik visual kelas Capnodium "
            "berdasarkan dataset PalmGuard."
        )
    },

    "hara": {
        "name": "Defisiensi / Ketidakseimbangan Unsur Hara",
        "description": (
            "Gejala visual pada daun kelapa sawit yang berkaitan dengan "
            "kekurangan atau ketidakseimbangan unsur hara. Sistem hanya "
            "mengenali gejala visual secara umum dan tidak mengidentifikasi "
            "jenis unsur hara spesifik yang mengalami kekurangan."
        ),
        "symptoms": [
            "Daun mengalami perubahan warna menjadi kekuningan, pucat, atau belang tidak merata.",
            "Dapat muncul klorosis (menguningnya jaringan daun) pada sebagian atau seluruh helaian daun.",
            "Pada kondisi tertentu dapat disertai perubahan warna atau nekrosis di ujung/tepi daun.",
            "Pola gejala visual dapat berbeda-beda tergantung kondisi nutrisi tanaman."
        ],
        "handling": [
            "Amati pola perubahan warna pada daun muda maupun daun tua di beberapa pokok tanaman.",
            "Evaluasi riwayat pemupukan, drainase, dan kondisi tanah di lokasi penanaman.",
            "Lakukan analisis daun atau uji tanah untuk mengetahui unsur hara spesifik yang kurang sebelum pemupukan korektif."
        ],
        "note": (
            "Sistem tidak mengidentifikasi unsur hara spesifik yang kurang; "
            "diperlukan pemeriksaan lapangan atau uji laboratorium untuk kepastian jenis hara."
        )
    },

    "normal": {
        "name": "Normal",
        "description": (
            "Kondisi daun yang secara visual tidak menunjukkan gejala bercak daun, "
            "lapisan hitam embun jelaga (Capnodium), maupun gangguan unsur hara yang "
            "jelas berdasarkan empat kelas PalmGuard."
        ),
        "symptoms": [
            "Warna daun relatif hijau merata.",
            "Tidak terlihat bercak cokelat atau kekuningan yang mencolok.",
            "Tidak terlihat lapisan hitam seperti jelaga pada permukaan daun.",
            "Tidak tampak perubahan warna atau kerusakan jaringan daun yang mencolok."
        ],
        "handling": [
            "Pertahankan pemeliharaan rutin seperti pemupukan berimbang, sanitasi kebun, dan pengamatan berkala.",
            "Tetap lakukan pemeriksaan fisik tanaman karena gejala awal penyakit lain mungkin belum tampak jelas pada foto."
        ],
        "note": (
            "Prediksi Normal didasarkan pada karakteristik visual empat kelas PalmGuard "
            "dan tidak menjamin tanaman sepenuhnya bebas dari penyakit atau gangguan lain."
        )
    }
}





# ==========================================
# 6. MENJALANKAN APLIKASI
# ==========================================

load_model()

root.mainloop()
