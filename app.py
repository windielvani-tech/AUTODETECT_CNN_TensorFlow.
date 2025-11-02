# app.py
import tkinter as tk
from tkinter import filedialog, messagebox, Label, Button
from PIL import Image, ImageTk
import tensorflow as tf
import numpy as np
import os
from datetime import datetime

# === Konfigurasi ===
MODEL_PATH = "model_mobil.h5"
CLASS_NAMES = ['bmw', 'ferrari', 'toyota']  # Sesuaikan dengan folder Anda!
IMG_SIZE = (180, 180)
RESULT_FILE = "hasil_prediksi.txt"

# === Muat Model ===
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print("✅ Model berhasil dimuat.")
except Exception as e:
    print(f"❌ Gagal memuat model: {e}")
    model = None

# === Fungsi Prediksi dengan Softmax ===
def predict_image(img_path):
    if model is None:
        return "Model tidak tersedia", 0.0

    img = Image.open(img_path).convert("RGB")
    img_resized = img.resize(IMG_SIZE)
    img_array = np.array(img_resized)
    img_array = np.expand_dims(img_array, 0) / 255.0

    logits = model.predict(img_array, verbose=0)
    probabilities = tf.nn.softmax(logits).numpy()
    pred_idx = np.argmax(probabilities[0])
    confidence = float(probabilities[0][pred_idx]) * 100

    return CLASS_NAMES[pred_idx], confidence

# === Simpan ke File ===
def save_result(img_path, predicted_class, confidence):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    filename = os.path.basename(img_path)
    with open(RESULT_FILE, "a", encoding="utf-8") as f:
        f.write(f"[{timestamp}] File: {filename} → Prediksi: {predicted_class} ({confidence:.2f}%)\n")

# === GUI dengan Tkinter ===
class CarPredictorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("🚗 AI Pengenal Mobil")
        self.root.geometry("600x500")
        self.root.resizable(False, False)

        # Judul
        Label(root, text="Tarik & Jatuhkan Gambar Mobil", font=("Arial", 16, "bold")).pack(pady=10)

        # Area drag & drop (pakai Button sebagai placeholder)
        self.drop_label = Label(
            root,
            text="Klik di sini untuk pilih gambar\n(atau salin file ke folder lalu pilih)",
            bg="#f0f0f0",
            width=60,
            height=10,
            relief="groove"
        )
        self.drop_label.pack(pady=10)
        self.drop_label.bind("<Button-1>", self.select_file)

        # Tombol pilih file (karena tkinter tidak support drag-drop asli di Windows)
        Button(root, text="📁 Pilih Gambar", command=self.select_file, width=20).pack(pady=5)

        # Hasil prediksi
        self.result_label = Label(root, text="", font=("Arial", 14), fg="green")
        self.result_label.pack(pady=10)

        # Preview gambar
        self.image_label = Label(root)
        self.image_label.pack(pady=10)

    def select_file(self, event=None):
        file_path = filedialog.askopenfilename(
            title="Pilih Gambar Mobil",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png")]
        )
        if file_path:
            self.process_image(file_path)

    def process_image(self, file_path):
        try:
            # Prediksi
            predicted_class, confidence = predict_image(file_path)

            # Tampilkan hasil
            result_text = f"🔍 Prediksi: {predicted_class}\n✅ Kepercayaan: {confidence:.2f}%"
            self.result_label.config(text=result_text)

            # Tampilkan preview gambar kecil
            img = Image.open(file_path)
            img.thumbnail((200, 200))
            img_tk = ImageTk.PhotoImage(img)
            self.image_label.config(image=img_tk)
            self.image_label.image = img_tk  # Simpan referensi

            # Simpan ke file
            save_result(file_path, predicted_class, confidence)
            print(f"✅ Hasil disimpan ke {RESULT_FILE}")

        except Exception as e:
            messagebox.showerror("Error", f"Gagal memproses gambar:\n{str(e)}")

# === Jalankan Aplikasi ===
if __name__ == "__main__":
    root = tk.Tk()
    app = CarPredictorApp(root)
    root.mainloop()