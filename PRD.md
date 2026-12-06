# Project: FaceTime-Style Gesture Reactions (Real-Time Computer Vision)

## 1. Tujuan Proyek
Membangun aplikasi desktop Python real-time yang membaca feed webcam, mendeteksi gerakan tangan (hand gestures) menggunakan MediaPipe, dan merender efek visual dinamis di lapisan latar belakang (di belakang siluet tubuh pengguna) menggunakan OpenCV.

## 2. Tech Stack & Environment
- **Language:** Python 3.12.10 (sudah aktif di `.venv`)
- **Core Libraries:**
  - `opencv-python` (Video capture, rendering efek visual, compositing layer)
  - `mediapipe` (Hands detection 21 landmarks & Selfie Segmentation)
  - `numpy` (Kalkulasi vektor/sudut jari & manipulasi matriks frame)
- **Target Hardware:** Laptop CPU (AMD Ryzen 5 5600H, 8GB RAM) — wajib berjalan ringan dan stabil pada 25–30 FPS tanpa GPU diskrit.

## 3. Arsitektur Folder Modular
Buat struktur direktori berikut langsung di dalam root workspace (`D:\LOCAL DISK D\Python\Proyek`):
```text
Proyek/
├── main.py                  # Entry point: loop webcam, orchestrator pipeline, FPS counter
├── requirements.txt         # Daftar dependensi (opencv-python, mediapipe, numpy)
├── core/
│   ├── detector.py          # Wrapper MediaPipe Hands & Selfie Segmentation
│   └── gesture_classifier.py# Logika matematika pengenalan 4 pose tangan
├── effects/
│   ├── base_effect.py       # Kelas dasar / interface untuk manajemen partikel & durasi
│   ├── rain.py              # Efek rintik hujan + tint suasana mendung
│   ├── hearts.py            # Efek gelembung hati melayang + tint kemerahan
│   ├── fireworks.py         # Efek partikel ledakan kembang api
│   └── lasers.py            # Efek sorotan sinar laser warna-warni dari sudut layar
└── utils/
    └── compositor.py        # Penggabungan layer: Background + Efek + Siluet Orang (Masking)
```

## 4. Alur Kerja Pipeline (Per Frame)
1. **Capture & Flip:** Baca frame dari webcam (`cv2.VideoCapture(0)`), lakukan horizontal flip (`cv2.flip(frame, 1)`) agar seperti cermin.
2. **Segmentation Mask:** Ekstrak mask siluet tubuh menggunakan `mp.solutions.selfie_segmentation` (threshold > 0.5) untuk memisahkan objek manusia (foreground) dan latar belakang (background).
3. **Hand Landmark Extraction:** Deteksi hingga 2 tangan menggunakan `mp.solutions.hands` (`max_num_hands=2`, `min_detection_confidence=0.7`).
4. **Gesture Classification:** Klasifikasikan koordinat 21 titik sendi menjadi salah satu dari 4 pemicu (dengan mekanisme *cooldown/debounce* ~0.5 detik agar efek tidak berkedip liar):
   - **`RAIN` (Hujan):** Kedua tangan terangkat di area atas/samping kepala dengan kelima jari terbuka (*open palms*).
   - **`HEARTS` (Hati/Love):** Kedua tangan berdekatan di depan dada/wajah membentuk simbol hati (ujung telunjuk saling bertemu di atas, ujung ibu jari saling bertemu di bawah).
   - **`FIREWORKS` (Kembang Api):** Satu atau dua tangan dalam pose *Thumbs Up* (ibu jari mengarah ke atas, 4 jari lainnya menekuk ke telapak).
   - **`LASERS` (Lampu Laser):** Satu atau dua tangan dalam pose *Rock / Horns* (jari telunjuk dan kelingking tegak ke atas; jari tengah, manis, dan ibu jari menekuk).
5. **Layer Compositing (Urutan Render):**
   - **Layer 1 (Bawah):** Frame webcam asli + color grading atmosfer (misal: agak gelap/biru untuk hujan, kemerahan untuk hati).
   - **Layer 2 (Tengah):** Render partikel efek aktif (`rain`, `hearts`, `fireworks`, atau `lasers`).
   - **Layer 3 (Atas):** Tempelkan kembali piksel subjek manusia asli menggunakan *Selfie Segmentation mask* sehingga efek berada **di belakang** tubuh pengguna.
   - **Layer 4 (Opsional Debug):** Toggle tombol `D` pada keyboard untuk menampilkan/menyembunyikan kerangka hijau *hand landmarks* dan kotak pratinjau *segmentation mask* di pojok kanan bawah.

## 5. Instruksi Pengerjaan untuk Agent
1. Buat struktur folder (`core/`, `effects/`, `utils/` beserta file `__init__.py` di tiap folder) dan `requirements.txt` langsung di root proyek (jangan membuat sub-folder `gesture-reactions/` lagi di dalam `Proyek/`).
2. Implementasikan modul secara bertahap: mulai dari `core/detector.py` dan `utils/compositor.py`, lalu `core/gesture_classifier.py`, dilanjutkan dengan masing-masing modul di folder `effects/`, dan terakhir satukan di `main.py`.
3. Pastikan setiap efek dibuat secara prosedural menggunakan fungsi gambar OpenCV (`cv2.line`, `cv2.circle`, `cv2.ellipse`, `cv2.addWeighted`) tanpa bergantung pada file gambar eksternal agar langsung siap dijalankan.
4. Sediakan tombol `Q` atau `ESC` untuk keluar dengan aman dan tombol `D` untuk mode debug.