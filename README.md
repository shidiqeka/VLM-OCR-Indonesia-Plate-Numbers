# 🚗 Indonesian License Plate Recognition OCR using VLM (LM Studio)

Proyek ini adalah implementasi program Python untuk melakukan **Optical Character Recognition (OCR)** pada plat nomor kendaraan Indonesia dari dataset menggunakan **Visual Language Model (VLM)** yang dijalankan secara lokal/remote via **LM Studio**.

Program ini mengintegrasikan VLM dengan Python via OpenAI API standard, mengevaluasi akurasi menggunakan metrik **Character Error Rate (CER)**, serta menghasilkan file laporan CSV yang berisi perbandingan antara *ground truth* (yang diekstrak secara otomatis dari label koordinat YOLO) dan hasil *prediction* model.

---

## 📂 Struktur Repository

Repository ini sudah dilengkapi dengan dataset `test` dan label *ground truth*, sehingga pengguna lain dapat langsung menguji program setelah mengkloning repository:

```text
VLM-OCR-Indonesia-Plate-Numbers/
├── ocr_plat.py              # Script utama VLM OCR & Evaluasi CER
├── test/                    # Folder dataset test (197 gambar plat nomor .jpg)
├── labels/
│   └── test/                # Folder label YOLO ground truth (197 file .txt)
├── classes.names            # Pemetaan indeks kelas YOLO ke karakter (0-9, A-Z)
├── requirements.txt         # Pustaka/dependensi Python
├── hasil_prediksi_plat.csv  # Laporan hasil output evaluasi (CSV)
└── README.md                # Dokumentasi & petunjuk penggunaan
```

---

## 📋 Prasyarat & Instalasi

### 1. Clone Repository & Install Dependensi
Buka terminal pada perangkat Anda dan jalankan perintah berikut:

```bash
# Clone repository
git clone https://github.com/shidiqeka/VLM-OCR-Indonesia-Plate-Numbers.git
cd VLM-OCR-Indonesia-Plate-Numbers

# Install dependensi Python
pip install -r requirements.txt
```

*(Dependensi utama: `openai`, `jiwer`, `opencv-python`)*

---

## 🛠️ Konfigurasi LM Studio

### Opsi A: Menjalankan LM Studio di Device yang Sama (Localhost)
1. Unduh dan buka **LM Studio**.
2. Cari dan muat model multimodal/VLM (contoh: `qwen2-vl`, `llava`, `bakllava`, dsb.).
3. Buka tab **Local Server** (ikon `<->` di sisi kiri).
4. Pastikan port diset ke `1234`.
5. Klik **Start Server**.

### Opsi B: Menjalankan LM Studio di Device Berbeda (Remote Computer / GPU Server)
Jika LM Studio berjalan pada komputer/GPU server lain di jaringan lokal:
1. Buka **LM Studio** pada device remote dan muat model VLM.
2. Pada tab **Local Server**, aktifkan server.
3. Jika server terkunci di localhost (`127.0.0.1`), Anda dapat menggunakan `socat` di Linux remote untuk port-forwarding ke jaringan luar:
   ```bash
   socat TCP-LISTEN:12345,fork,reuseaddr TCP:127.0.0.1:1234
   ```
4. Catat IP Address komputer remote tersebut (contoh: `192.168.1.100` atau `172.20.10.2`).

---

## 🚀 Petunjuk Eksekusi Program

Setelah repository dikloning dan dependensi terinstall, jalankan `ocr_plat.py` sesuai mode berikut:

### 1. Mode Mock / Simulasi (Tanpa Perlunya GPU / Server LM Studio)
Mode ini sangat cocok bagi pengguna lain yang ingin menguji logika evaluasi CER dan alur program secara cepat tanpa harus menyiapkan server LM Studio:

```bash
# Uji coba simulasi cepat untuk 10 gambar pertama
python3 ocr_plat.py --mock --limit 10

# Uji coba simulasi untuk seluruh 197 gambar dataset
python3 ocr_plat.py --mock
```

### 2. Mode Localhost (LM Studio pada Device yang Sama)
```bash
python3 ocr_plat.py
```

### 3. Mode Remote (LM Studio pada Device Lain)
```bash
python3 ocr_plat.py --host 192.168.1.100 --port 1234
```
*(Ganti `192.168.1.100` dan `1234` sesuai IP dan Port server remote Anda).*

---

## ⚙️ Opsi & Parameter Command Line (CLI)

| Argumen | Default | Deskripsi |
| :--- | :--- | :--- |
| `--host` | `localhost` | IP address atau hostname server LM Studio |
| `--port` | `1234` | Port API LM Studio |
| `--model` | `local-model` | Nama model yang di-load di LM Studio |
| `--dataset_dir` | `./test` | Folder gambar dataset (mengandung file `.jpg` / `.png`) |
| `--labels_dir` | `./labels/test` | Folder label YOLO (mengandung file `.txt`) |
| `--classes_file` | `classes.names` | Path ke file pemetaan karakter YOLO |
| `--output` | `hasil_prediksi_plat.csv` | File output CSV laporan evaluasi |
| `--limit` | `None` | Membatasi jumlah gambar yang diproses (contoh: `--limit 5`) |
| `--mock` | `False` | Mengaktifkan mode simulasi VLM tanpa server LM Studio |

*Jika Anda ingin menggunakan folder dataset sendiri di luar repository:*
```bash
python3 ocr_plat.py --dataset_dir /path/to/custom_images --labels_dir /path/to/custom_labels --mock
```

---

## 📊 Output Laporan & Metrik Evaluasi

### 1. File Laporan CSV (`hasil_prediksi_plat.csv`)
File output CSV berisi perbaris detail prediksi:
- `image`: Nama file gambar (contoh: `test001_1.jpg`)
- `ground_truth`: Karakter plat nomor asli yang direkonstruksi otomatis dari label YOLO (contoh: `B 9140 BCD`)
- `prediction`: Hasil OCR VLM setelah proses normalisasi (contoh: `B 9140 BCD`)
- `CER_score`: Nilai Character Error Rate (0.0000 = Akurasi Sempurna)

### 2. Perhitungan Character Error Rate (CER)
Evaluasi dihitung menggunakan metrik CER:

$$\text{CER} = \frac{S + D + I}{N}$$

- **S** (*Substitution*): Karakter yang salah terprediksi.
- **D** (*Deletion*): Karakter yang tidak terbaca / terhapus.
- **I** (*Insertion*): Karakter tambahan yang tersisip.
- **N**: Jumlah total karakter pada *ground truth*.

### 3. Normalisasi Teks Otomatis
Script melakukan normalisasi teks otomatis pada hasil OCR untuk memastikan perbandingan yang adil:
- Menghapus karakter non-alphanumeric.
- Mengubah teks menjadi huruf kapital.
- Memformat spasi standar plat nomor Indonesia (pola `Huruf [Spasi] Angka [Spasi] Huruf`).
