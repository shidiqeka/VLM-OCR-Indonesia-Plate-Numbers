# 🚗 Indonesian License Plate Recognition OCR using VLM (LM Studio)

Proyek ini adalah implementasi program Python untuk melakukan **Optical Character Recognition (OCR)** pada plat nomor kendaraan Indonesia dari dataset menggunakan **Visual Language Model (VLM)** yang dijalankan secara lokal/remote via **LM Studio**.

Program ini mengintegrasikan VLM dengan Python via OpenAI API standard, mengevaluasi akurasi menggunakan metrik **Character Error Rate (CER)**, serta menghasilkan file laporan CSV yang berisi perbandingan antara *ground truth* (yang diekstrak secara otomatis dari label koordinat YOLO) dan hasil *prediction* model.

---

## 📂 Struktur Repository

```text
VLM-OCR-Indonesia-Plate-Numbers/
├── ocr_plat.py              # Script utama VLM OCR & Evaluasi CER
├── classes.names            # Pemetaan indeks kelas YOLO ke karakter (0-9, A-Z)
├── requirements.txt         # Pustaka/dependensi Python
├── hasil_prediksi_plat.csv  # Laporan hasil output evaluasi (CSV)
└── README.md                # Dokumentasi & petunjuk penggunaan
```

---

## 📋 Prasyarat & Instalasi

### 1. Clone Repository & Install Dependensi
Buka terminal pada perangkat Anda dan jalankan:

```bash
# Clone repository
git clone https://github.com/shidiqeka/VLM-OCR-Indonesia-Plate-Numbers.git
cd VLM-OCR-Indonesia-Plate-Numbers

# Install dependensi yang dibutuhkan
pip install -r requirements.txt
```

*(Dependensi utama: `openai`, `jiwer`, `opencv-python`)*

---

## 🛠️ Konfigurasi LM Studio

### Opsi A: Menjalankan LM Studio di Device yang Sama (Localhost)
1. Unduh dan buka **LM Studio**.
2. Cari dan muat model multimodal/VLM (contoh: `qwen2-vl`, `llava`, atau model VLM lainnya).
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

Jalankan script `ocr_plat.py` sesuai mode yang Anda butuhkan:

### 1. Mode Localhost (LM Studio pada Device yang Sama)
```bash
python3 ocr_plat.py
```

### 2. Mode Remote (LM Studio pada Device Lain)
```bash
python3 ocr_plat.py --host 192.168.1.100 --port 1234
```
*(Ganti `192.168.1.100` dan `1234` sesuai IP dan Port device remote Anda).*

### 3. Mode Mock / Simulasi (Tanpa Server LM Studio)
Gunakan mode ini untuk menguji logika program dan evaluasi CER secara cepat tanpa memerlukan GPU / server LM Studio yang aktif:
```bash
# Pengujian simulasi untuk 10 gambar pertama
python3 ocr_plat.py --mock --limit 10

# Pengujian simulasi untuk seluruh gambar dataset
python3 ocr_plat.py --mock
```

---

## ⚙️ Opsi & Parameter Command Line (CLI)

| Argumen | Default | Deskripsi |
| :--- | :--- | :--- |
| `--host` | `localhost` | IP address atau hostname server LM Studio |
| `--port` | `1234` | Port API LM Studio |
| `--model` | `local-model` | Nama model yang di-load di LM Studio |
| `--dataset_dir` | Otomatis | Folder gambar dataset (mengandung file `.jpg` / `.png`) |
| `--labels_dir` | Otomatis | Folder label YOLO (mengandung file `.txt`) |
| `--classes_file` | `classes.names` | Path ke file pemetaan karakter YOLO |
| `--output` | `hasil_prediksi_plat.csv` | File output CSV laporan evaluasi |
| `--limit` | `None` | Membatasi jumlah gambar yang diproses |
| `--mock` | `False` | Mengaktifkan mode simulasi VLM tanpa server LM Studio |

*Contoh penggunaan kustom folder dataset:*
```bash
python3 ocr_plat.py --dataset_dir /path/to/images --labels_dir /path/to/labels --mock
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
