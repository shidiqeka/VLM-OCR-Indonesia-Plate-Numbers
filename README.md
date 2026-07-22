# Indonesian License Plate Recognition OCR using VLM (LM Studio)

Proyek ini adalah implementasi program Python untuk melakukan Optical Character Recognition (OCR) pada plat nomor kendaraan Indonesia dari dataset menggunakan **Visual Language Model (VLM)** yang dijalankan via **LM Studio**.

Program ini mengintegrasikan VLM dengan Python, mengevaluasi akurasi menggunakan metrik **Character Error Rate (CER)**, serta menghasilkan file laporan CSV yang berisi perbandingan antara *ground truth* (yang diekstrak secara otomatis dari label koordinat YOLO) dan hasil *prediction* model.

---

## 📋 Prasyarat Sistem

Sebelum menjalankan program, pastikan Anda telah menginstal pustaka Python yang diperlukan:

```bash
pip install openai jiwer
```

---

## 🛠️ Konfigurasi LM Studio pada Perangkat Berbeda (Remote Device)

Jika Anda menjalankan LM Studio di perangkat berbeda (misalnya komputer/PC lain dengan spesifikasi GPU lebih tinggi) dan ingin menghubungkannya dengan script Python di laptop Anda, ikuti langkah-langkah berikut:

### Langkah 1: Aktifkan Server LM Studio di Device Remote
1. Buka **LM Studio** pada device remote.
2. Unduh dan muat model multimodal (misalnya `llava`, `bakllava`, atau model VLM lainnya).
3. Pindah ke tab **Local Server** (ikon bertanda `<->` di sisi kiri).
4. Di panel pengaturan sebelah kanan, cari bagian **Network Binding** / **Listen Address**.
5. Ubah nilainya dari `127.0.0.1` (localhost) menjadi `0.0.0.0`. Ini sangat penting agar server LM Studio dapat mendengarkan request dari perangkat lain di jaringan lokal yang sama.
6. Klik **Start Server**.

### Langkah 2: Dapatkan IP Address Device Remote
Temukan IP address lokal dari device remote tersebut:
- **Windows**: Buka Command Prompt (`cmd`) dan ketik `ipconfig`. Cari IPv4 Address pada adapter aktif Anda (misalnya `192.168.1.100`).
- **Linux/macOS**: Buka terminal dan ketik `ip a` atau `ifconfig`. Cari IP lokal Anda.

---

## 🚀 Petunjuk Eksekusi Program

Masuk ke folder proyek, lalu jalankan perintah di bawah ini melalui terminal:

### 1. Eksekusi Menggunakan LM Studio pada Device Berbeda (Remote)
Jalankan program dengan menyertakan argumen `--host` yang berisi IP address device remote Anda:

```bash
python3 images/ocr_plat.py --host 192.168.1.100
```
*(Ganti `192.168.1.100` dengan IP address device remote Anda).*

Jika port LM Studio diubah dari port bawaan `1234`, Anda bisa menyertakan argumen `--port`:
```bash
python3 images/ocr_plat.py --host 192.168.1.100 --port 1234
```

### 2. Eksekusi Uji Coba Cepat (Mock/Simulasi Mode)
Jika server LM Studio belum siap atau Anda ingin melakukan pengujian logika program terlebih dahulu tanpa memanggil model VLM asli, gunakan flag `--mock`. Mode ini akan mensimulasikan OCR dan menambahkan sedikit error acak secara realistis untuk menguji fungsi evaluasi CER:

```bash
# Uji coba simulasi untuk seluruh gambar (197 gambar)
python3 images/ocr_plat.py --mock

# Uji coba simulasi dibatasi hanya untuk 10 gambar pertama
python3 images/ocr_plat.py --mock --limit 10
```

### 3. Eksekusi Menggunakan LM Studio pada Device yang Sama (Localhost)
Jika sewaktu-waktu Anda menjalankan LM Studio di device yang sama:
```bash
python3 images/ocr_plat.py
```

---

## 📊 Hasil Output dan Metrik Evaluasi

### 1. File CSV Laporan (`hasil_prediksi_plat.csv`)
Program akan menyimpan hasil prediksi dalam format CSV dengan kolom:
- `image`: Nama file gambar (contoh: `test001_1.jpg`)
- `ground_truth`: Karakter plat nomor asli yang disusun dari label YOLO (contoh: `B 9140 BCD`)
- `prediction`: Hasil OCR VLM yang telah dinormalisasi (contoh: `B 9140 BCD`)
- `CER_score`: Nilai Character Error Rate untuk gambar tersebut

### 2. Perhitungan Character Error Rate (CER)
Evaluasi menggunakan metrik CER berdasarkan rumus:

$$\text{CER} = \frac{S + D + I}{N}$$

Dengan penjelasan:
- **S** (*Substitution*): Jumlah karakter salah substitusi (misal 'E' terbaca 'S').
- **D** (*Deletion*): Jumlah karakter yang terhapus/hilang pada hasil prediksi.
- **I** (*Insertion*): Jumlah karakter tambahan yang tersisipkan pada hasil prediksi.
- **N**: Jumlah total karakter pada *ground truth*.

### 3. Normalisasi Cerdas
Untuk menjaga hasil evaluasi tetap adil, script secara otomatis melakukan normalisasi pada teks hasil deteksi VLM. Prediksi dibersihkan dari simbol non-alphanumeric, diubah ke huruf kapital, dan diformat dengan transisi spasi standar plat nomor Indonesia (Pola: `Huruf [Spasi] Angka [Spasi] Huruf`).
