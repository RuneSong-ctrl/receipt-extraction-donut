# Ekstraksi Informasi Nota Belanja dengan DONUT Empat Label

Repositori ini berisi kode Tugas 2 Deep Learning kelompok kami. Kami melatih ulang DONUT, model pembaca dokumen tanpa OCR (encoder Swin dan decoder BART), agar hanya mengeluarkan empat informasi dari foto nota belanja, yaitu nama item, jumlah, harga, dan total. Model terbaik kemudian dipasang di API FastAPI.

Anggota kelompok

| Nama | NIM |
|---|---|
| Putu Rama Devantara | 2405551067 |
| I Putu Gunamanta Yuana | 2405551100 |
| M. Rizki Ibnu Effendi | 2405551032 |

## Latar belakang

Bendahara kegiatan organisasi biasanya mengetik ulang isi nota ke lembar pembukuan. Untuk pembukuan, yang dibutuhkan hanya nama item, jumlah, harga, dan total. Model DONUT yang dilatih dengan skema CORD lengkap menghasilkan jauh lebih banyak field, misalnya pajak, kembalian, dan harga satuan. Kami ingin tahu apakah memangkas target latih menjadi empat label membuat keluaran lebih pendek dan inferensi lebih cepat tanpa menurunkan akurasi secara berarti.

Memfilter keluaran model lengkap setelah inferensi tidak mengurangi waktu decoding, karena decoder tetap membangkitkan semua token. Karena itu model empat label dilatih ulang dari awal.

## Model yang dibandingkan

| Kode | Model | Keterangan |
|---|---|---|
| M | donut-cord-4label | Fine-tune donut-base dengan CORD v2 dan 155 nota lokal, target empat label |
| B | donut-cord-full | Fine-tune dengan data dan pengaturan yang sama, target semua field |
| A | donut-base-finetuned-cord-v2 | Model resmi Naver tanpa pelatihan tambahan |
| F | donut-base | Model dasar tanpa fine-tune |

Model A memakai processor bawaannya sendiri dengan resolusi 1280 x 960, jadi perbandingannya dengan M dan B bersifat eksternal. Pembanding yang terkontrol adalah B.

Alur penelitian dari pengumpulan data sampai API.

![Alur penelitian](assets/alur_penelitian.png)

## Struktur folder

```
.
├── api/
│   └── main.py               API FastAPI, endpoint /health dan /extract
├── assets/                   gambar untuk README
├── examples/                 contoh foto nota dari CORD test untuk mencoba API
├── notebooks/
│   ├── 01_data_prep.ipynb    memuat data, cek anotasi, statistik panjang token
│   ├── 02_train.ipynb        fine-tune model M atau B
│   └── 03_eval.ipynb         evaluasi M, B, A, F di dua set uji
├── data/
│   └── split.csv             pembagian nota lokal ke train dan test
├── results/
│   ├── metrics.csv           metrik per model dari 03_eval
│   ├── metrics_sebelum.csv   metrik sebelum nota lokal ditambahkan ke data latih
│   ├── model_legend.csv      keterangan kode model
│   ├── train_log_4label.csv  log loss pelatihan M
│   ├── train_log_full.csv    log loss pelatihan B
│   └── report/               tabel yang dipakai di laporan
├── receipt_utils.py          fungsi bersama untuk data, metrik, dan inferensi
├── test_receipt_utils.py     unit test untuk receipt_utils
└── requirements.txt
```

Bobot model tidak disimpan di repositori karena ukurannya sekitar 800 MB per model. Unduh dari tautan di bagian bobot model.

## Dataset

Data latih dan uji berasal dari dua sumber.

1. [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2) dari Hugging Face, berisi 1.000 nota restoran dari Indonesia. Kami memakai pembagian resminya, yaitu 800 train, 100 validasi, dan 100 test. CORD v0, v1, dan versi Roboflow berisi gambar yang sama, jadi hanya v2 yang dipakai.
2. Nota lokal yang kami kumpulkan dari tiga kegiatan organisasi, yaitu Baksos Build, Pilmapres, dan PKMTI. Jumlahnya 223 nota yang dianotasi manual dengan format CORD. Sebanyak 155 nota masuk data latih dan 68 nota menjadi set uji Nota Lokal. Pembagiannya tercatat di `data/split.csv`.

| Split | Isi | Jumlah |
|---|---|---|
| Train | 800 CORD dan 155 nota lokal | 955 |
| Validasi | CORD | 100 |
| Test CORD | CORD | 100 |
| Test Nota Lokal | Baksos Build, Pilmapres, PKMTI | 68 |

Anotasi lokal memakai field `nm`, `cnt`, `price`, `unitprice`, dan `discountprice` untuk item, `subtotal_price`, `discount_price`, `service_price`, dan `tax_price` untuk subtotal, serta `total_price`, `cashprice`, dan `changeprice` untuk total. Fungsi `to_4label` di `receipt_utils.py` menyaring anotasi itu menjadi empat label. Beberapa nota memang tidak mencetak total, jadi anotasinya juga tidak punya `total_price`.

Sebelum dibandingkan, nilai dinormalisasi. Harga hanya disisakan angkanya, jumlah diambil bilangan bulat pertamanya, dan nama item diubah ke huruf kecil dengan spasi dirapikan.

## Bobot model

| Model | Tautan |
|---|---|
| M, donut-cord-4label (dipakai API) | [Google Drive](https://drive.google.com/drive/folders/1LlNfk-HSOA5sWJljEJcf6YqofM5fwI94) |
| B, donut-cord-full | [Google Drive](https://drive.google.com/drive/folders/1g7eSTdoq27Q55P_ALwI5QIanQOn0dE5t) |

Setiap folder berisi `config.json`, `generation_config.json`, `model.safetensors`, `processor_config.json`, `tokenizer.json`, dan `tokenizer_config.json`. Simpan isinya ke `models/donut-cord-4label` dan `models/donut-cord-full`.

Folder bisa diunduh lewat browser, atau dengan gdown seperti di bawah. Perintah ini membuat folder baru bernama sama dengan folder Drive di dalam `models`.

```powershell
.venv\Scripts\python.exe -m pip install gdown
.venv\Scripts\python.exe -m gdown --folder https://drive.google.com/drive/folders/1LlNfk-HSOA5sWJljEJcf6YqofM5fwI94 -O models
```

## Menjalankan notebook di Google Colab

Notebook ditulis untuk Colab dan membaca semua data dari Google Drive.

1. Salin isi repositori ke `MyDrive/Colab Notebooks/deep_learning`. Kalau memakai folder lain, ubah `PROJECT_DIR` di sel pertama setiap notebook.
2. Unduh file parquet CORD v2 dari Hugging Face ke `datasets/cord-v2/data`.
3. Letakkan nota latih lokal (gambar dan JSON `real_*.json`) di `data/personal/train`, lalu nota uji di `datasets/dataset_baksos_build/val`, `datasets/dataset_pilmapres/val`, dan `datasets/dataset_PKMTI/val`. Setiap folder `val` berisi gambar beserta `metadata_4label.jsonl` dan `metadata_full.jsonl`.
4. Jalankan `01_data_prep.ipynb`. Notebook ini memeriksa anotasi lokal dan menghitung panjang maksimum target, yaitu persentil ke-99 yang dibulatkan ke kelipatan 64.
5. Jalankan `02_train.ipynb` dua kali. Pertama dengan `LABEL_MODE = "4label"` untuk model M, lalu dengan `LABEL_MODE = "full"` untuk model B. Setel `SMOKE = True` kalau hanya ingin mencoba pipeline selama dua langkah. Hasil akhir tersimpan di `models/donut-cord-4label` dan `models/donut-cord-full`.
6. Jalankan `03_eval.ipynb` untuk mengevaluasi keempat model. Metrik tersimpan di `results/metrics.csv` dan prediksi per nota di `results/preds_*.jsonl`.

Output yang tersimpan di `02_train.ipynb` berasal dari run B. Log run M ada di `results/train_log_4label.csv`.

Pengaturan pelatihan M dan B sama, yaitu resolusi input 960 x 720, 15 epoch, learning rate 3e-5, batch efektif 8, fp16, dan seed 42. Checkpoint terbaik dipilih berdasarkan loss validasi, sehingga M diambil dari epoch 5 dan B dari epoch 12. Pelatihan berjalan di GPU NVIDIA L4 selama sekitar 90 menit untuk M dan 50 menit untuk B. Evaluasi dan pengukuran latensi dilakukan di Tesla T4 dengan batch 1 dan lima kali pemanasan.

Grafik loss M dan B. Tanda bintang menunjukkan checkpoint yang dipakai.

![Grafik loss pelatihan M dan B](assets/loss.png)

## Menjalankan API

API membaca model M dari folder `models/donut-cord-4label`. Jalankan perintah berikut dari folder utama repositori.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m uvicorn api.main:app --port 8000
```

Folder model bisa diganti lewat variabel lingkungan `MODEL_ID` sebelum menjalankan uvicorn.

```powershell
$env:MODEL_ID = "models/donut-cord-full"
```

API bisa berjalan di CPU, tetapi inferensi jauh lebih lambat dibanding GPU. Dokumentasi interaktif tersedia di `http://localhost:8000/docs`.

| Endpoint | Metode | Fungsi |
|---|---|---|
| `/health` | GET | Mengecek status API, model yang dimuat, dan perangkat |
| `/extract` | POST | Menerima foto nota dan mengembalikan hasil ekstraksi |

Folder `examples` berisi dua foto nota dari CORD test yang bisa langsung dipakai untuk mencoba API. Contoh permintaan dengan curl.

```powershell
curl.exe -X POST http://localhost:8000/extract -F "file=@examples/cord_test_000.jpg"
```

Di Postman, pilih metode POST, isi Body dengan tipe form-data, beri key `file` bertipe File, lalu pilih foto nota.

Respons `/extract` berbentuk JSON dengan field berikut.

| Field | Isi |
|---|---|
| `items` | Daftar item, masing-masing berisi `item_name`, `quantity`, dan `price` |
| `total` | Total harga, atau null kalau tidak terbaca |
| `parsed` | true kalau keluaran model berhasil diubah menjadi struktur yang valid |
| `raw_output` | Urutan token mentah dari decoder |
| `latency_ms` | Lama inferensi dalam milidetik |

Berikut respons API untuk `examples/cord_test_000.jpg`.

```json
{
  "items": [
    {"item_name": "- ticket cp", "quantity": "2", "price": "60000"}
  ],
  "total": "60000",
  "parsed": true,
  "raw_output": "<s_menu><s_nm> - TICKET CP</s_nm><s_cnt> 2</s_cnt><s_price> 60.000</s_price></s_menu><s_total><s_total_price> 60.000</s_total_price></s_total>",
  "latency_ms": 2248
}
```

Tampilan pengujian yang sama lewat halaman `/docs`.

![Pengujian endpoint extract di Swagger UI](assets/api_swagger.png)

API menolak file di atas 10 MB dan gambar di atas 40 megapiksel dengan kode 413, serta file yang bukan gambar dengan kode 400.

## Unit test

```powershell
python test_receipt_utils.py
```

Test ini memeriksa konversi ke empat label, normalisasi nilai, konversi JSON ke token, perhitungan F1 per field, akurasi TED, confusion matrix, pengecekan penjumlahan, dan pembacaan folder uji lokal.

## Hasil

Metrik utama adalah macro F1 dari empat label. Kami juga melaporkan akurasi TED (tree edit distance), exact match per nota, parse rate, rata-rata token keluaran, dan latensi. Hasil di bawah diambil dari `results/report/metrics_main.csv`.

| Model | Set uji | Macro F1 | TED acc | Exact match | Parse rate | Token | Latensi (ms) |
|---|---|---|---|---|---|---|---|
| M | CORD Test | 0,820 | 0,791 | 0,41 | 1,00 | 54,5 | 375 |
| B | CORD Test | 0,837 | 0,843 | 0,44 | 0,99 | 73,9 | 487 |
| A | CORD Test | 0,909 | 0,892 | 0,60 | 1,00 | 73,7 | 548 |
| F | CORD Test | 0,000 | 0,000 | 0,00 | 0,00 | 6,1 | 119 |
| M | Nota Lokal | 0,606 | 0,692 | 0,09 | 1,00 | 48,6 | 345 |
| B | Nota Lokal | 0,657 | 0,768 | 0,10 | 1,00 | 43,1 | 314 |
| A | Nota Lokal | 0,347 | 0,232 | 0,00 | 0,82 | 150,9 | 972 |
| F | Nota Lokal | 0,000 | 0,000 | 0,00 | 0,00 | 34,8 | 278 |

Selisih M terhadap B diuji dengan bootstrap berpasangan (CI 95%, `results/report/bootstrap_ci.csv`). Di CORD Test, selisih macro F1 sebesar -0,016 dengan CI [-0,047, 0,014] memuat nol, jadi tidak signifikan. Token keluaran M turun 26,3% dan latensinya turun 23,0%, dan CI keduanya tidak memuat nol. Di Nota Lokal penghematan itu tidak terlihat. Selisih macro F1 -0,051 dengan CI [-0,108, 0,008], sedangkan token dan latensi M justru sedikit lebih tinggi dan tidak signifikan. Anotasi nota lokal memang sudah pendek, rata-rata hanya 43 token pada model B, sehingga hampir tidak ada yang bisa dipangkas.

Confusion matrix model M di kedua set uji. Baris none berarti model mengeluarkan field yang tidak ada di ground truth, sedangkan kolom none berarti field di ground truth tidak terbaca.

![Confusion matrix model M](assets/confusion_matrix_M.png)

Model F tidak menghasilkan satu pun keluaran valid. Token skema baru belum pernah dilatih, jadi fine-tune tetap diperlukan.

Tabel pendukung lain di `results/report` mencakup hasil per kegiatan, perbandingan sebelum dan sesudah nota lokal ditambahkan ke data latih (`exp1_lokal68.csv`), serta kategori kesalahan pada nota yang gagal. Tabel ini dibuat dengan skrip analisis terpisah dari prediksi `03_eval.ipynb`.

## Keterbatasan

Perbandingan M dan B memakai satu seed, checkpoint dengan umur latih berbeda (epoch 5 dan 12), dan batas decoding berbeda (256 dan 384 token). CI bootstrap hanya menggambarkan variasi sampel uji, belum variasi pelatihan. Set uji Nota Lokal juga kecil, hanya 68 nota.
