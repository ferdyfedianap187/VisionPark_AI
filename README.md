# VisionPark AI

**Sistem Deteksi dan Monitoring Ketersediaan Parkir Menggunakan Computer Vision Secara Real-Time pada Video**

Aplikasi lokal Streamlit untuk prediksi YOLO dari video MP4. Menggunakan checkpoint pengguna, tanpa training ulang, webcam, CCTV, RTSP atau pengunduhan model alternatif. CPU-only. Kecepatan visualisasi mengikuti kapasitas pemrosesan laptop, bukan jaminan FPS asli.

## 1. Instalasi di Windows (Python 3.11)

1. Ekstrak ZIP hingga terlihat folder `VisionPark_AI` yang berisi `run.py`. Jangan menjalankan aplikasi langsung dari dalam ZIP.
2. Instal Python 3.11 64-bit jika belum tersedia. Buka folder proyek di VS Code lalu buka terminal PowerShell.
3. Jalankan perintah berikut (dari folder yang memuat `run.py`):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python run.py
```

Jika PowerShell memblokir aktivasi, tidak perlu mengubah kebijakan keamanan sistem. Gunakan langsung interpreter virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py
```

Alternatif Command Prompt: `.venv\Scripts\activate.bat`. Di Linux/macOS, buat venv dengan `python3.11 -m venv .venv` lalu `source .venv/bin/activate`.

Buka alamat yang dicetak terminal, biasanya `http://localhost:8501`. Server dibatasi ke 127.0.0.1. Untuk menutup server, tekan Ctrl+C di terminal. Instalasi dependensi memerlukan internet; tidak ada model baru yang diunduh oleh kode aplikasi. Jika instalasi gagal, periksa versi Python, jaringan, serta ketersediaan versi paket. Jangan mengganti checkpoint dengan model umum. Gunakan checkpoint `.pt` hanya dari sumber yang dipercaya karena format checkpoint PyTorch dapat mengeksekusi kode saat dimuat.

## 2. Berkas yang disertakan

| Berkas | Status |
|---|---|
| `models/best.pt` | Checkpoint asli dari ZIP pengguna, disalin tanpa perubahan. Metadata serialisasi menyatakan versi Ultralytics 8.4.234. |
| `assets/videos/parking_1920_1080_loop.mp4` | Video asli, 1920×1080, sekitar 29,98 FPS, 15.282 frame, durasi sekitar 8 menit 30 detik. Ini video demo/uji, bukan dataset training. |
| `assets/images/results.png` | Gambar hasil training asli. |
| `assets/images/confusion_matrix.png` | Tidak ditemukan dalam ZIP sumber. Tambahkan berkas asli secara manual jika tersedia. Halaman evaluasi menampilkan peringatan, tidak membuat pengganti palsu. |
| `assets/images/logo.png` | Logo antarmuka baru. |
| `legacy/` | Kedua skrip lama disimpan sebagai referensi; tidak dipakai pada aplikasi baru. |

Virtual environment lama tidak dimasukkan ke ZIP karena tidak portabel. Instal ulang dependensi dari requirements. Metadata checkpoint diperiksa secara statis dan menunjukkan `0: empty, 1: moving_car, 2: occupied`. Saat aplikasi berjalan, `Detector` memeriksa lagi `YOLO(...).names` langsung melalui Ultralytics. Ketidaksesuaian akan menghentikan sesi dengan informasi pemetaan yang ditemukan, bukan mengubahnya secara otomatis.

## 3. Penggunaan

- **Dashboard:** sebelum ada prediksi, kartu menampilkan tanda — dan grafik kosong. Setelah memulai sesi, halaman memperlihatkan hasil frame terbaru, okupansi, dan grafik aktual.
- **Deteksi Video:** pilih video bawaan atau upload MP4 (maksimal 250 MB). Aplikasi membaca metadata dan frame pertama. Atur confidence, ukuran inferensi, interval frame dan smoothing pada sidebar. Klik Start Detection. Frame beranotasi dan progres akan muncul selama pemrosesan.
- **Stop Detection:** meminta worker berhenti; inferensi native yang sudah berjalan tidak dapat dipotong di tengah dan akan selesai terlebih dahulu. Tidak ada sesi baru pada riwayat jika dihentikan sebelum selesai.
- **Reset:** menghentikan sesi aktif lalu mengosongkan tampilan dan statistik. Tidak menghapus riwayat yang sudah disimpan.
- **Replay Video:** memulai sesi baru dari frame pertama dengan sumber serta pengaturan sesi terakhir, jika sumber yang sama masih dipilih (termasuk setelah Reset). Start Detection juga dapat mengulang video dari awal menggunakan pengaturan terbaru. Mengganti sumber membutuhkan Start Detection.
- **Riwayat Monitoring:** filter tanggal, cari nama video, buka detail, ekspor CSV sesuai filter, dan hapus sesi pilihan dengan konfirmasi. Riwayat disimpan otomatis satu baris per sesi yang selesai, bukan setiap frame.
- **Evaluasi Model:** verifikasi metadata langsung dari YOLO, lihat gambar training asli dan penjelasan metrik. Jika confusion matrix tersedia, tempatkan pada `assets/images/confusion_matrix.png`.
- **Tentang Aplikasi:** tujuan, teknologi, alur kerja dan batasan sistem.

Sesi tetap berjalan saat berpindah menu, dan ada kontrol Stop pada halaman lain kecuali Dashboard (gunakan menu Deteksi Video). Jika sesi browser tidak memberi heartbeat selama lebih dari 120 detik, worker meminta penghentian pada kesempatan berikutnya. Untuk menjamin pembersihan upload, hentikan proses sebelum menutup paksa server. Pemutusan paksa proses OS dapat meninggalkan file sementara `visionpark_*.mp4` di folder TEMP sistem; hapus hanya file sementara proyek yang tidak sedang digunakan.

## 4. Statistik dan performa

- Total slot = empty + occupied. Moving car tidak termasuk total slot.
- Occupancy = occupied / total × 100%; Availability = empty / total × 100%. Keduanya 0% jika total nol.
- Status: ≤30% lengang, >30% sampai 70% mulai ramai, >70% hampir penuh. Jika tidak ada slot terdeteksi, status tidak diketahui (bukan bukti area kosong).
- Angka kartu dan bounding box berasal dari frame terakhir yang **diprediksi**. Bukan jumlah slot atau kendaraan unik, dan belum menggunakan tracking atau ROI. Rata-rata sesi dihitung dari seluruh frame yang diprediksi, bukan penjumlahan deteksi sebagai kendaraan unik. Rata-rata okupansi merupakan mean persentase per frame, bukan rasio dari dua mean slot.
- Default interval 3 berarti prediksi frame 1, 4, 7, dst. Pilih 1 untuk memprediksi setiap frame. Progres mencatat frame sumber yang dibaca/dilewati, sementara FPS pemrosesan menghitung jumlah prediksi dibagi waktu proses (termasuk pemuatan model). Pengaturan baru berlaku pada Start Detection berikutnya.
- Smoothing hanya mengubah kurva rata-rata bergerak, bukan hitungan aktual atau CSV. Grafik memuat maksimal 600 titik terakhir untuk membatasi RAM. Riwayat tetap menggunakan seluruh prediksi.
- Untuk CPU lambat, coba ukuran 416/512 dan interval 5/10. Ukuran lebih kecil dapat menurunkan akurasi. Video dibaca bertahap, hanya JPEG terakhir dan data statistik terbatas yang disimpan di RAM. Upload Streamlit sendiri tetap memakai buffer memori hingga batas upload.
- Worker terpisah dari UI, sinkronisasi status menggunakan lock, resource model di-cache dan dipakai bergantian antar sesi. `VideoCapture` dilepas pada penyelesaian, Stop, atau exception. Temp upload dibersihkan saat probe dan finalisasi worker. CSV ditulis atomik dalam proses server lokal tunggal. Aplikasi tidak menyimpan video hasil anotasi sebagai MP4.

## 5. Struktur proyek

```
VisionPark_AI/
├── app/
│   ├── app.py
│   └── components/
│       ├── dashboard.py       # Dashboard dan pembaruan fragment
│       ├── video_player.py    # Input video, kontrol, progres dan preview
│       ├── sidebar.py         # Navigasi dan parameter
│       ├── metrics.py         # Kartu statistik
│       ├── charts.py          # Grafik Plotly
│       ├── history_page.py    # Filter, detail, ekspor, hapus
│       └── info_pages.py      # Evaluasi dan Tentang
├── src/
│   ├── detector.py            # YOLO dan anotasi
│   ├── video_processor.py     # Metadata dan worker yang dapat dihentikan
│   ├── parking_counter.py     # Validasi kelas, rumus dan smoothing
│   ├── statistics.py         # Rata-rata sesi dan seri waktu
│   ├── history_manager.py    # CSV persisten
│   └── utils.py              # Path, temp file dan format durasi
├── models/best.pt
├── assets/{videos,images,styles}/
├── data/history/detection_history.csv
├── tests/
├── legacy/
├── .streamlit/config.toml
├── requirements.txt
├── pytest.ini
├── .gitignore
├── run.py
└── README.md
```

## 6. Testing

```powershell
python -m pytest -v
```

Tes mencakup validasi model hilang, mapping kelas, hitung slot/okupansi, pembacaan video asli, video rusak/kosong, interval, pemrosesan ulang, Stop, error, pembersihan upload, riwayat dan statistik. Tes worker menggunakan detektor tiruan **khusus untuk pengujian**, bukan pada aplikasi. Dua tes integrasi menggunakan model asli (load dan prediksi frame asli). Jika Ultralytics belum terpasang, dua tes tersebut dilewati; setelah requirements terinstal seharusnya dijalankan tanpa skip.

Hasil pemeriksaan di lingkungan pembuat ZIP: compile Python berhasil, 10 tes lulus dan 2 tes integrasi dilewati karena paket Ultralytics tidak tersedia dan jaringan instalasi tidak dapat diakses. Streamlit juga tidak tersedia sehingga UI belum dapat diuji langsung. Lingkungan pemeriksaan memakai Python 3.13, bukan Windows/Python 3.11. Uji akhir pada laptop target diperlukan, termasuk melihat bounding box asli, tombol Stop/Reset/Replay, kelima menu, file upload dan satu sesi lengkap (atau video pendek untuk uji cepat). Tidak ada klaim bahwa inferensi asli atau tampilan browser telah diverifikasi di lingkungan pembuat ZIP.

## 7. Troubleshooting

- **Model tidak ditemukan/gagal dimuat:** cek `models/best.pt`, versi Ultralytics/PyTorch, dan gunakan Python 3.11 64-bit. Jika nama kelas berbeda, baca pesan metadata dan pastikan checkpoint yang benar.
- **Video gagal:** pilih MP4 yang dapat didekode OpenCV (mis. H.264 atau MPEG-4). Ekstensi MP4 saja tidak menjamin codec valid.
- **Tidak ada deteksi:** periksa kualitas video, objek yang terlihat, dan threshold; tidak ada statistik palsu yang dibuat.
- **Riwayat gagal disimpan:** pastikan folder `data/history` dapat ditulis dan CSV tidak dikunci aplikasi lain seperti Excel.
- **UI lambat:** naikkan interval dan turunkan ukuran inferensi. Stop selesai setelah inferensi aktif kembali; jangan menekan berkali-kali.
- **Port sibuk:** `python -m streamlit run app/app.py --server.port 8502` dari root proyek.
