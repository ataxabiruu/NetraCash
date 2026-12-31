# NetraCash
NetraCash adalah aplikasi berbasis Computer Vision yang membantu penyandang tunanetra mengenali nominal uang kertas Rupiah secara mandiri. Pengguna cukup mengarahkan uang ke kamera, lalu sistem melakukan pra-pemrosesan citra (deteksi kontur, perspective transform, dan normalisasi pencahayaan) dan mengklasifikasikan nominalnya menggunakan model deep learning ringan. Hasilnya diucapkan melalui text-to-speech berbahasa Indonesia. Aplikasi juga memiliki mode hitung total untuk beberapa lembar sekaligus dan panduan suara untuk membantu pengguna mengatur posisi uang serta pencahayaan.

## Fitur
- Deteksi nominal Rp1.000 sampai Rp100.000 dengan YOLO11n
- Hitung total beberapa lembar sekaligus
- Hasil dibacakan dalam bahasa Indonesia (gTTS)
- Normalisasi pencahayaan (CLAHE)
- Deteksi kontur dan perspective transform (cadangan saat terdeteksi paling banyak satu lembar)
- Panduan suara posisi dan cahaya setelah foto yang belum terbaca

## Alur
Foto → normalisasi cahaya → kontur → deteksi YOLO11n → total → suara

## Dataset
Indonesia Rupiah Detection (format COCO), uang kertas TE 2022.
Data yang dipakai: 774 latih, 220 validasi, 109 uji.

## Hasil pada data uji
| Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|
| 0,985 | 0,987 | 0,987 | 0,853 |

Angka ini diukur pada foto dari dataset yang sama. Hasil di kamera HP dicatat di [pengujian](pengujian/hasil_pengujian.md).

## Cara menjalankan
Butuh Python dan koneksi internet (untuk suara).

```bash
git clone https://github.com/ataxabiruu/NetraCash.git
cd NetraCash
pip install -r requirements.txt
streamlit run app.py
```

## Struktur
```
app.py             aplikasi Streamlit
models/best.pt     model hasil latih
training/          skrip latih (Google Colab)
pengujian/         catatan pengujian
```

## Keterbatasan
- Hanya dilatih dengan uang TE 2022.
- Panduan suara belum real-time.
- Pengguna masih harus menekan tombol kamera.

## Progres proyek
[Folder Google Drive](https://drive.google.com/drive/folders/1gzGVr-lFJvFII5_3HEPFpW1TlYEmYqr4)

## Tim 
Sindi Seftiani
Destya Na'ilah Nabil
