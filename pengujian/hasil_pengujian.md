# Hasil Pengujian NetraCash

## A. Data uji (109 foto)

| Nominal | Jumlah | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| Rp1.000 | 19 | 0,997 | 1,000 | 1,000 | 0,849 |
| Rp2.000 | 9 | 0,992 | 1,000 | 1,000 | 0,888 |
| Rp5.000 | 16 | 0,992 | 0,938 | 0,931 | 0,803 |
| Rp10.000 | 15 | 0,995 | 1,000 | 1,000 | 0,841 |
| Rp20.000 | 22 | 0,988 | 1,000 | 1,000 | 0,897 |
| Rp50.000 | 13 | 1,000 | 0,975 | 1,000 | 0,864 |
| Rp100.000 | 15 | 0,931 | 1,000 | 0,979 | 0,831 |
| **Semua** | **109** | **0,985** | **0,987** | **0,987** | **0,853** |

## B. Pengujian aplikasi (benar/percobaan)

| Nominal | Depan | Belakang |
|---|---|---|
| Rp1.000 | 1/1 | 1/1 |
| Rp2.000 | 1/1 | 1/1 |
| Rp5.000 | 1/2 | 1/1 |
| Rp10.000 | 2/3 | 1/1 |
| Rp20.000 | 2/2 | 1/1 |
| Rp50.000 | 1/1 | 1/1 |
| Rp100.000 | 1/1 | 1/1 |

**Total: 16 benar dari 18 percobaan (88,9%).**

## C. Kasus gagal

- Rp5.000 sisi depan terbaca Rp1.000 (keyakinan 0,88).
- Rp10.000 tidak terbaca: foto buram dan uang dipegang.
- Rp5.000 emisi 2016 tidak terdeteksi (model dilatih dengan emisi 2022).
- Uang yang sebagian besar tertutup tangan tidak terdeteksi.

## Kesimpulan

Model sangat baik pada data uji (mAP50 0,987). Pada pengujian aplikasi masih ada kegagalan, terutama foto buram, uang tertutup, dan satu salah baca. Jumlah percobaan masih sedikit.
