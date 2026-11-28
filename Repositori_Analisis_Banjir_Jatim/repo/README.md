# Analisis dan Pemetaan Bahaya Banjir di Jawa Timur (Machine Learning)

Kode dan hasil untuk draf artikel "Analisis dan Pemetaan Bahaya Banjir di Jawa Timur Menggunakan Machine Learning dengan Integrasi Data Curah Hujan dan Data Spasial".

## Isi
- `notebook/` : notebook Google Colab (pengambilan data hujan, fitur spasial, pemodelan).
- `kode/run_pipeline.py` : pipeline utama (Random Forest, XGBoost, SVM; SMOTE hanya pada data latih; uji temporal, CV acak dan blok wilayah).
- `kode/run_extra.py` : multi-seed, rolling-origin, uji bootstrap terhadap baseline, peta out-of-fold.
- `kode/seasonal.py`, `kode/map2.py` : probabilitas out-of-fold per baris dan peta musiman.
- `data/` : `hujan.csv` (fitur hujan bulanan) dan `spasial.csv` (fitur spasial per kabupaten/kota).
- `hasil/` : keluaran analisis (CSV dan gambar).

## Data kejadian banjir
797 catatan banjir 2020-2025 berasal dari BNPB (https://www.bnpb.go.id/), diunduh 1 November 2026. Berkas `kejadian.csv` tidak disertakan di repositori ini; unduh dari BNPB lalu letakkan di `data/kejadian.csv` (kolom: tanggal YYYY-MM-DD, kabupaten_kota).

## Menjalankan
```
python kode/run_pipeline.py --data data --out hasil
python kode/run_extra.py --data data --out hasil/tambahan
```
Hasil dapat sedikit berbeda antarversi pustaka (scikit-learn, XGBoost, imbalanced-learn).
Pustaka yang dipakai pada penelitian ini: Python 3.13, scikit-learn 1.9.1, XGBoost 3.4.1, imbalanced-learn 0.14.2 (hasil di folder `hasil/tambahan`).
