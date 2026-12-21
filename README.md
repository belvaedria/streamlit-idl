# Segmentasi pelanggan Online Retail

Dashboard Streamlit untuk membandingkan DBSCAN, K-Means, dan Agglomerative (HAC) pada 4.334 pelanggan. Pilih algoritma di Ringkasan atau Profil Segmen. Simulasi menampilkan hasil ketiganya sekaligus. Tombol **Unduh Excel** menghasilkan `segmen_pelanggan.xlsx` dengan dua lembar.

- **Pelanggan** memuat RFM, label, nama segmen, dan status model untuk semua pelanggan. Gunakan filter di judul kolom untuk mencari segmen tertentu.
- **Perbandingan** memuat skor sesuai pengaturan **Sampel sama** saat file diunduh. Pilihan ini tidak mengubah isi lembar Pelanggan.

## Menjalankan aplikasi

Gunakan Python 3.12 di folder proyek.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Model kelompok

| Algoritma | Parameter | Pelanggan per cluster, mulai dari 0 | Noise | Silhouette | DBI |
| --- | --- | --- | ---: | ---: | ---: |
| DBSCAN | eps 0,35 dan min_samples 6 | 1.866 / 1.477 / 820 | 171 | 0,1761 | 1,6976 |
| K-Means | k = 2, n_init = 10, seed 42 | 2.672 / 1.662 | — | 0,4328 | 0,8904 |
| Agglomerative | Ward, k = 2, Euclidean | 3.223 / 1.111 | — | 0,4343 | 0,8487 |

Skor di atas mengikuti masing-masing notebook. DBSCAN mengecualikan noise. Aktifkan **Sampel sama** untuk menilai ketiga hasil pada 4.163 pelanggan yang sama tanpa melatih ulang model. Nomor cluster hanya berlaku di dalam masing-masing model.

- [DBSCAN](notebooks/01_DBSCAN.ipynb) memakai `models/DBSCAN_OnlineRetail_model.joblib`. Simulasi mengambil label titik inti terdekat dalam radius eps, atau −1 jika di luar radius.
- K-Means memakai `models/kmeans.joblib` dari `KMeans_OnlineRetail_model.joblib`. Simulasi menggunakan `predict`.
- Agglomerative memakai `models/agglomerative.joblib` dari `HAC_OnlineRetail_model.joblib`. Simulasi mengestimasi label berdasarkan pelanggan latih terdekat pada fitur scaled.

Ketiga model menggunakan scikit-learn 1.6.1. Untuk K-Means dan HAC, cluster dengan rata-rata Monetary terstandardisasi tertinggi diberi nama **Aktif / nilai tinggi**, sesuai notebook kelompok.

## Data dan scaler

Web menggunakan `OnlineRetail_scaler.joblib` dari preprocessing kelompok, disimpan sebagai `models/scaler.joblib`. Simulasi menerapkan `np.log1p` lalu `scaler.transform` pada Recency, Frequency, dan Monetary. CSV scaled sudah siap dipakai dalam urutan baris aslinya. CustomerID hanya untuk identifikasi.

Untuk mengekspor ulang scaler di Colab, jalankan kode berikut setelah `scaler.fit_transform(np.log1p(rfm[features]))` di [bagian F1](notebooks/00_Preprocessing_RFM.ipynb).

```python
import joblib
joblib.dump(scaler, "/content/drive/MyDrive/IlmuDataLanjut/OnlineRetail_scaler.joblib")
```

Data diolah dari [Online Retail, D. Chen, UCI (2015)](https://doi.org/10.24432/C5BW33), lisensi [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). CSV scaled berasal dari preprocessing kelompok. RFM dalam satuan asli direkonstruksi dari data UCI dengan aturan yang sama dan diverifikasi terhadap scaler kelompok.

![Ringkasan](ringkasan.png)
