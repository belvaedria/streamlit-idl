# Segmentasi pelanggan Online Retail

Dashboard Streamlit untuk menampilkan sebaran RFM, profil segmen, dan simulasi pelanggan. DBSCAN memakai model asli dari notebook kelompok dengan `eps=0.35` dan `min_samples=6`. Dari 4.334 pelanggan, 171 termasuk noise.

## Menjalankan aplikasi

Gunakan Python 3.12 di folder proyek.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Ekspor scaler di Colab

Tambahkan kode ini di akhir bagian F1 [notebook preprocessing](notebooks/00_Preprocessing_RFM.ipynb), setelah `scaler.fit_transform(np.log1p(rfm[features]))`. Salinan notebook di repo sudah memuatnya.

```python
import joblib
joblib.dump(scaler, "/content/drive/MyDrive/IlmuDataLanjut/scaler.joblib")
```

Letakkan hasil ekspor di `models/scaler.joblib`. Scaler yang disertakan di repo dibuat ulang dari RFM asli dengan cara yang sama. Hasilnya cocok dengan seluruh baris `OnlineRetail_Scaled.csv` hingga toleransi 1e-12. Simulasi menerapkan `np.log1p` lalu `scaler.transform` pada Recency, Frequency, dan Monetary. Gunakan CSV scaled langsung untuk pelatihan.

## Model

- [DBSCAN](notebooks/01_DBSCAN.ipynb) menggunakan `models/DBSCAN_OnlineRetail_model.joblib`. Simulasi memakai label titik inti terdekat dalam radius eps. Jika di luar radius, hasilnya −1.
- Saat model dari Sabil dan Arkan siap, simpan sebagai `models/kmeans.joblib` dan `models/agglomerative.joblib`. Web otomatis menampilkan model yang tersedia. Gunakan urutan baris dan fitur CSV scaled yang sama tanpa CustomerID sebagai fitur. Versi scikit-learn model DBSCAN adalah 1.6.1.

Data diolah dari [Online Retail, D. Chen, UCI (2015)](https://doi.org/10.24432/C5BW33), lisensi [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). CSV scaled berasal dari preprocessing kelompok. RFM dalam satuan asli direkonstruksi dari data UCI dengan aturan yang sama.

![Ringkasan](ringkasan.png)
