"""Kontrak bersama antara notebook, ekspor model, dan Streamlit."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
DATA, MODELS = ROOT / "data", ROOT / "models"
FEATURES = ["Recency", "Frequency", "Monetary"]
SCALED = [f"{c}_Scaled" for c in FEATURES]
NAMES = {"dbscan": "DBSCAN", "kmeans": "K-Means", "agglomerative": "Agglomerative"}
TYPES = dict(zip(NAMES, [DBSCAN, KMeans, AgglomerativeClustering]))
START, END, REFERENCE = "2010-12-01", "2011-12-09", "2011-12-10"


def read_data():
    raw = pd.read_csv(DATA / "Dataset_RFM.csv").set_index("CustomerID", verify_integrity=True)
    scaled = pd.read_csv(DATA / "OnlineRetail_Scaled.csv").set_index("CustomerID", verify_integrity=True)
    if raw.index.hasnans or set(raw.index) != set(scaled.index):
        raise ValueError("CustomerID pada kedua CSV harus lengkap dan sama.")
    raw, scaled = raw.loc[scaled.index, FEATURES], scaled[SCALED]
    if not np.isfinite(raw).all().all() or (raw <= 0).any().any() or not np.isfinite(scaled).all().all():
        raise ValueError("Periksa nilai RFM. Nilai asli harus positif dan semua fitur harus terisi.")
    return raw, scaled


def check_scaler(raw, scaled, scaler):
    result = scaler.transform(np.log1p(raw[FEATURES]))
    if not np.allclose(result, scaled.to_numpy(), rtol=0, atol=1e-12):
        raise ValueError("Scaler dan RFM tidak menghasilkan nilai yang sama dengan OnlineRetail_Scaled.csv.")


def evaluate(X, labels, mask=None):
    """Skor internal pada data terstandardisasi. Noise dikeluarkan."""
    labels = np.asarray(labels)
    valid = labels != -1
    if mask is not None:
        valid &= np.asarray(mask)
    x, y = np.asarray(X)[valid], labels[valid]
    k = len(np.unique(y))
    scores = {"n": len(y), "k": k, "noise": int(sum(labels == -1)),
              "silhouette": None, "dbi": None}
    if 2 <= k < len(y):
        with threadpool_limits(limits=1):
            scores.update(silhouette=float(silhouette_score(x, y)),
                          dbi=float(davies_bouldin_score(x, y)))
    return scores


def model_input(model, frame):
    if hasattr(model, "feature_names_in_"):
        if list(model.feature_names_in_) != SCALED:
            raise ValueError(f"Urutan fitur model harus {SCALED}.")
        return frame[SCALED]
    return frame[SCALED].to_numpy()


def check_model(key, model, scaled):
    if not isinstance(model, TYPES[key]) or not hasattr(model, "labels_"):
        raise ValueError(f"Gunakan model {NAMES[key]} dari scikit-learn yang sudah di-fit.")
    if model.n_features_in_ != 3 or len(model.labels_) != len(scaled):
        raise ValueError("Jumlah baris atau fitur saat pelatihan berbeda.")
    X = model_input(model, scaled)
    if key == "kmeans" and not np.array_equal(model.predict(X), model.labels_):
        raise ValueError("Label K-Means berbeda dari hasil predict pada data latih.")
    if key == "agglomerative" and model.metric != "euclidean":
        raise ValueError("Simulasi Agglomerative saat ini menggunakan jarak Euclidean.")
    if key == "dbscan":
        if model.metric == "precomputed" or callable(model.metric):
            raise ValueError("DBSCAN memerlukan metrik jarak berbasis fitur.")
        if not np.allclose(model.components_, scaled.to_numpy()[model.core_sample_indices_],
                           atol=1e-12, rtol=0):
            raise ValueError("Titik inti DBSCAN tidak sesuai dengan CSV.")


def load_assets():
    raw, scaled = read_data()
    scaler = joblib.load(MODELS / "scaler.joblib")
    check_scaler(raw, scaled, scaler)
    models, info = {}, {}
    for key in NAMES:
        filename = "DBSCAN_OnlineRetail_model.joblib" if key == "dbscan" else f"{key}.joblib"
        path = MODELS / filename
        if key != "dbscan" and not path.exists():
            continue
        model = joblib.load(path)
        check_model(key, model, scaled)
        models[key] = model
        info[key] = {"status": "Aktif", "scores": evaluate(scaled, model.labels_)}
    return raw, scaled, scaler, models, info


def simulate(values, scaled, scaler, models):
    """Satu input dalam satuan asli. Model, scaler, dan label historis tetap."""
    a = np.asarray(values, dtype=float)
    if (a.shape != (3,) or not np.isfinite(a).all() or a[0] < 0 or a[1] < 1
            or a[2] <= 0 or not a[0].is_integer() or not a[1].is_integer()):
        raise ValueError("Isi hari bulat ≥ 0, transaksi bulat ≥ 1, serta belanja > 0.")
    row = pd.DataFrame([a], columns=FEATURES)
    x = scaler.transform(np.log1p(row))
    query = pd.DataFrame(x, columns=SCALED)
    results = {}
    for key, model in models.items():
        if key == "kmeans":
            data = model_input(model, query)
            label = int(model.predict(data)[0])
            dist = float(model.transform(data)[0, label])
        elif key == "agglomerative":
            nn = NearestNeighbors(n_neighbors=1).fit(scaled.to_numpy())
            d, i = nn.kneighbors(x)
            label, dist = int(model.labels_[i[0, 0]]), float(d[0, 0])
        else:
            label, dist = -1, float("inf")
            if len(model.components_):
                nn = NearestNeighbors(n_neighbors=1, metric=model.metric,
                                      metric_params=model.metric_params, p=model.p or 2)
                d, i = nn.fit(model.components_).kneighbors(x)
                dist = float(d[0, 0])
                if dist <= model.eps:
                    label = int(model.labels_[model.core_sample_indices_[i[0, 0]]])
        results[key] = (label, dist)
    return results


def describe_segment(label, median, raw):
    """Nama dan saran ditetapkan dari median RFM, tidak melekat pada nomor cluster."""
    r, f, m = median
    r0, f0, m0 = raw.median()
    if label == -1:
        return ("Pola tidak umum", "Periksa riwayat pesanan satu per satu. Hubungi tim B2B jika pembelian grosir terkonfirmasi.")
    if r <= r0 and f > f0 and m >= raw.Monetary.quantile(.75):
        return ("Pelanggan unggulan", "Tawarkan akses awal ke koleksi baru dan hadiah khusus untuk mempertahankan pelanggan.")
    if r <= r0 and f > f0 and m >= m0:
        return ("Pelanggan loyal", "Berikan poin loyalitas dan rekomendasi produk pelengkap pada pembelian berikutnya.")
    if r >= raw.Recency.quantile(.65) and f <= f0:
        return ("Berisiko pergi", "Kirim pengingat dengan voucher kembali belanja. Ukur pembelian ulang dalam 30 hari.")
    if f <= 1 and r <= r0:
        return ("Pembeli baru", "Berikan voucher untuk pesanan kedua dan rekomendasikan produk terkait pembelian awal.")
    if r > r0 and m > m0:
        return ("Bernilai tinggi, pasif", "Tawarkan bantuan personal untuk mengaktifkan kembali pelanggan dengan riwayat belanja besar.")
    return ("Pembeli berkala", "Uji paket produk dan voucher dengan minimum belanja agar pelanggan lebih sering kembali.")


def profiles(raw, scaled, key, labels):
    """Gunakan aturan nama dari notebook, dengan statistik dalam satuan asli."""
    if key != "dbscan":
        active = scaled["Monetary_Scaled"].groupby(labels).mean().idxmax()
    segments = {}
    for label in sorted(np.unique(labels), key=lambda x: (x == -1, x)):
        sub = raw.loc[labels == label]
        median = sub.median()
        if key == "dbscan":
            name, action = describe_segment(label, median, raw)
        elif label == active:
            name = "Aktif / nilai tinggi"
            action = "Tawarkan poin loyalitas dan akses awal ke produk baru untuk mempertahankan pelanggan."
        else:
            name = "Kurang aktif / nilai rendah"
            action = "Kirim voucher kembali belanja dan ukur jumlah pelanggan yang kembali dalam 30 hari."
        segments[int(label)] = dict(name=name, action=action, n=len(sub),
                                    median=median, mean=sub.mean())
    return segments
