"""Statistik RFM, nama segmen, dan rekomendasi untuk setiap model."""
import numpy as np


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
