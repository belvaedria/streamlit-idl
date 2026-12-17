"""Validasi independen CSV dan scaler dari berkas transaksi UCI atau CSV kelompok."""
import argparse
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from segmentation import START, END, REFERENCE, read_data, check_scaler


def aggregate(path):
    types = {"InvoiceNo": str, "StockCode": str}
    if path.suffix.lower() == ".csv":
        tx = pd.read_csv(path, encoding="latin1", dtype=types)
        tx.InvoiceDate = pd.to_datetime(tx.InvoiceDate, format="%d-%m-%Y %H:%M", errors="coerce")
    elif path.suffix.lower() in {".zip", ".xlsx"}:
        source = path
        if path.suffix.lower() == ".zip":
            with ZipFile(path) as z:
                source = io.BytesIO(z.read("Online Retail.xlsx"))
        tx = pd.read_excel(source, engine="calamine", dtype=types)
        tx.InvoiceDate = tx.InvoiceDate.dt.floor("min")
    else:
        raise ValueError("Gunakan .csv, .xlsx atau ZIP asli UCI.")

    tx = tx.dropna(subset=["CustomerID", "InvoiceDate", "InvoiceNo"]).drop_duplicates()
    tx = tx[(tx.Quantity > 0) & (tx.UnitPrice > 0)
            & ~tx.InvoiceNo.str.upper().str.startswith("C")
            & tx.StockCode.str.match(r"^\d", na=False)].copy()
    tx["CustomerID"] = tx.CustomerID.astype(int)
    tx["TotalPrice"] = tx.Quantity * tx.UnitPrice
    start, end = tx.InvoiceDate.min().normalize(), tx.InvoiceDate.max().normalize()
    ref = end + pd.Timedelta(days=1)
    if [str(d.date()) for d in [start, end, ref]] != [START, END, REFERENCE]:
        raise ValueError("Periode berbeda dari data kelompok.")
    print("Baris transaksi valid", len(tx))
    return tx.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda v: (ref-v.max().normalize()).days),
        Frequency=("InvoiceNo", "nunique"), Monetary=("TotalPrice", "sum"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    rebuilt = aggregate(args.path)
    raw, scaled = read_data()
    pd.testing.assert_frame_equal(rebuilt, raw, atol=1e-8, rtol=0)
    scaler = StandardScaler().fit(np.log1p(rebuilt))
    check_scaler(rebuilt, scaled, scaler)
    print("RFM dan scaler sesuai dengan kedua CSV untuk", len(raw), "pelanggan.")
