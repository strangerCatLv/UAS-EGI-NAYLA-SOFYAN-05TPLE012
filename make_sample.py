"""Buat sampel kecil dari creditcard.csv agar bisa di-upload ke GitHub (batas 100 MB/file).
Semua 492 fraud dipertahankan + 30.000 transaksi normal acak.
Jalankan:  python make_sample.py   (pastikan creditcard.csv ada di folder yang sama)
"""
import pandas as pd

df = pd.read_csv("creditcard.csv")
fraud = df[df["Class"] == 1]
normal = df[df["Class"] == 0].sample(30000, random_state=42)
sample = pd.concat([fraud, normal]).sample(frac=1, random_state=42).reset_index(drop=True)
sample.to_csv("creditcard_sample.csv.gz", index=False, compression="gzip")
print(sample.shape, sample["Class"].value_counts().to_dict())