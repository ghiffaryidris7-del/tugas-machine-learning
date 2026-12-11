"""Latih model dan simpan artefak ke folder artifacts/.

Pemakaian:
    python train.py                       # unduh dataset OWID otomatis
    python train.py --raw owid-covid-data.csv   # pakai file lokal (tanpa internet)
"""
import argparse

import pipeline as pl

ap = argparse.ArgumentParser()
ap.add_argument('--raw', help='path owid-covid-data.csv (opsional)')
ap.add_argument('--out', default='artifacts')
a = ap.parse_args()

print('Memuat data...')
snap, idn, ambang = pl.build_snapshot(pl.load_raw(a.raw))
print(f'{len(snap)} negara dipakai | median CFR (ambang) = {ambang:.3f}%')
print('Melatih 3 model (GridSearchCV)...')
model, info = pl.train_models(snap)
for n, m in info['metrik'].items():
    print(f"  {n:20s} F1={m['f1']:.3f}  ROC-AUC={m['roc_auc']:.3f}  Akurasi={m['akurasi']:.3f}")
print('Model terbaik:', info['terbaik'])
pl.save_artifacts(a.out, model, info, snap, idn)
print('Artefak tersimpan di', a.out)
