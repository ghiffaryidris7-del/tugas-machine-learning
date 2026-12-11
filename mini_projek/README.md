# 🦠 CovidRisk — Prediksi CFR COVID-19 per Negara

Mini project Machine Learning (CRISP-DM end-to-end) oleh **Bagas Pratama** (NPM 202343500161, Kelas R7B).

Aplikasi web Streamlit yang memprediksi apakah suatu negara memiliki **Case Fatality Rate (CFR) tinggi**
(di atas median dunia) dari 12 indikator demografi, ekonomi, kesehatan, dan vaksinasi.
Data: [Our World in Data – COVID-19](https://github.com/owid/covid-19-data).

🔗 **Demo:** _tempel link aplikasi Streamlit di sini setelah deploy_

## Fitur aplikasi
| Tab | Isi |
|---|---|
| 🔮 Prediksi | Atur 12 slider (atau isi otomatis dari satu negara) lalu lihat probabilitas CFR tinggi |
| 🌍 Jelajah Negara | CFR aktual vs prediksi model, dan 15 negara dengan CFR tertinggi |
| 📈 Tren Indonesia | Kasus dan kematian harian Indonesia |
| ℹ️ Tentang Model | Metrik evaluasi 3 model dan fitur paling berpengaruh |

## Metodologi singkat
1. **Data:** deret waktu harian OWID diubah menjadi satu baris per negara (snapshot terakhir), minimal 1.000 kasus.
2. **Target:** `cfr_tinggi` = 1 jika CFR >= median CFR seluruh negara.
3. **Fitur:** 12 fitur asli + 4 hasil feature engineering (`lansia_tinggi`, `log_gdp`, `log_kepadatan`, `vaksin_tinggi`).
   Kematian per juta penduduk **tidak dipakai** karena membocorkan target (data leakage).
4. **Model:** Logistic Regression, Random Forest, SVM (GridSearchCV, 5-fold, scoring F1); terbaik dipilih dari F1 lalu ROC-AUC.
5. **Catatan:** hasil adalah asosiasi statistik, bukan sebab-akibat. CFR dipengaruhi kualitas pelaporan dan cakupan tes tiap negara.

## Struktur repositori
```
proyek-covid/
├── app.py              # aplikasi Streamlit
├── pipeline.py         # fitur, pelatihan, simpan/muat model (dipakai app & train)
├── train.py            # skrip pelatihan -> menghasilkan folder artifacts/
├── requirements.txt
├── artifacts/          # model_covid.pkl, metrik.json, snapshot_negara.csv, indonesia_harian.csv
├── notebooks/          # notebook praktikum (EDA, modeling, evaluasi)
└── .streamlit/config.toml
```

## Menjalankan di komputer sendiri
```bash
pip install -r requirements.txt
python train.py            # unduh data OWID, latih model, simpan ke artifacts/
streamlit run app.py
```
Tanpa internet: unduh `owid-covid-data.csv` manual lalu `python train.py --raw owid-covid-data.csv`.

## Deploy ke Streamlit Community Cloud
1. Jalankan `python train.py` lalu **commit folder `artifacts/`** (total sekitar 700 KB) agar aplikasi langsung cepat.
2. Push ke GitHub (lihat perintah di bawah).
3. Buka <https://share.streamlit.io>, login dengan GitHub, klik **Create app**.
4. Pilih repositori, branch `main`, **Main file path: `app.py`**, lalu **Deploy**.

```bash
git init
git add .
git commit -m "CovidRisk: mini project ML COVID-19"
git branch -M main
git remote add origin https://github.com/<username>/proyek-covid.git
git push -u origin main
```

> Jika folder `artifacts/` kosong atau versi scikit-learn berbeda dengan saat pelatihan, aplikasi akan
> menyiapkan/melatih ulang modelnya sendiri saat dibuka pertama kali (bisa 1-2 menit).
