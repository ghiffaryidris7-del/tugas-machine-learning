import os

import pandas as pd
import streamlit as st

import pipeline as pl

st.set_page_config(page_title="CovidRisk", page_icon="🦠", layout="wide")

ART = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts")

LABEL = {
    "total_cases_per_million": "Total kasus per juta penduduk",
    "people_fully_vaccinated_per_hundred": "Vaksinasi lengkap (per 100 penduduk)",
    "population_density": "Kepadatan penduduk (per km²)",
    "median_age": "Usia median penduduk",
    "aged_65_older": "Penduduk usia 65+ (%)",
    "gdp_per_capita": "PDB per kapita (USD)",
    "extreme_poverty": "Kemiskinan ekstrem (%)",
    "cardiovasc_death_rate": "Kematian kardiovaskular (per 100 rb)",
    "diabetes_prevalence": "Prevalensi diabetes (%)",
    "hospital_beds_per_thousand": "Tempat tidur RS per 1.000 penduduk",
    "life_expectancy": "Harapan hidup (tahun)",
    "human_development_index": "Indeks Pembangunan Manusia (IPM)",
    "lansia_tinggi": "Lansia tinggi (65+ >= 10%)",
    "log_gdp": "log PDB per kapita",
    "log_kepadatan": "log kepadatan penduduk",
    "vaksin_tinggi": "Vaksinasi tinggi (>= 60%)",
}


@st.cache_resource(show_spinner="Menyiapkan model (pertama kali bisa 1-2 menit)...")
def muat():
    return pl.ensure_artifacts(ART)


try:
    model, info, snap, idn = muat()
except Exception as e:  # noqa: BLE001
    st.error("Data/model gagal disiapkan. Jalankan `python train.py` lalu commit folder `artifacts/`.")
    st.exception(e)
    st.stop()

ambang = float(snap["cfr"].median())


def prediksi(baris: pd.DataFrame) -> float:
    return float(model.predict_proba(pl.add_features(baris[pl.FITUR]))[0, 1])


st.title("🦠 CovidRisk")
st.caption("Prediksi apakah suatu negara memiliki **Case Fatality Rate (CFR) COVID-19 tinggi** "
           f"(di atas median dunia ≈ {ambang:.2f}%) dari karakteristik demografi, ekonomi, kesehatan, dan vaksinasi. "
           "Data: Our World in Data.")

tab1, tab2, tab3, tab4 = st.tabs(["🔮 Prediksi", "🌍 Jelajah Negara", "📈 Tren Indonesia", "ℹ️ Tentang Model"])

# ------------------------------------------------------------------ Prediksi
with tab1:
    st.subheader("Simulasikan karakteristik suatu negara")
    pilih = st.selectbox("Isi otomatis dari negara (opsional)", ["(isi manual)"] + sorted(snap.index),
                         index=0)
    dasar = snap.loc[pilih, pl.FITUR] if pilih != "(isi manual)" else snap[pl.FITUR].median()

    nilai, kol = {}, st.columns(2)
    for i, f in enumerate(pl.FITUR):
        lo, hi = float(snap[f].min()), float(snap[f].max())
        v = dasar[f]
        v = float(snap[f].median()) if pd.isna(v) else float(v)
        v = min(max(v, lo), hi)
        nilai[f] = kol[i % 2].slider(LABEL[f], lo, hi, v, step=(hi - lo) / 200 or 1.0, key=f"{f}|{pilih}")

    if st.button("Prediksi", type="primary"):
        p = prediksi(pd.DataFrame([nilai]))
        c1, c2 = st.columns([1, 2])
        c1.metric("Probabilitas CFR tinggi", f"{p:.1%}")
        c2.progress(min(max(p, 0.0), 1.0))
        if p >= 0.5:
            st.error("Berisiko **CFR TINGGI** (di atas median dunia).")
        else:
            st.success("CFR cenderung **RENDAH** (di bawah median dunia).")
        st.caption("Hasil adalah asosiasi statistik dari data historis, bukan diagnosis dan bukan hubungan sebab-akibat.")

# ------------------------------------------------------------------ Jelajah
with tab2:
    st.subheader("Perbandingan CFR aktual dan prediksi model")
    negara = st.selectbox("Pilih negara", sorted(snap.index),
                          index=sorted(snap.index).index("Indonesia") if "Indonesia" in snap.index else 0)
    r = snap.loc[negara]
    p = prediksi(snap.loc[[negara]])
    a, b, c = st.columns(3)
    a.metric("CFR aktual", f"{r['cfr']:.2f}%", f"{r['cfr'] - ambang:+.2f} pt dari median", delta_color="off")
    b.metric("Kelas aktual", "TINGGI" if r["cfr_tinggi"] == 1 else "RENDAH")
    c.metric("Prob. CFR tinggi (model)", f"{p:.1%}")
    st.caption("Negara ini termasuk data latih/uji, jadi ini ilustrasi, bukan validasi independen.")
    st.dataframe(pd.DataFrame({"Fitur": [LABEL[f] for f in pl.FITUR],
                               "Nilai": [r[f] for f in pl.FITUR]}), hide_index=True)

    st.subheader("15 negara dengan CFR tertinggi")
    st.bar_chart(snap["cfr"].sort_values(ascending=False).head(15), y_label="CFR (%)")

# ------------------------------------------------------------------ Indonesia
with tab3:
    st.subheader("COVID-19 di Indonesia")
    if idn.empty:
        st.info("Data Indonesia tidak tersedia.")
    else:
        a, b = st.columns(2)
        a.metric("Total kasus", f"{idn['total_cases'].max():,.0f}")
        b.metric("Total kematian", f"{idn['total_deaths'].max():,.0f}")
        d = idn.set_index("date")
        st.markdown("**Kasus baru harian (rata-rata 7 hari)**")
        st.line_chart(d["new_cases_smoothed"])
        st.markdown("**Kematian harian (rata-rata 7 hari)**")
        st.line_chart(d["new_deaths_smoothed"], color="#cf222e")

# ------------------------------------------------------------------ Model
with tab4:
    st.subheader("Evaluasi model pada data uji")
    st.write(f"Model terpilih: **{info['terbaik']}** (F1 tertinggi, lalu ROC-AUC). "
             f"Dilatih pada {info['n_negara']} negara; data uji {info['n_uji']} negara.")
    tabel = pd.DataFrame(info["metrik"]).T.drop(columns="param").astype(float).round(3)
    tabel.columns = ["Akurasi", "Precision", "Recall", "F1", "ROC-AUC"]
    st.dataframe(tabel)
    st.subheader("Fitur paling berpengaruh (permutation importance)")
    imp = pd.Series(info["importance"]).rename(index=LABEL).sort_values()
    st.bar_chart(imp, horizontal=True, x_label="Penurunan F1 saat fitur diacak")
    st.info("Data uji kecil, jadi selisih tipis antarmodel jangan ditafsirkan berlebihan. "
            "CFR juga dipengaruhi kualitas pelaporan dan cakupan tes tiap negara.")
