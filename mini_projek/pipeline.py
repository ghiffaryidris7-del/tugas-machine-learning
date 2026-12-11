"""Logika data & model bersama untuk train.py dan app.py.

Dengan satu sumber kebenaran untuk FITUR dan add_features(), pelatihan dan
aplikasi dijamin memakai pemrosesan fitur yang identik (mencegah train-serve skew).
"""
import json
import warnings
import os

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

FITUR = ['total_cases_per_million', 'people_fully_vaccinated_per_hundred',
         'population_density', 'median_age', 'aged_65_older', 'gdp_per_capita',
         'extreme_poverty', 'cardiovasc_death_rate', 'diabetes_prevalence',
         'hospital_beds_per_thousand', 'life_expectancy', 'human_development_index']

KOLOM_PAKAI = ['iso_code', 'continent', 'location', 'date',
               'total_cases', 'new_cases_smoothed', 'total_deaths', 'new_deaths_smoothed'] + FITUR

SUMBER = ['https://covid.ourworldindata.org/data/owid-covid-data.csv',
          'https://raw.githubusercontent.com/owid/covid-19-data/master/public/data/owid-covid-data.csv']

warnings.filterwarnings('ignore')

MIN_KASUS = 1000
FILE_MODEL, FILE_INFO = 'model_covid.pkl', 'metrik.json'
FILE_SNAP, FILE_IDN = 'snapshot_negara.csv', 'indonesia_harian.csv'


def add_features(d):
    d = d.copy()
    d['lansia_tinggi'] = (d['aged_65_older'] >= 10).astype(float).where(d['aged_65_older'].notna())
    d['log_gdp'] = np.log1p(d['gdp_per_capita'])
    d['log_kepadatan'] = np.log1p(d['population_density'])
    d['vaksin_tinggi'] = (d['people_fully_vaccinated_per_hundred'] >= 60).astype(float) \
        .where(d['people_fully_vaccinated_per_hundred'].notna())
    return d


# ---------------------------------------------------------------- data
def load_raw(path=None):
    """Baca data OWID dari file lokal (path) atau unduh dari internet."""
    pakai = lambda c: c in KOLOM_PAKAI
    if path:
        return pd.read_csv(path, usecols=pakai, parse_dates=['date'])
    galat = None
    for url in SUMBER:
        try:
            return pd.read_csv(url, usecols=pakai, parse_dates=['date'])
        except Exception as e:  # noqa: BLE001
            galat = e
    raise RuntimeError(f'Gagal mengunduh dataset OWID: {galat}')


def build_snapshot(raw):
    """Ubah deret waktu harian menjadi satu baris per negara + deret harian Indonesia."""
    df = raw[~raw['iso_code'].astype(str).str.startswith('OWID_')].copy()
    snap = df.sort_values('date').groupby('location').last(numeric_only=False)
    snap = snap[(snap['total_cases'] >= MIN_KASUS) & snap['total_deaths'].notna()].copy()
    snap['cfr'] = snap['total_deaths'] / snap['total_cases'] * 100
    ambang = float(snap['cfr'].median())
    snap['cfr_tinggi'] = (snap['cfr'] >= ambang).astype(int)
    kolom = ['continent', 'total_cases', 'total_deaths', 'cfr', 'cfr_tinggi'] + FITUR
    snap = snap[kolom]
    idn = (df[df['location'] == 'Indonesia']
           [['date', 'total_cases', 'total_deaths', 'new_cases_smoothed', 'new_deaths_smoothed']]
           .sort_values('date').reset_index(drop=True))
    return snap, idn, ambang


# ---------------------------------------------------------------- model
def _pipe(clf, scale=True):
    langkah = [('imp', SimpleImputer(strategy='median'))]
    if scale:
        langkah.append(('sc', StandardScaler()))
    return Pipeline(langkah + [('clf', clf)])


def train_models(snap):
    X, y = snap[FITUR], snap['cfr_tinggi']
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    X_tr, X_te = add_features(X_tr), add_features(X_te)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    kandidat = {
        'Logistic Regression': (_pipe(LogisticRegression(max_iter=2000)), {'clf__C': [0.1, 1, 10]}),
        'Random Forest': (_pipe(RandomForestClassifier(random_state=42), scale=False),
                          {'clf__n_estimators': [100, 200], 'clf__max_depth': [None, 5],
                           'clf__min_samples_leaf': [1, 3]}),
        'SVM (RBF)': (_pipe(SVC(probability=True, random_state=42)),
                      {'clf__C': [0.5, 5], 'clf__gamma': ['scale', 0.05]}),
    }
    hasil, metrik = {}, {}
    for nama, (est, grid) in kandidat.items():
        gs = GridSearchCV(est, grid, cv=cv, scoring='f1', n_jobs=1).fit(X_tr, y_tr)
        yp, pr = gs.predict(X_te), gs.predict_proba(X_te)[:, 1]
        hasil[nama] = gs
        metrik[nama] = {'akurasi': accuracy_score(y_te, yp), 'precision': precision_score(y_te, yp),
                        'recall': recall_score(y_te, yp), 'f1': f1_score(y_te, yp),
                        'roc_auc': roc_auc_score(y_te, pr), 'param': str(gs.best_params_)}
    terbaik = max(metrik, key=lambda n: (metrik[n]['f1'], metrik[n]['roc_auc']))
    model = hasil[terbaik].best_estimator_
    pi = permutation_importance(model, X_te, y_te, scoring='f1', n_repeats=20, random_state=42)
    penting = dict(sorted(zip(X_te.columns, map(float, pi.importances_mean)), key=lambda kv: -kv[1]))
    info = {'terbaik': terbaik, 'metrik': metrik, 'importance': penting,
            'n_negara': int(len(snap)), 'n_uji': int(len(y_te)), 'sklearn': sklearn.__version__}
    return model, info


# ---------------------------------------------------------------- simpan / muat
def save_artifacts(outdir, model, info, snap, idn):
    os.makedirs(outdir, exist_ok=True)
    joblib.dump(model, os.path.join(outdir, FILE_MODEL))
    with open(os.path.join(outdir, FILE_INFO), 'w') as f:
        json.dump(info, f, indent=2)
    snap.to_csv(os.path.join(outdir, FILE_SNAP))
    idn.to_csv(os.path.join(outdir, FILE_IDN), index=False)


def _baca(outdir):
    snap = pd.read_csv(os.path.join(outdir, FILE_SNAP), index_col='location')
    idn = pd.read_csv(os.path.join(outdir, FILE_IDN), parse_dates=['date'])
    return snap, idn


def ensure_artifacts(outdir):
    """Muat artefak; bila tidak ada / versi scikit-learn beda, bangun ulang secara otomatis."""
    p = lambda n: os.path.join(outdir, n)
    ada_snap = os.path.exists(p(FILE_SNAP)) and os.path.exists(p(FILE_IDN))
    if ada_snap and os.path.exists(p(FILE_MODEL)) and os.path.exists(p(FILE_INFO)):
        with open(p(FILE_INFO)) as f:
            info = json.load(f)
        if info.get('sklearn') == sklearn.__version__:
            try:
                snap, idn = _baca(outdir)
                return joblib.load(p(FILE_MODEL)), info, snap, idn
            except Exception:  # noqa: BLE001  (pkl rusak -> latih ulang)
                pass
    if ada_snap:                       # model tidak cocok -> latih ulang dari snapshot
        snap, idn = _baca(outdir)
    else:                              # belum ada apa pun -> unduh data & bangun semuanya
        snap, idn, _ = build_snapshot(load_raw())
    model, info = train_models(snap)
    try:
        save_artifacts(outdir, model, info, snap, idn)
    except OSError:
        pass
    return model, info, snap, idn
