# -*- coding: utf-8 -*-
"""
Pipeline pemetaan risiko banjir Jawa Timur (kab/kota-bulan).
Menghasilkan semua angka untuk Tabel 5 dan bagian Hasil artikel.

Input (CSV, letakkan di folder data/):
  kejadian.csv : tanggal (YYYY-MM-DD), kabupaten_kota
  hujan.csv    : kabupaten_kota, bulan (YYYY-MM), total_mm, max_harian_mm, hari_hujan_lebat
  spasial.csv  : kabupaten_kota, lat, lon, elevasi, lereng, jarak_sungai, (kolom numerik lain boleh ditambah)

Jalankan:  python run_pipeline.py --data data --out hasil
"""
import argparse, os, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline as SkPipe
from sklearn.impute import SimpleImputer
from sklearn.cluster import KMeans
from sklearn.model_selection import StratifiedKFold, GroupKFold, RandomizedSearchCV
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score,
                             recall_score, precision_score, accuracy_score)
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier
from imblearn.pipeline import Pipeline as ImbPipe
from imblearn.over_sampling import SMOTE
warnings.filterwarnings("ignore")
SEED = 42
MUSIM = {11, 12, 1, 2, 3}

def norm(s):
    return s.astype(str).str.upper().str.strip().str.replace(r"\s+", " ", regex=True)

def build_table(path):
    ev = pd.read_csv(f"{path}/kejadian.csv"); rain = pd.read_csv(f"{path}/hujan.csv"); sp = pd.read_csv(f"{path}/spasial.csv")
    for d in (ev, rain, sp): d["kabupaten_kota"] = norm(d["kabupaten_kota"])
    ev["tanggal"] = pd.to_datetime(ev["tanggal"], errors="coerce")
    ev = ev.dropna(subset=["tanggal", "kabupaten_kota"]).drop_duplicates()
    ev["bulan"] = ev["tanggal"].dt.to_period("M").astype(str)
    lab = ev.groupby(["kabupaten_kota", "bulan"]).size().rename("n_kejadian").reset_index()
    rain["bulan"] = pd.to_datetime(rain["bulan"]).dt.to_period("M").astype(str)
    df = rain.merge(sp, on="kabupaten_kota", how="inner").merge(lab, on=["kabupaten_kota", "bulan"], how="left")
    df["banjir"] = (df["n_kejadian"].fillna(0) > 0).astype(int)
    df["periode"] = pd.PeriodIndex(df["bulan"], freq="M")
    df = df.sort_values(["kabupaten_kota", "periode"]).reset_index(drop=True)
    g = df.groupby("kabupaten_kota")["total_mm"]
    df["hujan_lag1"] = g.shift(1)
    df["hujan_akum3"] = g.transform(lambda x: x.rolling(3, min_periods=1).sum())  # hanya masa lalu+kini
    df["bln_sin"] = np.sin(2 * np.pi * df["periode"].dt.month / 12)
    df["bln_cos"] = np.cos(2 * np.pi * df["periode"].dt.month / 12)
    df["tahun"] = df["periode"].dt.year
    df["bulan_num"] = df["periode"].dt.month
    df["hujan_anom"] = df["total_mm"] - df.groupby(["kabupaten_kota", "bulan_num"])["total_mm"].transform("mean")
    df = df[df["tahun"] >= 2020].reset_index(drop=True)   # bulan 2019 hanya untuk lag
    return df

def features(df):
    drop = {"kabupaten_kota", "bulan", "n_kejadian", "banjir", "periode", "tahun", "bulan_num", "lat", "lon"}
    return [c for c in df.columns if c not in drop and pd.api.types.is_numeric_dtype(df[c])]

def models():
    imp = ("imp", SimpleImputer(strategy="median"))
    rf = ImbPipe([imp, ("smote", SMOTE(random_state=SEED)), ("m", RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1))])
    xg = ImbPipe([imp, ("smote", SMOTE(random_state=SEED)), ("m", XGBClassifier(eval_metric="logloss", random_state=SEED, n_jobs=-1))])
    sv = ImbPipe([imp, ("sc", StandardScaler()), ("smote", SMOTE(random_state=SEED)), ("m", SVC(kernel="rbf", probability=True, random_state=SEED))])
    grids = {
        "Random Forest": (rf, {"m__max_depth": [None, 6, 10], "m__min_samples_leaf": [1, 3, 5], "m__max_features": ["sqrt", 0.5]}),
        "XGBoost": (xg, {"m__max_depth": [3, 4, 6], "m__learning_rate": [0.03, 0.1], "m__n_estimators": [150, 300], "m__subsample": [0.8, 1.0]}),
        "SVM": (sv, {"m__C": [0.5, 1, 5, 10], "m__gamma": ["scale", 0.01, 0.1]}),
    }
    return grids

def best_threshold(y, p):
    ts = np.linspace(0.05, 0.95, 91)
    return ts[int(np.argmax([f1_score(y, p >= t, zero_division=0) for t in ts]))]

def metrics(y, p, thr):
    yh = (p >= thr).astype(int)
    return dict(ROC_AUC=roc_auc_score(y, p), PR_AUC=average_precision_score(y, p), F1=f1_score(y, yh, zero_division=0),
                Recall=recall_score(y, yh, zero_division=0), Precision=precision_score(y, yh, zero_division=0), Accuracy=accuracy_score(y, yh))

def cv_scores(est, X, y, splits):
    out = []
    for tr, te in splits:
        m = _clone(est); m.fit(X.iloc[tr], y.iloc[tr]); p = m.predict_proba(X.iloc[te])[:, 1]
        if y.iloc[te].nunique() < 2: continue
        out.append((roc_auc_score(y.iloc[te], p), average_precision_score(y.iloc[te], p)))
    a = np.array(out); return a.mean(0), a.std(0, ddof=1) if len(a) > 1 else np.zeros(2)

def _clone(e):
    from sklearn.base import clone; return clone(e)

def boot_auc_diff(y, p1, p2, B=2000):
    rng = np.random.default_rng(SEED); y = np.asarray(y); d = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2: continue
        d.append(roc_auc_score(y[i], p1[i]) - roc_auc_score(y[i], p2[i]))
    d = np.array(d); return d.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5)

def main(a):
    os.makedirs(a.out, exist_ok=True)
    df = build_table(a.data); F = features(df)
    print(f"Observasi akhir: {len(df)} | prevalensi banjir: {df.banjir.mean():.3f} | fitur: {F}")
    pd.DataFrame({"observasi": [len(df)], "positif": [int(df.banjir.sum())], "prevalensi": [df.banjir.mean()]}).to_csv(f"{a.out}/prevalensi.csv", index=False)
    tr = df[df.tahun <= a.train_end].reset_index(drop=True); te = df[df.tahun > a.train_end].reset_index(drop=True)
    sets = {"dengan_2023": tr}
    if a.sens: sets["tanpa_2023"] = tr[tr.tahun != 2023].reset_index(drop=True)
    # kelompok blok wilayah (kedekatan geografis)
    reg = df.groupby("kabupaten_kota")[["lat", "lon"]].first()
    reg["blok"] = KMeans(5, random_state=SEED, n_init=10).fit_predict(reg[["lat", "lon"]])
    rows, cvrows, preds = [], [], {}
    for sname, T in sets.items():
        X, y = T[F], T["banjir"]
        skf = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y))
        grp = T["kabupaten_kota"].map(reg["blok"]); blk = list(GroupKFold(5).split(X, y, grp))
        for name, (est, grid) in models().items():
            rs = RandomizedSearchCV(est, grid, n_iter=min(a.n_iter, int(np.prod([len(v) for v in grid.values()]))), scoring="average_precision",
                                    cv=StratifiedKFold(5, shuffle=True, random_state=SEED), random_state=SEED, n_jobs=1)
            rs.fit(X, y); best = rs.best_estimator_
            m1, s1 = cv_scores(best, X, y, skf); m2, s2 = cv_scores(best, X, y, blk)
            oof = np.zeros(len(y))
            for t_, e_ in skf:
                m = _clone(best).fit(X.iloc[t_], y.iloc[t_]); oof[e_] = m.predict_proba(X.iloc[e_])[:, 1]
            thr = best_threshold(y, oof)
            best.fit(X, y); p = best.predict_proba(te[F])[:, 1]
            r = metrics(te["banjir"], p, thr); r.update(model=name, skenario=sname, ambang=thr, params=str(rs.best_params_)); rows.append(r)
            cvrows.append(dict(model=name, skenario=sname, CV_acak_AUC=f"{m1[0]:.3f} ± {s1[0]:.3f}", CV_acak_PRAUC=f"{m1[1]:.3f} ± {s1[1]:.3f}",
                               CV_blok_AUC=f"{m2[0]:.3f} ± {s2[0]:.3f}", CV_blok_PRAUC=f"{m2[1]:.3f} ± {s2[1]:.3f}"))
            if sname == "dengan_2023":
                preds[name] = p
                if name == "Random Forest":
                    pi = permutation_importance(best, te[F], te["banjir"], scoring="average_precision", n_repeats=20, random_state=SEED)
                    pd.DataFrame({"fitur": F, "importance": pi.importances_mean, "sd": pi.importances_std}).sort_values("importance", ascending=False).to_csv(f"{a.out}/permutation_importance_RF.csv", index=False)
        # baseline
        thr0 = 0.5
        pm = te["bulan_num"].isin(MUSIM).astype(float).values
        r = metrics(te["banjir"], pm, thr0); r.update(model="Baseline musiman", skenario=sname); rows.append(r)
        freq = tr.groupby("kabupaten_kota")["banjir"].mean()
        ph = te["kabupaten_kota"].map(freq).fillna(freq.mean()).values
        r = metrics(te["banjir"], ph, best_threshold(tr["banjir"], tr["kabupaten_kota"].map(freq).values)); r.update(model="Baseline historis", skenario=sname); rows.append(r)
    res = pd.DataFrame(rows); res.to_csv(f"{a.out}/tabel5_uji_temporal.csv", index=False)
    pd.DataFrame(cvrows).to_csv(f"{a.out}/cv_acak_dan_blok.csv", index=False)
    # uji signifikansi: model terbaik (AUC) vs lainnya
    main_ = res[(res.skenario == "dengan_2023") & res.model.isin(preds)].sort_values("ROC_AUC", ascending=False)
    top = main_.model.iloc[0]; sig = []
    for m in preds:
        if m != top:
            d, lo, hi = boot_auc_diff(te["banjir"], preds[top], preds[m]); sig.append(dict(model_terbaik=top, pembanding=m, selisih_AUC=d, CI95_low=lo, CI95_high=hi))
    pd.DataFrame(sig).to_csv(f"{a.out}/uji_bootstrap_AUC.csv", index=False)
    # peta risiko: model terbaik dilatih ulang pada semua data -> skor rata-rata per kab/kota -> 3 kelas (kuantil)
    est, grid = models()[top]; est.fit(df[F], df["banjir"])
    df["prob"] = est.predict_proba(df[F])[:, 1]
    rk = df.groupby("kabupaten_kota")["prob"].mean().rename("skor_risiko").reset_index()
    rk["kelas"] = pd.qcut(rk["skor_risiko"].rank(method="first"), 3, labels=["Rendah", "Sedang", "Tinggi"])
    rk.sort_values("skor_risiko", ascending=False).to_csv(f"{a.out}/peta_risiko_kabkota.csv", index=False)
    print(res[["model", "skenario", "ROC_AUC", "PR_AUC", "F1", "Recall", "Precision", "Accuracy"]].round(3).to_string(index=False))
    print("Selesai. Lihat folder:", a.out)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data"); ap.add_argument("--out", default="hasil")
    ap.add_argument("--train_end", type=int, default=2024); ap.add_argument("--n_iter", type=int, default=10)
    ap.add_argument("--sens", type=int, default=1, help="1 = jalankan uji sensitivitas tanpa 2023")
    main(ap.parse_args())
