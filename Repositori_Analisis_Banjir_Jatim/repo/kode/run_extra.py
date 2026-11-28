"""Analisis tambahan (memakai fungsi run_pipeline.py): multi-seed, rolling-origin, uji vs baseline, peta out-of-fold."""
import sys, os, argparse, numpy as np, pandas as pd
import run_pipeline as rp
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.base import clone
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.stats import spearmanr

def fit_model(name, T, F, seed, n_iter=10):
    rp.SEED = seed
    est, grid = rp.models()[name]
    X, y = T[F], T["banjir"]
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    rs = RandomizedSearchCV(est, grid, n_iter=n_iter, scoring="average_precision", cv=cv, random_state=seed, n_jobs=1).fit(X, y)
    best = rs.best_estimator_
    oof = np.zeros(len(y))
    for t_, e_ in cv.split(X, y):
        m = clone(best).fit(X.iloc[t_], y.iloc[t_]); oof[e_] = m.predict_proba(X.iloc[e_])[:, 1]
    thr = rp.best_threshold(y, oof); best.fit(X, y)
    return best, thr, rs.best_params_

def baselines(tr, te):
    pm = te["bulan_num"].isin(rp.MUSIM).astype(float).values
    freq = tr.groupby("kabupaten_kota")["banjir"].mean()
    ph = te["kabupaten_kota"].map(freq).fillna(freq.mean()).values
    thr_h = rp.best_threshold(tr["banjir"], tr["kabupaten_kota"].map(freq).values)
    return {"Baseline musiman": (pm, 0.5), "Baseline historis": (ph, thr_h)}

def main(a):
    os.makedirs(a.out, exist_ok=True)
    df = rp.build_table(a.data); F = rp.features(df)
    tr = df[df.tahun <= 2024].reset_index(drop=True); te = df[df.tahun == 2025].reset_index(drop=True)
    # A. multi-seed
    rows, preds42 = [], {}
    for seed in a.seeds:
        for name in ["Random Forest", "XGBoost", "SVM"]:
            best, thr, bp = fit_model(name, tr, F, seed, a.n_iter)
            p = best.predict_proba(te[F])[:, 1]; r = rp.metrics(te["banjir"], p, thr)
            r.update(seed=seed, model=name, ambang=thr, params=str(bp)); rows.append(r)
            if seed == 42: preds42[name] = p
        print("seed", seed, "selesai", flush=True)
    ms = pd.DataFrame(rows); ms.to_csv(f"{a.out}/multiseed_uji_temporal.csv", index=False)
    print(ms.groupby("model")[["ROC_AUC", "PR_AUC", "F1", "Recall", "Precision", "Accuracy"]].agg(["mean", "std"]).round(3).to_string(), flush=True)
    # B. uji vs baseline (seed 42)
    rp.SEED = 42; bl = baselines(tr, te); out = []
    for m, p in preds42.items():
        for b, (pb, _) in bl.items():
            d, lo, hi = rp.boot_auc_diff(te["banjir"], p, pb); out.append(dict(model=m, pembanding=b, selisih_AUC=d, CI95_low=lo, CI95_high=hi))
    # antar model (seed 42)
    ranks = ms[ms.seed == 42].sort_values("ROC_AUC", ascending=False).model.tolist(); top = ranks[0]
    for m in ranks[1:]:
        d, lo, hi = rp.boot_auc_diff(te["banjir"], preds42[top], preds42[m]); out.append(dict(model=top, pembanding=m, selisih_AUC=d, CI95_low=lo, CI95_high=hi))
    pd.DataFrame(out).to_csv(f"{a.out}/uji_bootstrap_lengkap.csv", index=False); print(pd.DataFrame(out).round(3).to_string(), flush=True)
    # C. rolling-origin (seed 42)
    ro = []
    for yr in [2023, 2024, 2025]:
        T = df[df.tahun < yr].reset_index(drop=True); E = df[df.tahun == yr].reset_index(drop=True)
        for name in ["Random Forest", "XGBoost", "SVM"]:
            best, thr, _ = fit_model(name, T, F, 42, a.n_iter); p = best.predict_proba(E[F])[:, 1]
            r = rp.metrics(E["banjir"], p, thr); r.update(tahun_uji=yr, model=name, n_uji=len(E), prevalensi_uji=E.banjir.mean()); ro.append(r)
        for b, (pb, thb) in baselines(T, E).items():
            r = rp.metrics(E["banjir"], pb, thb); r.update(tahun_uji=yr, model=b, n_uji=len(E), prevalensi_uji=E.banjir.mean()); ro.append(r)
        print("rolling", yr, flush=True)
    ro = pd.DataFrame(ro); ro.to_csv(f"{a.out}/rolling_origin.csv", index=False); print(ro[["tahun_uji", "model", "ROC_AUC", "PR_AUC", "F1", "prevalensi_uji"]].round(3).to_string(), flush=True)
    # D. peta berbasis prediksi out-of-fold (XGBoost dituning, seluruh data)
    best, thr, bp = fit_model("XGBoost", df, F, 42, a.n_iter)
    X, y = df[F], df["banjir"]; oof = np.zeros(len(y))
    for t_, e_ in StratifiedKFold(5, shuffle=True, random_state=42).split(X, y):
        oof[e_] = clone(best).fit(X.iloc[t_], y.iloc[t_]).predict_proba(X.iloc[e_])[:, 1]
    df["prob_oof"] = oof; print("AUC OOF seluruh data:", round(roc_auc_score(y, oof), 3), "PR-AUC:", round(average_precision_score(y, oof), 3), "params:", bp)
    rk = df.groupby("kabupaten_kota")["prob_oof"].mean().rename("skor_bahaya").reset_index()
    rk["kelas"] = pd.qcut(rk["skor_bahaya"].rank(method="first"), 3, labels=["Rendah", "Sedang", "Tinggi"])
    freq = df.groupby("kabupaten_kota")["banjir"].mean().rename("frekuensi_bulan_banjir").reset_index(); rk = rk.merge(freq, on="kabupaten_kota")
    rk.sort_values("skor_bahaya", ascending=False).to_csv(f"{a.out}/peta_bahaya_oof.csv", index=False)
    print("Spearman skor vs frekuensi historis:", round(spearmanr(rk.skor_bahaya, rk.frekuensi_bulan_banjir)[0], 3))
    print(rk.sort_values("skor_bahaya", ascending=False).round(3).to_string(index=False))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data"); ap.add_argument("--out"); ap.add_argument("--n_iter", type=int, default=10)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 2, 3, 4, 5, 6, 7]); main(ap.parse_args())
