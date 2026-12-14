#!/usr/bin/env python3
"""Build the paper's train / holdout split table from stored scores.

    uv run --no-project --with pandas python studies/make_paper_split.py

Inputs (all in the repo):
  data/paper_split/candidate_baseline_scores.jsonl  local sets, studies/candidate_baselines.py
  data/paper_split/batch2_baselines_results.csv     D90-D111 baselines, Perun job 204616
  data/paper_split/train_candidates_results.csv     Perun dev sets, DelTriC + baselines, job 204940
  benchmarks/holdout_n50k/outputs/results.csv       holdout_n50k, DelTriC + baselines (commit 79a2278)
  results/full_analysis/metrics.csv                 DelTriC on local dev sets
  evolve/holdout_results, evolve/holdout2_results   DelTriC ("shipped" column) on laptop holdout / batch2

Solvability rule (fixed by the authors): a set is kept if ANY method reaches ari_all >= 0.2.
KMeans, Genie and Birch are given n_groups = number of distinct values of y, i.e. k_true + 1
when the set has anomalies (the anomaly group is handed to them). The table therefore also
reports the best score without those oracle methods and pass flags at 0.1 and 0.2 for both
rules, so the paper can show how membership depends on the rule.

Outputs: data/paper_split/split.csv and data/paper_split/sensitivity.md.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PS = ROOT / "data/paper_split"
ORACLE = ("kmeans", "genie", "birch")
NO_K = ("deltric", "hdbscan", "umap_hdbscan", "optics")
C = "candidates/colleague/"

# ----------------------------------------------------------------------------- selection
# (dataset, family, domain, kind, note). kind: real / synthetic (template text counts as synthetic).
TRAIN = [
    ("01_shapes_2d_compound_easy_3600_k6__anom10.npz", "own shapes v1", "2D non-convex + injected anomalies", "synthetic", ""),
    ("moons__d50__n2000__anom10.npz", "own moons", "high-d non-convex", "synthetic", ""),
    ("blobs_varied_density__d100__n2000__anom10.npz", "own blobs", "varied density, 100-d", "synthetic", ""),
    ("clusters_on_swiss_roll__d100__n2000__anom10.npz", "own manifolds", "clusters on a manifold", "synthetic", ""),
    ("10_v3_close_scurves_50d_5000_k6__anom10.npz", "own shapes v3", "close S-curves, 50-d", "synthetic", ""),
    ("other/chameleon_t7_10k.npz", "chameleon", "2D shapes + noise", "synthetic", ""),
    (C + "training/2d__graves__zigzag_outliers.npz", "graves", "2D + outliers", "synthetic", ""),
    ("61_h2mg_64_70.npz", "gagolews gKmg/hKmg", "Gaussian mixture, 64-d", "synthetic", ""),
    ("gaia_ngc_2516.npz", "gaia", "astronomy", "real", ""),
    ("testing/real_world/anuran_frogs.npz", "anuran", "bioacoustics", "real", ""),
    ("testing/real_world/dry_bean.npz", "dry bean", "tabular (imaging features)", "real", ""),
    ("testing/real_world/hcv.npz", "hcv", "medical tabular", "real", ""),
    ("digits.npz", "optdigits", "image 8x8", "real", ""),
    (C + "training/multidim__mnist__fashion.npz", "fashion-mnist", "image 784-d", "real", ""),
]
# Perun dev sets proposed for training (filled in from job 204940; each must pass the rule).
TRAIN_PERUN = [
    ("D45_usps", "usps", "image 16x16 digits", "real", "Perun dev"),
    ("D36_ecg5000", "ecg5000", "ECG time series", "real", "Perun dev"),
    ("D49_coil100", "coil-100", "object images 49152-d", "real", "Perun dev"),
    ("D54_20newsgroups_embedded", "20 newsgroups", "text embedding", "real", "Perun dev"),
    ("D25_gas_drift_batches", "gas sensor drift", "chemical sensor array", "real", "Perun dev"),
    ("D33_pamap2", "pamap2", "wearable activity", "real", "Perun dev"),
]

HOLDOUT = [
    *[(n, n.split("_", 1)[1], dm, "real", "") for n, dm in [
        ("D46_mnist_test", "image"), ("D22_landsat_full_uci146", "remote sensing tabular"),
        ("D14_breastw_wisconsin_original", "medical tabular"), ("D16_wine_cultivars", "chemistry tabular"),
        ("D24_dermatology", "medical tabular"), ("D30_hai", "ICS time series"),
        ("D34_daphnet", "wearable time series"), ("D53_orl_att", "image faces"),
        ("D55_reuters21578", "text embedding"), ("D58_dbpedia14", "text embedding"),
        ("D62_cellbench_10x_5cl", "scRNA"), ("D66_gtex_v8", "bulk RNA"), ("D67_allen_visp_alm", "scRNA"),
        ("D68_tabula_muris_droplet", "scRNA"), ("D69_tabula_sapiens_v2", "scRNA"),
        ("D70_nyc_taxi_2026_01", "geospatial"), ("D73_nyc_parking_violations", "geospatial"),
        ("D86_kepler_koi", "astronomy"), ("D88_wisdm_v11_actitracker", "wearable HAR")]],
    *[(n, n.split("_", 1)[1], dm, "real", "") for n, dm in [
        ("D90_cytof_levine32", "CyTOF"), ("D91_cytof_samusik_all", "CyTOF"), ("D95_hsi_salinas", "hyperspectral"),
        ("D96_hsi_pavia_university", "hyperspectral"), ("D102_tep_rieth", "process control"),
        ("D103_aps_scania", "truck sensor failures"), ("D107_oakland3d", "LiDAR point cloud"),
        ("D108_cicids2017", "network intrusion"), ("D99_medmnist_blood", "microscopy images")]],
    ("holdout/additional_anomaly/adbench_pageblocks.npz", "pageblocks", "document layout", "real", ""),
    ("holdout/additional_anomaly/adbench_stamps.npz", "stamps", "forensics tabular", "real", ""),
    ("holdout/extra/adbench_mvtec_wood.npz", "mvtec", "image embedding (industrial)", "real", ""),
    ("holdout/extra/adbench_skin.npz", "skin", "pixel colour", "real", ""),
    ("holdout/odds_shuttle.npz", "shuttle", "aerospace sensors", "real", ""),
    ("holdout/real_world/htru2.npz", "htru2", "radio astronomy", "real", ""),
    ("holdout/extra/isolet.npz", "isolet", "speech features", "real", ""),
    ("holdout/real_world/mice_protein.npz", "mice protein", "proteomics", "real", ""),
    ("holdout/real_world/sdss_colors.npz", "sdss", "astronomy photometry", "real", ""),
    ("holdout/extra/uci_har.npz", "uci har", "smartphone HAR", "real", ""),
    ("holdout/extra/sipu_unbalance_noise.npz", "sipu", "2D unbalanced + noise", "synthetic", ""),
    ("holdout/extra/fcps_target.npz", "fcps", "2D + outliers", "synthetic", ""),
    (C + "validation/curated_2d__sipu__compound.npz", "sipu", "2D mixed density", "synthetic", ""),
    (C + "validation/curated_2d__sipu__pathbased.npz", "sipu", "2D non-convex", "synthetic", ""),
    (C + "validation/synthetic_2d__sipu__spiral.npz", "sipu", "2D spirals", "synthetic", ""),
    (C + "validation/synthetic_multidim__fcps__atom.npz", "fcps", "3D nested", "synthetic", ""),
    (C + "validation/synthetic_multidim__fcps__chainlink.npz", "fcps", "3D linked rings", "synthetic", ""),
    (C + "training/2d__fcps__engytime.npz", "fcps", "2D overlapping Gaussians", "synthetic", ""),
    (C + "validation/synthetic_2d__wut__cross.npz", "wut", "2D crossing lines", "synthetic", ""),
    (C + "validation/synthetic_2d__wut__graph.npz", "wut", "2D graph-like", "synthetic", ""),
    (C + "validation/synthetic_multidim__wut__trapped_lovers.npz", "wut", "3D nested", "synthetic", ""),
]
RESERVE = [("D94_hsi_indian_pines", "hsi_indian_pines", "hyperspectral", "real", "3rd hyperspectral set")]
REMOVED = {  # removed after the blind review, with the reason
    "holdout/real_world/gaia_orion.npz": "same catalogue (J/A+A/673/A114) as train gaia_ngc_2516 and dev gaia_*",
    "holdout/other/chameleon_t4_8k.npz": "chameleon family: t7 in train, t5 in dev",
    "holdout/other/chameleon_t8_8k.npz": "chameleon family: t7 in train, t5 in dev",
    C + "validation/synthetic_multidim__g2mg__g2mg_128_60.npz": "sibling generator of h2mg (train/dev)",
    C + "validation/synthetic_multidim__g2mg__g2mg_32_30.npz": "sibling generator of h2mg (train/dev)",
    "blobs_large_2d_20c__anom10.npz": "train trimmed for Perun dev additions (2D blobs, kept 2D shapes)",
    "other/hdbscan.npz": "train trimmed for Perun dev additions (second 2D + noise set; chameleon_t7 kept)",
    "blobs_informative_subspace__d50__n2000__anom10.npz": "train trimmed (close to varied-density blobs)",
    "text_support_tickets__qwen3emb06b.npz": "train: template-generated text, replaced by D54 20 Newsgroups",
    "D41_kitsune (Perun dev, not added)": "passes only via oracle Genie; 84% of rows are labelled anomalies",
}

# ----------------------------------------------------------------------------- scores
def long_rows():
    """One row per (dataset, method) with ari_all, ari_real, f1, n_full, n_used, d, k, n_anom_used."""
    rows = []
    for line in (PS / "candidate_baseline_scores.jsonl").read_text().splitlines():
        r = json.loads(line)
        for m in ("kmeans", "genie", "birch", "hdbscan", "umap_hdbscan", "optics"):
            s = r.get(m)
            if isinstance(s, dict) and "ari_all" in s:
                rows.append(dict(dataset=r["dataset"], method=m, **s, n_full=r["n_full"], n_used=r["n_used"],
                                 d=r["d"], k=r["k"], n_anom_used=r["n_anom_used"], src="local baselines (n<=20k)"))
    for f, src in ((ROOT / "benchmarks/holdout_n50k/outputs/results.csv", "holdout_n50k 79a2278"),
                   (PS / "batch2_baselines_results.csv", "Perun job 204616"),
                   (PS / "train_candidates_results.csv", "Perun job 204940")):
        if not f.exists():
            continue
        t = pd.read_csv(f).query("status == 'ok'")
        for _, r in t.iterrows():
            rows.append(dict(dataset=r.dataset, method=r.method, ari_all=r.ari_all, ari_real=r.ari_real, f1=r.f1,
                             n_full=r.n_orig, n_used=r.n, d=r.d, k=r.k_true, n_anom_used=r.n_true_anomaly, src=src))
    # DelTriC for local dev sets and for the laptop holdout / batch2 (single provenance each)
    fa = pd.read_csv(ROOT / "results/full_analysis/metrics.csv")
    for _, r in fa.iterrows():
        for key in {r.dataset, r.dataset.replace("__", "/", 1) if r.dataset.startswith("other__") else r.dataset}:
            rows.append(dict(dataset=key, method="deltric", ari_all=r.deltric_ari_all, ari_real=r.deltric_ari_real,
                             f1=r.deltric_f1, src="results/full_analysis"))
    for f, src in ((ROOT / "evolve/holdout_results/per_dataset.csv", "evolve holdout compare, shipped"),
                   (ROOT / "evolve/holdout2_results/per_dataset.csv", "evolve holdout2 compare, shipped")):
        t = pd.read_csv(f)
        if "holdout2" in str(f):
            t = t[t.group == "batch2"]
        for _, r in t.iterrows():
            rows.append(dict(dataset=r.dataset, method="deltric", ari_all=r.ari_shipped, ari_real=np.nan,
                             f1=r.f1_shipped, src=src))
    return pd.DataFrame(rows)


def key_of(name: str) -> list[str]:
    """Names under which a selected dataset may appear in the score files."""
    stem = name[:-4] if name.endswith(".npz") else name
    base = stem.split("/")[-1]
    return [name, stem, base, stem.replace("/", "__")]


def build():
    L = long_rows()
    out = []
    for split, items in (("train", TRAIN + TRAIN_PERUN), ("holdout", HOLDOUT), ("reserve", RESERVE)):
        for name, family, domain, kind, note in items:
            keys = key_of(name)
            s = L[L.dataset.isin(keys)]
            base = s[s.method != "deltric"]
            if base.empty:
                raise SystemExit(f"no baseline scores for {name}")
            info = base.iloc[0]
            per = s.groupby("method")[["ari_all", "ari_real", "f1"]].max()
            nok = per.loc[per.index.isin(NO_K), "ari_all"]
            rate = info.n_anom_used / info.n_used
            k = int(info.k)
            if info.n_anom_used == 0:
                stratum = "clustering only"
            elif rate >= 0.25:
                stratum = "non-rare anomaly class (>=25%)"
            elif k == 1:
                stratum = "anomaly vs normal (k=1)"
            else:
                stratum = "clusters + rare anomalies"
            dl = per.ari_all.get("deltric", np.nan)
            out.append(dict(
                split=split, dataset=name, kind=kind, domain=domain, family=family, stratum=stratum,
                n_full=int(info.n_full), n_used=int(info.n_used), d=int(info.d), k=k,
                n_anom_used=int(info.n_anom_used), anomaly_rate=round(rate, 4),
                best_ari_all=round(per.ari_all.max(), 3), best_method=per.ari_all.idxmax(),
                best_ari_all_no_oracle=round(nok.max(), 3) if len(nok) else np.nan,
                best_method_no_oracle=nok.idxmax() if len(nok.dropna()) else "",
                # ari_real is degenerate with one true cluster (k=1): left blank
                best_ari_real=round(per.ari_real.max(), 3) if k > 1 else np.nan, best_f1=round(per.f1.max(), 3),
                deltric_ari_all=round(dl, 3) if pd.notna(dl) else np.nan,
                deltric_source=", ".join(sorted(set(s[s.method == "deltric"].src))),
                baseline_source=", ".join(sorted(set(base.src))),
                note=note))
    df = pd.DataFrame(out)
    for thr in (0.2, 0.1):
        df[f"pass_any_{thr}"] = df.best_ari_all >= thr
        df[f"pass_no_oracle_{thr}"] = df.best_ari_all_no_oracle >= thr
    return df


def sensitivity(df: pd.DataFrame) -> str:
    lines = ["# Paper split: summary and filter sensitivity", "",
             "Generated by `studies/make_paper_split.py`. Rule in force: any method >= 0.2 "
             "(oracle methods KMeans/Genie/Birch get k_true + 1 groups when anomalies are present).", ""]
    for split in ("train", "holdout"):
        x = df[df.split == split]
        lines += [f"## {split}: {len(x)} sets", "",
                  f"- real {sum(x.kind == 'real')}, synthetic {sum(x.kind == 'synthetic')}; "
                  f"with anomalies {sum(x.n_anom_used > 0)}; median anomaly rate (sets with anomalies) "
                  f"{x[x.n_anom_used > 0].anomaly_rate.median():.3f}",
                  f"- median n_full {int(x.n_full.median())}; d: <=3 {sum(x.d <= 3)}, 4-20 {sum((x.d > 3) & (x.d <= 20))}, "
                  f"21-100 {sum((x.d > 20) & (x.d <= 100))}, >100 {sum(x.d > 100)}",
                  f"- best ARI median {x.best_ari_all.median():.2f}; sets at >= 0.95: {sum(x.best_ari_all >= 0.95)}", "",
                  "| stratum | sets |", "|---|---|"]
        lines += [f"| {k} | {v} |" for k, v in x.stratum.value_counts().items()]
        lines += ["", "| rule | 0.2 | 0.1 |", "|---|---|---|",
                  f"| any method (incl. oracle k+1) | {int(x['pass_any_0.2'].sum())} | {int(x['pass_any_0.1'].sum())} |",
                  f"| no oracle methods | {int(x['pass_no_oracle_0.2'].sum())} | {int(x['pass_no_oracle_0.1'].sum())} |", ""]
        drop = x[~x["pass_no_oracle_0.2"]]
        if len(drop):
            lines += [f"Sets that pass only through an oracle-k method at 0.2 ({len(drop)}): "
                      + ", ".join(f"`{d}` ({b:.2f} via {m}; no-oracle {o:.2f})" for d, b, m, o in
                                  zip(drop.dataset, drop.best_ari_all, drop.best_method,
                                      drop.best_ari_all_no_oracle.fillna(np.nan))), ""]
    lines += ["## Removed after the blind review", "", "| dataset | reason |", "|---|---|"]
    lines += [f"| `{k}` | {v} |" for k, v in REMOVED.items()]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    df = build()
    bad = df[(df.split != "reserve") & ~df["pass_any_0.2"]]
    if len(bad):
        print("WARNING: selected sets failing the rule:\n", bad[["split", "dataset", "best_ari_all"]])
    df.to_csv(PS / "split.csv", index=False)
    (PS / "sensitivity.md").write_text(sensitivity(df))
    print((PS / "sensitivity.md").read_text())
