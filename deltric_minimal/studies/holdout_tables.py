#!/usr/bin/env python3
"""Report tables for a ``holdout_benchmark.py`` run.

Reads ``results.csv`` and writes ``REPORT.md`` next to it plus one CSV per
table under ``tables/<filter>/``.

Method groups (never ranked against each other):

  no-k     deltric, hdbscan, umap_hdbscan, optics   -- the actual comparison
  with-k   kmeans, genie, birch                     -- given the oracle number
                                                       of groups; reported only
                                                       as a separate reference

Dataset filter: a dataset is dropped (from the tables only, nothing is
deleted) when no method of the filter's base reaches ARI > ``--floor``.
Both bases are reported:

  all      any of the 7 methods may clear the floor
  no_k     only a no-k method counts

Pairwise wins: for a pair (A, B) a dataset is skipped when both scores are
below ``--floor`` (both failed, nobody wins); otherwise the higher score
wins. Anomaly F1 uses the same rule on F1, over datasets with true
anomalies only.

Domains are by data modality. The text builders are not in this repo; the
split into 768-d sentence embeddings vs TF-IDF-100 follows d and
studies/DATASET_HUNT_2026-10-08.md.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

NO_K = ("deltric", "hdbscan", "umap_hdbscan", "optics")
WITH_K = ("kmeans", "genie", "birch")
ALL = NO_K + WITH_K
FILTERS = {"all": ALL, "no_k": NO_K}

_DOMAINS = {
    "images": "D2 D10 D46 D48 D50 D51 D52 D53",
    "text: sentence embedding (768-d)": "D55 D58 D59",
    "text: TF-IDF (100-d)": "D57 D60",
    "biology: expression (PCA-50)": "D62 D66 D67 D68 D69",
    "tabular (UCI/ODDS/ADBench)": "D4 D6 D7 D12 D13 D14 D15 D16 D17 D19 D20 D22 D23a D23b D24",
    "time series / sensors": "D29 D30 D34 D38 D88",
    "network": "D8 D9 D43 D44",
    "geospatial": "D70 D71 D72 D73 D74 D75",
    "finance": "D78 D81 D82",
    "astronomy": "D86 D87",
}
DOMAIN = {tag: dom for dom, tags in _DOMAINS.items() for tag in tags.split()}
DOMAIN_ORDER = list(_DOMAINS)


def tag(dataset: str) -> str:
    return dataset.split("_")[0]


def tag_key(dataset: str) -> tuple[int, str]:
    t = tag(dataset)[1:]
    digits = "".join(c for c in t if c.isdigit())
    return int(digits), t[len(digits):]


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------

def load(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    r = pd.read_csv(path)
    bad = r[r.status != "ok"]
    if len(bad):
        print(f"ignoring {len(bad)} non-ok tasks")
    r = r[r.status == "ok"]
    ari = r.pivot(index="dataset", columns="method", values="ari_all")
    # F1 is undefined (NaN) where the truth has no anomalies.
    f1 = r[r.n_true_anomaly > 0].pivot(index="dataset", columns="method", values="f1")
    info = r.groupby("dataset")[["n", "d", "k_true", "n_true_anomaly"]].first()
    missing = sorted(set(info.index.map(tag)) - set(DOMAIN))
    if missing:
        raise SystemExit(f"no domain for {missing}; add them to _DOMAINS")
    info["domain"] = info.index.map(lambda ds: DOMAIN[tag(ds)])
    order = sorted(info.index, key=lambda ds: (DOMAIN_ORDER.index(info.domain[ds]), tag_key(ds)))
    return ari.loc[order, list(ALL)], f1.reindex([d for d in order if d in f1.index])[list(ALL)], info.loc[order]


def filter_table(ari: pd.DataFrame, info: pd.DataFrame, floor: float) -> pd.DataFrame:
    rows = []
    for ds in ari.index:
        best_all, best_nok = ari.loc[ds].idxmax(), ari.loc[ds, list(NO_K)].idxmax()
        rows.append({
            "dataset": ds, "domain": info.domain[ds],
            "best_ari": ari.loc[ds, best_all], "best_method": best_all,
            "best_no_k_ari": ari.loc[ds, best_nok], "best_no_k_method": best_nok,
            "kept_all": bool(ari.loc[ds].max() > floor),
            "kept_no_k": bool(ari.loc[ds, list(NO_K)].max() > floor),
        })
    return pd.DataFrame(rows).set_index("dataset")


def with_summary(scores: pd.DataFrame, methods: tuple[str, ...]) -> pd.DataFrame:
    """Per-dataset scores plus mean / median / mean rank / #best rows."""
    s = scores[list(methods)]
    ranks = s.rank(axis=1, ascending=False, method="average")
    best = s.eq(s.max(axis=1), axis=0).sum()
    summary = pd.DataFrame([s.mean(), s.median(), ranks.mean(), best.astype(float)],
                           index=["**mean**", "**median**", "**mean rank**", "**#best**"])
    return pd.concat([s, summary])


def pairwise(scores: pd.DataFrame, methods: tuple[str, ...], floor: float):
    """Row-vs-column wins/losses/ties/skipped (both below floor)."""
    out = {k: pd.DataFrame(0, index=list(methods), columns=list(methods)) for k in ("W", "L", "T", "skip")}
    delta = pd.DataFrame(np.nan, index=list(methods), columns=list(methods))
    for a in methods:
        for b in methods:
            if a == b:
                continue
            x, y = scores[a], scores[b]
            valid = x.notna() & y.notna()
            both_low = valid & (x < floor) & (y < floor)
            cmp = valid & ~both_low
            out["W"].loc[a, b] = int((x[cmp] > y[cmp]).sum())
            out["L"].loc[a, b] = int((x[cmp] < y[cmp]).sum())
            out["T"].loc[a, b] = int((x[cmp] == y[cmp]).sum())
            out["skip"].loc[a, b] = int(both_low.sum())
            delta.loc[a, b] = float((x[cmp] - y[cmp]).mean()) if cmp.any() else np.nan
    return out, delta


def sign_test_p(w: int, l: int) -> float:
    """Two-sided exact binomial sign test, ties dropped."""
    n = w + l
    if n == 0:
        return float("nan")
    k = min(w, l)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def head_to_head(pw: dict, delta: pd.DataFrame, me: str = "deltric") -> pd.DataFrame:
    rows = []
    for other in pw["W"].columns:
        if other == me:
            continue
        w, l, t = pw["W"].loc[me, other], pw["L"].loc[me, other], pw["T"].loc[me, other]
        rows.append({"vs": other, "compared": w + l + t, "W": w, "L": l, "T": t,
                     "skipped (both < floor)": pw["skip"].loc[me, other],
                     "mean Δ (deltric − other)": delta.loc[me, other],
                     "sign-test p": sign_test_p(w, l)})
    return pd.DataFrame(rows).set_index("vs")


def domain_table(scores: pd.DataFrame, info: pd.DataFrame, floor: float) -> pd.DataFrame:
    rows = []
    for dom in DOMAIN_ORDER:
        s = scores[info.domain.reindex(scores.index) == dom][list(NO_K)]
        if s.empty:
            continue
        others = s.drop(columns="deltric").max(axis=1)
        cmp = ~((s.deltric < floor) & (others < floor))
        best = s.idxmax(axis=1)
        rows.append({
            "domain": dom, "n": len(s),
            **{m: s[m].mean() for m in NO_K},
            "deltric best (no-k)": f"{int((best[cmp] == 'deltric').sum())}/{int(cmp.sum())}",
            "deltric − best other (mean)": float((s.deltric - others)[cmp].mean()) if cmp.any() else np.nan,
            "datasets": " ".join(tag(ds) for ds in s.index),
        })
    return pd.DataFrame(rows).set_index("domain")


# ---------------------------------------------------------------------------
# markdown
# ---------------------------------------------------------------------------

def fmt(v, digits: int = 3) -> str:
    if isinstance(v, (bool, np.bool_)):
        return "✓" if v else "✗"
    if isinstance(v, (int, np.integer)):
        return str(v)
    if isinstance(v, (float, np.floating)):
        return "–" if math.isnan(v) else f"{v:.{digits}f}"
    return str(v)


def md(df: pd.DataFrame, bold_max_cols: tuple[str, ...] = (), index_name: str | None = None) -> str:
    """Markdown table; within ``bold_max_cols`` the row maximum is bolded."""
    cols = list(df.columns)
    head = [index_name or df.index.name or ""] + cols
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for i, idx in enumerate(df.index):
        best = None
        if bold_max_cols and not str(idx).startswith("**"):
            vals = df.iloc[i][list(bold_max_cols)].astype(float)
            best = vals.max() if vals.notna().any() else None
        cells = []
        for c in cols:
            v = df[c].iloc[i]  # per column, so int columns stay int
            s = str(int(v)) if idx == "**#best**" and isinstance(v, (float, np.floating)) else fmt(v)
            if best is not None and c in bold_max_cols and v == best:
                s = f"**{s}**"
            cells.append(s)
        lines.append("| " + " | ".join([str(idx)] + cells) + " |")
    return "\n".join(lines)


def md_pairwise(pw: dict) -> str:
    m = list(pw["W"].index)
    lines = ["| row vs col | " + " | ".join(m) + " |", "|" + "---|" * (len(m) + 1)]
    for a in m:
        cells = []
        for b in m:
            if a == b:
                cells.append("·")
                continue
            w, l, t = pw["W"].loc[a, b], pw["L"].loc[a, b], pw["T"].loc[a, b]
            cells.append(f"{w}–{l}" + (f" ({t}T)" if t else ""))
        lines.append(f"| **{a}** | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def with_domain(df: pd.DataFrame, info: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.insert(0, "domain", [info.domain.get(ds, "") for ds in out.index])
    return out


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------

def section(name: str, ari, f1, info, ft, floor, tdir: Path) -> list[str]:
    kept = ft.index[ft[f"kept_{name}"]]
    a, f = ari.loc[kept], f1.loc[f1.index.intersection(kept)]
    tdir.mkdir(parents=True, exist_ok=True)

    main = with_summary(a, NO_K)
    ref = with_summary(a, WITH_K)
    f1_main = with_summary(f, NO_K)
    pw_a, d_a = pairwise(a, NO_K, floor)
    pw_f, d_f = pairwise(f, NO_K, floor)
    h2h_a, h2h_f = head_to_head(pw_a, d_a), head_to_head(pw_f, d_f)
    dom_a, dom_f = domain_table(a, info, floor), domain_table(f, info, floor)

    main.to_csv(tdir / "ari_no_k.csv")
    ref.to_csv(tdir / "ari_with_k_reference.csv")
    f1_main.to_csv(tdir / "f1_no_k.csv")
    for key, frame in pw_a.items():
        frame.to_csv(tdir / f"pairwise_ari_{key}.csv")
    for key, frame in pw_f.items():
        frame.to_csv(tdir / f"pairwise_f1_{key}.csv")
    h2h_a.to_csv(tdir / "deltric_h2h_ari.csv")
    h2h_f.to_csv(tdir / "deltric_h2h_f1.csv")
    dom_a.to_csv(tdir / "domain_ari.csv")
    dom_f.to_csv(tdir / "domain_f1.csv")

    label = "any of the 7 methods" if name == "all" else "a no-k method (deltric/hdbscan/umap_hdbscan/optics)"
    return [
        f"## Filter `{name}`: kept if {label} has ARI > {floor}",
        f"{len(kept)} of {len(ft)} datasets kept. CSVs: `{tdir.relative_to(tdir.parents[1])}/`.",
        "",
        "### 1. Main comparison: ARI, methods without k",
        "Bold = best of the four on that dataset. Mean rank: 1 = best.",
        "",
        md(with_domain(main, info), bold_max_cols=NO_K, index_name="dataset"),
        "",
        "### 2. Reference only: ARI of methods given the oracle k",
        ("KMeans / Genie / Birch get the true number of groups (anomaly label counted as one group). "
        "This is a 'best case with k' and is **not** compared with the table above."),
        "",
        md(with_domain(ref, info), bold_max_cols=WITH_K, index_name="dataset"),
        "",
        "### 3. Pairwise wins, ARI (methods without k)",
        f"Cell = row wins–row losses vs column. A dataset is skipped for a pair when both are below ARI {floor}.",
        "",
        md_pairwise(pw_a),
        "",
        "DelTriC head-to-head (ARI):",
        "",
        md(h2h_a, index_name="vs"),
        "",
        "### 3b. Pairwise wins, anomaly F1 (methods without k, datasets with true anomalies)",
        f"Same rule on F1: skipped when both F1 < {floor}. {len(f)} datasets with anomalies in this filter.",
        "",
        md_pairwise(pw_f),
        "",
        "DelTriC head-to-head (F1):",
        "",
        md(h2h_f, index_name="vs"),
        "",
        "Mean / median anomaly F1:",
        "",
        md(f1_main.loc[["**mean**", "**median**", "**mean rank**", "**#best**"]], index_name=""),
        "",
        "### 4. By domain (methods without k)",
        ("Mean ARI per domain. 'deltric best' counts datasets where DelTriC is the top no-k method, "
        f"out of those where some no-k method reaches {floor}. "
        "'deltric − best other' is the mean gap to the best other no-k method on those datasets."),
        "",
        md(dom_a, bold_max_cols=NO_K),
        "",
        "Same by anomaly F1:",
        "",
        md(dom_f, bold_max_cols=NO_K),
        "",
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", type=Path, required=True, help="results.csv of holdout_benchmark.py")
    ap.add_argument("--floor", type=float, default=0.1)
    ap.add_argument("--name", help="run name in the report title (default: results.csv folder)")
    args = ap.parse_args()

    out = args.results.parent
    name = args.name or out.name
    ari, f1, info = load(args.results)
    ft = filter_table(ari, info, args.floor)
    (out / "tables").mkdir(exist_ok=True)
    ft.to_csv(out / "tables" / "dataset_filter.csv")

    removed = ft[~ft.kept_all | ~ft.kept_no_k]
    lines = [
        f"# Holdout benchmark tables ({name})",
        "",
        (f"Generated by `studies/holdout_tables.py --floor {args.floor}` from `results.csv` "
        f"({len(ari)} datasets × {len(ALL)} methods). ARI = `ari_all` (anomaly label −1 is one more group)."),
        "",
        "- **Methods without k** (compared): " + ", ".join(NO_K),
        "- **Methods given the oracle k** (reference only, never ranked against the above): " + ", ".join(WITH_K),
        "",
        "## 0. Dataset filter",
        (f"Datasets are dropped from the tables (not deleted) when no method clears ARI {args.floor}. "
        f"Base `all` keeps {int(ft.kept_all.sum())}, base `no_k` keeps {int(ft.kept_no_k.sum())}."),
        "",
        "Datasets dropped by at least one base:",
        "",
        md(removed, index_name="dataset"),
        "",
    ]
    for name in FILTERS:
        lines += section(name, ari, f1, info, ft, args.floor, out / "tables" / name)
    (out / "REPORT.md").write_text("\n".join(lines))
    print(f"wrote {out / 'REPORT.md'}")


if __name__ == "__main__":
    main()
