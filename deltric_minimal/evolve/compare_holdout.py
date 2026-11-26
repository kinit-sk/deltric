#!/usr/bin/env python3
"""One-shot holdout comparison: no reassignment vs. shipped stage vs. evolved program.

All three are scored on the same frozen stage inputs (``EVOLVE_CACHE``, default
``evolve/cache_holdout``) with the evaluator's own objective, so the numbers are
directly comparable with the dev scores:

  none      the stage input (outliers stay -1); objective 0 by definition
  shipped   production ``_assign_anomalies_cost_gate`` output saved by build_cache.py
  evolved   PROGRAM run through runner.py (sandbox + contract checks as in evolution)

The seed program is also run once to confirm it reproduces ``shipped`` bit-exactly
on every holdout dataset (a check that the cache and the stage code agree).

Score each candidate on the holdout once. Do not tune on these numbers.

``COMPARE_OUT`` sets the results folder (default ``evolve/holdout_results``).

Usage (from deltric_minimal/):
    EVOLVE_CACHE=evolve/cache_holdout .venv/bin/python evolve/compare_holdout.py evolve/winner_9d37c75c.py
    EVOLVE_CACHE=evolve/cache_holdout2 COMPARE_OUT=evolve/holdout2_results \
        .venv/bin/python evolve/compare_holdout.py evolve/winner_9d37c75c.py
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

EVOLVE_DIR = Path(__file__).resolve().parent
# Absolute: runner.py is started in a temporary working directory.
os.environ["EVOLVE_CACHE"] = str(Path(os.environ.get("EVOLVE_CACHE", EVOLVE_DIR / "cache_holdout")).resolve())
sys.path.insert(0, str(EVOLVE_DIR))
import evaluator as ev  # noqa: E402
from sklearn.metrics import adjusted_rand_score, f1_score, precision_score, recall_score  # noqa: E402

METHODS = ("none", "shipped", "evolved")


# Named holdout batches get their own group; everything else is the original holdout.
BATCHES = ("extra", "n50k", "batch2")


def group_of(root: str) -> str:
    for b in BATCHES:
        if root.startswith(f"data/holdout/{b}"):
            return b
    return "original"


def per_dataset(row: dict, pred: np.ndarray) -> dict:
    predicted = pred < 0
    return dict(
        f1=float(f1_score(row["true_anomaly"], predicted, zero_division=0)),
        ari=float(adjusted_rand_score(row["y"], pred)),
        precision=float(precision_score(row["true_anomaly"], predicted, zero_division=0)),
        recall=float(recall_score(row["true_anomaly"], predicted, zero_division=0)),
        claims=int(row["n_outliers_in"] - predicted.sum()),
    )


def group_scores(rows, split_a, buckets, results, idx) -> dict:
    """Evaluator objective restricted to the datasets in ``idx``."""
    out = {}
    for m in METHODS:
        f1_d = np.array([results[i][m]["f1"] - results[i]["none"]["f1"] for i in idx])
        ari_d = np.array([results[i][m]["ari"] - results[i]["none"]["ari"] for i in idx])
        b = buckets[idx]
        a = split_a[idx]
        s_all = ev._robust_score(f1_d, ari_d, b)
        s_a = ev._robust_score(f1_d[a], ari_d[a], b[a]) if a.any() else float("nan")
        s_b = ev._robust_score(f1_d[~a], ari_d[~a], b[~a]) if (~a).any() else float("nan")
        out[m] = dict(
            objective=float(s_all - ev.SPLIT_DISAGREEMENT_WEIGHT * abs(s_a - s_b)),
            s_all=float(s_all),
            mean_f1=float(np.mean([results[i][m]["f1"] for i in idx])),
            mean_ari=float(np.mean([results[i][m]["ari"] for i in idx])),
            mean_precision=float(np.mean([results[i][m]["precision"] for i in idx])),
            mean_recall=float(np.mean([results[i][m]["recall"] for i in idx])),
            mean_claims=float(np.mean([results[i][m]["claims"] for i in idx])),
        )
    d = np.array([results[i]["evolved"]["f1"] - results[i]["shipped"]["f1"] for i in idx])
    out["evolved_vs_shipped_f1"] = dict(
        wins=int((d > ev.DEADBAND).sum()), losses=int((d < -ev.DEADBAND).sum()),
        ties=int((np.abs(d) <= ev.DEADBAND).sum()), n=len(idx))
    return out


def main() -> None:
    program = Path(sys.argv[1] if len(sys.argv) > 1 else EVOLVE_DIR / "winner_9d37c75c.py").resolve()
    out_dir = Path(os.environ.get("COMPARE_OUT", EVOLVE_DIR / "holdout_results")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    st = ev._state()
    rows, names = st["rows"], st["names"]
    manifest = {e["name"]: e for e in json.loads((ev.CACHE / "manifest.json").read_text())["datasets"]}
    groups = np.array([group_of(manifest[n]["root"]) for n in names])
    print(f"cache {ev.CACHE}: {len(rows)} datasets ("
          + ", ".join(f"{(groups == g).sum()} {g}" for g in sorted(set(groups))) + ")")

    # Seed must reproduce the shipped output exactly.
    seed_preds, _, seed_err, _ = ev._run_candidate(str(ev.SEED_PROGRAM), names)
    if seed_err:
        raise SystemExit(f"seed program failed: {seed_err}")
    mismatch = [r["name"] for r in rows if not np.array_equal(seed_preds[r["name"]], r["shipped"])]
    print(f"seed reproduces shipped: {len(rows) - len(mismatch)}/{len(rows)}"
          + (f"  MISMATCH: {mismatch}" if mismatch else ""))

    # Evolved program through the full evaluator (sandbox, contract, runtime).
    full = ev._evaluate(str(program))
    if not full["metrics"].get("valid"):
        raise SystemExit(f"evolved program invalid on holdout: {full['artifacts']}")
    evo_preds, seconds, _, _ = ev._run_candidate(str(program), names)

    results = []
    for r in rows:
        results.append({
            "none": per_dataset(r, r["labels"]),
            "shipped": per_dataset(r, r["shipped"]),
            "evolved": per_dataset(r, evo_preds[r["name"]]),
        })

    summary = {
        "program": str(program.relative_to(EVOLVE_DIR.parent)),
        "cache": str(ev.CACHE),
        "seed_matches_shipped": len(mismatch) == 0,
        "evaluator_metrics": full["metrics"],
        "groups": {},
    }
    for label, mask in [("all", np.ones(len(rows), bool))] + [(g, groups == g) for g in sorted(set(groups))]:
        if not mask.any():
            continue
        summary["groups"][label] = group_scores(rows, st["split_a"], st["buckets"], results,
                                                np.flatnonzero(mask))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    with (out_dir / "per_dataset.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "group", "d", "k", "n", "n_true_anomaly", "n_outliers_in",
                    *[f"f1_{m}" for m in METHODS], *[f"ari_{m}" for m in METHODS],
                    "claims_shipped", "claims_evolved", "evolved_seconds"])
        for r, res, g in zip(rows, results, groups):
            w.writerow([r["name"], g, r["d"], r["k"], len(r["y"]), int(r["true_anomaly"].sum()),
                        r["n_outliers_in"], *[f"{res[m]['f1']:.4f}" for m in METHODS],
                        *[f"{res[m]['ari']:.4f}" for m in METHODS], res["shipped"]["claims"],
                        res["evolved"]["claims"], f"{seconds.get(r['name'], float('nan')):.2f}"])

    # Console report.
    for label, g in summary["groups"].items():
        wl = g["evolved_vs_shipped_f1"]
        print(f"\n== {label} (n={wl['n']})")
        print(f"{'':9s} {'objective':>9s} {'F1':>6s} {'ARI':>6s} {'prec':>6s} {'recall':>6s} {'claims':>7s}")
        for m in METHODS:
            s = g[m]
            print(f"{m:9s} {s['objective']:+9.4f} {s['mean_f1']:6.3f} {s['mean_ari']:6.3f} "
                  f"{s['mean_precision']:6.3f} {s['mean_recall']:6.3f} {s['mean_claims']:7.1f}")
        print(f"evolved vs shipped, per-dataset F1 (deadband {ev.DEADBAND}): "
              f"{wl['wins']} wins, {wl['losses']} losses, {wl['ties']} ties")
    print(f"\n{'dataset':38s} {'grp':5s} {'d':>4s} | {'F1 none':>7s} {'shipped':>7s} {'evolved':>7s} | "
          f"{'ARI none':>8s} {'shipped':>7s} {'evolved':>7s}")
    for r, res, g in sorted(zip(rows, results, groups), key=lambda t: (t[2], t[0]["name"])):
        print(f"{r['name']:38s} {g[:5]:5s} {r['d']:4d} | {res['none']['f1']:7.3f} "
              f"{res['shipped']['f1']:7.3f} {res['evolved']['f1']:7.3f} | {res['none']['ari']:8.3f} "
              f"{res['shipped']['ari']:7.3f} {res['evolved']['ari']:7.3f}")
    print(f"\nwrote {out_dir}/summary.json and per_dataset.csv")


if __name__ == "__main__":
    main()
