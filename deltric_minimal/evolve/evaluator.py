"""OpenEvolve evaluator for DelTriC's outlier-reassignment stage.

``evaluate(program_path)`` runs the candidate over the frozen dev cache (built
by build_cache.py) in a separate process, then scores its predictions here.

Objective: the same robust objective as studies/anomaly_cost_gate_optuna.py.
  * per-dataset deltas of anomaly F1 and ARI (ARI with -1 kept as its own
    label) against *no reassignment* (the stage input), so datasets the stage
    leaves alone contribute 0;
  * F1 deltas inside a +-0.02 deadband count as 0 (single-UMAP-seed noise);
  * deltas are averaged within dimensionality buckets, and the score is
    0.5 * mean bucket + 0.5 * mean of the worst quarter of buckets;
  * ARI enters only as a one-sided floor: mean ARI delta < 0 is subtracted;
  * the alternating A/B dataset split enters as a disagreement penalty:
    objective = S(all) - 0.5 * |S(A) - S(B)|.
One adaptation: the Optuna cache had five distinct d values, this one has ~30
(real datasets each have their own d), so buckets are d *ranges*.

Hard rules (violations score INVALID_SCORE): a candidate may only relabel -1
points, only to an existing cluster id, must return one int per point, must not
crash on any dataset, and must not touch files, processes or the import system.

Environment:
  EVOLVE_CACHE          cache folder (default evolve/cache)
  EVOLVE_EVAL_WORKERS   processes per evaluation (default 4)
  EVOLVE_RUN_TIMEOUT    seconds per evaluation (default 900)
  EVOLVE_RUNTIME_BUDGET summed per-dataset seconds before a runtime penalty
                        (default: 4x the shipped stage, measured on first use)
"""

from __future__ import annotations

import ast
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_rand_score, f1_score, precision_score, recall_score

EVOLVE_DIR = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("EVOLVE_CACHE", EVOLVE_DIR / "cache"))
WORKERS = int(os.environ.get("EVOLVE_EVAL_WORKERS", "4"))
RUN_TIMEOUT = int(os.environ.get("EVOLVE_RUN_TIMEOUT", "900"))
SEED_PROGRAM = EVOLVE_DIR / "initial_program.py"

# Same constants as studies/anomaly_cost_gate_optuna.py.
DEADBAND = 0.02
WORST_FRACTION = 0.25
ARI_PENALTY_WEIGHT = 1.0
SPLIT_DISAGREEMENT_WEIGHT = 0.5

D_BUCKETS = ((2, 2, "d=2"), (3, 9, "d3-9"), (10, 29, "d10-29"), (30, 79, "d30-79"),
             (80, 10**9, "d80+"))
INVALID_SCORE = -1.0
RUNTIME_BUDGET_FACTOR = 4.0
RUNTIME_PENALTY = 0.02  # per doubling beyond the budget

ALLOWED_IMPORTS = {"numpy", "heapq", "math", "collections", "itertools", "functools",
                   "bisect", "scipy", "sklearn", "numba", "typing", "__future__",
                   "dataclasses", "operator"}
BANNED_NAMES = {"open", "eval", "exec", "compile", "__import__", "globals", "locals",
                "vars", "breakpoint", "input", "__file__", "__builtins__", "__loader__",
                "__spec__", "load", "loadtxt", "genfromtxt", "fromfile", "tofile", "save",
                "savez", "savez_compressed", "savetxt", "memmap", "DataSource"}


# ---------------------------------------------------------------------------
# static checks
# ---------------------------------------------------------------------------

def static_check(source: str) -> str | None:
    """Return a reason string if the candidate breaks the sandbox rules."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return f"syntax error: {exc}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots = [alias.name.split(".")[0] for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            roots = [(node.module or "").split(".")[0]]
        else:
            roots = []
        for root in roots:
            if root not in ALLOWED_IMPORTS:
                return f"import of '{root}' is not allowed (allowed: {sorted(ALLOWED_IMPORTS)})"
        name = (node.id if isinstance(node, ast.Name)
                else node.attr if isinstance(node, ast.Attribute) else None)
        if name in BANNED_NAMES:
            return f"use of '{name}' is not allowed (no file, process or introspection access)"
    if "def reassign_outliers" not in source:
        return "reassign_outliers() was removed"
    return None


# ---------------------------------------------------------------------------
# cached ground truth and references
# ---------------------------------------------------------------------------

_STATE: dict = {}


def _bucket(d: int) -> str:
    for lo, hi, label in D_BUCKETS:
        if lo <= d <= hi:
            return label
    raise ValueError(d)


def _state() -> dict:
    if _STATE:
        return _STATE
    manifest = json.loads((CACHE / "manifest.json").read_text())
    names = sorted(e["name"] for e in manifest["datasets"])
    rows = []
    for name in names:
        with np.load(CACHE / "truth" / f"{name}.npz", allow_pickle=False) as t:
            y, shipped, d = t["y"].astype(np.int64), t["shipped"].astype(np.int64), int(t["d"])
        with np.load(CACHE / "inputs" / f"{name}.npz", allow_pickle=False) as i:
            labels = i["labels"].astype(np.int64)
        true_anomaly = y < 0
        rows.append(dict(
            name=name, d=d, bucket=_bucket(d), y=y, labels=labels,
            true_anomaly=true_anomaly, shipped=shipped,
            k=int(labels.max()) + 1 if (labels >= 0).any() else 0,
            n_outliers_in=int((labels < 0).sum()),
            base_f1=f1_score(true_anomaly, labels < 0, zero_division=0),
            base_ari=float(adjusted_rand_score(y, labels)),
        ))
    _STATE.update(names=names, rows=rows,
                  split_a=np.array([i % 2 == 0 for i in range(len(rows))]),
                  buckets=np.array([r["bucket"] for r in rows]))
    _STATE["shipped_scores"] = _score([r["shipped"] for r in rows])
    return _STATE


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------

def _robust_score(f1_deltas, ari_deltas, buckets) -> float:
    """studies/anomaly_cost_gate_optuna.py::_robust_score with d-range buckets."""
    if len(f1_deltas) == 0:
        return float("nan")
    tilde = np.sign(f1_deltas) * np.maximum(0.0, np.abs(f1_deltas) - DEADBAND)
    bucket_means = np.array(sorted(
        float(tilde[buckets == b].mean()) for b in sorted(set(buckets.tolist()))))
    n_worst = max(1, math.ceil(WORST_FRACTION * len(bucket_means)))
    return (0.5 * bucket_means.mean() + 0.5 * bucket_means[:n_worst].mean()
            - ARI_PENALTY_WEIGHT * max(0.0, -float(ari_deltas.mean())))


def _score(predictions: list[np.ndarray]) -> dict:
    st = _STATE
    rows = st["rows"]
    per = []
    for row, pred in zip(rows, predictions):
        predicted = pred < 0
        f1 = f1_score(row["true_anomaly"], predicted, zero_division=0)
        ari = float(adjusted_rand_score(row["y"], pred))
        per.append(dict(
            f1=f1, ari=ari, f1_delta=f1 - row["base_f1"], ari_delta=ari - row["base_ari"],
            precision=precision_score(row["true_anomaly"], predicted, zero_division=0),
            recall=recall_score(row["true_anomaly"], predicted, zero_division=0),
            claims=int(row["n_outliers_in"] - predicted.sum()),
            claim_rate=(row["n_outliers_in"] - predicted.sum()) / max(row["n_outliers_in"], 1),
        ))
    f1_d = np.array([p["f1_delta"] for p in per])
    ari_d = np.array([p["ari_delta"] for p in per])
    a, b, buckets = st["split_a"], ~st["split_a"], st["buckets"]
    s_all = _robust_score(f1_d, ari_d, buckets)
    s_a = _robust_score(f1_d[a], ari_d[a], buckets[a])
    s_b = _robust_score(f1_d[b], ari_d[b], buckets[b])
    return dict(
        per=per, s_all=s_all, s_a=s_a, s_b=s_b,
        objective=s_all - SPLIT_DISAGREEMENT_WEIGHT * abs(s_a - s_b),
        mean_f1=float(np.mean([p["f1"] for p in per])),
        mean_ari=float(np.mean([p["ari"] for p in per])),
        mean_f1_delta=float(f1_d.mean()), mean_ari_delta=float(ari_d.mean()),
        precision=float(np.mean([p["precision"] for p in per])),
        recall=float(np.mean([p["recall"] for p in per])),
        claim_rate=float(np.mean([p["claim_rate"] for p in per])),
    )


def _bucket_table(scores: dict, shipped: dict) -> str:
    rows, buckets = _STATE["rows"], _STATE["buckets"]
    lines = ["bucket   n  | this: dF1    dARI   claims | shipped: dF1   dARI   claims",
             "(deltas vs. no reassignment; claims = mean points relabelled per dataset)"]
    for _, _, label in D_BUCKETS:
        idx = np.flatnonzero(buckets == label)
        if not len(idx):
            continue

        def m(s, key):
            return float(np.mean([s["per"][i][key] for i in idx]))
        lines.append(
            f"{label:7s} {len(idx):3d} | {m(scores, 'f1_delta'):+.3f} {m(scores, 'ari_delta'):+.3f} "
            f"{m(scores, 'claims'):7.1f} | {m(shipped, 'f1_delta'):+.3f} "
            f"{m(shipped, 'ari_delta'):+.3f} {m(shipped, 'claims'):7.1f}")
    diffs = sorted(((scores["per"][i]["f1_delta"] - shipped["per"][i]["f1_delta"], i)
                    for i in range(len(rows))))
    fmt = lambda pair: (f"  {rows[pair[1]]['name']} (d={rows[pair[1]]['d']}): "
                        f"F1 {scores['per'][pair[1]]['f1']:.3f} vs shipped "
                        f"{shipped['per'][pair[1]]['f1']:.3f}")
    lines.append("largest F1 losses vs shipped:")
    lines += [fmt(p) for p in diffs[:5] if p[0] < 0]
    lines.append("largest F1 gains vs shipped:")
    lines += [fmt(p) for p in diffs[::-1][:5] if p[0] > 0]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# running a candidate
# ---------------------------------------------------------------------------

def _run_candidate(program_path: str, names: list[str]) -> tuple[dict, dict, dict, float]:
    with tempfile.TemporaryDirectory(prefix="evolve_eval_") as tmp:
        tmp = Path(tmp)
        (tmp / "names.json").write_text(json.dumps(names))
        out = tmp / "pred.npz"
        started = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, str(EVOLVE_DIR / "runner.py"), str(program_path),
             str(CACHE / "inputs"), str(tmp / "names.json"), str(out),
             "--workers", str(WORKERS)],
            capture_output=True, text=True, timeout=RUN_TIMEOUT, cwd=tmp,
        )
        wall = time.perf_counter() - started
        if proc.returncode != 0 or not out.exists():
            raise RuntimeError(f"runner exited {proc.returncode}: {proc.stderr[-3000:]}")
        meta = json.loads(out.with_suffix(".json").read_text())
        with np.load(out, allow_pickle=False) as npz:
            preds = {key[len("pred__"):]: npz[key] for key in npz.files}
    return preds, meta["seconds"], meta["errors"], wall


def _runtime_budget() -> float:
    if "budget" not in _STATE:
        env = os.environ.get("EVOLVE_RUNTIME_BUDGET")
        if env:
            _STATE["budget"] = float(env)
        else:
            _, seconds, errors, _ = _run_candidate(str(SEED_PROGRAM), _STATE["names"])
            if errors:
                raise RuntimeError(f"seed program failed: {errors}")
            _STATE["budget"] = RUNTIME_BUDGET_FACTOR * sum(seconds.values())
    return _STATE["budget"]


def _invalid(reason: str, **extra) -> dict:
    return {"metrics": {"combined_score": INVALID_SCORE, "valid": 0.0, **extra},
            "artifacts": {"error": reason[:4000]}}


def _evaluate(program_path: str) -> dict:
    st = _state()
    reason = static_check(Path(program_path).read_text())
    if reason:
        return _invalid(f"rejected before running: {reason}")
    budget = _runtime_budget()
    try:
        preds, seconds, errors, wall = _run_candidate(program_path, st["names"])
    except subprocess.TimeoutExpired:
        return _invalid(f"evaluation exceeded {RUN_TIMEOUT}s over all datasets; "
                        f"the shipped stage takes about {budget / RUNTIME_BUDGET_FACTOR:.0f}s")
    except Exception as exc:
        return _invalid(str(exc))
    if errors:
        name, tb = next(iter(errors.items()))
        return _invalid(f"crashed on {len(errors)} dataset(s); first: {name}\n{tb}")

    predictions = []
    for row in st["rows"]:
        pred = preds.get(row["name"])
        labels = row["labels"]
        problem = None
        if pred is None or pred.shape != labels.shape:
            problem = f"wrong output shape {None if pred is None else pred.shape}, expected {labels.shape}"
        elif not np.array_equal(pred[labels >= 0], labels[labels >= 0]):
            problem = "changed the label of a point that was already in a cluster"
        elif pred.min() < -1 or (row["k"] > 0 and pred.max() >= row["k"]):
            problem = f"produced a label outside -1..{row['k'] - 1} (new clusters are not allowed)"
        elif row["k"] == 0 and np.any(pred >= 0):
            problem = "assigned points although there are no clusters"
        if problem:
            return _invalid(f"contract violation on {row['name']}: {problem}")
        predictions.append(pred)

    scores = _score(predictions)
    shipped = st["shipped_scores"]
    runtime = float(sum(seconds.values()))
    penalty = RUNTIME_PENALTY * max(0.0, math.log2(runtime / budget)) if runtime > budget else 0.0
    combined = scores["objective"] - penalty
    metrics = {
        "combined_score": combined,
        "valid": 1.0,
        "objective": scores["objective"],
        "vs_shipped": scores["objective"] - shipped["objective"],
        "s_all": scores["s_all"], "s_a": scores["s_a"], "s_b": scores["s_b"],
        "mean_f1": scores["mean_f1"], "mean_ari": scores["mean_ari"],
        "mean_f1_delta": scores["mean_f1_delta"], "mean_ari_delta": scores["mean_ari_delta"],
        "precision": scores["precision"], "recall": scores["recall"],
        "claim_rate": scores["claim_rate"],
        "runtime_s": runtime, "runtime_penalty": penalty,
    }
    artifacts = {
        "summary": (
            f"objective {scores['objective']:+.4f} (shipped stage {shipped['objective']:+.4f}, "
            f"no reassignment 0.0000); mean F1 {scores['mean_f1']:.3f} "
            f"(shipped {shipped['mean_f1']:.3f}), mean ARI {scores['mean_ari']:.3f} "
            f"(shipped {shipped['mean_ari']:.3f}); runtime {runtime:.1f}s "
            f"(budget {budget:.1f}s, penalty {penalty:.4f})"),
        "by_dimension": _bucket_table(scores, shipped),
    }
    return {"metrics": metrics, "artifacts": artifacts}


def evaluate(program_path: str):
    result = _evaluate(program_path)
    try:
        from openevolve.evaluation_result import EvaluationResult
        return EvaluationResult(metrics=result["metrics"], artifacts=result["artifacts"])
    except ImportError:  # running standalone without openevolve installed
        return result


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else str(SEED_PROGRAM)
    res = _evaluate(target)
    print(json.dumps(res["metrics"], indent=2))
    for key, value in res["artifacts"].items():
        print(f"\n[{key}]\n{value}")
