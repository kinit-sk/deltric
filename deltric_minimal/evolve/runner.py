#!/usr/bin/env python3
"""Run one candidate program over cached stage inputs; write predictions only.

Started by evaluator.py in a separate process so a crashing, hanging or
memory-hungry candidate cannot take the OpenEvolve controller down, and so the
candidate never shares a process with the scoring code or the ground truth.

    python runner.py PROGRAM INPUTS_DIR NAMES_FILE OUT_NPZ --workers N
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402

_PROGRAM = None


def _load_program(path: str):
    spec = importlib.util.spec_from_file_location("candidate_program", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _init(program_path: str) -> None:
    global _PROGRAM
    _PROGRAM = _load_program(program_path)


def _run_one(task: tuple[str, str]) -> tuple[str, np.ndarray | None, float, str | None]:
    name, path = task
    with np.load(path, allow_pickle=False) as npz:
        inputs = {key: npz[key] for key in npz.files}
    started = time.perf_counter()
    try:
        out = _PROGRAM.reassign_outliers(
            inputs["labels"].copy(), inputs["edge_keys"].copy(),
            inputs["edge_lengths"].copy(), inputs["X"].copy(), inputs["X_proj"].copy())
        elapsed = time.perf_counter() - started
        out = np.asarray(out)
        if out.dtype.kind not in "iub" or out.ndim != 1:
            return name, None, elapsed, (
                f"reassign_outliers must return a 1-D integer array, got "
                f"dtype={out.dtype} shape={out.shape}")
        return name, out.astype(np.int64), elapsed, None
    except Exception:
        return name, None, time.perf_counter() - started, traceback.format_exc(limit=6)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("program")
    parser.add_argument("inputs_dir", type=Path)
    parser.add_argument("names_file", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    names = json.loads(args.names_file.read_text())
    tasks = [(name, str(args.inputs_dir / f"{name}.npz")) for name in names]
    predictions, seconds, errors = {}, {}, {}
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers, initializer=_init,
                                 initargs=(args.program,)) as pool:
            results = list(pool.map(_run_one, tasks, chunksize=1))
    else:
        _init(args.program)
        results = [_run_one(task) for task in tasks]
    for name, out, secs, err in results:
        seconds[name] = secs
        if err is not None:
            errors[name] = err
        else:
            predictions[name] = out
    np.savez(args.out, **{f"pred__{k}": v for k, v in predictions.items()})
    args.out.with_suffix(".json").write_text(json.dumps({"seconds": seconds, "errors": errors}))


if __name__ == "__main__":
    main()
