#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=2.2,<3", "matplotlib>=3.10,<4", "scikit-learn>=1.7,<2", "umap-learn>=0.5.9,<0.6"]
# ///
"""Temporary, truth-only dataset reviewer (no clustering is run).

Run from anywhere:
    uv run --python 3.12 /path/to/deltric_minimal/review_datasets_tmp.py
Or use `python review_datasets_tmp.py` in an environment with the dependencies.
To prepare every projection without opening a window, add --precompute.
The viewer prepares missing caches before opening and then reads them from disk.

y / n: makes sense / doesn't make sense, save, then advance
s: skip for now; b / Left / Backspace: previous dataset
u: undo the last decision; t: toggle original truth labels, when available
q / Escape: quit (every decision is already saved)

Stored features are used without rescaling. PCA only centers them as usual.
Holdout folders, source/download folders, and holdout JSON sidecars are excluded.
Samples preserve label proportions, with at least one point from each class.
Skipped datasets are offered again on the next run. Decisions never move data.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import queue
import tempfile
import threading
import time
import zipfile

import numpy as np


HERE = Path(__file__).resolve().parent
FIELDS = [
    "dataset", "decision", "reviewed_at", "truth_key", "n_total", "n_shown",
    "n_features", "sample_method", "max_points", "seed", "n_neighbors",
    "min_dist", "feature_scaling", "source_size", "source_mtime_ns", "error",
]
DECIDED = {"makes_sense", "doesnt_make_sense"}
ORIGINAL_KEYS = ("source_y", "y_odds", "y_adbench", "y_gaia")
CACHE_VERSION = 1


def discover(root: Path) -> list[Path]:
    paths = []
    for path in root.rglob("*.npz"):
        folders = {part.lower() for part in path.relative_to(root).parts[:-1]}
        if folders & {"holdout", "source", "sources", "raw", "downloads"}:
            continue
        sidecar = path.with_suffix(".json")
        if sidecar.exists():
            meta = json.loads(sidecar.read_text())
            if str(meta.get("split", "")).lower() == "holdout":
                continue
        paths.append(path)
    return sorted(paths, key=lambda path: path.relative_to(root).as_posix().lower())


def sample_indices(labels: np.ndarray, limit: int, seed: int) -> np.ndarray:
    """Proportional, deterministic sampling that does not lose rare classes."""
    if limit == 0 or len(labels) <= limit:
        return np.arange(len(labels))
    _, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    if len(counts) > limit:
        raise ValueError("--max-points must be at least the number of truth classes")
    # Reserve one per class, then allocate the remaining slots proportionally.
    capacity = counts - 1
    exact = capacity * ((limit - len(counts)) / capacity.sum())
    allocation = np.floor(exact).astype(int) + 1
    remaining = limit - int(allocation.sum())
    order = np.argsort(-(exact - np.floor(exact)), kind="stable")
    allocation[order[:remaining]] += 1
    rng = np.random.default_rng(seed)
    chosen = [rng.choice(np.flatnonzero(inverse == i), size=int(n), replace=False)
              for i, n in enumerate(allocation)]
    return np.sort(np.concatenate(chosen))


def project(path: Path, args, progress=None) -> dict:
    from sklearn.decomposition import PCA

    with np.load(path, allow_pickle=False) as archive:
        X = np.asarray(archive["X"], dtype=np.float64)
        y = np.asarray(archive["y"])
        if X.ndim != 2 or X.shape[0] < 4 or X.shape[1] < 2:
            raise ValueError("Expected X[n,d] with at least 4 rows and 2 features")
        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("Expected y[n], one truth label per point")
        if not np.isfinite(X).all():
            raise ValueError("Features contain NaN or infinity")
        if np.issubdtype(y.dtype, np.number) and not np.isfinite(y).all():
            raise ValueError("Truth labels contain NaN or infinity")
        indices = sample_indices(y, args.max_points, args.seed)
        if len(indices) < 4:
            raise ValueError("Need at least 4 sampled points for UMAP")
        labels = {"y": y[indices]}
        counts = {"y": dict(zip(*np.unique(y, return_counts=True)))}
        for key in ORIGINAL_KEYS:
            if key not in archive.files:
                continue
            try:
                original = archive[key]
            except ValueError:  # Do not enable pickle for an optional label array.
                continue
            if original.ndim == 1 and len(original) == len(X):
                labels[key] = original[indices]
                counts[key] = dict(zip(*np.unique(original, return_counts=True)))
        n_total, n_features = X.shape
        shown = X[indices]
    pca = PCA(n_components=2, random_state=args.seed)
    pca_xy = pca.fit_transform(shown)
    result = dict(umap=None, pca=pca_xy, variance=pca.explained_variance_ratio_,
                  labels=labels, counts=counts, indices=indices, n_total=n_total,
                  n_features=n_features)
    if progress:
        progress(result)
    # Let the PCA view appear before UMAP imports or compiles its first projection.
    from umap import UMAP
    neighbors = min(args.n_neighbors, len(shown) - 1)
    # No y is passed: truth labels only select the sample and color the plots.
    umap_xy = UMAP(n_components=2, n_neighbors=neighbors, min_dist=args.min_dist,
                   metric="euclidean", random_state=args.seed, n_jobs=1,
                   low_memory=True).fit_transform(shown)
    if not np.isfinite(umap_xy).all() or not np.isfinite(pca_xy).all():
        raise ValueError("Projection produced nonfinite coordinates")
    return {**result, "umap": umap_xy}


def cache_identity(path: Path, args) -> dict:
    stat = path.stat()
    return dict(version=CACHE_VERSION, source=str(path.resolve()),
                source_size=stat.st_size, source_mtime_ns=stat.st_mtime_ns,
                max_points=args.max_points, seed=args.seed,
                n_neighbors=args.n_neighbors, min_dist=args.min_dist,
                feature_scaling="none")


def cache_path(path: Path, args) -> Path:
    identity = json.dumps(cache_identity(path, args), sort_keys=True)
    digest = hashlib.sha256(identity.encode()).hexdigest()[:24]
    return args.cache_dir / f"{path.stem}_{digest}.npz"


def load_cached(path: Path, args):
    cached = cache_path(path, args)
    if not cached.exists():
        return None
    try:
        with np.load(cached, allow_pickle=False) as archive:
            if json.loads(str(archive["identity"].item())) != cache_identity(path, args):
                return None
            labels, counts = {}, {}
            for i, key in enumerate(archive["label_keys"].tolist()):
                labels[key] = archive[f"labels_{i}"]
                counts[key] = dict(zip(archive[f"values_{i}"], archive[f"counts_{i}"]))
            data = dict(umap=archive["umap"], pca=archive["pca"],
                        variance=archive["variance"], indices=archive["indices"],
                        labels=labels, counts=counts, n_total=int(archive["n_total"]),
                        n_features=int(archive["n_features"]))
        n = len(data["indices"])
        if (data["umap"].shape != (n, 2) or data["pca"].shape != (n, 2)
                or "y" not in labels or any(len(vector) != n for vector in labels.values())
                or not np.isfinite(data["umap"]).all() or not np.isfinite(data["pca"]).all()):
            return None
        return data
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return None


def precompute_one(path: Path, args) -> str:
    from threadpoolctl import threadpool_limits

    identity = cache_identity(path, args)
    with threadpool_limits(limits=1):
        data = project(path, args)
    if cache_identity(path, args) != identity:
        raise RuntimeError("Dataset changed while its projection was being computed")
    arrays = dict(identity=np.array(json.dumps(identity, sort_keys=True)),
                  umap=data["umap"], pca=data["pca"], variance=data["variance"],
                  indices=data["indices"], n_total=np.array(data["n_total"]),
                  n_features=np.array(data["n_features"]),
                  label_keys=np.array(list(data["labels"])))
    for i, (key, labels) in enumerate(data["labels"].items()):
        arrays[f"labels_{i}"] = labels
        arrays[f"values_{i}"] = np.array(list(data["counts"][key]))
        arrays[f"counts_{i}"] = np.array(list(data["counts"][key].values()))
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("wb", dir=args.cache_dir, delete=False,
                                         suffix=".tmp") as handle:
            temporary = Path(handle.name)
            np.savez_compressed(handle, **arrays)
        temporary.replace(cache_path(path, args))
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path.relative_to(args.data_dir).as_posix()


def precompute(paths: list[Path], args) -> None:
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import multiprocessing

    missing = [path for path in paths if load_cached(path, args) is None]
    completed = len(paths) - len(missing)
    print(f"Projection cache: {completed}/{len(paths)} ready. Folder: {args.cache_dir}", flush=True)
    if not missing:
        return
    started = time.monotonic()
    failures = []
    # Spawn keeps computation independent of GUI state. Each projection stays seeded.
    with ProcessPoolExecutor(max_workers=min(args.workers, len(missing)),
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = {pool.submit(precompute_one, path, args): path for path in missing}
        for future in as_completed(jobs):
            path = jobs[future]
            try:
                name = future.result()
                completed += 1
                print(f"[{completed}/{len(paths)}] cached {name} ({time.monotonic()-started:.0f}s elapsed)",
                      flush=True)
            except Exception as exc:
                failures.append(f"{path.relative_to(args.data_dir)}: {type(exc).__name__}: {exc}")
                print(f"FAILED: {failures[-1]}", flush=True)
    if failures:
        raise SystemExit("Some projections could not be cached:\n" + "\n".join(failures))
    print(f"All {len(paths)} projections ready. Reviewing now only loads cached coordinates.", flush=True)


def read_reviews(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != FIELDS:
            raise ValueError(f"Unexpected CSV columns in {path}; use a different --output")
        return {row["dataset"]: row for row in reader}


def save_reviews(path: Path, rows: dict[str, dict]) -> None:
    """Replace the CSV atomically so a failed write retains previous decisions."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=path.parent, newline="",
                                         delete=False, suffix=".tmp") as handle:
            temporary = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows[key] for key in sorted(rows))
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class Reviewer:
    def __init__(self, paths: list[Path], args, plt):
        self.paths, self.args, self.plt = paths, args, plt
        self.rows = read_reviews(args.output)
        self.history = []
        self.data, self.error, self.label_key = None, "", "y"
        self.ready = False
        self.loading_started, self.elapsed_shown = time.monotonic(), -1
        self.index, self.request_id = 0, 0
        self.jobs, self.results = queue.Queue(), queue.Queue()
        self.closed = threading.Event()
        self.fig, self.axes = plt.subplots(1, 2, figsize=(15, 8))
        self.fig.subplots_adjust(left=.065, right=.79, bottom=.18, top=.80, wspace=.27)
        self.fig.canvas.manager.set_window_title("Dataset benchmark review")
        self.heading = self.fig.suptitle("", fontsize=14, y=.97)
        self.info = self.fig.text(.5, .895, "", ha="center", fontsize=10)
        self.status = self.fig.text(.5, .085, "", ha="center", fontsize=11)
        self.fig.text(.5, .035,
                      "Y: makes sense    N: doesn't    S: skip    B / Left: back    "
                      "U: undo    T: truth labels    Q / Esc: quit",
                      ha="center", fontsize=10)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.fig.canvas.mpl_connect("close_event", self.on_close)
        self.timer = self.fig.canvas.new_timer(interval=100)
        self.timer.add_callback(self.poll)
        self.timer.start()
        # Only the main thread touches Matplotlib; closing stays responsive during UMAP.
        threading.Thread(target=self.worker, daemon=True).start()
        self.show(self.next_unreviewed(0))

    def name(self, index: int) -> str:
        return self.paths[index].relative_to(self.args.data_dir).as_posix()

    def reviewed(self, index: int) -> bool:
        row = self.rows.get(self.name(index), {})
        stat = self.paths[index].stat()
        expected = dict(source_size=stat.st_size, source_mtime_ns=stat.st_mtime_ns,
                        max_points=self.args.max_points, seed=self.args.seed,
                        n_neighbors=self.args.n_neighbors, min_dist=self.args.min_dist)
        return (row.get("decision") in DECIDED and
                all(str(row.get(key)) == str(value) for key, value in expected.items()))

    def next_unreviewed(self, start: int) -> int:
        return next((i for i in range(start, len(self.paths)) if not self.reviewed(i)),
                    len(self.paths))

    def worker(self):
        cache = OrderedDict()
        while not self.closed.is_set():
            request, path = self.jobs.get()
            # Navigation can replace a queued request before computation starts.
            while not self.jobs.empty():
                request, path = self.jobs.get()
            if self.closed.is_set():
                return
            try:
                stat = path.stat()
                key = (path, stat.st_size, stat.st_mtime_ns)
                if key not in cache:
                    cache[key] = load_cached(path, self.args)
                    if cache[key] is None:
                        raise RuntimeError("Projection cache missing or outdated. Reopen the script to precompute it.")
                cache.move_to_end(key)
                while len(cache) > 3:
                    cache.popitem(last=False)
                self.results.put((request, cache[key], ""))
            except Exception as exc:
                self.results.put((request, None, f"{type(exc).__name__}: {exc}"))

    def show(self, index: int):
        self.index = index
        self.request_id += 1
        self.data, self.error, self.label_key = None, "", "y"
        self.ready = False
        self.loading_started, self.elapsed_shown = time.monotonic(), -1
        for legend in list(self.fig.legends):
            legend.remove()
        for ax in self.axes:
            ax.clear()
            ax.set_axis_off()
        self.info.set_text("")
        if index == len(self.paths):
            decided = sum(self.reviewed(i) for i in range(len(self.paths)))
            self.heading.set_text(f"Session finished — {decided}/{len(self.paths)} judged")
            self.axes[0].text(.5, .5, "Decisions saved.\nSkipped datasets return next time.",
                              transform=self.axes[0].transAxes, ha="center", fontsize=13)
            self.status.set_text(f"U: undo last decision   B: go back   Q: quit\n{self.args.output}")
        else:
            self.heading.set_text(f"{index + 1}/{len(self.paths)} — {self.name(index)}")
            for ax, message in zip(self.axes, ("Loading UMAP…", "Loading PCA…")):
                ax.text(.5, .5, message.replace("Loading", "Reading cached"), transform=ax.transAxes,
                        ha="center", va="center", fontsize=16, color="#555555")
            self.status.set_text("Reading cached projection…  Q: quit   B: back   U: undo")
            self.jobs.put((self.request_id, self.paths[index]))
        self.fig.canvas.draw()

    def poll(self):
        while not self.results.empty():
            request, data, error = self.results.get()
            if request != self.request_id:
                continue
            self.data, self.error = data, error
            if error:
                self.status.set_text("Unable to project this dataset. S: skip   B: back   Q: quit")
                self.axes[0].text(.05, .5, error, transform=self.axes[0].transAxes,
                                  fontsize=10, wrap=True)
                print(f"{self.name(self.index)}: {error}", flush=True)
                self.fig.canvas.draw_idle()
            else:
                self.ready = data["umap"] is not None
                if self.ready:
                    print(f"Ready: {self.name(self.index)}", flush=True)
                self.draw()
        if self.index < len(self.paths) and not self.ready and not self.error:
            elapsed = int(time.monotonic() - self.loading_started)
            if elapsed != self.elapsed_shown:
                self.elapsed_shown = elapsed
                message = "Reading cached projections"
                self.status.set_text(f"{message} · {elapsed}s · Y / N enabled when both plots are ready")
                self.fig.canvas.draw_idle()

    def draw(self):
        from matplotlib.lines import Line2D

        data = self.data
        labels = data["labels"][self.label_key]
        unique, shown_counts = np.unique(labels, return_counts=True)
        palette = self.plt.get_cmap("tab20").colors
        # Use distinct dark hues before their pale counterparts; reserve red for anomalies.
        colors = [palette[i] for i in (0, 2, 4, 8, 10, 12, 14, 16, 18,
                                      1, 3, 5, 9, 11, 13, 15, 17, 19)]
        colors += list(self.plt.get_cmap("tab20b").colors)
        legend = []
        for ax in self.axes:
            ax.clear()
            ax.set_axis_on()
            ax.set_aspect("equal", adjustable="box")
            ax.tick_params(labelsize=8)
        # Paint anomalies last so small anomalous groups remain visible.
        groups = sorted(enumerate(unique), key=lambda pair: self.label_key == "y"
                        and np.issubdtype(labels.dtype, np.number) and pair[1] < 0)
        color_index = 0
        for i, label in groups:
            anomaly = (self.label_key == "y" and np.issubdtype(labels.dtype, np.number)
                       and label < 0)
            color, marker = ("#d7191c", "x") if anomaly else (colors[color_index % len(colors)], "o")
            if not anomaly:
                color_index += 1
            mask = labels == label
            for ax, xy in zip(self.axes, (data["umap"], data["pca"])):
                if xy is None:
                    continue
                ax.scatter(*xy[mask].T, c=[color], marker=marker,
                           s=23 if anomaly else 9, alpha=.95 if anomaly else .75,
                           linewidths=.9 if anomaly else 0)
            total = data["counts"][self.label_key][label]
            name = f"{label}" + (" (anomaly)" if anomaly else "")
            count = f"{shown_counts[i]:,}/{total:,}" if len(labels) < data["n_total"] else f"{total:,}"
            legend.append(Line2D([], [], color=color, marker=marker, linestyle="",
                                 label=f"{name} · {count}", markersize=6))
        for old in list(self.fig.legends):
            old.remove()
        self.fig.legend(handles=legend, loc="center left", bbox_to_anchor=(.81, .50),
                        title=f"Truth: {self.label_key}\nShown/total" if len(labels) < data["n_total"]
                        else f"Truth: {self.label_key}\nPoint counts", fontsize=8, frameon=False)
        self.axes[0].set_title("2D UMAP", fontsize=12)
        self.axes[0].set_xlabel("UMAP 1")
        self.axes[0].set_ylabel("UMAP 2")
        if data["umap"] is None:
            self.axes[0].set_axis_off()
            self.axes[0].text(.5, .5, "Computing UMAP…\nPCA is shown on the right.",
                              transform=self.axes[0].transAxes, ha="center",
                              va="center", fontsize=16, color="#555555")
        variance = data["variance"]
        self.axes[1].set_title(f"2D PCA · {np.sum(variance):.1%} variance shown", fontsize=12)
        self.axes[1].set_xlabel(f"PC1 ({variance[0]:.1%})")
        self.axes[1].set_ylabel(f"PC2 ({variance[1]:.1%})")
        self.info.set_text(f"{data['n_total']:,} points · {data['n_features']:,} features · "
                           f"{len(labels):,} shown · Stored feature values, no rescaling\n"
                           f"UMAP: neighbors={min(self.args.n_neighbors, len(labels)-1)}, "
                           f"min_dist={self.args.min_dist:g}, seed={self.args.seed}")
        previous = self.rows.get(self.name(self.index), {}).get("decision", "unreviewed")
        if self.ready:
            self.status.set_text(f"{previous.replace('_', ' ')} · Y: makes sense   N: doesn't make sense")
        self.fig.canvas.draw_idle()

    def record(self, decision: str):
        name = self.name(self.index)
        stat = self.paths[self.index].stat()
        data = self.data
        row = dict(dataset=name, decision=decision, reviewed_at=datetime.now(timezone.utc).isoformat(),
                   truth_key=self.label_key, n_total=data["n_total"] if data else "",
                   n_shown=len(data["indices"]) if data else "",
                   n_features=data["n_features"] if data else "",
                   sample_method="all" if data and len(data["indices"]) == data["n_total"]
                   else "proportional_by_y_minimum_one_per_class",
                   max_points=self.args.max_points, seed=self.args.seed,
                   n_neighbors=self.args.n_neighbors, min_dist=self.args.min_dist,
                   feature_scaling="none", source_size=stat.st_size,
                   source_mtime_ns=stat.st_mtime_ns, error=self.error)
        previous = self.rows.get(name)
        updated = {**self.rows, name: row}
        save_reviews(self.args.output, updated)  # Advance only after a successful save.
        self.rows = updated
        self.history.append((self.index, previous))
        print(f"{name}: {decision}", flush=True)
        self.show(self.next_unreviewed(self.index + 1))

    def on_key(self, event):
        key = (event.key or "").lower()
        try:
            if key in {"q", "escape"}:
                self.plt.close(self.fig)
            elif key in {"b", "left", "backspace"}:
                self.show(max(0, self.index - 1))
            elif key == "u" and self.history:
                index, previous = self.history[-1]
                updated = dict(self.rows)
                if previous is None:
                    updated.pop(self.name(index), None)
                else:
                    updated[self.name(index)] = previous
                save_reviews(self.args.output, updated)
                self.rows = updated
                self.history.pop()
                self.show(index)
            elif key == "t" and self.data:
                keys = list(self.data["labels"])
                self.label_key = keys[(keys.index(self.label_key) + 1) % len(keys)]
                self.draw()
            elif self.index < len(self.paths) and self.ready and key in {"y", "n", "s"}:
                self.record({"y": "makes_sense", "n": "doesnt_make_sense", "s": "skipped"}[key])
            elif key == "s" and self.error:
                self.record("skipped")
        except OSError as exc:
            self.status.set_text(f"Could not save: {exc}. Decision kept on screen; retry.")
            self.fig.canvas.draw_idle()

    def on_close(self, event):
        self.closed.set()
        self.timer.stop()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=HERE / "data")
    parser.add_argument("--output", type=Path, default=HERE / "studies/results/dataset_review/review.csv")
    parser.add_argument("--cache-dir", type=Path, help="Projection cache folder (default: next to review.csv)")
    parser.add_argument("--precompute", action="store_true", help="Cache all projections, then exit without opening a window")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1), help="Parallel precomputation workers (default: up to 4)")
    parser.add_argument("--max-points", type=int, default=10_000, help="Sample cap; 0 displays all points")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-neighbors", type=int, default=15)
    parser.add_argument("--min-dist", type=float, default=.1)
    parser.add_argument("--list", action="store_true", help="List included datasets without opening a window")
    parser.add_argument("--preview", type=Path, help="Render the first unreviewed dataset as an image, without recording a decision")
    args = parser.parse_args(argv)
    if args.max_points < 0 or 0 < args.max_points < 4:
        parser.error("--max-points must be 0 or at least 4")
    if args.n_neighbors < 2 or not 0 <= args.min_dist <= 1 or not 0 <= args.seed < 2**32:
        parser.error("Need n-neighbors >= 2, min-dist in [0,1], and seed in [0,2**32)")
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    args.data_dir, args.output = args.data_dir.resolve(), args.output.resolve()
    args.cache_dir = (args.cache_dir or args.output.parent / "projections").resolve()
    if not args.data_dir.is_dir():
        parser.error(f"Data folder does not exist: {args.data_dir}")
    return args


def main(argv=None):
    args = parse_args(argv)
    paths = discover(args.data_dir)
    if args.list:
        for path in paths:
            print(path.relative_to(args.data_dir))
        print(f"\n{len(paths)} datasets (holdout and source copies excluded)")
        return
    if not paths:
        raise SystemExit("No eligible .npz datasets found")
    precompute(paths, args)
    if args.precompute:
        return
    import matplotlib
    if args.preview:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    reserved = {"y", "n", "s", "b", "left", "backspace", "u", "t", "q", "escape"}
    for setting in matplotlib.rcParams:
        if setting.startswith("keymap."):
            matplotlib.rcParams[setting] = [key for key in matplotlib.rcParams[setting] if key not in reserved]
    print(f"{len(paths)} datasets. Decisions: {args.output}", flush=True)
    reviewer = Reviewer(paths, args, plt)
    if args.preview:
        # The preview uses the same renderer; it neither decides nor saves a review.
        if reviewer.index == len(paths):
            raise SystemExit("All datasets are already reviewed")
        while True:
            request, data, error = reviewer.results.get()
            if error:
                raise SystemExit(error)
            if data["umap"] is not None:
                break
        reviewer.data = data
        reviewer.ready = True
        reviewer.draw()
        args.preview.parent.mkdir(parents=True, exist_ok=True)
        reviewer.fig.savefig(args.preview, dpi=120)
        print(f"Preview: {args.preview}")
        plt.close(reviewer.fig)
    else:
        if "agg" == matplotlib.get_backend().lower():
            raise SystemExit("No interactive plotting backend. Use a desktop Python environment with Tk or Qt.")
        plt.show()


if __name__ == "__main__":
    main()
