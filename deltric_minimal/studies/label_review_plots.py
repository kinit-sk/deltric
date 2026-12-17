#!/usr/bin/env python3
"""Draw the label-review plots and manifest from studies/label_review_embeddings.py output.

    deltric_minimal/.venv/bin/python deltric_minimal/studies/label_review_plots.py \
        --emb deltric_minimal/studies/results/label_review/emb \
        --out deltric_lab/data/label_review

Points are colored by truth class only; true anomalies (y = -1) are black crosses.
No clustering result or score appears in the plots or the manifest, so the review is
blind to the methods. `review` marks the sets that need a manual verdict: no method
without a given k (DelTriC, HDBSCAN, UMAP+HDBSCAN, OPTICS) reaches ari_all >= 0.2.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import hsv_to_rgb, to_hex  # noqa: E402

from label_review_embeddings import key  # noqa: E402

METHODS = ("umap", "tsne", "raw")


def palette(k):
    if k <= 10:
        return [to_hex(c) for c in plt.get_cmap("tab10").colors[:k]]
    if k <= 20:
        base = plt.get_cmap("tab20").colors
        return [to_hex(base[i]) for i in [*range(0, 20, 2), *range(1, 20, 2)][:k]]
    golden = 0.618033988749895
    return [to_hex(hsv_to_rgb(((i * golden) % 1.0, 0.85 - 0.3 * (i % 3 == 1), 0.95 - 0.35 * (i % 3 == 2))))
            for i in range(k)]


def draw(coords, y, colors, path, anomaly_on_top):
    n = len(y)
    size = float(np.clip(9000 / n, 1.2, 18))
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(6.4, 6.4), dpi=125)
    anom = y < 0
    normal = np.flatnonzero(~anom)
    order = rng.permutation(normal) if anomaly_on_top else rng.permutation(n)
    cols = np.array([colors[c] if c >= 0 else "#111111" for c in y], dtype=object)
    if anomaly_on_top:
        ax.scatter(coords[order, 0], coords[order, 1], s=size, c=list(cols[order]), linewidths=0, alpha=0.8)
        a = np.flatnonzero(anom)
        ax.scatter(coords[a, 0], coords[a, 1], s=size * 1.6 + 4, c="#111111", marker="x", linewidths=0.7, alpha=0.85)
    else:
        ax.scatter(coords[order, 0], coords[order, 1], s=size, c=list(cols[order]), linewidths=0, alpha=0.75)
    ax.set_xticks([]), ax.set_yticks([])
    for side in ax.spines.values():
        side.set_color("#d0d5de")
    ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout(pad=0.3)
    fig.savefig(path)
    plt.close(fig)


def main():
    here = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", type=Path, default=here / "data/paper_split/split.csv")
    ap.add_argument("--emb", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    (args.out / "img").mkdir(parents=True, exist_ok=True)

    rows = list(csv.DictReader(args.split.open()))
    sets, missing = [], []
    for order, row in enumerate(rows):
        name = row["dataset"]
        found = [d / f"{key(name)}.npz" for d in args.emb if (d / f"{key(name)}.npz").exists()]
        if not found:
            missing.append(name)
            continue
        z = np.load(found[0])
        y = z["y"]
        labels, counts = np.unique(y[y >= 0], return_counts=True)
        colors = dict(zip(labels.tolist(), palette(len(labels))))
        n_anom = int((y < 0).sum())
        images = {}
        for method in METHODS:
            if method not in z.files:
                continue
            file = f"{key(name)}__{method}.png"
            draw(z[method], y, colors, args.out / "img" / file, anomaly_on_top=n_anom < 0.25 * len(y))
            images[method] = file
        sets.append(dict(
            id=key(name), dataset=name, order=order, split=row["split"], kind=row["kind"],
            domain=row["domain"], stratum=row["stratum"], n_full=int(z["n_full"]), n_plot=len(y),
            d=int(z["d"]), classes=[dict(label=int(l), count=int(c), color=colors[l])
                                    for l, c in zip(labels, counts)],
            n_anomaly=n_anom, review=row["pass_no_oracle_0.2"] != "True", images=images))
        print(f"{name}: {', '.join(images)}", flush=True)
    manifest = dict(source="deltric_minimal/data/paper_split/split.csv", n_max=10000,
                    method=("standardize; PCA to 50 if d > 50; UMAP n_neighbors=15 min_dist=0.1; "
                            "t-SNE perplexity 30, PCA init; seed 0; stratified subsample <= 10k rows"),
                    sets=sets, missing=missing)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"{len(sets)} sets drawn, {len(missing)} missing: {missing}")


if __name__ == "__main__":
    main()
