"""Browser entry point: run the four clustering algorithms on drawn points.

Loaded by ``worker.js`` inside Pyodide. DelTriC is the unmodified code from
``deltric_minimal`` (copied into ``py/`` by ``sync.sh``). Two of its imports
cannot or need not load in WebAssembly, so they are stubbed before import:

* ``umap`` depends on numba, which has no WebAssembly build. Drawn points are
  already 2-D, so DelTriC never projects them and UMAP is never constructed.
* ``matplotlib`` is only used for figures, which ``--metrics-only`` skips.
  Stubbing it saves roughly 10 MB of downloads.

Any stubbed attribute that is actually used raises, so a change in DelTriC
that starts to need either package fails loudly instead of silently.
"""

from __future__ import annotations

import json
import sys
import types

import numpy as np


class _Unavailable:
    def __init__(self, name: str):
        self._name = name

    def __call__(self, *args, **kwargs):
        raise RuntimeError(f"{self._name} is not available in the browser demo")

    def __getattr__(self, attr: str):
        return _Unavailable(f"{self._name}.{attr}")


def _stub(name: str) -> None:
    module = types.ModuleType(name)
    module.__path__ = []  # lets ``from name.sub import x`` resolve
    module.__getattr__ = lambda attr, _n=name: _Unavailable(f"{_n}.{attr}")
    sys.modules[name] = module


for _name in ("umap", "matplotlib", "matplotlib.pyplot", "matplotlib.collections",
              "matplotlib.lines", "matplotlib.colors", "matplotlib.patches"):
    _stub(_name)
sys.modules["matplotlib"].use = lambda *args, **kwargs: None

sys.path.insert(0, "/deltric")

from sklearn.cluster import DBSCAN, HDBSCAN, KMeans  # noqa: E402

from deltric import DelTriC  # noqa: E402
import plot_seed_component_recomputed_growth  # noqa: E402,F401  (imported lazily by DelTriC)


def _kmeans(X, p):
    k = max(1, min(int(p["k"]), len(X)))
    return KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X)


def _dbscan(X, p):
    return DBSCAN(eps=float(p["eps"]), min_samples=int(p["min_samples"])).fit_predict(X)


def _hdbscan(X, p):
    min_samples = int(p["min_samples"]) if p.get("min_samples") not in (None, "") else None
    return HDBSCAN(min_cluster_size=int(p["min_cluster_size"]), min_samples=min_samples).fit_predict(X)


def _deltric(X, p):
    # Drawn data is 2-D, so the ``*_2d`` limits are the ones DelTriC uses.
    return DelTriC(
        seed_hard_limit_2d=float(p["seed_limit"]),
        hard_growth_limit_2d=float(p["growth_limit"]),
    ).fit_predict(X)


ALGORITHMS = {"kmeans": _kmeans, "dbscan": _dbscan, "hdbscan": _hdbscan, "deltric": _deltric}

MIN_POINTS = {"kmeans": 1, "dbscan": 1, "hdbscan": 2, "deltric": 3}


def run(name: str, points_json: str, params_json: str) -> str:
    """Return JSON ``{"labels": [...]}`` or ``{"error": "..."}``."""
    X = np.asarray(json.loads(points_json), dtype=np.float64).reshape(-1, 2)
    if len(X) < MIN_POINTS[name]:
        return json.dumps({"error": f"Needs at least {MIN_POINTS[name]} points."})
    try:
        labels = ALGORITHMS[name](X, json.loads(params_json))
    except Exception as exc:  # shown in the card, not a crash of the page
        return json.dumps({"error": f"{type(exc).__name__}: {exc}"})
    return json.dumps({"labels": np.asarray(labels, dtype=int).tolist()})


def warm_up() -> None:
    """The first DelTriC call pays one-off import and setup costs; do it early."""
    rng = np.random.default_rng(0)
    X = np.concatenate([rng.normal(25, 4, (40, 2)), rng.normal(70, 4, (40, 2))])
    run("deltric", json.dumps(X.tolist()), json.dumps({"seed_limit": 0.1, "growth_limit": 1.5}))
