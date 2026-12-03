# DelTriC web demo

A static page where you draw 2-D points and compare K-means, DBSCAN, HDBSCAN
and DelTriC on them. All four run in the browser via
[Pyodide](https://pyodide.org) (CPython compiled to WebAssembly), so there is
no backend. DelTriC is the unmodified code from `deltric_minimal`, not a port.

```bash
./deltric_web/run.sh            # syncs sources, serves http://127.0.0.1:8000
PORT=8791 ./deltric_web/run.sh  # another port
```

It has to be served over HTTP: opening `index.html` as a file blocks the web
worker.

## How it works

| File | Role |
| --- | --- |
| `index.html`, `style.css`, `app.js` | Page, drawing canvas, result rendering |
| `worker.js` | Loads Pyodide from the jsDelivr CDN in a web worker, then NumPy, SciPy, scikit-learn and NetworkX |
| `demo.py` | Runs the four algorithms; stubs `umap` and `matplotlib` before importing DelTriC |
| `py/` | Copies of the DelTriC sources, refreshed by `sync.sh` |

- **UMAP** needs numba, which has no WebAssembly build. Drawn points are
  already 2-D, so DelTriC never projects them and never constructs UMAP.
- **matplotlib** is only used for figures, which DelTriC's `--metrics-only`
  path skips. Stubbing it avoids about 10 MB of downloads. A stubbed attribute
  raises if called, so a future dependency on either shows up as an error in
  the DelTriC card.
- The DelTriC card exposes `seed_hard_limit_2d` (seed limit) and
  `hard_growth_limit_2d` (growth limit); everything else uses the estimator's
  defaults.

## Updating DelTriC

After changing `deltric_minimal`, run `./sync.sh` (`run.sh` does this too) and
commit the refreshed `py/` so a static host serves the new version. If a
change adds an import of a module that's not in Pyodide, add the package to
`loadPackage` in `worker.js`, or stub it in `demo.py` if the demo never uses it.

## Performance

The first visit downloads about 25 MB (Pyodide plus packages), which the
browser caches after that. Loading takes roughly 10–20 s, including a DelTriC
warm-up run. After that, DelTriC takes about 0.5 s for 150 points and 2 s for
1,000; the other three take milliseconds. Results match native Python exactly.

## Hosting

Any static host works (GitHub Pages, Netlify, an S3 bucket): upload this
folder, `py/` included.
