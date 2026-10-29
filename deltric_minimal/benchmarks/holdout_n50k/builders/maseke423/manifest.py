"""Write manifest.json (url, bytes, sha256 per file) for D39-D44 raw dirs. Skips docs/ and readme/ extraction dirs."""
import json, os, sys
from datetime import date
from pathlib import Path
sys.path.insert(0, os.path.expanduser("~/data_hunt/scripts/maseke423"))
from common import RAW, sha256_file

URLS = {
    "D39_ctu13": "https://mcfp.felk.cvut.cz/publicDatasets/CTU-13-Dataset/CTU-13-Dataset.tar.bz2",
    "D40_iot23": "https://zenodo.org/records/4743746 (file iot_23_datasets_full.tar.gz; download via https://zenodo.org/api/records/4743746/files/iot_23_datasets_full.tar.gz/content)",
    "D41_kitsune": "https://archive.ics.uci.edu/static/public/516/kitsune+network+attack+dataset.zip",
    "D43_litnet2020": "https://github.com/Grigaliunas/electronics9050800 (ALLinONE.zip; exact file URL not recorded in logs)",
    "D44_boun_ddos": "https://data.mendeley.com/datasets/mfnn9bh42m/1",
}
ONLY = [d for d in URLS if d != "D40_iot23"]  # D40 excluded until download completes
for d in ONLY:
    root = RAW / d
    files = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if rel.startswith(("docs/", "readme/")):
            continue
        files.append({"path": rel, "bytes": p.stat().st_size, "sha256": sha256_file(p)})
    man = {"dataset": d, "url": URLS[d], "retrieved_on": date.today().isoformat(),
           "total_bytes": sum(f["bytes"] for f in files), "files": files}
    (root / "manifest.json").write_text(json.dumps(man, indent=2))
    print(d, len(files), man["total_bytes"], flush=True)
