import zipfile, os, sys
from pathlib import Path
ROOT = Path(os.path.expanduser("~/data_hunt/raw"))
for did in sys.argv[1:]:
    for z in sorted((ROOT / did).glob("*.zip")):
        d = z.parent / "extracted" / z.stem
        d.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(z) as zf:
            for m in zf.namelist():
                if m.endswith("/"): continue
                p = d / m
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(zf.read(m))
        print(did, sorted(str(p.relative_to(d)) for p in d.rglob("*") if p.is_file())[:40], flush=True)
