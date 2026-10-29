import hashlib
import json
import os
from pathlib import Path

RAW = Path(os.path.expanduser("~/data_hunt/raw"))
SOURCES = {
    "D54_20newsgroups_embedded": [("https://huggingface.co/datasets/lmcinnes/20newsgroups_embedded/resolve/main/data/train-00000-of-00001.parquet", "train-00000-of-00001.parquet"),
                                  ("https://huggingface.co/datasets/lmcinnes/20newsgroups_embedded/resolve/main/README.md", "README.md")],
    "D55_reuters21578": [("http://kdd.ics.uci.edu/databases/reuters21578/reuters21578.tar.gz", "reuters21578.tar.gz")],
    "D56_bbc_news": [("http://mlg.ucd.ie/files/datasets/bbc-fulltext.zip", "bbc-fulltext.zip")],
    "D57_bbc_sport": [("http://mlg.ucd.ie/files/datasets/bbcsport-fulltext.zip", "bbcsport-fulltext.zip")],
    "D58_dbpedia14": [("https://huggingface.co/datasets/fancyzhx/dbpedia_14/resolve/main/dbpedia_14/train-00000-of-00001.parquet", "train-00000-of-00001.parquet"),
                      ("https://huggingface.co/datasets/fancyzhx/dbpedia_14/resolve/main/dbpedia_14/test-00000-of-00001.parquet", "test-00000-of-00001.parquet"),
                      ("https://huggingface.co/datasets/fancyzhx/dbpedia_14/resolve/main/README.md", "README.md")],
    "D59_huffpost": [("https://huggingface.co/datasets/khalidalt/HuffPost/resolve/main/News_Category_Dataset_v2.json", "News_Category_Dataset_v2.json"),
                     ("https://huggingface.co/datasets/khalidalt/HuffPost/resolve/main/README.md", "README.md")],
    "D60_sms_spam": [("https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip", "smsspamcollection.zip")],
}
for ds, items in SOURCES.items():
    entries = []
    for url, fname in items:
        p = RAW / ds / fname
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        entries.append({"file": fname, "url": url, "bytes": p.stat().st_size, "sha256": h.hexdigest()})
    (RAW / ds / "manifest.json").write_text(json.dumps({"dataset": ds, "files": entries}, indent=2) + "\n")
    print(ds, len(entries))
