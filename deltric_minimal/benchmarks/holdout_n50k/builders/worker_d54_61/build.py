#!/usr/bin/env python3
"""Build D54-D60 text datasets into deltric repo format (npz X,y,source_y + json sidecar).

Run as:  python -I build.py <dataset-key> [--stats]
Keys: d54 d55 d56 d57 d58 d59 d60   (D61 TDT2 is LDC-walled and is not built.)
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import html
import json
import os
import re
from datetime import date
from pathlib import Path

import numpy as np

HOME = Path(os.path.expanduser("~"))
HUNT = HOME / "data_hunt"
RAW = HUNT / "raw"
WORK = HUNT / "work" / "d54_61"
BUILT = HUNT / "built"
SEED = 0
MPNET = "sentence-transformers/all-mpnet-base-v2"
TODAY = date.today().isoformat()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def encode(labels: np.ndarray, anomaly_classes: set) -> tuple:
    """Identical to studies/make_real_world_datasets.py: -1 anomaly, 0..k-1 by descending size."""
    labels = labels.astype(str)
    normal = [c for c in labels if c not in anomaly_classes]
    uniq, counts = np.unique(normal, return_counts=True)
    order = [str(u) for u in uniq[np.argsort(-counts, kind="stable")]]
    lut = {c: i for i, c in enumerate(order)}
    y = np.array([-1 if c in anomaly_classes else lut[c] for c in labels], dtype=np.int64)
    return y, order


def write_out(stem, split, X, lab, anomalies, meta, raw_files):
    X = np.asarray(X, dtype=np.float64)
    assert X.ndim == 2 and np.isfinite(X).all(), stem
    labels = np.asarray(lab).astype(str)
    assert len(labels) == len(X), stem
    anomalies = set(anomalies)
    y, clusters = encode(labels, anomalies)
    out_dir = BUILT / split
    out_dir.mkdir(parents=True, exist_ok=True)
    npz = out_dir / (stem + ".npz")
    np.savez_compressed(npz, X=X, y=y, source_y=labels)
    n_anom = int((y < 0).sum())
    info = {
        "name": stem,
        "split": split,
        "path": str(npz),
        "n": int(len(X)),
        "d": int(X.shape[1]),
        "k_clusters": len(clusters),
        "clusters": clusters,
        "anomaly_classes": sorted(anomalies),
        "n_anomaly": n_anom,
        "contamination": n_anom / len(X),
        "duplicate_feature_rows": int(len(X) - len(np.unique(X, axis=0))),
        "label_encoding": {"y": "-1 anomaly, 0..k-1 cluster (ordered by size)", "source_y": "original class label"},
        "preprocessing": "Published features, no scaling; evaluator standardizes per dataset.",
        "built_on": TODAY,
        "builder": "~/data_hunt/scripts/worker_d54_61/build.py",
    }
    info.update(meta)
    info["sha256"] = sha256_file(npz)
    info["source_sha256"] = {p.name: sha256_file(p) for p in raw_files}
    (out_dir / (stem + ".json")).write_text(json.dumps(info, indent=2) + "\n")
    print("[%s] %s n=%d d=%d k=%d anom=%d (%.2f%%)" % (
        split, stem, info["n"], info["d"], info["k_clusters"], n_anom, 100.0 * info["contamination"]), flush=True)
    return info


def mpnet_embed(texts, cache: Path) -> np.ndarray:
    if cache.exists():
        return np.load(cache)
    os.environ.setdefault("HF_HOME", str(HUNT / "hf_cache"))
    import torch
    from sentence_transformers import SentenceTransformer

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("embedding %d texts with %s on %s" % (len(texts), MPNET, dev), flush=True)
    model = SentenceTransformer(MPNET, device=dev)  # max_seq_length 384 (model default)
    E = model.encode(texts, batch_size=128, show_progress_bar=False, convert_to_numpy=True)
    E = E.astype(np.float32)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, E)
    return E


def tfidf_svd(texts, d=100):
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    vec = TfidfVectorizer(stop_words="english", min_df=2, max_df=0.95, sublinear_tf=True,
                          token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b")
    M = vec.fit_transform(texts)
    svd = TruncatedSVD(n_components=d, random_state=SEED, algorithm="randomized")
    X = svd.fit_transform(M)
    return X, {"tfidf_vocab_size": int(M.shape[1]),
               "svd_explained_variance_ratio_sum": float(svd.explained_variance_ratio_.sum())}


def read_text(p: Path) -> str:
    return p.read_bytes().decode("utf-8", errors="replace")


# ------------------------------------------------------------------ D54
def build_d54(args):
    import pandas as pd
    src = RAW / "D54_20newsgroups_embedded" / "train-00000-of-00001.parquet"
    df = pd.read_parquet(src)
    X = np.stack([np.asarray(e, dtype=np.float64) for e in df["embedding"]])
    lab = df["newsgroup"].astype(str).to_numpy()
    counts = collections.Counter(lab.tolist())
    smallest2 = [c for c, _ in sorted(counts.items(), key=lambda kv: (kv[1], kv[0]))[:2]]
    n_anom = sum(counts[c] for c in smallest2)
    meta = {
        "source_url": "https://huggingface.co/datasets/lmcinnes/20newsgroups_embedded (data/train-00000-of-00001.parquet)",
        "source_license": "Public Domain (HF card); underlying 20 Newsgroups corpus is public",
        "documentation": "https://huggingface.co/datasets/lmcinnes/20newsgroups_embedded",
        "features": "precomputed all-mpnet-base-v2 embeddings (768-d) shipped with the HF dataset; no re-embedding",
        "construction": "All 18,170 posts kept; 20 newsgroups are clusters ordered by size. The two smallest "
                        "newsgroups are the anomaly class at natural rate (no downsampling).",
        "anomaly_origin": "natural_rare_class: two smallest natural newsgroups held out as -1",
        "embedding_model": MPNET,
        "notes": [
            "Two smallest groups (%s) total %d docs = %.1f%%; hunt doc estimated ~2-4%%, realised rate is higher (recipe followed as written)." % (
                " and ".join(smallest2), n_anom, 100.0 * n_anom / len(lab)),
            "Near-duplicate topic pairs (e.g. talk.politics.guns vs talk.politics.misc) stress Delaunay edges, as intended.",
        ],
    }
    return write_out("D54_20newsgroups_embedded", "testing", X, lab, smallest2, meta, [src])


# ------------------------------------------------------------------ D55
REUTERS_DIR = WORK / "reuters"


def parse_reuters():
    docs = []
    for f in sorted(glob.glob(str(REUTERS_DIR / "reut2-*.sgm"))):
        text = Path(f).read_bytes().decode("latin-1")
        for m in re.finditer(r"<REUTERS(.*?)>(.*?)</REUTERS>", text, re.S):
            attrs, body = m.group(1), m.group(2)
            split = re.search(r'LEWISSPLIT="(\w+)"', attrs)
            tm = re.search(r"<TOPICS>(.*?)</TOPICS>", body, re.S)
            topics = re.findall(r"<D>(.*?)</D>", tm.group(1)) if tm else []
            title = re.search(r"<TITLE>(.*?)</TITLE>", body, re.S)
            bod = re.search(r"<BODY>(.*?)</BODY>", body, re.S)
            t = html.unescape(title.group(1)).strip() if title else ""
            b = html.unescape(bod.group(1)).replace("\x03", " ").strip() if bod else ""
            docs.append({"split": split.group(1) if split else "", "topics": topics,
                         "text": (t + " " + b).strip()})
    return docs


def build_d55(args):
    docs = parse_reuters()
    single = [d for d in docs if len(d["topics"]) == 1 and d["text"]]
    cnt = collections.Counter(d["topics"][0] for d in single)
    ranked = [c for c, _ in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))]
    top10 = set(ranked[:10])
    tail = set(ranked[10:])
    n_tail = sum(cnt[c] for c in tail)
    print("docs=%d single_label_with_text=%d topics_single=%d tail_cats=%d tail_docs=%d (%.2f%%)" % (
        len(docs), len(single), len(cnt), len(tail), n_tail, 100.0 * n_tail / len(single)), flush=True)
    print("top10", [(c, cnt[c]) for c in ranked[:10]], flush=True)
    if args.stats:
        return None
    # Tail is 13.2% of single-label docs (above the hunt doc's ~5-8%): downsample the tail with a
    # fixed seed to RATE (midpoint of 5-8%), keeping all top-10 docs (same rule as downsample_class).
    RATE = 0.065
    rng = np.random.default_rng(SEED)
    top_idx = [i for i, d in enumerate(single) if d["topics"][0] in top10]
    tail_idx = [i for i, d in enumerate(single) if d["topics"][0] in tail]
    target = int(round(len(top_idx) * RATE / (1.0 - RATE)))
    n_tail_full = len(tail_idx)
    if len(tail_idx) > target:
        tail_idx = sorted(rng.choice(tail_idx, size=target, replace=False).tolist())
    keep = [single[i] for i in sorted(top_idx + tail_idx)]
    print("tail downsampled %d -> %d (rate target %.3f)" % (n_tail_full, len(tail_idx), RATE), flush=True)
    texts = [d["text"] for d in keep]
    lab = np.array([d["topics"][0] for d in keep])
    E = mpnet_embed(texts, WORK / "emb_d55_reuters_mpnet.npy").astype(np.float64)
    meta = {
        "source_url": "http://kdd.ics.uci.edu/databases/reuters21578/reuters21578.tar.gz",
        "source_license": "Reuters-21578 distribution 1.0: free for research use (see README in archive)",
        "documentation": "https://archive.ics.uci.edu/dataset/137/reuters+21578+text+categorization+collection",
        "features": "all-mpnet-base-v2 sentence embeddings (768-d) of TITLE + BODY, computed locally on perun (GPU)",
        "construction": "All 21,578 SGML docs; keep single-label docs (exactly one TOPICS entry) with non-empty text; "
                        "top-10 topics by single-label count are clusters 0..9 (ordered by size); all remaining topics "
                        "(%d categories) are the -1 anomaly class, downsampled with seed 0 to a 6.5%% rate "
                        "(full tail = %.1f%% of single-label docs, above the hunt doc's 5-8%%). LEWISSPLIT ignored (whole corpus)." % (
                            len(tail), 100.0 * n_tail / len(single)),
        "anomaly_origin": "natural_rare_class: tail topics beyond the top 10 by single-label count",
        "top10_topics": {c: cnt[c] for c in ranked[:10]},
        "embedding_model": MPNET,
        "embedding_max_seq_length": 384,
        "notes": [
            "Tail rate is set by the recipe (top-10 clusters, rest anomalous); see n_anomaly for the realised rate.",
            "Reuters copyright (Reuters Ltd); research use only per the distribution README.",
        ],
    }
    return write_out("D55_reuters21578", "holdout", E, lab, tail, meta, [RAW / "D55_reuters21578" / "reuters21578.tar.gz"])


# ------------------------------------------------------------------ D56 / D57
def build_bbc_like(stem, extracted_root, split, anomaly, src_zip, meta_extra):
    files = sorted(glob.glob(str(extracted_root / "*" / "*.txt")))
    texts, lab = [], []
    for f in files:
        texts.append(read_text(Path(f)))
        lab.append(Path(f).parent.name)
    X, extra = tfidf_svd(texts, 100)
    meta = {"features": "TF-IDF (english stopwords, min_df=2, max_df=0.95, sublinear tf) + TruncatedSVD to 100 dims, random_state=0",
            "embedding_model": None, "n_files": len(files)}
    meta.update(extra)
    meta.update(meta_extra)
    return write_out(stem, split, X, np.array(lab), {anomaly}, meta, [src_zip])


def build_d56(args):
    root = WORK / "bbc" / "bbc"
    return build_bbc_like(
        "D56_bbc_news", root, "testing", "entertainment", RAW / "D56_bbc_news" / "bbc-fulltext.zip",
        {"source_url": "http://mlg.ucd.ie/files/datasets/bbc-fulltext.zip",
         "source_license": "BBC copyright; non-commercial research use (UCD MLG page)",
         "documentation": "http://mlg.ucd.ie/datasets/bbc.html (Greene & Cunningham 2006)",
         "construction": "All 2,225 articles; 5 folders (business, entertainment, politics, sport, tech). "
                         "Anomaly = entertainment (natural rate); clusters = remaining 4 folders by size.",
         "anomaly_origin": "natural_rare_class: entertainment folder held out (high rate, not rare)",
         "notes": ["Anomaly rate ~17% is high for an anomaly class; treat as a hard-overlap stress test, not a rare-class benchmark.",
                   "Diagonal-dominance foil (graph-geometry method). TF-IDF-100 per shared rule."]})


def build_d57(args):
    root = WORK / "bbcsport" / "bbcsport"
    return build_bbc_like(
        "D57_bbc_sport", root, "holdout", "tennis", RAW / "D57_bbc_sport" / "bbcsport-fulltext.zip",
        {"source_url": "http://mlg.ucd.ie/files/datasets/bbcsport-fulltext.zip (linked from the UCD MLG BBC Sport page)",
         "source_license": "BBC copyright; non-commercial research use",
         "documentation": "http://mlg.ucd.ie/datasets/bbc.html",
         "construction": "All 737 articles; 5 folders (athletics, cricket, football, rugby, tennis). "
                         "Anomaly = smallest folder (tennis) at natural rate; clusters = other 4 by size.",
         "anomaly_origin": "natural_rare_class: smallest natural sport folder held out",
         "notes": ["Direct zip URL was not verbatim on the page; bbcsport-fulltext.zip resolved (HTTP 200) and was used.",
                   "TF-IDF-100 per shared rule."]})


# ------------------------------------------------------------------ D58
DBP = ["Company", "EducationalInstitution", "Artist", "Athlete", "OfficeHolder", "MeanOfTransportation",
       "Building", "NaturalPlace", "Village", "Animal", "Plant", "Album", "Film", "WrittenWork"]


def build_d58(args):
    import pandas as pd
    srcs = [RAW / "D58_dbpedia14" / "train-00000-of-00001.parquet",
            RAW / "D58_dbpedia14" / "test-00000-of-00001.parquet"]
    df = pd.concat([pd.read_parquet(s) for s in srcs], ignore_index=True)
    texts = (df["title"].fillna("") + ". " + df["content"].fillna("")).str.strip().tolist()
    lab = np.array([DBP[i] for i in df["label"].to_numpy()])
    anomalies = {"Animal", "WrittenWork"}  # fixed choice: 2 of 14 classes held out (14.3%)
    E = mpnet_embed(texts, WORK / "emb_d58_dbpedia_mpnet.npy").astype(np.float64)
    meta = {
        "source_url": "https://huggingface.co/datasets/fancyzhx/dbpedia_14 (train + test parquet, 560k + 70k)",
        "source_license": "CC-BY-SA 3.0 (+ GFDL) per DBpedia-14 card (Zhang et al. 2015); unverified on HF card, verify before redistribution",
        "documentation": "https://huggingface.co/datasets/fancyzhx/dbpedia_14",
        "features": "all-mpnet-base-v2 embeddings (768-d) of title + '. ' + content, computed locally on perun (GPU)",
        "construction": "All 630,000 docs (train 560k + test 70k; 14 classes). Constructed anomaly: two classes held out "
                        "as -1 (Animal, WrittenWork; 14.3%); remaining 12 classes are clusters ordered by size "
                        "(balanced; ties broken by label name).",
        "anomaly_origin": "constructed: held-out ontology classes Animal and WrittenWork",
        "embedding_model": MPNET,
        "embedding_max_seq_length": 384,
        "notes": ["Holding out 2 of 14 classes (14.3%, top of the 7-14% range) is a fixed choice, not randomized.",
                  "Scale stress test (n=630k); npz is large (~3.9 GB float64)."],
    }
    return write_out("D58_dbpedia14", "holdout", E, lab, anomalies, meta, srcs)


# ------------------------------------------------------------------ D59
def build_d59(args):
    src = RAW / "D59_huffpost" / "News_Category_Dataset_v2.json"
    cats, texts = [], []
    with open(src, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            cats.append(r["category"])
            texts.append(((r.get("headline") or "") + " " + (r.get("short_description") or "")).strip())
    lab = np.array(cats)
    counts = collections.Counter(cats)
    bottom10 = [c for c, _ in sorted(counts.items(), key=lambda kv: (kv[1], kv[0]))[:10]]
    n_anom = sum(counts[c] for c in bottom10)
    E = mpnet_embed(texts, WORK / "emb_d59_huffpost_mpnet.npy").astype(np.float64)
    meta = {
        "source_url": "https://huggingface.co/datasets/khalidalt/HuffPost (News_Category_Dataset_v2.json, Misra 2022)",
        "source_license": "HF metadata tag cc0-1.0 (hunt doc expected non-commercial terms; verify upstream before redistribution)",
        "documentation": "https://huggingface.co/datasets/khalidalt/HuffPost",
        "features": "all-mpnet-base-v2 embeddings (768-d) of headline + ' ' + short_description, computed locally on perun (GPU)",
        "construction": "All 200,853 records; 41 categories. Anomaly = bottom-10 categories by count (natural rate, "
                        "no downsampling); clusters = remaining 31 categories ordered by size.",
        "anomaly_origin": "natural_rare_class: 10 smallest natural categories held out",
        "anomaly_categories": bottom10,
        "embedding_model": MPNET,
        "embedding_max_seq_length": 384,
        "notes": ["Bottom-10 categories total %d docs = %.2f%%; hunt doc estimated ~3-5%%, realised rate is higher (recipe followed as written)." % (
                      n_anom, 100.0 * n_anom / len(cats)),
                  "Near-synonym categories (ARTS / ARTS & CULTURE / CULTURE & ARTS) make overlap expected."],
    }
    return write_out("D59_huffpost", "holdout", E, lab, bottom10, meta, [src])


# ------------------------------------------------------------------ D60
def build_d60(args):
    src = WORK / "sms" / "SMSSpamCollection"
    labs, texts = [], []
    with open(src, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            l, t = line.split("\t", 1)
            labs.append(l)
            texts.append(t)
    X, extra = tfidf_svd(texts, 100)
    meta = {
        "source_url": "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip",
        "source_license": "CC BY 4.0 (UCI SMS Spam Collection, Almeida & Gomez Hidalgo)",
        "documentation": "https://archive.ics.uci.edu/dataset/228/sms+spam+collection",
        "features": "TF-IDF (english stopwords, min_df=2, max_df=0.95, sublinear tf) + TruncatedSVD to 100 dims, random_state=0",
        "construction": "All 5,574 messages; anomaly = spam (747, natural rate); single cluster = ham (k=1).",
        "anomaly_origin": "natural: spam messages as -1; clusters are ham only",
        "embedding_model": None,
        "notes": ["k=1 by construction, so this is weak as a clustering benchmark; use as an anomaly/geometry stress test.",
                  "Adversarial spam vocabulary (short messages, numbers, URLs) is the point."],
    }
    meta.update(extra)
    return write_out("D60_sms_spam", "holdout", X, np.array(labs), {"spam"}, meta, [src])


BUILDERS = {"d54": build_d54, "d55": build_d55, "d56": build_d56, "d57": build_d57,
            "d58": build_d58, "d59": build_d59, "d60": build_d60}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("key", choices=sorted(BUILDERS))
    ap.add_argument("--stats", action="store_true")
    args = ap.parse_args()
    BUILDERS[args.key](args)


if __name__ == "__main__":
    main()
