"""Download raw sources for D01-D28 into ~/data_hunt/raw/<id>_<slug>/ with manifest.json."""
import hashlib, json, os, sys, urllib.request
from pathlib import Path

RAW = Path(os.path.expanduser("~/data_hunt/raw"))
UCI = "https://archive.ics.uci.edu/static/public"
AD = "https://raw.githubusercontent.com/Minqi824/ADBench/main/adbench/datasets/Classical"
CL = "https://github.com/gagolews/clustering-data-v1/raw/v1.1.0"

SOURCES = {
    "D01_ecoli": [("ecoli.data.gz", f"{CL}/uci/ecoli.data.gz"), ("ecoli.labels0.gz", f"{CL}/uci/ecoli.labels0.gz")],
    "D02_mnist_clustbench": [("digits.data.gz", f"{CL}/mnist/digits.data.gz"), ("digits.labels0.gz", f"{CL}/mnist/digits.labels0.gz")],
    "D03_steel_fault_adbench": [("12_fault.npz", f"{AD}/12_fault.npz"), ("steel_uci198.zip", f"{UCI}/198/steel+plates+faults.zip")],
    "D04_landsat_adbench": [("19_landsat.npz", f"{AD}/19_landsat.npz"), ("statlog_landsat_uci146.zip", f"{UCI}/146/statlog+landsat+satellite.zip")],
    "D05_optdigits_adbench": [("26_optdigits.npz", f"{AD}/26_optdigits.npz"), ("optdigits_uci80.zip", f"{UCI}/80/optical+recognition+of+handwritten+digits.zip")],
    "D06_yeast_adbench": [("47_yeast.npz", f"{AD}/47_yeast.npz"), ("yeast_uci110.zip", f"{UCI}/110/yeast.zip")],
    "D07_satellite_adbench": [("30_satellite.npz", f"{AD}/30_satellite.npz"), ("statlog_landsat_uci146.zip", f"{UCI}/146/statlog+landsat+satellite.zip")],
    "D08_http_adbench": [("16_http.npz", f"{AD}/16_http.npz")],
    "D09_smtp_adbench": [("34_smtp.npz", f"{AD}/34_smtp.npz")],
    "D10_mnist_odds_adbench": [("24_mnist.npz", f"{AD}/24_mnist.npz")],
    "D11_annthyroid": [("2_annthyroid.npz", f"{AD}/2_annthyroid.npz"), ("thyroid_uci102.zip", f"{UCI}/102/thyroid+disease.zip")],
    "D12_seismic_bumps": [("seismic_bumps_uci266.zip", f"{UCI}/266/seismic+bumps.zip")],
    "D13_pima_adbench": [("29_Pima.npz", f"{AD}/29_Pima.npz")],
    "D14_breastw_wisconsin_original": [("breast_cancer_wisconsin_uci15.zip", f"{UCI}/15/breast+cancer+wisconsin+original.zip")],
    "D15_lymphography": [("lymphography_uci63.zip", f"{UCI}/63/lymphography.zip")],
    "D16_wine_clustering": [("wine_uci109.zip", f"{UCI}/109/wine.zip")],
    "D17_vertebral_column": [("vertebral_column_uci212.zip", f"{UCI}/212/vertebral+column.zip")],
    "D18_steel_tabular": [("steel_uci198.zip", f"{UCI}/198/steel+plates+faults.zip")],
    "D19_oil_spill_openml311": [("oil_spill.arff", "https://openml.org/data/v1/download/52215/oil_spill.arff")],
    "D20_wall_following": [("wall_following_uci194.zip", f"{UCI}/194/wall+following+robot+navigation+data.zip")],
    "D21_first_order_theorem_proving": [("fotp_uci249.zip", f"{UCI}/249/first+order+theorem+proving.zip")],
    "D22_landsat_full_uci146": [("statlog_landsat_uci146.zip", f"{UCI}/146/statlog+landsat+satellite.zip")],
    "D23_wine_quality": [("wine_quality_uci186.zip", f"{UCI}/186/wine+quality.zip")],
    "D24_dermatology": [("dermatology_uci33.zip", f"{UCI}/33/dermatology.zip")],
    "D25_gas_sensor_drift": [("gas_drift_uci224.zip", f"{UCI}/224/gas+sensor+array+drift+dataset.zip")],
    "D26_segment": [("image_segmentation_uci50.zip", f"{UCI}/50/image+segmentation.zip")],
    "D27_optdigits_full_uci80": [("optdigits_uci80.zip", f"{UCI}/80/optical+recognition+of+handwritten+digits.zip")],
    "D28_letter_full_uci59": [("letter_recognition_uci59.zip", f"{UCI}/59/letter+recognition.zip")],
}

def main(only=None):
    for did, files in SOURCES.items():
        if only and did not in only:
            continue
        d = RAW / did
        d.mkdir(parents=True, exist_ok=True)
        man = {}
        for fname, url in files:
            dest = d / fname
            if not dest.exists() or dest.stat().st_size == 0:
                req = urllib.request.Request(url, headers={"User-Agent": "deltric-bench/1.0"})
                with urllib.request.urlopen(req, timeout=900) as r, open(dest, "wb") as f:
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
            h = hashlib.sha256(dest.read_bytes()).hexdigest()
            man[fname] = {"url": url, "bytes": dest.stat().st_size, "sha256": h}
            print(did, fname, dest.stat().st_size, h[:12], flush=True)
        (d / "manifest.json").write_text(json.dumps(man, indent=2) + "\n")

if __name__ == "__main__":
    main(set(sys.argv[1:]) or None)
