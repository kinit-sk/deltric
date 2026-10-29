import hashlib, json, sys, shutil
from pathlib import Path
R = Path.home() / "data_hunt" / "raw"
URLS = {
 "45_usps": ["https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass/usps.bz2", "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass/usps.t.bz2"],
 "46_mnist_test": ["https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz", "https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz"],
 "47_cifar10": ["https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"],
 "48_cifar100": ["https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz"],
 "49_coil100": ["https://www.cs.columbia.edu/CAVE/databases/SLAM_coil-20_coil-100/coil-100/coil-100.zip"],
 "50_caltech101": ["https://data.caltech.edu/api/records/mzrjq-6wc02/files/caltech-101.zip/content"],
 "51_caltech256": ["https://data.caltech.edu/api/records/nyy15-4j048/files/256_ObjectCategories.tar/content"],
 "52_stl10": ["https://ai.stanford.edu/~acoates/stl10/stl10_binary.tar.gz"],
 "53_orl_att": ["https://www.cl.cam.ac.uk/research/dtg/attarchive/pub/data/att_faces.tar.Z"],
}
NEW = {"45_usps":"D45_usps","46_mnist_test":"D46_mnist_test","47_cifar10":"D47_cifar10","48_cifar100":"D48_cifar100","49_coil100":"D49_coil100","50_caltech101":"D50_caltech101","51_caltech256":"D51_caltech256","52_stl10":"D52_stl10","53_orl_att":"D53_orl_att"}
for old, urls in URLS.items():
    d = R / old
    files = [f for f in sorted(d.iterdir()) if f.is_file() and f.name != "manifest.json"]
    man = {"downloaded_utc_note": "fetched 2026-10-08 by worker D45-D53 (curl -L)", "urls": urls, "files": []}
    for f in files:
        h = hashlib.sha256(f.read_bytes()).hexdigest()
        man["files"].append({"name": f.name, "bytes": f.stat().st_size, "sha256": h})
    (d / "manifest.json").write_text(json.dumps(man, indent=2) + "\n")
    ex = d / "extracted"
    if ex.exists():
        shutil.rmtree(ex)
    new = R / NEW[old]
    if not new.exists():
        d.rename(new)
    print(NEW[old], [(x["name"], x["bytes"]) for x in man["files"]])
