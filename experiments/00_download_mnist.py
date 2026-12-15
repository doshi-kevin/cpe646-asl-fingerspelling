"""Build data/sign_mnist.npz from the Hugging Face parquet shards of Voxel51/American-Sign-Language-MNIST
(a mirror of Kaggle Sign Language MNIST). Letters come from data/mnist_samples.json (FiftyOne index).
Shards: .../resolve/refs%2Fconvert%2Fparquet/default/{train,test}/0000.parquet  (saved as data/mnist_{train,test}.parquet).
Row n of each shard is the n-th file in lexicographic path order; we verify this by comparing JPEG byte sizes with the index."""
import json, io, re, numpy as np, pandas as pd
from PIL import Image
S = json.load(open("data/mnist_samples.json"))["samples"]
meta = {}
for sp_ in ("train", "test"):   # parquet rows follow lexicographic order of file path (data_0, data_1, data_10, ...)
    for n, s in enumerate(sorted((s for s in S if f"/{sp_}_" in s["filepath"]), key=lambda s: s["filepath"])):
        meta[(sp_, n)] = (s["ground_truth"]["label"], s["metadata"]["size_bytes"])
X, y, sp = [], [], []
for split in ("train", "test"):
    df = pd.read_parquet(f"data/mnist_{split}.parquet")
    for n, im in enumerate(df.image):
        lab, size = meta[(split, n)]
        assert len(im["bytes"]) == size, (split, n)       # row/file alignment check
        X.append(np.array(Image.open(io.BytesIO(im["bytes"])).convert("L"), dtype=np.uint8)); y.append(lab); sp.append(split)
X = np.stack(X); y = np.array(y); sp = np.array(sp)
np.savez_compressed("data/sign_mnist.npz", X=X, y=y, split=sp)
print(X.shape, sorted(np.unique(y)), (sp == "train").sum(), (sp == "test").sum())
