import numpy as np, os, hashlib
import torch
from torchvision import datasets

root = "work/data"
os.makedirs(root, exist_ok=True)
tr = datasets.MNIST(root=root, train=True, download=True)
te = datasets.MNIST(root=root, train=False, download=True)
Xtr = tr.data.numpy().astype(np.uint8)
ytr = tr.targets.numpy().astype(np.uint8)
Xte = te.data.numpy().astype(np.uint8)
yte = te.targets.numpy().astype(np.uint8)
print("train", Xtr.shape, ytr.shape, "test", Xte.shape, yte.shape)
print("class counts train:", np.bincount(ytr), "test:", np.bincount(yte))
np.savez_compressed("work/data/mnist.npz", Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte)
for name, a in [("Xtr", Xtr), ("Xte", Xte)]:
    print(name, "sha256", hashlib.sha256(a.tobytes()).hexdigest()[:32], "mean", a.mean(), "max", a.max())
print("saved work/data/mnist.npz", os.path.getsize("work/data/mnist.npz"))
