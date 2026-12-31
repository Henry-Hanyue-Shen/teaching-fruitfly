import numpy as np
d = np.load("work/data/mnist.npz")
y = d["ytr"]
rng = np.random.default_rng(0)
val_idx = []
for c in range(10):
    idx = np.where(y == c)[0]
    pick = rng.choice(idx, size=600, replace=False)
    val_idx.append(pick)
val_idx = np.sort(np.concatenate(val_idx))
mask = np.zeros(len(y), bool); mask[val_idx] = True
train_idx = np.where(~mask)[0]
assert len(val_idx) == 6000 and len(train_idx) == 54000
np.savez("work/data/split.npz", train_idx=train_idx, val_idx=val_idx)
print("val per class:", np.bincount(y[val_idx]))
print("train per class:", np.bincount(y[train_idx]))
print("saved work/data/split.npz")
