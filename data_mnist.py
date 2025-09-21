from typing import List, Tuple
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms
import numpy as np
import os, time

def _wait_for_mnist_ready(root: str, timeout_s: int = 90):
    raw = os.path.join(root, "MNIST", "raw")
    needed = [
        "train-images-idx3-ubyte", "train-labels-idx1-ubyte",
        "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte",
    ]
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if os.path.isdir(raw):
            files = os.listdir(raw)
            if all(any(f.startswith(n) for f in files) for n in needed): return
        time.sleep(1)

def _dirichlet_partition(labels: np.ndarray, num_clients: int, alpha: float, seed: int = 42):
    rng = np.random.default_rng(seed)
    K = int(labels.max()) + 1
    idx_per_client = [[] for _ in range(num_clients)]
    for c in range(K):
        idx_c = np.where(labels == c)[0]
        rng.shuffle(idx_c)
        props = rng.dirichlet([alpha] * num_clients)
        cuts = (np.cumsum(props) * len(idx_c)).astype(int)
        prev = 0
        for k, cut in enumerate(cuts):
            idx_per_client[k].extend(idx_c[prev:cut].tolist())
            prev = cut
    for k in range(num_clients): rng.shuffle(idx_per_client[k])
    return idx_per_client

def load_mnist_per_client(
    num_clients: int = 3,
    batch_size: int = 64,
    root: str = "./data",
    download: bool = False,      # Only Client 0 should set this to True
    partition: str = "iid",      # "iid" or "dirichlet"
    alpha: float = 0.3,
    seed: int = 42,
) -> Tuple[List[DataLoader], DataLoader]:
    tfm = transforms.Compose([transforms.ToTensor()])
    if download:
        train = datasets.MNIST(root, train=True,  download=True,  transform=tfm)
        test  = datasets.MNIST(root, train=False, download=True,  transform=tfm)
    else:
        _wait_for_mnist_ready(root, timeout_s=90)
        train = datasets.MNIST(root, train=True,  download=False, transform=tfm)
        test  = datasets.MNIST(root, train=False, download=False, transform=tfm)

    if partition.lower() == "iid":
        n = len(train)
        base = n // num_clients
        sizes = [base]*(num_clients-1) + [n - base*(num_clients-1)]
        idx = np.arange(n)
        np.random.default_rng(seed).shuffle(idx)
        splits = np.split(idx, np.cumsum(sizes)[:-1])
        parts = [Subset(train, s.tolist()) for s in splits]
    else:
        y = np.array(train.targets)
        idxs = _dirichlet_partition(y, num_clients=num_clients, alpha=alpha, seed=seed)
        parts = [Subset(train, s) for s in idxs]

    train_loaders = [DataLoader(p, batch_size=batch_size, shuffle=True) for p in parts]
    test_loader = DataLoader(test, batch_size=batch_size, shuffle=False)
    return train_loaders, test_loader
