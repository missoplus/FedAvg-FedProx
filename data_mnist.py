# data_mnist.py
from typing import List, Tuple
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import os, time

def _wait_for_mnist_ready(root: str, timeout_s: int = 90):
    raw_dir = os.path.join(root, "MNIST", "raw")
    needed = [
        "train-images-idx3-ubyte",
        "train-labels-idx1-ubyte",
        "t10k-images-idx3-ubyte",
        "t10k-labels-idx1-ubyte",
    ]
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if os.path.isdir(raw_dir):
            existing = os.listdir(raw_dir)
            if all(any(f.startswith(n) for f in existing) for n in needed):
                return
        time.sleep(1)
    # اگر به تایم‌اوت رسیدیم هم ادامه می‌دهیم؛ اغلب کافی است

def load_mnist_per_client(
    num_clients: int = 3,
    batch_size: int = 64,
    root: str = "./data",
    download: bool = False,     # ← فقط برای یک کلاینت True
) -> Tuple[List[DataLoader], DataLoader]:
    tfm = transforms.Compose([transforms.ToTensor()])

    if download:
        train = datasets.MNIST(root, train=True,  download=True,  transform=tfm)
        test  = datasets.MNIST(root, train=False, download=True,  transform=tfm)
    else:
        _wait_for_mnist_ready(root, timeout_s=90)
        train = datasets.MNIST(root, train=True,  download=False, transform=tfm)
        test  = datasets.MNIST(root, train=False, download=False, transform=tfm)

    # تقسیم IID (تقریباً مساوی؛ remainder به آخری)
    n = len(train)
    base = n // num_clients
    sizes = [base] * (num_clients - 1) + [n - base * (num_clients - 1)]

    parts = random_split(train, sizes)
    train_loaders = [DataLoader(p, batch_size=batch_size, shuffle=True) for p in parts]
    test_loader = DataLoader(test, batch_size=batch_size, shuffle=False)
    return train_loaders, test_loader
