# client.py
import os, time
import flwr as fl
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from models import MLP
from data_mnist import load_mnist_per_client

def get_env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except Exception:
        return default

SERVER_ADDR = os.getenv("SERVER_ADDR", "127.0.0.1:8081")
CLIENT_ID   = get_env_int("CLIENT_ID", 0)
NUM_CLIENTS = get_env_int("NUM_CLIENTS", 3)
BATCH_SIZE  = get_env_int("BATCH_SIZE", 64)
EPOCHS_PER_ROUND = get_env_int("EPOCHS", 1)
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

class FedClient(fl.client.NumPyClient):
    def __init__(self, train_loader: DataLoader, test_loader: DataLoader):
        self.model = MLP().to(DEVICE)
        self.train_loader = train_loader
        self.test_loader = test_loader

    def get_parameters(self, config):
        return [p.detach().cpu().numpy() for p in self.model.state_dict().values()]

    def set_parameters(self, params):
        sd = self.model.state_dict()
        for (k, _), w in zip(sd.items(), params):
            sd[k] = torch.tensor(w)
        self.model.load_state_dict(sd, strict=False)

    def fit(self, parameters, config):
        if parameters:
            self.set_parameters(parameters)

        prox_mu = float(config.get("prox_mu", 0.0))
        w0 = None
        if prox_mu > 0.0:
            w0 = [p.detach().clone().to(DEVICE) for p in self.model.parameters()]

        self.model.train()
        opt = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        epochs = int(config.get("epochs", EPOCHS_PER_ROUND))

        for _ in range(epochs):
            for xb, yb in self.train_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                opt.zero_grad()
                logits = self.model(xb)
                loss = F.cross_entropy(logits, yb)
                if prox_mu > 0.0 and w0 is not None:
                    prox_term = 0.0
                    for p, p0 in zip(self.model.parameters(), w0):
                        prox_term = prox_term + torch.sum((p - p0) ** 2)
                    loss = loss + (prox_mu / 2.0) * prox_term
                loss.backward()
                opt.step()

        num_examples = len(self.train_loader.dataset)
        return self.get_parameters(config), num_examples, {}

    def evaluate(self, parameters, config):
        if parameters:
            self.set_parameters(parameters)
        self.model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for xb, yb in self.test_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                pred = self.model(xb).argmax(1)
                correct += (pred == yb).sum().item()
                total   += yb.numel()
        acc = correct / total
        return float(1 - acc), total, {"acc": float(acc)}

def main():
    # فقط Client 0 دانلود می‌کند، بقیه منتظر آماده‌شدن کش می‌مانند
    download_flag = (CLIENT_ID == 0)
    train_loaders, test_loader = load_mnist_per_client(
        num_clients=NUM_CLIENTS,
        batch_size=BATCH_SIZE,
        root="./data",
        download=download_flag,
    )
    client = FedClient(train_loaders[CLIENT_ID], test_loader)

    for attempt in range(1, 6):
        try:
            print(f"[client {CLIENT_ID}] Connecting to {SERVER_ADDR} (attempt {attempt}/5) ...")
            fl.client.start_client(server_address=SERVER_ADDR, client=client.to_client())
            break
        except Exception as e:
            print(f"[client {CLIENT_ID}] Connection failed: {e}")
            time.sleep(2)

if __name__ == "__main__":
    main()
