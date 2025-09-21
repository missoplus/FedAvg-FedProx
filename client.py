import os, time
import flwr as fl
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from models import MLP
from data_mnist import load_mnist_per_client

def _get_int(name, default):
    try: return int(os.getenv(name, str(default)))
    except: return default

SERVER_ADDR = os.getenv("SERVER_ADDR","127.0.0.1:8081")
CLIENT_ID   = _get_int("CLIENT_ID", 0)
NUM_CLIENTS = _get_int("NUM_CLIENTS", 3)
BATCH_SIZE  = _get_int("BATCH_SIZE", 64)
EPOCHS_PER_ROUND = _get_int("EPOCHS", 1)
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

class FedClient(fl.client.NumPyClient):
    def __init__(self, tl: DataLoader, te: DataLoader):
        self.model = MLP().to(DEVICE)
        self.tl, self.te = tl, te

    def get_parameters(self, config):  # ← Flower calls this with keyword argument
        return [p.detach().cpu().numpy() for p in self.model.state_dict().values()]

    def set_parameters(self, params):
        sd = self.model.state_dict()
        for (k,_), w in zip(sd.items(), params): sd[k] = torch.tensor(w)
        self.model.load_state_dict(sd, strict=False)

    def fit(self, parameters, config):
        if parameters: self.set_parameters(parameters)
        prox_mu = float(config.get("prox_mu", 0.0))
        w0 = [p.detach().clone().to(DEVICE) for p in self.model.parameters()] if prox_mu>0 else None
        opt = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        epochs = int(config.get("epochs", EPOCHS_PER_ROUND))
        self.model.train()
        for _ in range(epochs):
            for xb, yb in self.tl:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                opt.zero_grad()
                logits = self.model(xb)
                loss = F.cross_entropy(logits, yb)
                if prox_mu>0 and w0 is not None:
                    prox = 0.0
                    for p, p0 in zip(self.model.parameters(), w0):
                        prox = prox + torch.sum((p - p0) ** 2)
                    loss = loss + (prox_mu/2.0)*prox
                loss.backward(); opt.step()
        return self.get_parameters(config), len(self.tl.dataset), {}

    def evaluate(self, parameters, _):
        if parameters: self.set_parameters(parameters)
        self.model.eval(); correct=0; total=0
        with torch.no_grad():
            for xb,yb in self.te:
                xb,yb = xb.to(DEVICE), yb.to(DEVICE)
                pred = self.model(xb).argmax(1)
                correct += (pred==yb).sum().item(); total += yb.numel()
        acc = correct/total
        return float(1-acc), total, {"acc": float(acc)}

def main():
    part = os.getenv("PARTITION","iid")
    alpha_env = os.getenv("DIRICHLET_ALPHA","")
    alpha = float(alpha_env) if alpha_env.strip()!="" else 0.3
    download = (CLIENT_ID==0)
    tls, te = load_mnist_per_client(
        num_clients=NUM_CLIENTS, batch_size=BATCH_SIZE, root="./data",
        download=download, partition=part, alpha=alpha, seed=42
    )
    print(f"[client {CLIENT_ID}] start | partition={part} alpha={alpha} download={download}", flush=True)
    client = FedClient(tls[CLIENT_ID], te)

    for attempt in range(1,6):
        try:
            print(f"[client {CLIENT_ID}] connect {SERVER_ADDR} ({attempt}/5)")
            fl.client.start_client(server_address=SERVER_ADDR, client=client.to_client())
            break
        except Exception as e:
            print(f"[client {CLIENT_ID}] retry after error: {e}"); time.sleep(2)

if __name__=="__main__": main()
