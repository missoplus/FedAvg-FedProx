# server.py
import os, csv, time
import flwr as fl
import numpy as np

def make_eval_agg(recorder):
    def _agg(eval_metrics_list):
        """
        In newer versions of Flower, this argument is usually given as List[Dict[str, Scalar]].
        But for compatibility, we also handle tuple or EvaluateRes formats.
        """
        accs = []

        for item in eval_metrics_list:
            metrics = None
            # Common new case: Dict[str, Scalar]
            if isinstance(item, dict):
                metrics = item
            # Some versions: Tuple[client, Dict]
            elif isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], dict):
                metrics = item[1]
            # Older versions: Tuple[client, EvaluateRes] with a .metrics field
            elif isinstance(item, tuple) and len(item) == 2 and hasattr(item[1], "metrics"):
                metrics = item[1].metrics

            if metrics is None:
                continue
            if "acc" in metrics:
                try:
                    accs.append(float(metrics["acc"]))
                except Exception:
                    pass

        if not accs:
            # If there are no metrics, return nothing
            return {}

        m = float(np.mean(accs))
        s = float(np.std(accs, ddof=0))
        recorder.append((m, s))
        print(f"[server] Round {len(recorder)} agg eval -> {{'acc_mean': {m:.4f}, 'acc_std': {s:.4f}}}")
        return {"acc_mean": m, "acc_std": s}
    return _agg

def write_csv(history, strategy_name):
    ts = int(time.time())
    path = f"history_{strategy_name}_{ts}.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["round", "acc_mean", "acc_std"])
        for r, (m, s) in enumerate(history, start=1):
            w.writerow([r, m, s])
    print(f"[server] wrote {path}")

def main():
    addr = os.getenv("SERVER_ADDR","127.0.0.1:8081")
    num_clients = int(os.getenv("NUM_CLIENTS","3"))
    rounds = int(os.getenv("ROUNDS","3"))
    strategy_name = os.getenv("STRATEGY","fedavg").lower()
    prox_mu = float(os.getenv("PROX_MU","0.0"))

    eval_hist = []

    strategy_obj = fl.server.strategy.FedAvg(
        fraction_fit=1.0,
        min_fit_clients=num_clients,
        min_available_clients=num_clients,
        on_fit_config_fn=lambda rnd: {"epochs": 1, "prox_mu": prox_mu},
        evaluate_metrics_aggregation_fn=make_eval_agg(eval_hist),
    )

    print(f"[server] {strategy_name.upper()} on {addr} (clients={num_clients}, rounds={rounds}, prox_mu={prox_mu})")
    fl.server.start_server(
        server_address=addr,
        strategy=strategy_obj,
        config=fl.server.ServerConfig(num_rounds=rounds),
    )

    # After training is finished
    write_csv(eval_hist, strategy_name)

if __name__=="__main__":
    main()
