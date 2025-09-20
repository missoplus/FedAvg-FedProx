# server.py
import os, time, csv
import numpy as np
import flwr as fl

def aggregate_eval_metrics(eval_metrics):
    # eval_metrics: [(num_examples, metrics_dict), ...]
    accs = [float(m["acc"]) for (n, m) in eval_metrics if isinstance(m, dict) and "acc" in m]
    if not accs:
        return {}
    return {"acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs))}

def main():
    server_addr = os.getenv("SERVER_ADDR", "127.0.0.1:8081")
    num_clients = int(os.getenv("NUM_CLIENTS", "3"))
    rounds = int(os.getenv("ROUNDS", "3"))
    strategy_name = os.getenv("STRATEGY", "fedavg").lower()  # fedavg | fedprox
    prox_mu = float(os.getenv("PROX_MU", "0.0"))

    # CSV برای لاگ متریک‌ها
    logfile = f"history_{strategy_name}_{int(time.time())}.csv"
    with open(logfile, "w", newline="") as f:
        csv.writer(f).writerow(["round", "acc_mean", "acc_std"])

    round_counter = {"r": 0}
    def eval_metrics_agg_fn(eval_metrics):
        agg = aggregate_eval_metrics(eval_metrics)
        if agg:
            round_counter["r"] += 1
            with open(logfile, "a", newline="") as f:
                csv.writer(f).writerow([round_counter["r"], agg["acc_mean"], agg["acc_std"]])
            print(f"[server] Round {round_counter['r']} agg eval -> {agg}")
        return agg

    def on_fit_config_fn(rnd: int):
        cfg = {"epochs": 1}
        if strategy_name == "fedprox":
            cfg["prox_mu"] = prox_mu  # به کلاینت می‌گوید ترم پروکس را فعال کند
        return cfg

    strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0,
        min_fit_clients=num_clients,
        min_available_clients=num_clients,
        on_fit_config_fn=on_fit_config_fn,
        evaluate_metrics_aggregation_fn=eval_metrics_agg_fn,
    )

    print(f"[server] {strategy_name.upper()} on {server_addr} (clients={num_clients}, rounds={rounds}, prox_mu={prox_mu})")
    fl.server.start_server(
        server_address=server_addr,
        strategy=strategy,
        config=fl.server.ServerConfig(num_rounds=rounds),
    )

if __name__ == "__main__":
    main()
