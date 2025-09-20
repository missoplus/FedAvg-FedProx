import os, sys, subprocess, time
PY = sys.executable
ROOT = os.path.dirname(os.path.abspath(__file__))

SERVER_ADDR="127.0.0.1:8081"; NUM_CLIENTS=3; BATCH_SIZE=128
ROUNDS_LIST=[10]; EPOCHS_LIST=[1]
PARTITIONS=[("iid", None), ("dirichlet", 0.3)]
PROX_MUS=[0.0, 0.01, 0.05, 0.1]

def run_once(strategy, rounds, epochs, partition, alpha, mu):
    env = {**os.environ}
    env.update({
        "SERVER_ADDR": SERVER_ADDR, "NUM_CLIENTS": str(NUM_CLIENTS),
        "ROUNDS": str(rounds), "EPOCHS": str(epochs), "BATCH_SIZE": str(BATCH_SIZE),
        "STRATEGY": strategy, "PROX_MU": str(mu),
        "PARTITION": partition, "DIRICHLET_ALPHA": "" if alpha is None else str(alpha),
    })
    print(f"\n=== RUN strategy={strategy}, rounds={rounds}, epochs={epochs}, part={partition}, alpha={alpha}, mu={mu} ===")
    t0=time.time(); subprocess.run([PY, f"{ROOT}/run_all.py"], env=env, check=True)
    print(f"=== DONE in {time.time()-t0:.1f}s ===")

def main():
    for r in ROUNDS_LIST:
        for e in EPOCHS_LIST:
            for part, alpha in PARTITIONS:
                run_once("fedavg", r, e, part, alpha, 0.0)
                for mu in PROX_MUS[1:]:
                    run_once("fedprox", r, e, part, alpha, mu)

if __name__=="__main__": main()
