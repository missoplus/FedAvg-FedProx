# run_all.py
import os, sys, time, subprocess, signal

ADDR = os.getenv("SERVER_ADDR", "127.0.0.1:8081")
NUM_CLIENTS = int(os.getenv("NUM_CLIENTS", "3"))
ROUNDS = int(os.getenv("ROUNDS", "3"))
EPOCHS = os.getenv("EPOCHS", "1")
BATCH_SIZE = os.getenv("BATCH_SIZE", "64")
STRATEGY = os.getenv("STRATEGY", "fedavg").lower()  # fedavg | fedprox
PROX_MU = os.getenv("PROX_MU", "0.0")               # فقط برای fedprox

PY = sys.executable
procs = []

def launch(cmd, env=None):
    env = {**os.environ, **(env or {})}
    return subprocess.Popen(cmd, env=env)

try:
    print(f"[runner] starting server on {ADDR} with STRATEGY={STRATEGY}")
    srv_env = {
        "SERVER_ADDR": ADDR,
        "NUM_CLIENTS": str(NUM_CLIENTS),
        "ROUNDS": str(ROUNDS),
        "STRATEGY": STRATEGY,
        "PROX_MU": PROX_MU,
    }
    srv = launch([PY, "server.py"], env=srv_env)
    procs.append(srv)
    time.sleep(3)  # صبر تا سرور بایند شود

    for cid in range(NUM_CLIENTS):
        print(f"[runner] starting client {cid}")
        cli_env = {
            "SERVER_ADDR": ADDR,
            "CLIENT_ID": str(cid),
            "NUM_CLIENTS": str(NUM_CLIENTS),
            "EPOCHS": EPOCHS,
            "BATCH_SIZE": BATCH_SIZE,
        }
        procs.append(launch([PY, "client.py"], env=cli_env))
        time.sleep(1)

    for p in procs:
        p.wait()
except KeyboardInterrupt:
    for p in procs:
        try:
            if p.poll() is None:
                if os.name == "nt":
                    p.send_signal(signal.CTRL_BREAK_EVENT)
                else:
                    p.terminate()
        except:
            pass
finally:
    print("[runner] done.")
