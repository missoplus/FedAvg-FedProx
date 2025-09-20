import glob, csv, os
import matplotlib.pyplot as plt

def read_csv(path):
    rounds, accm = [], []
    with open(path, "r", newline="") as f:
        for i, row in enumerate(csv.DictReader(f)):
            rounds.append(int(row["round"]))
            accm.append(float(row["acc_mean"]))
    return rounds, accm

def main():
    files = sorted(glob.glob("history_*.csv"))
    if not files:
        print("No CSV files (history_*.csv) found."); return
    plt.figure()
    for fp in files:
        r, a = read_csv(fp)
        label = os.path.splitext(os.path.basename(fp))[0]
        plt.plot(r, a, marker="o", label=label)
    plt.xlabel("Round"); plt.ylabel("Accuracy (mean)")
    plt.title("FedAvg vs FedProx (sweep)")
    plt.grid(True); plt.legend(); plt.tight_layout()
    plt.savefig("comparison_acc_mean.png", dpi=150)
    print("Saved: comparison_acc_mean.png")

if __name__=="__main__": main()
