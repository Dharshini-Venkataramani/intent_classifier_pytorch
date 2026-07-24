import matplotlib.pyplot as plt

# Your actual results from view_runs.py
runs = [
    {"config": "embed=64, lr=0.001, ep=100", "acc": 0.5714},
    {"config": "embed=64, lr=0.01, ep=50", "acc": 0.7143},
    {"config": "embed=32, lr=0.01, ep=50 (a)", "acc": 0.4286},
    {"config": "embed=32, lr=0.01, ep=50 (b)", "acc": 0.8571},
    {"config": "embed=32, lr=0.01, ep=50 (c)", "acc": 0.8571},
    {"config": "embed=32, lr=0.01, ep=50 (d)", "acc": 0.7143},
]

configs = [r["config"] for r in runs]
accs = [r["acc"] for r in runs]

plt.figure(figsize=(10, 5))
bars = plt.barh(configs, accs, color="steelblue")
plt.xlabel("Test Accuracy")
plt.title("MLflow Experiment Comparison — Intent Classifier")
plt.xlim(0, 1)

# Add accuracy labels on each bar
for bar, acc in zip(bars, accs):
    plt.text(acc + 0.01, bar.get_y() + bar.get_height()/2, f"{acc:.2f}", va="center")

plt.tight_layout()
plt.savefig("mlflow_run_comparison.png", dpi=150)
plt.show()
print("Saved: mlflow_run_comparison.png")