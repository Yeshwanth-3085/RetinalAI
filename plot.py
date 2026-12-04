import os
import pandas as pd
import matplotlib.pyplot as plt

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# ================== FIND LATEST CSV ==================
files = [
    f for f in os.listdir(RESULTS_DIR)
    if f.startswith("training_history") and f.endswith(".csv")
]

if not files:
    raise FileNotFoundError("No training_history CSV found in results/")

latest_file = max(files)  # latest by timestamp
csv_path = os.path.join(RESULTS_DIR, latest_file)

print(f"Using file: {latest_file}")

# ================== LOAD DATA ==================
df = pd.read_csv(csv_path)

epochs = df["epoch"]

train_acc = df["train_acc"]
val_acc   = df["val_acc"]

train_loss = df["train_loss"]
val_loss   = df["val_loss"]

# ================== ACCURACY PLOT ==================
plt.figure()
plt.plot(epochs, train_acc, marker='o', label='Train Accuracy')
plt.plot(epochs, val_acc, marker='o', label='Validation Accuracy')

# highlight best val
best_epoch = df["val_acc"].idxmax()
plt.scatter(df["epoch"][best_epoch], df["val_acc"][best_epoch], s=100)

plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("Training vs Validation Accuracy")
plt.legend()
plt.grid()

plt.savefig(os.path.join(RESULTS_DIR, "accuracy_plot.png"),
            dpi=300, bbox_inches='tight')
plt.close()

# ================== LOSS PLOT ==================
plt.figure()
plt.plot(epochs, train_loss, marker='o', label='Train Loss')
plt.plot(epochs, val_loss, marker='o', label='Validation Loss')

plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Training vs Validation Loss")
plt.legend()
plt.grid()

plt.savefig(os.path.join(RESULTS_DIR, "loss_plot.png"),
            dpi=300, bbox_inches='tight')
plt.close()

print(f"Plots saved in '{RESULTS_DIR}/'")