import os
import pandas as pd
import matplotlib.pyplot as plt

# ================== CONFIG ==================
BASE_DIR = "IDRiD_Dataset"

train_csv = os.path.join(BASE_DIR, "train.csv")
val_csv   = os.path.join(BASE_DIR, "val.csv")
test_csv  = os.path.join(BASE_DIR, "test.csv")

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)


# ================== FUNCTION ==================
def get_counts(csv_path):
    df = pd.read_csv(csv_path)

    # Diabetes
    d_1 = (df["label_diabetes"] == 1).sum()
    d_0 = (df["label_diabetes"] == 0).sum()

    # Heart
    h_1 = (df["label_heart"] == 1).sum()
    h_0 = (df["label_heart"] == 0).sum()

    return d_0, d_1, h_0, h_1, len(df)


# ================== LOAD COUNTS ==================
train = get_counts(train_csv)
val   = get_counts(val_csv)
test  = get_counts(test_csv)

# ================== BUILD TABLE ==================
summary = pd.DataFrame({
    "Set": ["Train", "Validation", "Test", "Total"],

    "Diabetes_Normal": [
        train[0], val[0], test[0],
        train[0] + val[0] + test[0]
    ],
    "Diabetes_Positive": [
        train[1], val[1], test[1],
        train[1] + val[1] + test[1]
    ],

    "Heart_Normal": [
        train[2], val[2], test[2],
        train[2] + val[2] + test[2]
    ],
    "Heart_Positive": [
        train[3], val[3], test[3],
        train[3] + val[3] + test[3]
    ],

    "Total": [
        train[4], val[4], test[4],
        train[4] + val[4] + test[4]
    ]
})

# ================== ADD PERCENTAGES ==================
summary["Diabetes_%"] = (summary["Diabetes_Positive"] / summary["Total"] * 100).round(2)
summary["Heart_%"] = (summary["Heart_Positive"] / summary["Total"] * 100).round(2)

print("\n===== DATA DISTRIBUTION =====\n")
print(summary.to_string(index=False))

# Save table
summary.to_csv(os.path.join(RESULTS_DIR, "data_distribution.csv"), index=False)


# ================== DIABETES PLOT ==================
def plot_diabetes_distribution():
    labels = ["Train", "Validation", "Test"]

    diabetes_pos = [train[1], val[1], test[1]]
    diabetes_neg = [train[0], val[0], test[0]]

    x = range(len(labels))

    plt.figure()
    plt.bar(x, diabetes_neg, label="Normal")
    plt.bar(x, diabetes_pos, bottom=diabetes_neg, label="Diabetic")

    plt.xticks(x, labels)
    plt.ylabel("Count")
    plt.title("Diabetes Distribution")
    plt.legend()

    plt.savefig(os.path.join(RESULTS_DIR, "diabetes_distribution.png"),
                dpi=300, bbox_inches='tight')
    plt.close()


# ================== HEART PLOT ==================
def plot_heart_distribution():
    labels = ["Train", "Validation", "Test"]

    heart_pos = [train[3], val[3], test[3]]
    heart_neg = [train[2], val[2], test[2]]

    x = range(len(labels))

    plt.figure()
    plt.bar(x, heart_neg, label="Normal")
    plt.bar(x, heart_pos, bottom=heart_neg, label="Heart Disease")

    plt.xticks(x, labels)
    plt.ylabel("Count")
    plt.title("Heart Disease Distribution")
    plt.legend()

    plt.savefig(os.path.join(RESULTS_DIR, "heart_distribution.png"),
                dpi=300, bbox_inches='tight')
    plt.close()


# ================== COMBINED PLOT ==================
def plot_combined_distribution():
    labels = ["Train", "Validation", "Test"]
    x = range(len(labels))

    diabetes_pos = [train[1], val[1], test[1]]
    heart_pos = [train[3], val[3], test[3]]

    width = 0.35

    plt.figure()
    plt.bar([i - width/2 for i in x], diabetes_pos, width=width, label="Diabetes Positive")
    plt.bar([i + width/2 for i in x], heart_pos, width=width, label="Heart Positive")

    plt.xticks(x, labels)
    plt.ylabel("Count")
    plt.title("Diabetes vs Heart Distribution")
    plt.legend()

    plt.savefig(os.path.join(RESULTS_DIR, "combined_distribution.png"),
                dpi=300, bbox_inches='tight')
    plt.close()


# ================== RUN ==================
plot_diabetes_distribution()
plot_heart_distribution()
plot_combined_distribution()

print(f"\nSaved all distribution data in '{RESULTS_DIR}/'")