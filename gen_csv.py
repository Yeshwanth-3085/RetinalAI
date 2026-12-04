import pandas as pd
import random
import os

# ======== CONFIG ========
BASE_DIR = "IDRiD_Dataset"

FILES = {
    "s_train.csv": "train.csv",
    "s_val.csv": "val.csv",
    "s_test.csv": "test.csv"
}

# ======== MASTER GENERATOR ========

def generate_all(severity):

    if severity == 0:
        age = random.randint(20, 35)
        bmi = round(random.uniform(18, 23), 1)
        glucose = random.randint(70, 120)
        bp = random.randint(90, 130)
        chol = random.randint(150, 200)

    elif severity == 1:
        age = random.randint(30, 45)
        bmi = round(random.uniform(20, 26), 1)
        glucose = random.randint(90, 150)
        bp = random.randint(100, 140)
        chol = random.randint(170, 220)

    elif severity == 2:
        age = random.randint(40, 55)
        bmi = round(random.uniform(24, 30), 1)
        glucose = random.randint(110, 180)
        bp = random.randint(110, 150)
        chol = random.randint(180, 240)

    elif severity == 3:
        age = random.randint(50, 65)
        bmi = round(random.uniform(28, 34), 1)
        glucose = random.randint(130, 220)
        bp = random.randint(120, 170)
        chol = random.randint(200, 280)

    else:  # severity 4
        age = random.randint(60, 80)
        bmi = round(random.uniform(30, 38), 1)
        glucose = random.randint(150, 260)
        bp = random.randint(130, 180)
        chol = random.randint(220, 320)

    # ===== DERIVED =====
    diabetes = 1 if glucose > 140 else 0

    # Diabetes label (still strong coupling)
    label_diabetes = 1 if severity >= 1 else 0

    # Heart label based on BP & Cholesterol
    label_heart = 1 if (bp > 140 or chol > 240) else 0

    return age, bp, bmi, glucose, chol, diabetes, label_heart, label_diabetes


# ======== PROCESS ========

def process_csv(input_csv, output_csv):
    input_path = os.path.join(BASE_DIR, input_csv)
    output_path = os.path.join(BASE_DIR, output_csv)

    df = pd.read_csv(input_path)
    rows = []

    for _, row in df.iterrows():
        image = str(row.iloc[0]).replace(".jpg", "").replace(".png", "")
        severity = int(row.iloc[1])

        age, bp, bmi, glucose, chol, diabetes, label_heart, label_diabetes = generate_all(severity)

        rows.append([
            f"{image}.jpg",
            bp,
            bmi,
            glucose,
            chol,
            age,
            diabetes,
            label_heart,
            label_diabetes
        ])

    new_df = pd.DataFrame(rows, columns=[
        "image",
        "bp",
        "bmi",
        "glucose",
        "cholesterol",
        "age",
        "diabetes",
        "label_heart",
        "label_diabetes"
    ])

    new_df.to_csv(output_path, index=False)
    print("Saved:", output_path)


# ======== RUN ========

for inp, out in FILES.items():
    process_csv(inp, out)