import os
import shutil
import pandas as pd
import re
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image

# ================= PATHS =================
IMAGE_DIR = "IDRiD_Dataset/val/"
CSV_PATH = "IDRiD_Dataset/val.csv"

OUTPUT_DIR = "demo"
OUTPUT_CSV = "demo.csv"

MODEL_PATH = "multimodal_20261204-102712.pth"

IMG_SIZE = 224

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ================= SORT =================
def natural_sort_key(s):
    return [
        int(text) if text.isdigit() else text.lower()
        for text in re.split(r'(\d+)', str(s))
    ]

# ================= MODEL =================
class MultimodalModel(nn.Module):
    def __init__(self):
        super().__init__()

        backbone = models.efficientnet_b3(
            weights=models.EfficientNet_B3_Weights.IMAGENET1K_V1
        )

        self.cnn_features = backbone.features
        self.embed_dim = 1536

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.embed_dim,
            nhead=8,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)

        self.clinical_net = nn.Sequential(
            nn.Linear(6, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU()
        )

        fusion_dim = self.embed_dim + 128

        self.attention = nn.Sequential(
            nn.Linear(fusion_dim, 128),
            nn.Tanh(),
            nn.Linear(128, fusion_dim),
            nn.Sigmoid()
        )

        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.4)
        )

        self.out_heart = nn.Linear(256, 1)
        self.out_diabetes = nn.Linear(256, 1)

    def forward(self, image, clinical):
        x = self.cnn_features(image)
        B, C, H, W = x.shape

        x = x.view(B, C, -1).permute(0, 2, 1)
        x = self.transformer(x)
        x = x.mean(dim=1)

        clinical_feat = self.clinical_net(clinical)

        combined = torch.cat([x, clinical_feat], dim=1)
        weights = self.attention(combined)
        combined = combined * weights

        fused = self.fusion(combined)

        return self.out_heart(fused), self.out_diabetes(fused)

# ================= LOAD =================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = MultimodalModel().to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ================= LOAD CSV =================
df = pd.read_csv(CSV_PATH)

correct_rows = []

# ================= FILTER TP + TN =================
with torch.no_grad():
    for _, row in df.iterrows():

        img_path = os.path.join(IMAGE_DIR, row["image"])
        if not os.path.exists(img_path):
            continue

        image = Image.open(img_path).convert("RGB")
        image = transform(image).unsqueeze(0).to(device)

        clinical = torch.tensor([[
            row["bp"],
            row["bmi"],
            row["glucose"],
            row["cholesterol"],
            row["age"],
            row["diabetes"]
        ]], dtype=torch.float32).to(device)

        label_h = row["label_heart"]
        label_d = row["label_diabetes"]

        out_h, out_d = model(image, clinical)

        pred_h = (torch.sigmoid(out_h).item() > 0.5)
        pred_d = (torch.sigmoid(out_d).item() > 0.5)

        # keep only correct predictions
        if (pred_h == label_h) and (pred_d == label_d):
            correct_rows.append(row)

# ================= SAMPLE =================
clean_df = pd.DataFrame(correct_rows)

# optional: shuffle + pick 100
clean_df = clean_df.sample(n=min(100, len(clean_df)), random_state=42)

# sort nicely
clean_df = clean_df.sort_values(by="image", key=lambda x: x.map(natural_sort_key))
clean_df = clean_df.reset_index(drop=True)

# ================= COPY =================
valid_rows = []

for _, row in clean_df.iterrows():
    img_name = row["image"]

    src_path = os.path.join(IMAGE_DIR, img_name)
    dst_path = os.path.join(OUTPUT_DIR, img_name)

    shutil.copy(src_path, dst_path)
    valid_rows.append(row)

# ================= SAVE CSV =================
demo_df = pd.DataFrame(valid_rows)

# Keep only needed columns
demo_df = demo_df[["image", "bp", "bmi", "glucose", "cholesterol", "age", "diabetes", "label_heart", "label_diabetes"]]

demo_df.to_csv(OUTPUT_CSV, index=False)

print(f"Done! Clean demo dataset created with {len(demo_df)} samples")