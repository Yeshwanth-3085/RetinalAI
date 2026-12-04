import os
import datetime
import random
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

from PIL import Image
from tqdm import tqdm
import sys


# ================== SEED ==================
SEED = 1337

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def seed_worker(worker_id):
    worker_seed = SEED + worker_id
    np.random.seed(worker_seed)
    random.seed(worker_seed)

class Tee:
    def __init__(self, *files):
        self.files = files

    def write(self, obj):
        for f in self.files:
            f.write(obj)
            f.flush()

    def flush(self):
        for f in self.files:
            f.flush()


# ================== GLOBAL CONFIG ==================
BASE_DIR = "IDRiD_Dataset"

TRAIN_CSV = os.path.join(BASE_DIR, "train.csv")
VAL_CSV   = os.path.join(BASE_DIR, "val.csv")
TEST_CSV  = os.path.join(BASE_DIR, "test.csv")

TRAIN_IMG_DIR = os.path.join(BASE_DIR, "train")
VAL_IMG_DIR   = os.path.join(BASE_DIR, "val")
TEST_IMG_DIR  = os.path.join(BASE_DIR, "test")

IMG_SIZE = 224
batch_size = 32
num_epochs = 10
num_workers = 4

lr = 1e-4


# ================== DATASET ==================
class MultimodalDataset(Dataset):
    def __init__(self, csv_file, image_dir, transform=None):
        self.df = pd.read_csv(csv_file)
        self.image_dir = image_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        img_path = os.path.join(self.image_dir, row["image"])
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        clinical = torch.tensor([
            row["bp"],
            row["bmi"],
            row["glucose"],
            row["cholesterol"],
            row["age"],
            row["diabetes"]
        ], dtype=torch.float32)

        label_heart = torch.tensor(row["label_heart"], dtype=torch.float32)
        label_diabetes = torch.tensor(row["label_diabetes"], dtype=torch.float32)

        return image, clinical, label_heart, label_diabetes


# ================== MODEL ==================
class MultimodalModel(nn.Module):
    def __init__(self):
        super().__init__()

        backbone = models.efficientnet_b3(
            weights=models.EfficientNet_B3_Weights.IMAGENET1K_V1
        )

        self.cnn_features = backbone.features
        self.embed_dim = 1536

        for param in self.cnn_features[:3].parameters():
            param.requires_grad = False

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.embed_dim,
            nhead=8,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=2
        )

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


# ================== TRAIN ==================
def train_one_epoch(epoch, model, loader, optimizer, device, scaler):
    model.train()

    total_loss = 0
    correct = 0
    total = 0

    correct_h = 0
    correct_d = 0
    total_samples = 0

    bce = nn.BCEWithLogitsLoss()

    if epoch == 1:
        first_batch = next(iter(loader))
        images_dbg, _, _, _ = first_batch
        images_dbg = images_dbg.to(device, non_blocking=True)

        print("\n================= DEBUG INFO =================")
        print("Seed           :", SEED)
        print("Model device   :", next(model.parameters()).device)
        print("Inputs device  :", images_dbg.device)
        print("Inputs shape   :", images_dbg.shape)
        print("Clinical shape :", first_batch[1].shape)
        print("==============================================\n")

    pbar = tqdm(loader, desc=f"Epoch [{epoch}/{num_epochs}]", leave=True)

    use_amp = device.type == "cuda"

    for images, clinical, heart, diabetes in pbar:

        images = images.to(device, non_blocking=True)
        clinical = clinical.to(device, non_blocking=True)

        heart = heart.to(device).unsqueeze(1)
        diabetes = diabetes.to(device).unsqueeze(1)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            out_h, out_d = model(images, clinical)
            loss = bce(out_h, heart) + bce(out_d, diabetes)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()

        preds_h = (torch.sigmoid(out_h) > 0.5).float()
        preds_d = (torch.sigmoid(out_d) > 0.5).float()

        correct += (preds_h == heart).sum().item()
        correct += (preds_d == diabetes).sum().item()
        total += heart.size(0) * 2

        correct_h += (preds_h == heart).sum().item()
        correct_d += (preds_d == diabetes).sum().item()
        total_samples += heart.size(0)

        pbar.set_postfix({
            "loss": f"{loss.item():.4f}",
            "acc": f"{correct/total:.4f}"
        })

    return (
        total_loss / len(loader),
        correct / total,
        correct_h / total_samples,
        correct_d / total_samples
    )


# ================== VALIDATE ==================
@torch.no_grad()
def validate(model, loader, device, name="Validation"):
    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    correct_h = 0
    correct_d = 0
    total_samples = 0

    bce = nn.BCEWithLogitsLoss()

    pbar = tqdm(loader, desc=name, leave=True)

    for images, clinical, heart, diabetes in pbar:
        images = images.to(device)
        clinical = clinical.to(device)

        heart = heart.to(device).unsqueeze(1)
        diabetes = diabetes.to(device).unsqueeze(1)

        out_h, out_d = model(images, clinical)

        loss = bce(out_h, heart) + bce(out_d, diabetes)
        total_loss += loss.item()

        preds_h = (torch.sigmoid(out_h) > 0.5).float()
        preds_d = (torch.sigmoid(out_d) > 0.5).float()

        correct += (preds_h == heart).sum().item()
        correct += (preds_d == diabetes).sum().item()
        total += heart.size(0) * 2

        correct_h += (preds_h == heart).sum().item()
        correct_d += (preds_d == diabetes).sum().item()
        total_samples += heart.size(0)

        pbar.set_postfix({
            "loss": f"{loss.item():.4f}",
            "acc": f"{correct/total:.4f}"
        })

    return (
        total_loss / len(loader),
        correct / total,
        correct_h / total_samples,
        correct_d / total_samples
    )


# ================== TEST ==================
@torch.no_grad()
def test(model, loader, device):
    return validate(model, loader, device, name="Testing")


# ================== MAIN ==================
def main():

    set_seed(SEED)

    g = torch.Generator()
    g.manual_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Create log file with timestamp
    log_name = f"training_log_{datetime.datetime.now():%Y%m%d-%H%M%S}.txt"
    log_file = open(log_name, "w", encoding="utf-8")

    # Redirect print output
    sys.stdout = Tee(sys.stdout, log_file)

    print(f"\nLogging to file: {log_name}\n")

    print("\nUsing device:", device)

    os.makedirs("results", exist_ok=True)

    best_train_acc = 0.0
    best_model_path = None

    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    train_loader = DataLoader(
        MultimodalDataset(TRAIN_CSV, TRAIN_IMG_DIR, train_transform),
        batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
        worker_init_fn=seed_worker,
        generator=g
    )

    val_loader = DataLoader(
        MultimodalDataset(VAL_CSV, VAL_IMG_DIR, val_transform),
        batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
        worker_init_fn=seed_worker,
        generator=g
    )

    test_loader = DataLoader(
        MultimodalDataset(TEST_CSV, TEST_IMG_DIR, val_transform),
        batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
        worker_init_fn=seed_worker,
        generator=g
    )

    model = MultimodalModel().to(device)

    optimizer = optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=1e-4
    )

    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    scaler = torch.amp.GradScaler(enabled=(device.type == "cuda"))

    best_val_acc = 0.0

    history = []
    test_results = {}

    for epoch in range(1, num_epochs + 1):

        train_loss, train_acc, train_h, train_d = train_one_epoch(
            epoch, model, train_loader, optimizer, device, scaler
        )

        val_loss, val_acc, val_h, val_d = validate(
            model, val_loader, device, name="Validation"
        )

        scheduler.step()

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "train_heart_acc": train_h,
            "train_diabetes_acc": train_d,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_heart_acc": val_h,
            "val_diabetes_acc": val_d
        })


        print("\n                 Training               \n"
              f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}\n"
              f"  L_H Acc:    {train_h:.4f} | L_D Acc:   {train_d:.4f}\n\n"
              "                Validation              \n"
              f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.4f}\n"
              f"  L_H Acc:    {val_h:.4f} | L_D Acc:   {val_d:.4f}\n")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_train_acc = train_acc

            if best_model_path is not None and os.path.exists(best_model_path):
                os.remove(best_model_path)

            model_name = f"multimodal_{datetime.datetime.now():%Y%m%d-%H%M%S}.pth"
            best_model_path = model_name

            torch.save(model.state_dict(), model_name)
            print(f"\n✔  Saved checkpoint: {model_name}")

        print()

    print("\n================ BEST RESULTS ================")
    print(f"Best Train Accuracy  : {best_train_acc:.4f}")
    print(f"Best Val Accuracy    : {best_val_acc:.4f}")
    print(f"Saved Model          : {best_model_path}")
    print("=============================================\n")

    if best_model_path is None:
        raise RuntimeError("No model was saved during training. Cannot proceed to testing. Please check training logs for issues.")

    model.load_state_dict(torch.load(best_model_path, map_location=device))

    test_loss, test_acc, test_h, test_d = test(model, test_loader, device)

    test_results = {
        "test_loss": test_loss,
        "test_acc": test_acc,
        "test_heart_acc": test_h,
        "test_diabetes_acc": test_d
    }

    print(f"\n               Final Test             \n"
          f"  Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f}\n"
          f"  L_H Acc:   {test_h:.4f} | L_D Acc:  {test_d:.4f}\n\n")
    
    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")

    df_history = pd.DataFrame(history)
    history_path = os.path.join("results", f"training_history_{timestamp}.csv")
    df_history.to_csv(history_path, index=False)

    df_test = pd.DataFrame([test_results])
    test_path = os.path.join("results", f"test_results_{timestamp}.csv")
    df_test.to_csv(test_path, index=False)

    print("\nSaved Results:")
    print(f"Saved training history to: {history_path}")
    print(f"Saved test results to: {test_path}\n")

if __name__ == "__main__":
    import torch.multiprocessing as mp
    mp.freeze_support()
    main()