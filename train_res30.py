import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import pytorch_msssim
import logging
import csv

from dataset import FastMRISliceDataset
from model import ResidualUNet
from utils import set_seed, compute_psnr

# ================= CONFIG =================
EPOCHS = 80
BATCH_SIZE = 8
LR = 2e-4
ACCEL = 4
# ==========================================

set_seed(42)

# ================= PATH SETUP =================
ROOT = os.path.expanduser("~/Anandhakrishnan P V")
DATA = os.path.join(ROOT, "data")

RES_DIR = os.path.join(ROOT, "res30")
CKPT_DIR = os.path.join(RES_DIR, "checkpoints")
LOG_DIR = os.path.join(RES_DIR, "logs")

os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# ================= LOGGING =================
log_file = os.path.join(LOG_DIR, "training_log.txt")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler()
    ]
)

# ================= CSV METRICS =================
csv_file = os.path.join(LOG_DIR, "metrics.csv")

if not os.path.exists(csv_file):
    with open(csv_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Epoch", "TrainLoss", "ValPSNR", "ValSSIM"])

# ================= DATA =================
train_files = [os.path.join(DATA, "train", f)
               for f in os.listdir(os.path.join(DATA, "train"))
               if f.endswith(".h5")]

val_files = [os.path.join(DATA, "val", f)
             for f in os.listdir(os.path.join(DATA, "val"))
             if f.endswith(".h5")]

train_ds = FastMRISliceDataset(train_files, accel=ACCEL)
val_ds   = FastMRISliceDataset(val_files, accel=ACCEL)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE,
                          shuffle=True, num_workers=4)

val_loader = DataLoader(val_ds, batch_size=1, num_workers=2)

# ================= MODEL =================
device = "cuda" if torch.cuda.is_available() else "cpu"
model = ResidualUNet().to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=EPOCHS
)

best_psnr = 0.0
start_epoch = 1

# ================= RESUME SUPPORT =================
last_ckpt_path = os.path.join(CKPT_DIR, "last_model.pth")

if os.path.exists(last_ckpt_path):
    checkpoint = torch.load(last_ckpt_path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    start_epoch = checkpoint["epoch"] + 1
    best_psnr = checkpoint["best_psnr"]
    logging.info(f"🔄 Resuming training from epoch {start_epoch}")

# ================= TRAINING LOOP =================
for epoch in range(start_epoch, EPOCHS + 1):

    model.train()
    total_loss = 0

    train_bar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}")

    for x, y in train_bar:
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        pred = model(x)

        l1 = F.l1_loss(pred, y)
        ssim_loss = 1 - pytorch_msssim.ssim(pred, y, data_range=1.0)

        loss = 0.8*l1 + 0.2*ssim_loss
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        train_bar.set_postfix(loss=f"{loss.item():.4f}")

    scheduler.step()

    # ================= VALIDATION =================
    model.eval()
    psnr_total = 0.0
    ssim_total = 0.0

    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)
            pred = model(x)

            psnr_total += compute_psnr(pred, y).item()
            ssim_total += pytorch_msssim.ssim(pred, y, data_range=1.0).item()

    train_loss = total_loss / len(train_loader)
    val_psnr = psnr_total / len(val_loader)
    val_ssim = ssim_total / len(val_loader)

    # ================= PRINT & LOG =================
    logging.info(
        f"Epoch {epoch} | "
        f"Loss={train_loss:.4f} | "
        f"PSNR={val_psnr:.2f} dB | "
        f"SSIM={val_ssim:.4f}"
    )

    with open(csv_file, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([epoch, train_loss, val_psnr, val_ssim])

    # ================= SAVE LAST CHECKPOINT =================
    torch.save({
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "best_psnr": best_psnr
    }, last_ckpt_path)

    # ================= SAVE BEST MODEL =================
    if val_psnr > best_psnr:
        best_psnr = val_psnr
        torch.save(model.state_dict(),
                   os.path.join(CKPT_DIR, "best_model.pth"))
        logging.info("💾 Best model saved")

logging.info("✅ Training completed successfully")
