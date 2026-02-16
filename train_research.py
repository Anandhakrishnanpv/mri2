import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import pytorch_msssim

from dataset import FastMRISliceDataset
from model import ReconstructionModel
from utils import set_seed, compute_psnr

EPOCHS = 50
BATCH_SIZE = 8
LR = 1e-4

set_seed(42)

ROOT = os.path.expanduser("~/Anandhakrishnan P V")
DATA = os.path.join(ROOT, "data")

train_files = [os.path.join(DATA, "train", f)
               for f in os.listdir(os.path.join(DATA, "train")) if f.endswith(".h5")]

val_files = [os.path.join(DATA, "val", f)
             for f in os.listdir(os.path.join(DATA, "val")) if f.endswith(".h5")]

train_ds = FastMRISliceDataset(train_files)
val_ds   = FastMRISliceDataset(val_files)

train_loader = DataLoader(train_ds, BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_ds, batch_size=1)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = ReconstructionModel().to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="max", factor=0.5, patience=5
)

scaler = torch.cuda.amp.GradScaler()

for epoch in range(EPOCHS):

    model.train()
    total_loss = 0

    for x, y, k_und, mask in tqdm(train_loader):

        x = x.to(device)
        y = y.to(device)
        k_und = k_und.to(device)
        mask = mask.to(device)

        optimizer.zero_grad()

        with torch.cuda.amp.autocast():
            pred = model(x, k_und, mask)
            l1 = F.l1_loss(pred, y)
            ssim_loss = 1 - pytorch_msssim.ssim(pred, y, data_range=1.0)
            loss = 0.8*l1 + 0.2*ssim_loss

        scaler.scale(loss).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()

    model.eval()
    psnr_total = 0

    with torch.no_grad():
        for x, y, k_und, mask in val_loader:
            x, y = x.to(device), y.to(device)
            k_und = k_und.to(device)
            mask = mask.to(device)

            pred = model(x, k_und, mask)
            psnr_total += compute_psnr(pred, y).item()

    val_psnr = psnr_total / len(val_loader)
    scheduler.step(val_psnr)

    print(f"Epoch {epoch+1} | PSNR: {val_psnr:.2f} dB")
