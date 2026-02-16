import os
import torch
import numpy as np
import matplotlib.pyplot as plt

from dataset import FastMRISliceDataset
from model import ResidualAttentionUNet

# ================= PATHS =================
ROOT = os.path.expanduser("~/Anandhakrishnan P V")
DATA = os.path.join(ROOT, "data", "val")

OUT_DIR = os.path.join(
    ROOT,
    "final_research_values",
    "clear_knee_recon_100"
)

CKPT = os.path.join(
    ROOT,
    "final_result",
    "checkpoints",
    "best_checkpoint.pth"
)

os.makedirs(OUT_DIR, exist_ok=True)

# ================= LOAD DATA =================
val_files = sorted([
    os.path.join(DATA, f)
    for f in os.listdir(DATA)
    if f.endswith(".h5")
])

dataset = FastMRISliceDataset(val_files)

# ================= LOAD MODEL =================
device = "cuda" if torch.cuda.is_available() else "cpu"
model = ResidualAttentionUNet().to(device)
model.load_state_dict(torch.load(CKPT, map_location=device))
model.eval()

# ================= SETTINGS =================
NUM_IMAGES = 100
indices = list(range(min(NUM_IMAGES, len(dataset))))

# ================= HIGH-CLARITY NORMALIZATION =================
def enhance_contrast(img):
    img = img.numpy()
    p1, p99 = np.percentile(img, (1, 99))
    img = np.clip(img, p1, p99)
    return (img - p1) / (p99 - p1 + 1e-8)

# ================= GENERATE IMAGES =================
for i, idx in enumerate(indices, 1):
    x, _ = dataset[idx]

    with torch.no_grad():
        recon = model(x.unsqueeze(0).to(device))[0, 0].cpu()

    recon_img = enhance_contrast(recon)

    plt.figure(figsize=(4, 4))
    plt.imshow(recon_img, cmap="gray", vmin=0, vmax=1)
    plt.axis("off")

    plt.savefig(
        os.path.join(OUT_DIR, f"knee_recon_{i:03d}.jpg"),
        dpi=300,
        bbox_inches="tight",
        pad_inches=0
    )
    plt.close()

print("✅ 100 high-clarity knee MRI reconstructions generated")
print(f"📁 Saved at: {OUT_DIR}")
