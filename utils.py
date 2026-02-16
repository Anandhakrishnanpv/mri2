import numpy as np
import torch
import random

# ================= SEED =================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# ================= CENTER CROP =================
def center_crop(img, crop_h, crop_w):
    H, W = img.shape
    sh = (H - crop_h) // 2
    sw = (W - crop_w) // 2
    return img[sh:sh+crop_h, sw:sw+crop_w]

# ================= FFT / IFFT =================
def ifft2c(kspace):
    return np.fft.ifftshift(
        np.fft.ifft2(
            np.fft.fftshift(kspace),
            norm="ortho"
        )
    )

def fft2c(img):
    return np.fft.fftshift(
        np.fft.fft2(
            np.fft.ifftshift(img),
            norm="ortho"
        )
    )

# ================= FIXED MASK =================
def create_mask(shape, accel=4):
    H, W = shape
    mask = np.zeros((H, W), dtype=np.float32)

    center_fraction = 0.12
    num_low = int(W * center_fraction)
    c = W // 2

    mask[:, c-num_low//2:c+num_low//2] = 1

    prob = (W/accel - num_low) / (W - num_low)

    rng = np.random.RandomState(42)

    for i in range(W):
        if mask[0, i] == 0 and rng.rand() < prob:
            mask[:, i] = 1

    return mask

# ================= PSNR =================
def compute_psnr(pred, target):
    mse = torch.mean((pred - target) ** 2)
    return 20 * torch.log10(1.0 / torch.sqrt(mse + 1e-8))
