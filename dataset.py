import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from utils import center_crop, create_mask, ifft2c

class FastMRISliceDataset(Dataset):
    def __init__(self, files, crop_size=256, accel=4):
        self.crop_size = crop_size
        self.accel = accel
        self.slices = []

        for fname in files:
            with h5py.File(fname, "r") as f:
                for i in range(f["kspace"].shape[0]):
                    self.slices.append((fname, i))

    def __len__(self):
        return len(self.slices)

    def __getitem__(self, idx):
        fname, slice_idx = self.slices[idx]

        with h5py.File(fname, "r") as f:
            k = f["kspace"][slice_idx]

        if k.ndim == 3:
            k = k[..., 0] + 1j * k[..., 1]

        mask = create_mask(k.shape, self.accel)
        k_und = k * mask

        img_und = np.abs(ifft2c(k_und))
        img_gt  = np.abs(ifft2c(k))

        img_und = center_crop(img_und, self.crop_size, self.crop_size)
        img_gt  = center_crop(img_gt,  self.crop_size, self.crop_size)

        H, W = k.shape
        sh = (H - self.crop_size) // 2
        sw = (W - self.crop_size) // 2

        k_und = k_und[sh:sh+self.crop_size, sw:sw+self.crop_size]
        mask  = mask[sh:sh+self.crop_size, sw:sw+self.crop_size]

        max_val = img_gt.max() + 1e-8
        img_und /= max_val
        img_gt  /= max_val

        return (
            torch.from_numpy(img_und).float().unsqueeze(0),
            torch.from_numpy(img_gt).float().unsqueeze(0),
            torch.from_numpy(k_und).to(torch.complex64),
            torch.from_numpy(mask).float()
        )
