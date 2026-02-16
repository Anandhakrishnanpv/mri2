import torch
import torch.nn as nn
import torch.nn.functional as F

# ================= UNET BLOCKS =================
class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1),
            nn.InstanceNorm2d(ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, 3, padding=1),
            nn.InstanceNorm2d(ch)
        )

    def forward(self, x):
        return F.relu(x + self.conv(x))

class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.InstanceNorm2d(out_ch),
            nn.ReLU(inplace=True),
            ResBlock(out_ch)
        )
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        x = self.conv(x)
        return x, self.pool(x)

class Up(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2)
        self.conv = nn.Sequential(
            nn.Conv2d(out_ch + skip_ch, out_ch, 3, padding=1),
            nn.InstanceNorm2d(out_ch),
            nn.ReLU(inplace=True),
            ResBlock(out_ch)
        )

    def forward(self, x, skip):
        x = self.up(x)
        return self.conv(torch.cat([x, skip], dim=1))

# ================= DATA CONSISTENCY =================
class DataConsistency(nn.Module):
    def forward(self, pred, k_und, mask):
        k_pred = torch.fft.fft2(pred.squeeze(1), norm="ortho")
        k_dc = mask * k_und + (1 - mask) * k_pred
        img_dc = torch.fft.ifft2(k_dc, norm="ortho")
        return torch.abs(img_dc).unsqueeze(1)

# ================= FULL MODEL =================
class ReconstructionModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.d1 = Down(1, 64)
        self.d2 = Down(64, 128)
        self.d3 = Down(128, 256)
        self.d4 = Down(256, 512)

        self.bottleneck = ResBlock(512)

        self.u4 = Up(512, 512, 256)
        self.u3 = Up(256, 256, 128)
        self.u2 = Up(128, 128, 64)
        self.u1 = Up(64, 64, 64)

        self.final = nn.Conv2d(64, 1, 1)
        self.dc = DataConsistency()

    def forward(self, x, k_und, mask):

        s1, p1 = self.d1(x)
        s2, p2 = self.d2(p1)
        s3, p3 = self.d3(p2)
        s4, p4 = self.d4(p3)

        b = self.bottleneck(p4)

        d4 = self.u4(b, s4)
        d3 = self.u3(d4, s3)
        d2 = self.u2(d3, s2)
        d1 = self.u1(d2, s1)

        pred = x + self.final(d1)
        pred = self.dc(pred, k_und, mask)

        return pred
