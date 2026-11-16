"""3D ResNet MRI encoder, tabular encoder/decoder, projection and age heads."""



import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    def __init__(self, in_ch, out_ch, s=1, dropout_p=0.1):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, 3, s, 1)
        self.bn1 = nn.BatchNorm3d(out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, 3, 1, 1)
        self.bn2 = nn.BatchNorm3d(out_ch)
        self.short = nn.Conv3d(in_ch, out_ch, 1, s) if s != 1 else nn.Identity()
        self.drop = nn.Dropout(dropout_p) if dropout_p > 0 else nn.Identity()

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)))
        h = self.drop(h)
        h = self.bn2(self.conv2(h))
        return F.relu(h + self.short(x))


class ResNet3D18(nn.Module):
    def __init__(self, latent=512, dropout_p=0.1):
        super().__init__()
        self.c1 = nn.Conv3d(1, 64, 7, 2, 3)
        self.b1 = nn.BatchNorm3d(64)
        self.p1 = nn.MaxPool3d(3, 2, 1)
        self.l1 = nn.Sequential(BasicBlock(64, 64, dropout_p=dropout_p), BasicBlock(64, 64, dropout_p=dropout_p))
        self.l2 = nn.Sequential(BasicBlock(64, 128, 2, dropout_p=dropout_p), BasicBlock(128, 128, dropout_p=dropout_p))
        self.l3 = nn.Sequential(BasicBlock(128, 256, 2, dropout_p=dropout_p), BasicBlock(256, 256, dropout_p=dropout_p))
        self.l4 = nn.Sequential(BasicBlock(256, 512, 2, dropout_p=dropout_p), BasicBlock(512, 512, dropout_p=dropout_p))
        self.avg = nn.AdaptiveAvgPool3d(1)
        self.dropout = nn.Dropout(p=dropout_p)
        self.fc = nn.Linear(512, latent)

    def forward(self, x):
        x = F.relu(self.b1(self.c1(x)))
        x = self.p1(x)
        x = self.l1(x)
        x = self.l2(x)
        x = self.l3(x)
        x = self.l4(x)
        x = self.avg(x).flatten(1)
        x = self.dropout(x)
        return self.fc(x)


class TabMLP(nn.Module):
    def __init__(self, d_in, d_lat, dropout_p=0.1):
        super().__init__()
        h = max(256, 4 * d_lat)
        self.net = nn.Sequential(
            nn.Linear(d_in, h),
            nn.LayerNorm(h),
            nn.GELU(),
            nn.Dropout(dropout_p),

            nn.Linear(h, h),
            nn.LayerNorm(h),
            nn.GELU(),
            nn.Dropout(dropout_p),

            nn.Linear(h, d_lat),
            nn.LayerNorm(d_lat),
            nn.GELU(),
            nn.Dropout(dropout_p * 0.5),
        )

    def forward(self, x):
        return self.net(x)


class TabDecoder(nn.Module):
    def __init__(self, d_lat, d_out, dropout_p=0.1):
        super().__init__()
        h = max(256, 4 * d_lat)
        self.net = nn.Sequential(
            nn.Linear(d_lat, h),
            nn.GELU(),
            nn.Dropout(dropout_p),
            nn.Linear(h, d_out),
        )

    def forward(self, z):
        return self.net(z)


class Projection(nn.Module):
    def __init__(self, d_in, d_out, dropout_p=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_in),
            nn.ReLU(),
            nn.Dropout(dropout_p),
            nn.Linear(d_in, d_out),
            nn.Dropout(dropout_p),
        )

    def forward(self, x):
        return self.net(x)


class AgeHead(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.fc = nn.Linear(d_in, 1)
    def forward(self, z):
        return self.fc(z).squeeze(1)
