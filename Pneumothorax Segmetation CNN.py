import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from medpy.metric.binary import hd95
import random
from PIL import Image, ImageOps
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import matplotlib.pyplot as plt
from scipy.spatial.distance import directed_hausdorff

# ---------------- Metrics ----------------
def dice_coefficient(pred, target, eps=1e-6):
    """Dice score for overlap quality."""
    pred = pred.view(-1).float()
    target = target.view(-1).float()
    intersection = (pred * target).sum()
    return (2. * intersection + eps) / (pred.sum() + target.sum() + eps)

def accuracy(pred, target):
    """Pixel accuracy."""
    pred = pred.view(-1).float()
    target = target.view(-1).float()
    return (pred == target).float().mean()

def hausdorff95(pred, target):
    """95th percentile Hausdorff distance."""
    pred = pred.cpu().numpy().astype(bool)
    target = target.cpu().numpy().astype(bool)

    pred_points = np.argwhere(pred)
    target_points = np.argwhere(target)

    if len(pred_points) == 0 or len(target_points) == 0:
        return np.nan  # invalid HD if one mask is empty

    # directed HD
    d1 = directed_hausdorff(pred_points, target_points)[0]
    d2 = directed_hausdorff(target_points, pred_points)[0]
    return np.percentile([d1, d2], 95)

class PneumoDataset(Dataset):
    def __init__(self, image_dir, mask_dir, percent=100, augment=True):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.percent = percent
        self.augment = augment

        images = os.listdir(image_dir)

        parsed = []
        for fname in images:
            # remove trailing suffixes for images
            core = fname.replace("__0000.png", ".png").replace("_0000.png", ".png")
            parts = core.replace(".png", "").split("_")  # drop extension, split
            
            # Example: ["2", "train", "1"]
            if len(parts) == 3:
                try:
                    x = int(parts[0])       # image number
                    category = parts[1]     # "train" or "test"
                    y = int(parts[2])       # 0 or 1
                    parsed.append((x, category, y, fname))
                except ValueError:
                    continue
            else:
                print("Skipping:", fname, "-> parts:", parts)  # DEBUG


        # Sort by x (image number)
        parsed.sort(key=lambda z: z[0])

        # Keep only percentage
        keep_n = int(len(parsed) * (percent / 100.0))
        parsed = parsed[:keep_n]

        # Split by class
        self.class0 = [p for p in parsed if p[2] == 0]
        self.class1 = [p for p in parsed if p[2] == 1]

        # Balance
        n0, n1 = len(self.class0), len(self.class1)
        if n0 > n1:
            self.class1 = self._augment_to_size(self.class1, n0)
        elif n1 > n0:
            self.class0 = self._augment_to_size(self.class0, n1)

        self.samples = self.class0 + self.class1

        print(f"Dataset loaded: {len(self.samples)} samples "
              f"({len(self.class0)} x y=0, {len(self.class1)} x y=1)")

        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor()
        ])

    def _augment_to_size(self, samples, target_size):
        aug_samples = []
        while len(samples) + len(aug_samples) < target_size:
            x, cat, y, fname = random.choice(samples)
            aug_samples.append((x, cat, y, fname + "_aug"))
        return samples + aug_samples[: target_size - len(samples)]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x, category, y, fname = self.samples[idx]

        # Remove "_aug" marker if present
        base_fname = fname.replace("_aug", "")

        # --- image ---
        img_path = os.path.join(self.image_dir, base_fname)  
        if not os.path.exists(img_path):
            # Ensure we always look for __0000 variant in images
            img_path = os.path.join(self.image_dir, base_fname.replace(".png", "__0000.png"))

        # --- mask ---
        mask_name = base_fname.replace("__0000", "").replace("_0000", "")
        if mask_name.endswith(".png"):
            mask_name = mask_name[:-4]  # remove ".png"
        if not mask_name.endswith("_"):
            mask_name += "_"
        mask_name = mask_name + ".png"
        mask_path = os.path.join(self.mask_dir, mask_name)

        # Load
        image = Image.open(img_path).convert("L")
        mask = Image.open(mask_path).convert("L")

        # --- augmentation ---
        if fname.endswith("_aug") and self.augment:
            if random.random() < 0.5:
                image = ImageOps.mirror(image)
                mask = ImageOps.mirror(mask)
            if random.random() < 0.5:
                image = ImageOps.flip(image)
                mask = ImageOps.flip(mask)

        # --- transforms ---
        if self.transform:
            image = self.transform(image)
            mask = self.transform(mask)
        else:
            # default tensor conversion
            image = torch.tensor(np.array(image, dtype=np.float32) / 255.0).unsqueeze(0)
            mask = torch.tensor(np.array(mask, dtype=np.float32) / 255.0).unsqueeze(0)

        return image, mask, x, y, fname

# ---------------- UNet ----------------
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)

class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.dconv1 = DoubleConv(1, 64)
        self.dconv2 = DoubleConv(64, 128)
        self.dconv3 = DoubleConv(128, 256)
        self.dconv4 = DoubleConv(256, 512)
        self.dconv5 = DoubleConv(512, 1024)

        self.pool = nn.MaxPool2d(2)
        self.up = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.uconv4 = DoubleConv(1024, 512)
        self.up2 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.uconv3 = DoubleConv(512, 256)
        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.uconv2 = DoubleConv(256, 128)
        self.up4 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.uconv1 = DoubleConv(128, 64)
        self.final = nn.Conv2d(64, 1, 1)

    def forward(self, x):
        c1 = self.dconv1(x)
        c2 = self.dconv2(self.pool(c1))
        c3 = self.dconv3(self.pool(c2))
        c4 = self.dconv4(self.pool(c3))
        c5 = self.dconv5(self.pool(c4))

        u4 = self.up(c5)
        u4 = torch.cat([u4, c4], dim=1)
        u4 = self.uconv4(u4)

        u3 = self.up2(u4)
        u3 = torch.cat([u3, c3], dim=1)
        u3 = self.uconv3(u3)

        u2 = self.up3(u3)
        u2 = torch.cat([u2, c2], dim=1)
        u2 = self.uconv2(u2)

        u1 = self.up4(u2)
        u1 = torch.cat([u1, c1], dim=1)
        u1 = self.uconv1(u1)

        return self.final(u1)  # logits (no sigmoid!)

# ---------------- Metrics ----------------
def dice_coefficient(pred, target, eps=1e-6):
    pred = pred.float()
    target = target.float()
    intersection = (pred * target).sum()
    return (2. * intersection + eps) / (pred.sum() + target.sum() + eps)

def pixel_accuracy(pred, target):
    correct = (pred == target).sum().float()
    total = torch.numel(pred)
    return correct / total

def hd95_numpy(pred, target):
    """Wrapper for medpy hd95 with NaN handling."""
    try:
        return hd95(pred, target)
    except Exception:
        return np.nan

# ---------------- Dataset ----------------
# ⚠️ You should have your PneumoDataset defined already
# It should return: image, mask, x, y, filename

# Paths
train_image_dir = "imagesTr"
test_image_dir = "imagesTs"
test_dir = "Ts_bin"
mask_dir = "Tr_bin"

train_dataset = PneumoDataset(train_image_dir, mask_dir, percent=100)
test_dataset = PneumoDataset(test_image_dir, test_dir, augment=False)
train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)

# ---------------- Training ----------------
device = "cuda" if torch.cuda.is_available() else "cpu"
model = UNet().to(device)

criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([10.0], device=device))
optimizer = optim.Adam(model.parameters(), lr=1e-4)

for epoch in range(15):
    model.train()
    epoch_loss = 0
    for images, masks, x, y, name in train_loader:
        images, masks = images.to(device), masks.to(device)

        logits = model(images)
        loss = criterion(logits, masks)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {epoch_loss/len(train_loader):.4f}")

# ---------------- Final Evaluation ----------------
model.eval()
sample_metrics = []

with torch.no_grad():
    for idx in range(len(test_dataset)):
        img, mask, x, y, fname = test_dataset[idx]
        img_batch = img.unsqueeze(0).to(device)

        logits = model(img_batch)
        probs  = torch.sigmoid(logits).cpu()
        pred_bin = (probs > 0.5).float().squeeze().numpy()
        mask_bin = (mask > 0.5).float().squeeze().numpy()

        acc  = pixel_accuracy(torch.tensor(pred_bin), torch.tensor(mask_bin)).item()
        dice = dice_coefficient(torch.tensor(pred_bin), torch.tensor(mask_bin)).item()
        hd95_val = hd95_numpy(pred_bin.astype(bool), mask_bin.astype(bool))

        sample_metrics.append({
            "fname": fname,
            "acc": acc,
            "dice": dice,
            "hd95": hd95_val,
            "img": img.squeeze().numpy(),
            "mask": mask_bin,
            "pred": pred_bin
        })

# ---- average metrics ----
avg_acc = np.nanmean([s["acc"] for s in sample_metrics])
avg_dice = np.nanmean([s["dice"] for s in sample_metrics])
avg_hd95 = np.nanmean([s["hd95"] for s in sample_metrics])

print(f"\nFinal Test Metrics:")
print(f"  Accuracy: {avg_acc:.4f}")
print(f"  Dice:     {avg_dice:.4f}")
print(f"  HD95:     {avg_hd95:.2f}")

# ---- worst 5 by HD95 ----
worst5 = sorted(
    sample_metrics,
    key=lambda d: (-d["hd95"] if not np.isnan(d["hd95"]) else float("-inf"))
)[:5]

# ---- visualize ----
fig, axes = plt.subplots(len(worst5), 3, figsize=(12, 3*len(worst5)))
if len(worst5) == 1:  # handle single-row case
    axes = np.expand_dims(axes, 0)

for i, sample in enumerate(worst5):
    img, mask, pred = sample["img"], sample["mask"], sample["pred"]

    axes[i,0].imshow(img, cmap="gray")
    axes[i,0].set_title(f"Image\n{sample['fname']}")
    axes[i,0].axis("off")

    axes[i,1].imshow(img, cmap="gray")
    axes[i,1].imshow(mask, cmap="Reds", alpha=0.4)
    axes[i,1].set_title(f"GT Mask\nDice={sample['dice']:.3f}")
    axes[i,1].axis("off")

    axes[i,2].imshow(img, cmap="gray")
    axes[i,2].imshow(pred, cmap="Blues", alpha=0.4)
    axes[i,2].set_title(f"Prediction\nHD95={sample['hd95']:.2f}")
    axes[i,2].axis("off")

plt.tight_layout()
plt.show()
