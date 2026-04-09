import os
import cv2
import time
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import LambdaLR
from export_onnx import main as export_onnx_main
from fast_scnn import make_fast_scnn

device = "cuda" if torch.cuda.is_available() else "cpu"

config = {
    # ===== OPTIMIZER =====
    "optimizer": "SGD",
    "learning_rate": 0.045,
    "momentum": 0.9,
    "weight_decay": 4e-5,

    # ===== LR SCHEDULER (poly) =====
    "lr_scheduler": "poly",
    "power": 0.9,
    "max_iters": None,  # isi: epochs * len(dataloader)

    # ===== TRAINING =====
    "batch_size": 12,
    "epochs": 300, # Fast-SCNN paper uses 1000 epochs

    # ===== LOSS =====
    "loss": "cross_entropy",

    # ===== AUXILIARY LOSS =====
    "use_aux_loss": True,
    "aux_weight": 0.4,

    # ===== ACTIVATION & NORMALIZATION =====
    "activation": "ReLU",
    "batch_norm": True,

    # ===== DROPOUT =====
    "dropout": 0.1,  # hanya di layer terakhir

    # ===== DATA AUGMENTATION =====
    "augmentation": {
        "random_resize": (0.5, 2.0),
        "random_crop": True,
        "horizontal_flip": True,
        "color_noise": True,
        "brightness": True,
    },

    # ===== MODEL =====
    "num_classes": 1,
    "input_channels": 3,

    # ===== DATA =====
    "image_size": (360, 640),
}

def _fmt_time(sec: float) -> str:
    sec = int(sec)
    h = sec // 3600
    m = (sec % 3600) // 60
    s = sec % 60
    return f"{h:02d}:{m:02d}:{s:02d}"

class SegDataset(Dataset):
    def __init__(self, root, image_size=(360, 640), augment=False, aug_cfg=None):
        self.img_dir = os.path.join(root, "images")
        self.mask_dir = os.path.join(root, "masks")
        self.files = sorted(os.listdir(self.img_dir))
        self.image_size = image_size  # (H, W)
        self.augment = augment
        self.aug_cfg = aug_cfg or {}

    def __len__(self):
        return len(self.files)

    def _random_scale(self, img, mask):
        scale_min, scale_max = self.aug_cfg.get("random_resize", (1.0, 1.0))
        if scale_min == 1.0 and scale_max == 1.0:
            return img, mask

        s = random.uniform(scale_min, scale_max)
        h, w = img.shape[:2]
        nh, nw = max(1, int(h * s)), max(1, int(w * s))

        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
        return img, mask

    def _random_crop_with_pad(self, img, mask):
        crop_h, crop_w = self.image_size
        h, w = img.shape[:2]

        pad_h = max(0, crop_h - h)
        pad_w = max(0, crop_w - w)
        if pad_h > 0 or pad_w > 0:
            img = cv2.copyMakeBorder(img, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=(0, 0, 0))
            mask = cv2.copyMakeBorder(mask, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=0)
            h, w = img.shape[:2]

        y1 = random.randint(0, h - crop_h)
        x1 = random.randint(0, w - crop_w)
        img = img[y1:y1 + crop_h, x1:x1 + crop_w]
        mask = mask[y1:y1 + crop_h, x1:x1 + crop_w]
        return img, mask

    def _center_crop_or_resize(self, img, mask):
        target_h, target_w = self.image_size
        h, w = img.shape[:2]

        if h >= target_h and w >= target_w:
            y1 = (h - target_h) // 2
            x1 = (w - target_w) // 2
            img = img[y1:y1 + target_h, x1:x1 + target_w]
            mask = mask[y1:y1 + target_h, x1:x1 + target_w]
        else:
            img = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(mask, (target_w, target_h), interpolation=cv2.INTER_NEAREST)

        return img, mask

    def __getitem__(self, idx):
        name = self.files[idx]

        img_path = os.path.join(self.img_dir, name)
        mask_path = os.path.join(self.mask_dir, name)

        img = cv2.imread(img_path)                 # BGR
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(mask_path, 0)            # grayscale

        if self.augment:
            # 1) random resize
            if self.aug_cfg.get("random_resize", None) is not None:
                img, mask = self._random_scale(img, mask)

            # 2) random crop
            if self.aug_cfg.get("random_crop", False):
                img, mask = self._random_crop_with_pad(img, mask)
            else:
                img, mask = self._center_crop_or_resize(img, mask)

            # 3) horizontal flip
            if self.aug_cfg.get("horizontal_flip", False) and random.random() < 0.5:
                img = cv2.flip(img, 1)
                mask = cv2.flip(mask, 1)
        else:
            img, mask = self._center_crop_or_resize(img, mask)

        img = img.astype(np.float32) / 255.0
        mask = (mask.astype(np.float32) / 255.0)
        mask = (mask > 0.5).astype(np.float32)  # keep binary

        img = torch.from_numpy(img).permute(2, 0, 1)      # [3,H,W]
        mask = torch.from_numpy(mask).unsqueeze(0)        # [1,H,W]
        return img, mask
    
def dice_score_from_logits(pred, target, eps=1e-6):
    pred_bin = (torch.sigmoid(pred) > 0.5).float()
    inter = (pred_bin * target).sum(dim=(1, 2, 3))
    union = pred_bin.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    dice = (2.0 * inter + eps) / (union + eps)
    return dice.mean().item()


def train(dataloader, model, loss_fn, optimizer, scheduler=None):
    size = len(dataloader.dataset)
    model.train()

    running_loss = 0.0
    running_dice = 0.0
    n_batches = 0

    for batch, (X, y) in enumerate(dataloader):
        X, y = X.to(device), y.to(device)

        # Compute prediction error
        pred = model(X)                 # [B,1,H,W]
        loss = loss_fn(pred, y)         # y is now [B,1,H,W]

        # Backpropagation
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        if scheduler is not None:
            scheduler.step()

        running_loss += loss.item()
        running_dice += dice_score_from_logits(pred.detach(), y)
        n_batches += 1

        if batch % 100 == 0:
            loss, current = loss.item(), (batch + 1) * len(X)
            print(f"loss: {loss:>7f}  [{current:>5d}/{size:>5d}]")

    return running_loss / n_batches, running_dice / n_batches

def test(dataloader, model, loss_fn):
    model.eval()
    test_loss, test_dice = 0.0, 0.0
    n_batches = 0

    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            pred = model(X)                            # [B,1,H,W]
            test_loss += loss_fn(pred, y).item()
            test_dice += dice_score_from_logits(pred, y)
            n_batches += 1

    return test_loss / n_batches, test_dice / n_batches

def main():
    # https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html
    full_dataset = SegDataset(
        "datasets",
        image_size=config["image_size"],
        augment=False,
        aug_cfg=config["augmentation"],
    )

    train_size = int(0.8 * len(full_dataset))
    test_size = len(full_dataset) - train_size
    train_idx, test_idx = torch.utils.data.random_split(
        range(len(full_dataset)), [train_size, test_size]
    )

    train_dataset = torch.utils.data.Subset(
        SegDataset("datasets", image_size=config["image_size"], augment=True, aug_cfg=config["augmentation"]),
        train_idx.indices
    )
    test_dataset = torch.utils.data.Subset(
        SegDataset("datasets", image_size=config["image_size"], augment=False, aug_cfg=config["augmentation"]),
        test_idx.indices
    )

    train_dataloader = DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True)
    test_dataloader = DataLoader(test_dataset, batch_size=config["batch_size"], shuffle=False)

    print(f"Training samples: {len(train_dataset)}, Testing samples: {len(test_dataset)}")

    # for X, y in train_dataloader:
    #     print(f"Shape of X [N, C, H, W]: {X.shape}")
    #     print(f"Shape of y: {y.shape} {y.dtype}")
    #     break

    # for X, y in test_dataloader:
    #     print(f"Shape of X [N, C, H, W]: {X.shape}")
    #     print(f"Shape of y: {y.shape} {y.dtype}")
    #     break

    device = "cuda" 
    if torch.cuda.is_available():
        device = "cuda"
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = "cpu"
        print("Using CPU")

    # https://docs.pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html
    model = make_fast_scnn(input_channel=config["input_channels"], num_classes=config["num_classes"]).to(device)
    # print(model)

    # https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html
    # Number of Epochs - the number of times to iterate over the dataset
    # Batch Size - the number of data samples propagated through the network before the parameters are updated
    # Learning Rate - how much to update models parameters at each batch/epoch. Smaller values yield slow learning speed, while large values may result in unpredictable behavior during training.
    # https://medium.com/@gosavipranav123/cross-entropy-vs-mse-understanding-loss-functions-in-classification-a07163cfc46a
    # https://www.tensortonic.com/ml-math/information-theory/cross-entropy
    # https://www.datacamp.com/tutorial/loss-function-in-machine-learning
    # MSE (Mean Squared Error) — mostly used in regression tasks
    # Cross-Entropy (CE) — mainly used for classification
    # Binary Cross-Entropy (BCE) — used for binary classification
    loss_fn = nn.BCEWithLogitsLoss() # We only have 1 class so -> Binary Cross-Entropy

    # https://docs.pytorch.org/docs/stable/optim.html
    # https://medium.com/@benjybo7/10-pytorch-optimizers-you-must-know-c99cf3390899
    if config["optimizer"].lower() == "sgd":
        optimizer = optim.SGD(
            model.parameters(),
            lr=config["learning_rate"],
            momentum=config["momentum"],
            weight_decay=config["weight_decay"],
        )
    elif config["optimizer"].lower() == "adam":
        optimizer = optim.Adam(
            model.parameters(),
            lr=config["learning_rate"],
            weight_decay=config["weight_decay"],
        )
    else:
        raise ValueError(f"Unsupported optimizer: {config['optimizer']}")

    epochs = config["epochs"]
    max_iters = epochs * len(train_dataloader)
    config["max_iters"] = max_iters

    def poly_lr(it):
        return (1 - it / max_iters) ** config["power"]
    
    scheduler = LambdaLR(optimizer, lr_lambda=poly_lr)

    header = (
        f"{'Epoch':>5} | {'Train Loss':>10} | {'Test Loss':>9} | "
        f"{'Train Dice':>10} | {'Test Dice':>9} | {'Gap Loss':>8} | "
        f"{'Epoch Time':>10} | {'ETA':>8} | {'Status':<12}"
    )
    print(f"\n{header}")
    print("-" * len(header))

    train_start = time.time()

    for t in range(epochs):
        epoch_start = time.time()

        train_loss, train_dice = train(train_dataloader, model, loss_fn, optimizer, scheduler)
        test_loss, test_dice = test(test_dataloader, model, loss_fn)

        gap = test_loss - train_loss
        if train_loss > 0.5 and test_loss > 0.5:
            status = "UNDERFITTING"
        elif gap > 0.15:
            status = "OVERFITTING"
        else:
            status = "OK"

        epoch_time = time.time() - epoch_start
        elapsed = time.time() - train_start
        avg_epoch_time = elapsed / (t + 1)
        remaining_epochs = epochs - (t + 1)
        eta_sec = avg_epoch_time * remaining_epochs

        print(
            f"{t+1:>5} | {train_loss:>10.4f} | {test_loss:>9.4f} | "
            f"{train_dice:>10.4f} | {test_dice:>9.4f} | {gap:>8.4f} | "
            f"{epoch_time:>10.2f}s | {_fmt_time(eta_sec):>8} | {status:<12}"
        )

    print(f"Done! Total training time: {_fmt_time(time.time() - train_start)}")

    torch.save(model.state_dict(), "fast_scnn.pth")
    print("Saved PyTorch Model State to fast_scnn.pth")

    return

if __name__ == "__main__":
    main()