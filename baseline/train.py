"""
Reference baseline training: PointNet with rotation/jitter/scale/dropout/outlier
augmentation, trained on the clean ModelNet40 train split.

Picks the checkpoint with the best CLEAN val accuracy and saves it as
``checkpoint.pth`` next to this file.

Run from this directory:
    python train.py --epochs 200
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from pointnet import PointNetCls
from pointnet2 import PointNet2Cls

MODELS = {"pointnet": PointNetCls, "pointnet2": PointNet2Cls}


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

THIS_DIR = Path(__file__).resolve().parent
DATA_ROOT = THIS_DIR.parent / "data_cls"


# --------------------------------------------------------------------------- #
# Augmentations -- the *whole point* of a robust classifier baseline.         #
# Implemented inline rather than imported from corrupt.py so students see     #
# what kinds of operations help and can iterate on them.                      #
# --------------------------------------------------------------------------- #
def _rand_rotation_matrix(rng: np.random.Generator) -> np.ndarray:
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis) + 1e-12
    angle = rng.uniform(0.0, 2.0 * np.pi)
    c, s, t = np.cos(angle), np.sin(angle), 1.0 - np.cos(angle)
    x, y, z = axis
    return np.array([
        [t*x*x + c,   t*x*y - s*z, t*x*z + s*y],
        [t*x*y + s*z, t*y*y + c,   t*y*z - s*x],
        [t*x*z - s*y, t*y*z + s*x, t*z*z + c  ],
    ], dtype=np.float32)


def augment(pts: np.ndarray, rng: np.random.Generator, mode: str = "full") -> np.ndarray:
    """Compose augmentations.

    mode='full'        : rotation + scale + jitter + dropout + outliers (heavy)
    mode='rotate-only' : just random SO(3) rotation (the cheapest, most general invariance)
    """
    pts = pts @ _rand_rotation_matrix(rng).T               # always: SO(3) rotation
    if mode == "rotate-only":
        return pts
    pts = pts * (1.0 + rng.uniform(-0.2, 0.2, size=3)).astype(np.float32)
    pts = pts + rng.normal(0.0, 0.01, size=pts.shape).astype(np.float32)
    n = pts.shape[0]
    drop = float(rng.uniform(0.0, 0.5))
    keep = max(64, int(round(n * (1.0 - drop))))
    if keep < n:
        idx = rng.choice(n, size=keep, replace=False)
        pts = pts[idx]
    n_now = pts.shape[0]
    n_extra = int(round(n_now * float(rng.uniform(0.0, 0.10))))
    if n_extra > 0:
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        extras = rng.uniform(lo, hi, size=(n_extra, 3)).astype(np.float32)
        pts = np.concatenate([pts, extras], axis=0)
        rng.shuffle(pts)
    return pts


def resample_to_n(pts: np.ndarray, n_target: int, rng: np.random.Generator) -> np.ndarray:
    """Random subsample/upsample to a fixed N for batching."""
    n = pts.shape[0]
    if n >= n_target:
        idx = rng.choice(n, size=n_target, replace=False)
    else:
        idx = rng.choice(n, size=n_target, replace=True)
    return pts[idx]


# --------------------------------------------------------------------------- #
# Datasets                                                                    #
# --------------------------------------------------------------------------- #
class ClsDataset(Dataset):
    def __init__(self, root: Path, class_names: list[str], n_points: int,
                 training: bool, use_augment: bool = True, aug_mode: str = "full"):
        self.n_points = n_points
        self.training = training
        self.use_augment = use_augment
        self.aug_mode = aug_mode
        self.items = []
        for cls_idx, name in enumerate(class_names):
            for f in sorted((root / name).glob("*.npy")):
                self.items.append((f, cls_idx))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        f, cls_idx = self.items[i]
        pts = np.load(f).astype(np.float32)
        rng = np.random.default_rng()
        if self.training and self.use_augment:
            pts = augment(pts, rng, self.aug_mode)
        pts = resample_to_n(pts, self.n_points, rng)
        return torch.from_numpy(pts), cls_idx


# --------------------------------------------------------------------------- #
# Train loop                                                                  #
# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--n-points", type=int, default=1024)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=str, default=str(THIS_DIR / "checkpoint.pth"))
    p.add_argument("--log-csv", type=str, default=str(THIS_DIR / "train_curve.csv"),
                   help="per-epoch metrics CSV (epoch, train_loss, train_acc, val_acc)")
    p.add_argument("--aug",  action="store_true",
                   help="apply on-the-fly augmentation on top of the already-corrupted "
                        "files (off by default; the data on disk is already corrupted)")
    p.add_argument("--aug-mode", type=str, default="full", choices=("full", "rotate-only"),
                   help="which subset of on-the-fly augmentations to use (only matters with --aug)")
    p.add_argument("--model", type=str, default="pointnet2", choices=tuple(MODELS),
                   help="which architecture to train")
    args = p.parse_args()

    class_names = [l.strip() for l in (DATA_ROOT / "shape_names.txt").read_text().splitlines() if l.strip()]
    train_ds = ClsDataset(DATA_ROOT / "train", class_names, args.n_points,
                          training=True, use_augment=args.aug, aug_mode=args.aug_mode)
    val_ds   = ClsDataset(DATA_ROOT / "val",   class_names, args.n_points, training=False)
    print(f"train={len(train_ds)}  val={len(val_ds)}  classes={len(class_names)}")

    train_ld = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                          num_workers=args.workers, drop_last=True, pin_memory=True)
    val_ld   = DataLoader(val_ds,   batch_size=args.batch, shuffle=False,
                          num_workers=args.workers, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MODELS[args.model](num_classes=len(class_names)).to(device)
    print(f"model={args.model}  trainable parameters: {count_params(model):,}")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    log_path = Path(args.log_csv)
    log_f = log_path.open("w")
    log_f.write("epoch,train_loss,train_acc,val_acc,best_val\n")
    log_f.flush()

    best_val = 0.0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss, tr_correct, tr_n = 0.0, 0, 0
        for pts, y in train_ld:
            pts, y = pts.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits = model(pts)
            loss = F.cross_entropy(logits, y, label_smoothing=0.1)
            loss.backward()
            opt.step()
            tr_loss += loss.item() * y.size(0)
            tr_correct += (logits.argmax(dim=1) == y).sum().item()
            tr_n += y.size(0)
        sched.step()

        model.eval()
        va_correct, va_n = 0, 0
        with torch.no_grad():
            for pts, y in val_ld:
                pts, y = pts.to(device, non_blocking=True), y.to(device, non_blocking=True)
                logits = model(pts)
                va_correct += (logits.argmax(dim=1) == y).sum().item()
                va_n += y.size(0)

        tr_acc = tr_correct / tr_n
        va_acc = va_correct / va_n
        dt = time.time() - t0
        marker = ""
        if va_acc > best_val:
            best_val = va_acc
            torch.save({"model": model.state_dict(),
                        "val_acc": va_acc,
                        "epoch": epoch,
                        "class_names": class_names,
                        "arch": args.model},
                       args.out)
            marker = "  <-- best"
        print(f"[{epoch:>3d}/{args.epochs}] "
              f"train_loss={tr_loss/tr_n:.4f}  train_acc={tr_acc:.4f}  "
              f"val_acc={va_acc:.4f}  best={best_val:.4f}  ({dt:.1f}s){marker}")
        log_f.write(f"{epoch},{tr_loss/tr_n:.6f},{tr_acc:.6f},{va_acc:.6f},{best_val:.6f}\n")
        log_f.flush()

    log_f.close()
    print(f"\nDone. Best val acc = {best_val:.4f} -> saved to {args.out}")
    print(f"Per-epoch metrics CSV: {log_path}")


if __name__ == "__main__":
    main()
