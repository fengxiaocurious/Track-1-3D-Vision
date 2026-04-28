"""
Reference baseline inference: produces ``submission.csv`` for the corrupted
test split using the trained ``checkpoint.pth``.

Run from this directory:
    python infer.py
    python infer.py --ckpt checkpoint.pth --out submission.csv --batch 64
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from pointnet import PointNetCls
from pointnet2 import PointNet2Cls

MODELS = {"pointnet": PointNetCls, "pointnet2": PointNet2Cls}

THIS_DIR = Path(__file__).resolve().parent
DATA_ROOT = THIS_DIR.parent / "data_cls"


def deterministic_resample(pts: np.ndarray, n_target: int) -> np.ndarray:
    """Sample exactly n_target points deterministically (rng seeded by file content hash).

    Determinism matters: graders may re-run inference and expect the same
    submission.csv byte-for-byte, modulo of course non-deterministic GPU ops.
    Per-file hash gives stable sampling even when files are processed in any
    order or batched differently.
    """
    n = pts.shape[0]
    h = int(np.frombuffer(np.ascontiguousarray(pts).tobytes()[:64].ljust(64, b"\0"),
                          dtype=np.int64).sum() & 0xFFFFFFFF)
    rng = np.random.default_rng(h)
    if n >= n_target:
        idx = rng.choice(n, size=n_target, replace=False)
    else:
        idx = rng.choice(n, size=n_target, replace=True)
    return pts[idx]


class TestDataset(Dataset):
    def __init__(self, root: Path, n_points: int):
        self.files = sorted((root / "test").glob("*.npy"))
        self.n_points = n_points
        if not self.files:
            raise FileNotFoundError(f"no test files found under {root/'test'}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        f = self.files[i]
        pts = np.load(f).astype(np.float32)
        pts = deterministic_resample(pts, self.n_points)
        return torch.from_numpy(pts), f"test/{f.name}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, default=str(THIS_DIR / "checkpoint.pth"))
    p.add_argument("--out",  type=str, default=str(THIS_DIR / "submission.csv"))
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--n-points", type=int, default=1024)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(args.ckpt, map_location=device)
    class_names = state["class_names"]
    arch = state.get("arch", "pointnet")
    print(f"checkpoint epoch={state.get('epoch','?')}  val_acc={state.get('val_acc','?'):.4f}  arch={arch}")

    model = MODELS[arch](num_classes=len(class_names)).to(device)
    model.load_state_dict(state["model"])
    model.eval()

    ds = TestDataset(DATA_ROOT, args.n_points)
    ld = DataLoader(ds, batch_size=args.batch, shuffle=False,
                    num_workers=args.workers, pin_memory=True)

    rows = []
    t0 = time.time()
    with torch.no_grad():
        for batch_i, (pts, paths) in enumerate(ld):
            pts = pts.to(device, non_blocking=True)
            preds = model(pts).argmax(dim=1).cpu().numpy()
            for path, p in zip(paths, preds):
                rows.append((path, class_names[int(p)]))
            if (batch_i + 1) % 50 == 0:
                done = (batch_i + 1) * args.batch
                print(f"  ... predicted {done:>6d} / {len(ds)}  ({time.time()-t0:.1f}s)")

    rows.sort(key=lambda r: r[0])              # canonical ordering -> reproducible CSV
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "label"])
        for r in rows:
            w.writerow(r)
    print(f"\nWrote {len(rows)} predictions -> {args.out}  (total {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
