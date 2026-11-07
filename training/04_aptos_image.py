"""APTOS 2019 image model: EfficientNet-B0 DR-grade classifier -> embeddings + Grad-CAM samples.

Runs unchanged locally or in Colab. Paths come from arguments or env vars (nothing hard-coded):
  --aptos-dir   (env APTOS_DIR)   folder with train.csv and train_images/
  --cache-dir   (env CACHE_DIR)   where resized 224x224 images are cached (.npy); use Colab's temp disk
  --models-dir  (env MODELS_DIR)  output: image_model.pt, image_meta.json, aptos_embeddings.npz
  --results-dir (env RESULTS_DIR) output: aptos_metrics.csv, gradcam_*.png, aptos_split.csv
  --smoke                          tiny fake dataset + 1 epoch per stage, no pretrained weights (code test only)

Two stages (BUILD_PLAN 3.8): A = head only (lr 1e-3), B = everything unfrozen (lr 1e-4, cosine).
The best epoch is chosen on validation quadratic weighted kappa (QWK).
The DR grade is a retinal representation signal, NOT a diabetes diagnosis.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from PIL import Image
from sklearn.metrics import accuracy_score, cohen_kappa_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.models import ImageEncoder  # noqa: E402
from core.preprocess import IMAGENET_MEAN, IMAGENET_STD, INPUT_SIZE, to_display_rgb  # noqa: E402
from core.splits import stratified_split  # noqa: E402

cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
SEED = cfg["seed"]
GRADE_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]


def parse_args():
    p = argparse.ArgumentParser()
    env = os.environ.get
    p.add_argument("--aptos-dir", default=env("APTOS_DIR", str(ROOT / "data/raw/aptos")))
    p.add_argument("--cache-dir", default=env("CACHE_DIR", str(ROOT / "data/processed/aptos_cache")))
    p.add_argument("--models-dir", default=env("MODELS_DIR", str(ROOT / cfg["paths"]["models"])))
    p.add_argument("--results-dir", default=env("RESULTS_DIR", str(ROOT / cfg["paths"]["results"])))
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


# ---------------------------------------------------------------- data
def make_smoke_data(aptos_dir: Path, n=60):
    """Fake 'fundus' images (a coloured disc on black) so the whole pipeline can be tested quickly."""
    (aptos_dir / "train_images").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    rows = []
    yy, xx = np.mgrid[:300, :300]
    for i in range(n):
        g = int(rng.integers(0, 5))
        img = np.zeros((300, 300, 3), np.uint8)
        disc = (yy - 150) ** 2 + (xx - 150) ** 2 < 120 ** 2
        img[disc] = rng.integers(40, 200, 3) + g * 10
        Image.fromarray(img).save(aptos_dir / "train_images" / f"s{i}.png")
        rows.append({"id_code": f"s{i}", "diagnosis": g})
    pd.DataFrame(rows).to_csv(aptos_dir / "train.csv", index=False)


def build_cache(aptos_dir: Path, cache_dir: Path, df: pd.DataFrame) -> np.ndarray:
    """Crop black borders + resize every image to 224x224 once; store as a uint8 .npy (N, 224, 224, 3)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / "images_224.npy"
    if path.exists():
        arr = np.load(path, mmap_mode="r")
        if len(arr) == len(df):
            print("using cached images:", path)
            return arr
    arr = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=(len(df), INPUT_SIZE, INPUT_SIZE, 3))
    folder = aptos_dir / "train_images"
    for i, code in enumerate(df["id_code"]):
        f = next((folder / f"{code}{e}" for e in (".png", ".jpg", ".jpeg") if (folder / f"{code}{e}").exists()))
        arr[i] = to_display_rgb(Image.open(f), INPUT_SIZE)
        if i % 500 == 0:
            print(f"  cached {i}/{len(df)}", flush=True)
    arr.flush()
    return arr


class FundusDataset(Dataset):
    """Cached uint8 images -> normalised tensors. Augmentation (train only): flips, rotation +-15, brightness."""

    def __init__(self, images, grades, indices, augment):
        self.images, self.grades, self.idx, self.augment = images, grades, indices, augment
        if augment:
            from torchvision import transforms as T
            self.tf = T.Compose([T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(15),
                                 T.ColorJitter(brightness=0.2)])
        self.mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD).view(3, 1, 1)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        i = self.idx[k]
        x = torch.from_numpy(np.array(self.images[i])).permute(2, 0, 1)  # uint8 CHW
        if self.augment:
            x = self.tf(x)
        x = (x.float() / 255.0 - self.mean) / self.std
        return x, int(self.grades[i])


# ---------------------------------------------------------------- training
@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds, ys = [], []
    for x, y in loader:
        preds.append(model(x.to(device)).argmax(1).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(preds)


def run_stage(name, model, params, epochs, lr, cosine, loaders, device, best):
    """Train for `epochs`; keep the best-validation-QWK weights in `best` (dict with 'qwk', 'state')."""
    opt = torch.optim.AdamW(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1)) if cosine else None
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)
    loss_fn = nn.CrossEntropyLoss()
    for ep in range(epochs):
        model.train()
        total = 0.0
        for x, y in loaders["train"]:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(y)
        if sched:
            sched.step()
        yv, pv = predict(model, loaders["val"], device)
        qwk = cohen_kappa_score(yv, pv, weights="quadratic")
        print(f"[{name}] epoch {ep + 1}/{epochs} loss={total / len(loaders['train'].dataset):.4f} val_QWK={qwk:.4f}",
              flush=True)
        if qwk > best["qwk"]:
            best["qwk"] = qwk
            best["state"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


@torch.no_grad()
def embed_all(encoder, images, device, bs=64):
    """1280-d pooled embeddings for every image (eval mode, no augmentation)."""
    encoder.eval()
    ds = FundusDataset(images, np.zeros(len(images), int), np.arange(len(images)), augment=False)
    out = []
    for x, _ in DataLoader(ds, batch_size=bs):
        out.append(encoder.embed(x.to(device)).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def save_gradcams(encoder, images, grades, split, device, out_dir: Path, n=5):
    """Grad-CAM PNGs for up to 5 TEST images (one per grade where possible). Target layer = last conv block."""
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    encoder.eval()
    cam = GradCAM(model=encoder, target_layers=[encoder.net.blocks[-1]])
    test_idx = np.where(split == "test")[0]
    chosen = [int(test_idx[grades[test_idx] == g][0]) for g in range(5) if (grades[test_idx] == g).any()][:n]
    ds = FundusDataset(images, grades, np.arange(len(images)), augment=False)
    for i in chosen:
        x, g = ds[i]
        heat = cam(input_tensor=x[None].to(device), targets=None)[0]  # None = predicted class
        overlay = show_cam_on_image(np.array(images[i]).astype(np.float32) / 255.0, heat, use_rgb=True)
        Image.fromarray(np.concatenate([np.array(images[i]), overlay], axis=1)).save(out_dir / f"gradcam_grade{g}_img{i}.png")


def main():
    a = parse_args()
    aptos_dir, cache_dir, models_dir, results_dir = (Path(p) for p in (a.aptos_dir, a.cache_dir, a.models_dir, a.results_dir))
    for p in (models_dir, results_dir):
        p.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    if a.smoke:
        aptos_dir = models_dir / "_smoke_aptos"
        cache_dir = models_dir / "_smoke_cache"
        make_smoke_data(aptos_dir)
    df = pd.read_csv(aptos_dir / "train.csv")
    grades = df["diagnosis"].to_numpy().astype(int)
    print("images:", len(df), " grade counts:", np.bincount(grades, minlength=5).tolist())

    images = build_cache(aptos_dir, cache_dir, df)
    split = stratified_split(grades.astype(str), SEED)  # 70/15/15 stratified on DR grade
    pd.DataFrame({"id_code": df["id_code"], "grade": grades, "split": split}).to_csv(results_dir / "aptos_split.csv", index=False)
    idx = {s: np.where(split == s)[0] for s in ("train", "val", "test")}

    # weighted sampling to counter class imbalance (train only)
    counts = np.bincount(grades[idx["train"]], minlength=5).clip(min=1)
    w = 1.0 / counts[grades[idx["train"]]]
    sampler = WeightedRandomSampler(w, num_samples=len(w), replacement=True)
    kw = dict(batch_size=a.batch_size, num_workers=0 if a.smoke else a.workers)
    loaders = {"train": DataLoader(FundusDataset(images, grades, idx["train"], True), sampler=sampler, **kw),
               "val": DataLoader(FundusDataset(images, grades, idx["val"], False), **kw),
               "test": DataLoader(FundusDataset(images, grades, idx["test"], False), **kw)}

    encoder = ImageEncoder(pretrained=not a.smoke, num_classes=5).to(device)
    icfg = cfg["image"]
    ep_a, ep_b = (1, 1) if a.smoke else (icfg["stage_a_epochs"], icfg["stage_b_epochs"])
    best = {"qwk": -2.0, "state": None}

    # Stage A: head only
    for p in encoder.parameters():
        p.requires_grad = False
    head = encoder.net.get_classifier()
    for p in head.parameters():
        p.requires_grad = True
    run_stage("A-head", encoder, list(head.parameters()), ep_a, icfg["stage_a_lr"], False, loaders, device, best)
    # Stage B: unfreeze all, cosine schedule
    for p in encoder.parameters():
        p.requires_grad = True
    run_stage("B-full", encoder, list(encoder.parameters()), ep_b, icfg["stage_b_lr"], True, loaders, device, best)

    encoder.load_state_dict(best["state"])
    encoder.to(device)

    # test-set report (honest: reported exactly as computed)
    yt, pt = predict(encoder, loaders["test"], device)
    metrics = {"val_qwk_best": best["qwk"], "test_qwk": cohen_kappa_score(yt, pt, weights="quadratic"),
               "test_accuracy": accuracy_score(yt, pt), "n_test": len(yt), "smoke_run": a.smoke}
    pd.DataFrame([metrics]).to_csv(results_dir / ("aptos_metrics_SMOKE.csv" if a.smoke else "aptos_metrics.csv"), index=False)
    print(metrics)

    # artifacts
    torch.save({"state_dict": best["state"], "arch": "efficientnet_b0", "num_classes": 5}, models_dir / "image_model.pt")
    (models_dir / "image_meta.json").write_text(json.dumps(
        {"input_size": INPUT_SIZE, "mean": IMAGENET_MEAN, "std": IMAGENET_STD, "grade_names": GRADE_NAMES}, indent=2))
    emb = embed_all(encoder, images, device)
    np.savez_compressed(models_dir / "aptos_embeddings.npz", ids=df["id_code"].to_numpy().astype(str),
                        grades=grades, split=split.astype(str), embeddings=emb)
    print("embeddings:", emb.shape)
    save_gradcams(encoder, images, grades, split, device, results_dir)
    print("Done. Bring back: models/image_model.pt, image_meta.json, aptos_embeddings.npz; results/aptos_*.csv, gradcam_*.png")


if __name__ == "__main__":
    main()
