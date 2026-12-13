from pathlib import Path
import numpy as np
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
PATCHES_DIR = ROOT_DIR / "data" / "patches"

DATASETS = {
    "Farmland_data": ("Farmland_1.bmp", "Farmland_2.bmp", "Farmland_gt.bmp"),
    "Ottawa_data": ("ottawa_1.bmp", "ottawa_2.bmp", "ottawa_gt.bmp"),
    "Yellowriver_data": ("Yellow_River_1.bmp", "Yellow_River_2.bmp", "Yellow_River_gt.bmp"),
}

PATCH_SIZE = 32
STRIDE = 8
CHANGE_RATIO_THRESHOLD = 0.05  # >= 5% changed pixels in a patch => class 1 (true change)
MAX_FALSE_ALARM_PER_SCENE = 600


def load_gray_and_mask(ds_name: str, f1: str, f2: str, fgt: str):
    ds_path = RAW_DIR / ds_name
    img1 = np.array(Image.open(ds_path / f1))
    img2 = np.array(Image.open(ds_path / f2))
    gt = np.array(Image.open(ds_path / fgt))

    gray1 = img1[:, :, 0] if img1.ndim == 3 else img1
    gray2 = img2[:, :, 0] if img2.ndim == 3 else img2
    gt_gray = gt[:, :, 0] if gt.ndim == 3 else gt

    mask = (gt_gray > 127).astype(np.uint8)
    return gray1.astype(np.uint8), gray2.astype(np.uint8), mask


def extract_patches_for_dataset(gray1: np.ndarray, gray2: np.ndarray, mask: np.ndarray):
    h, w = gray1.shape
    half = PATCH_SIZE // 2

    diff = np.abs(gray2.astype(np.int16) - gray1.astype(np.int16)).astype(np.uint8)
    cand_threshold = np.percentile(diff, 65)

    pos_patches = []
    neg_candidates = []

    for r in range(half, h - half, STRIDE):
        for c in range(half, w - half, STRIDE):
            r0, r1 = r - half, r + half
            c0, c1 = c - half, c + half

            p1 = gray1[r0:r1, c0:c1]
            p2 = gray2[r0:r1, c0:c1]
            pm = mask[r0:r1, c0:c1]
            pdiff = diff[r0:r1, c0:c1]

            # Shape (2, H, W): channel 0 = pre-event SAR, channel 1 = post-event SAR
            pair_patch = np.stack([p1, p2], axis=0).astype(np.uint8)
            change_frac = float(pm.mean())

            if change_frac >= CHANGE_RATIO_THRESHOLD:
                pos_patches.append(pair_patch)
            elif pdiff.mean() >= cand_threshold * 0.5:
                neg_candidates.append(pair_patch)

    rng = np.random.default_rng(42)
    if len(neg_candidates) > MAX_FALSE_ALARM_PER_SCENE:
        idx = rng.choice(len(neg_candidates), size=MAX_FALSE_ALARM_PER_SCENE, replace=False)
        neg_patches = [neg_candidates[i] for i in idx]
    else:
        neg_patches = neg_candidates

    if len(pos_patches) > 0 and len(neg_patches) > len(pos_patches) * 3:
        idx = rng.choice(len(neg_patches), size=len(pos_patches) * 3, replace=False)
        neg_patches = [neg_patches[i] for i in idx]

    X_pos = (
        np.array(pos_patches, dtype=np.uint8)
        if pos_patches
        else np.empty((0, 2, PATCH_SIZE, PATCH_SIZE), dtype=np.uint8)
    )
    X_neg = (
        np.array(neg_patches, dtype=np.uint8)
        if neg_patches
        else np.empty((0, 2, PATCH_SIZE, PATCH_SIZE), dtype=np.uint8)
    )

    X = np.concatenate([X_pos, X_neg], axis=0)
    y = np.concatenate(
        [
            np.ones(len(X_pos), dtype=np.int64),
            np.zeros(len(X_neg), dtype=np.int64),
        ],
        axis=0,
    )

    perm = rng.permutation(len(y))
    return X[perm], y[perm], len(X_pos), len(X_neg)


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    PATCHES_DIR.mkdir(parents=True, exist_ok=True)

    for ds_name, (f1, f2, fgt) in DATASETS.items():
        gray1, gray2, mask = load_gray_and_mask(ds_name, f1, f2, fgt)

        out_proc = PROCESSED_DIR / ds_name
        out_proc.mkdir(parents=True, exist_ok=True)
        Image.fromarray(gray1).save(out_proc / "pre.png")
        Image.fromarray(gray2).save(out_proc / "post.png")
        Image.fromarray((mask * 255).astype(np.uint8)).save(out_proc / "gt.png")

        X, y, n_pos, n_neg = extract_patches_for_dataset(gray1, gray2, mask)

        out_patch = PATCHES_DIR / ds_name
        out_patch.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_patch / "patches.npz", X=X, y=y)

        print(
            f"[{ds_name}] shape={gray1.shape} | saved processed PNGs | "
            f"patches={len(y)} (true_change={n_pos}, false_alarm/clutter={n_neg})"
        )


if __name__ == "__main__":
    main()