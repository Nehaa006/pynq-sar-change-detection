from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

ROOT_DIR = Path(__file__).resolve().parent.parent
PATCHES_DIR = ROOT_DIR / "data" / "patches"
CKPT_DIR = Path(__file__).resolve().parent / "checkpoints"

TRAIN_DATASETS = ["Farmland_data", "Ottawa_data"]
TEST_DATASETS = ["Yellowriver_data"]

BATCH_SIZE = 32
EPOCHS = 25
LEARNING_RATE = 1e-3
SEED = 42


def load_datasets(dataset_names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for name in dataset_names:
        npz_path = PATCHES_DIR / name / "patches.npz"
        if not npz_path.exists():
            raise FileNotFoundError(f"Missing {npz_path}. Run prepare_patches.py first.")
        data = np.load(npz_path)
        xs.append(data["X"])
        ys.append(data["y"])

    X = np.concatenate(xs, axis=0).astype(np.float32) / 255.0
    y = np.concatenate(ys, axis=0).astype(np.float32)
    return X, y


class TinyPatchCNN(nn.Module):
    def __init__(self, in_channels: int = 2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 32x32 -> 16x16
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),  # 16x16 -> 1x1
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x).squeeze(1)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    preds_all, targets_all = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            logits = model(xb)
            probs = torch.sigmoid(logits).cpu().numpy()
            preds = (probs >= 0.5).astype(np.float32)
            preds_all.append(preds)
            targets_all.append(yb.numpy())

    y_pred = np.concatenate(preds_all)
    y_true = np.concatenate(targets_all)

    tp = float(((y_pred == 1) & (y_true == 1)).sum())
    fp = float(((y_pred == 1) & (y_true == 0)).sum())
    tn = float(((y_pred == 0) & (y_true == 0)).sum())
    fn = float(((y_pred == 0) & (y_true == 1)).sum())

    acc = (tp + tn) / max(len(y_true), 1)
    prec = tp / max(tp + fp, 1.0)
    rec = tp / max(tp + fn, 1.0)
    f1 = (2 * prec * rec) / max(prec + rec, 1e-8)

    return {
        "acc": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def main() -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    X_train, y_train = load_datasets(TRAIN_DATASETS)
    X_test, y_test = load_datasets(TEST_DATASETS)

    print(f"Train samples: {len(y_train)} (pos={int(y_train.sum())}, neg={int((y_train == 0).sum())})")
    print(f"Test  samples: {len(y_test)} (pos={int(y_test.sum())}, neg={int((y_test == 0).sum())})")

    train_loader = DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)), batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test)), batch_size=BATCH_SIZE, shuffle=False)

    model = TinyPatchCNN(in_channels=X_train.shape[1]).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_f1 = -1.0
    best_path = CKPT_DIR / "tiny_patch_cnn_best.pt"

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(yb)

        avg_loss = total_loss / max(len(y_train), 1)
        metrics = evaluate(model, test_loader, device)

        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            torch.save(model.state_dict(), best_path)

        if epoch % 5 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:02d}/{EPOCHS:02d} | Loss: {avg_loss:.4f} | "
                f"Test Acc: {metrics['acc']:.3f} | Prec: {metrics['precision']:.3f} | "
                f"Rec: {metrics['recall']:.3f} | F1: {metrics['f1']:.3f} | "
                f"FP: {int(metrics['fp'])}"
            )

    print(f"\nBest Test F1: {best_f1:.3f} -> Saved to {best_path}")


if __name__ == "__main__":
    main()