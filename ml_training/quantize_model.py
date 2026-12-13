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

FP32_CKPT = CKPT_DIR / "tiny_patch_cnn_best.pt"
QUANT_CKPT = CKPT_DIR / "quantized_tiny_patch_cnn.pt"
INT8_EXPORT = CKPT_DIR / "quantized_weights_int8.npz"

BATCH_SIZE = 32
CALIB_SAMPLES = 256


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
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),  # 32x32 -> 16x16
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=False),
            nn.AdaptiveAvgPool2d((1, 1)),  # 16x16 -> 1x1
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x).squeeze(1)


def quantize_tensor_int8(tensor: torch.Tensor, scale: float | None = None) -> tuple[torch.Tensor, float]:
    if scale is None:
        max_abs = float(tensor.abs().max().item())
        scale = max(max_abs / 127.0, 1e-8)
    q = torch.clamp(torch.round(tensor / scale), -128, 127).to(torch.int8)
    return q, scale


def fake_quant_int8(tensor: torch.Tensor, scale: float) -> torch.Tensor:
    q = torch.clamp(torch.round(tensor / scale), -128, 127)
    return q * scale


class SimulatedINT8CNN(nn.Module):
    """Applies INT8 weight and activation quantization/dequantization for accuracy testing & export."""

    def __init__(self, fp32_model: TinyPatchCNN, calib_loader: DataLoader):
        super().__init__()
        self.fp32_model = fp32_model.eval()
        self.int8_weights: dict[str, np.ndarray] = {}
        self.scales: dict[str, float] = {}

        # Quantize weights of Conv2d and Linear layers
        for name, module in self.fp32_model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                w_q, w_scale = quantize_tensor_int8(module.weight.detach())
                self.int8_weights[f"{name}.weight_int8"] = w_q.cpu().numpy()
                self.scales[f"{name}.weight_scale"] = float(w_scale)
                if module.bias is not None:
                    self.int8_weights[f"{name}.bias_fp32"] = module.bias.detach().cpu().numpy().astype(np.float32)

        # Calibrate activation scales on calibration batches
        act_max = {"input": 1e-8, "conv1_out": 1e-8, "conv2_out": 1e-8}
        with torch.no_grad():
            for (xb,) in calib_loader:
                act_max["input"] = max(act_max["input"], float(xb.abs().max().item()))
                h1 = torch.relu(self.fp32_model.features[0](xb))
                act_max["conv1_out"] = max(act_max["conv1_out"], float(h1.abs().max().item()))
                p1 = self.fp32_model.features[2](h1)
                h2 = torch.relu(self.fp32_model.features[3](p1))
                act_max["conv2_out"] = max(act_max["conv2_out"], float(h2.abs().max().item()))

        self.scales["input_scale"] = max(act_max["input"] / 127.0, 1e-8)
        self.scales["conv1_out_scale"] = max(act_max["conv1_out"] / 127.0, 1e-8)
        self.scales["conv2_out_scale"] = max(act_max["conv2_out"] / 127.0, 1e-8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_q = fake_quant_int8(x, self.scales["input_scale"])

        w1_q = torch.from_numpy(self.int8_weights["features.0.weight_int8"]).to(x.device).float() * self.scales["features.0.weight_scale"]
        b1 = torch.from_numpy(self.int8_weights["features.0.bias_fp32"]).to(x.device)
        h1 = torch.relu(nn.functional.conv2d(x_q, w1_q, b1, padding=1))
        h1_q = fake_quant_int8(h1, self.scales["conv1_out_scale"])
        p1 = nn.functional.max_pool2d(h1_q, 2)

        w2_q = torch.from_numpy(self.int8_weights["features.3.weight_int8"]).to(x.device).float() * self.scales["features.3.weight_scale"]
        b2 = torch.from_numpy(self.int8_weights["features.3.bias_fp32"]).to(x.device)
        h2 = torch.relu(nn.functional.conv2d(p1, w2_q, b2, padding=1))
        h2_q = fake_quant_int8(h2, self.scales["conv2_out_scale"])
        p2 = nn.functional.adaptive_avg_pool2d(h2_q, (1, 1)).flatten(1)

        wf_q = torch.from_numpy(self.int8_weights["classifier.1.weight_int8"]).to(x.device).float() * self.scales["classifier.1.weight_scale"]
        bf = torch.from_numpy(self.int8_weights["classifier.1.bias_fp32"]).to(x.device)
        out = nn.functional.linear(p2, wf_q, bf)
        return out.squeeze(1)


def evaluate(model: nn.Module, loader: DataLoader) -> dict[str, float]:
    model.eval()
    preds_all, targets_all = [], []
    with torch.no_grad():
        for xb, yb in loader:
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
        "fp": fp,
    }


def main() -> None:
    if not FP32_CKPT.exists():
        raise FileNotFoundError(f"Checkpoint not found: {FP32_CKPT}. Run train_cnn.py first.")

    supported = getattr(torch.backends.quantized, "supported_engines", ["none"])
    print(f"PyTorch quantized supported_engines: {supported}")

    X_train, _ = load_datasets(TRAIN_DATASETS)
    X_test, y_test = load_datasets(TEST_DATASETS)

    calib_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train[:CALIB_SAMPLES])),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )
    test_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test)),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    fp32_model = TinyPatchCNN(in_channels=X_test.shape[1])
    fp32_model.load_state_dict(torch.load(FP32_CKPT, map_location="cpu"))
    fp32_model.eval()

    fp32_metrics = evaluate(fp32_model, test_loader)
    print(
        f"[FP32 Baseline] Acc: {fp32_metrics['acc']:.3f} | Prec: {fp32_metrics['precision']:.3f} | "
        f"Rec: {fp32_metrics['recall']:.3f} | F1: {fp32_metrics['f1']:.3f} | FP: {int(fp32_metrics['fp'])}"
    )

    int8_sim = SimulatedINT8CNN(fp32_model, calib_loader)
    int8_metrics = evaluate(int8_sim, test_loader)
    print(
        f"[INT8 Quantized] Acc: {int8_metrics['acc']:.3f} | Prec: {int8_metrics['precision']:.3f} | "
        f"Rec: {int8_metrics['recall']:.3f} | F1: {int8_metrics['f1']:.3f} | FP: {int(int8_metrics['fp'])}"
    )

    export_payload = {**int8_sim.int8_weights}
    for k, v in int8_sim.scales.items():
        export_payload[k] = np.array(v, dtype=np.float32)

    np.savez_compressed(INT8_EXPORT, **export_payload)
    torch.save({"scales": int8_sim.scales, "int8_weights": int8_sim.int8_weights}, QUANT_CKPT)
    print(f"Saved INT8 export to: {INT8_EXPORT}")
    print(f"Saved quantized bundle to: {QUANT_CKPT}")


if __name__ == "__main__":
    main()