from pathlib import Path
import numpy as np

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
DATASETS = ["Farmland_data", "Ottawa_data", "Yellowriver_data"]


def inspect_array(name: str, arr: np.ndarray) -> None:
    arr_np = np.asarray(arr)
    print(f"    - {name}: shape={arr_np.shape}, dtype={arr_np.dtype}, min={arr_np.min()}, max={arr_np.max()}")


def inspect_file(file_path: Path) -> None:
    ext = file_path.suffix.lower()
    print(f"  File: {file_path.name} ({ext})")

    if ext == ".mat":
        try:
            from scipy.io import loadmat
            data = loadmat(file_path)
            keys = [k for k in data.keys() if not k.startswith("__")]
            for k in keys:
                inspect_array(f"mat['{k}']", data[k])
        except Exception as e:
            print(f"    [!] Could not read .mat with scipy: {e}")

    elif ext in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
        try:
            from PIL import Image
            with Image.open(file_path) as img:
                arr = np.array(img)
                inspect_array("image", arr)
        except Exception as e:
            print(f"    [!] Could not read image: {e}")

    elif ext == ".npy":
        try:
            arr = np.load(file_path, allow_pickle=True)
            inspect_array("npy", arr)
        except Exception as e:
            print(f"    [!] Could not read .npy: {e}")


def main() -> None:
    if not RAW_DIR.exists():
        print(f"[!] Raw directory not found: {RAW_DIR}")
        return

    for ds in DATASETS:
        ds_path = RAW_DIR / ds
        print(f"\n=== Dataset: {ds} ===")
        if not ds_path.exists():
            print(f"  [!] Folder missing: {ds_path}")
            continue

        files = sorted([p for p in ds_path.rglob("*") if p.is_file()])
        if not files:
            print("  [!] No files found inside folder.")
            continue

        for f in files:
            inspect_file(f)


if __name__ == "__main__":
    main()