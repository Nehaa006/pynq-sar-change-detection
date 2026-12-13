import argparse
import signal
import time
from pathlib import Path
import numpy as np

try:
    from pynq import Overlay, allocate
    PYNQ_AVAILABLE = True
except ImportError:
    PYNQ_AVAILABLE = False

MAX_PIXELS = 8191  # 2 * 8191 = 16382 bytes <= 16383 AXI DMA max buffer
DEFAULT_OVERLAY = Path("/home/xilinx/nehaa/hardware/overlay/sar_change_det.bit")


class DmaTimeoutError(TimeoutError):
    pass


def _alarm_handler(signum, frame):
    raise DmaTimeoutError("AXI DMA transfer timed out")


def cpu_change_detection(pre_tile: np.ndarray, post_tile: np.ndarray, threshold: int = 50):
    t0 = time.perf_counter()
    diff = np.abs(post_tile.astype(np.int16) - pre_tile.astype(np.int16)).astype(np.uint8)
    mask = np.where(diff >= threshold, 255, 0).astype(np.uint8)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return mask, elapsed_ms


class SarChangeAccelerator:
    def __init__(
        self,
        bit_path: Path = DEFAULT_OVERLAY,
        force_cpu: bool = False,
        dma_timeout_sec: float = 1.0,
    ):
        self.bit_path = Path(bit_path)
        self.force_cpu = force_cpu
        self.dma_timeout_sec = dma_timeout_sec
        self.overlay = None
        self.dma = None
        self.hw_disabled = bool(force_cpu)

        if not self.hw_disabled and PYNQ_AVAILABLE and self.bit_path.exists():
            try:
                self.overlay = Overlay(str(self.bit_path))
                self.dma = getattr(self.overlay, "axi_dma_0", None)
                if self.dma is None:
                    self.hw_disabled = True
            except Exception:
                self.hw_disabled = True
        elif not self.hw_disabled:
            self.hw_disabled = True

    def _run_tile_pl(self, pre_tile: np.ndarray, post_tile: np.ndarray):
        n = pre_tile.size
        in_interleaved = allocate(shape=(2 * n,), dtype=np.uint8)
        out_mask = allocate(shape=(n,), dtype=np.uint8)

        prev_handler = signal.getsignal(signal.SIGALRM)
        signal.signal(signal.SIGALRM, _alarm_handler)
        sec = max(1, int(np.ceil(self.dma_timeout_sec)))

        try:
            in_interleaved[0::2] = pre_tile.ravel()
            in_interleaved[1::2] = post_tile.ravel()
            in_interleaved.sync_to_device()

            signal.alarm(sec)
            t0 = time.perf_counter()
            self.dma.recvchannel.transfer(out_mask)
            self.dma.sendchannel.transfer(in_interleaved)
            self.dma.sendchannel.wait()
            self.dma.recvchannel.wait()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            signal.alarm(0)

            out_mask.sync_from_device()
            result = np.array(out_mask, dtype=np.uint8).reshape(pre_tile.shape)
            return result, elapsed_ms
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, prev_handler)
            in_interleaved.freebuffer()
            out_mask.freebuffer()

    def run_tile(self, pre_tile: np.ndarray, post_tile: np.ndarray, threshold: int = 50):
        n = pre_tile.size
        if self.hw_disabled or n > MAX_PIXELS:
            mask, ms = cpu_change_detection(pre_tile, post_tile, threshold)
            return mask, ms, "CPU_FALLBACK"

        try:
            mask, ms = self._run_tile_pl(pre_tile, post_tile)
            return mask, ms, "PYNQ_PL"
        except Exception:
            # Disable PL for the remainder of this run so subsequent tiles don't stall
            self.hw_disabled = True
            mask, ms = cpu_change_detection(pre_tile, post_tile, threshold)
            return mask, ms, "CPU_FALLBACK"

    def run_image(
        self,
        pre_img: np.ndarray,
        post_img: np.ndarray,
        threshold: int = 50,
        tile_h: int = 64,
        tile_w: int = 127,
    ):
        if tile_h * tile_w > MAX_PIXELS:
            raise ValueError(f"tile_h * tile_w ({tile_h * tile_w}) must be <= {MAX_PIXELS}")

        h, w = pre_img.shape
        full_mask = np.zeros((h, w), dtype=np.uint8)
        total_ms = 0.0
        mode = "CPU_FALLBACK"

        for y in range(0, h, tile_h):
            for x in range(0, w, tile_w):
                sub_pre = pre_img[y : y + tile_h, x : x + tile_w]
                sub_post = post_img[y : y + tile_h, x : x + tile_w]
                sub_mask, dt_ms, mode = self.run_tile(sub_pre, sub_post, threshold=threshold)
                full_mask[y : y + sub_mask.shape[0], x : x + sub_mask.shape[1]] = sub_mask
                total_ms += dt_ms

        return full_mask, total_ms, mode


def parse_args():
    parser = argparse.ArgumentParser(description="SAR Change Detection on PYNQ / CPU")
    parser.add_argument("--bitstream", type=Path, default=DEFAULT_OVERLAY)
    parser.add_argument("--threshold", type=int, default=50)
    parser.add_argument("--tile-h", type=int, default=64)
    parser.add_argument("--tile-w", type=int, default=127)
    parser.add_argument("--timeout", type=float, default=1.0)
    parser.add_argument("--cpu-only", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    rng = np.random.default_rng(42)
    pre_demo = rng.integers(20, 90, size=(256, 256), dtype=np.uint8)
    post_demo = pre_demo.copy()
    post_demo[80:130, 100:160] = 210

    accel = SarChangeAccelerator(
        bit_path=args.bitstream,
        force_cpu=args.cpu_only,
        dma_timeout_sec=args.timeout,
    )
    pl_mask, pl_ms, mode = accel.run_image(
        pre_demo,
        post_demo,
        threshold=args.threshold,
        tile_h=args.tile_h,
        tile_w=args.tile_w,
    )
    cpu_mask, cpu_ms = cpu_change_detection(pre_demo, post_demo, threshold=args.threshold)
    mismatch = int(np.count_nonzero(pl_mask != cpu_mask))
    print(f"Mode: {mode} | PL ms: {pl_ms:.3f} | CPU ms: {cpu_ms:.3f} | Mismatch: {mismatch}")