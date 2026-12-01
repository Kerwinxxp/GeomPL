"""Check the private LPIPS runtime using synthetic inputs only."""
import hashlib
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "_deps"))

import torch
import torchvision
import lpips


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    torch.set_num_threads(4)
    model = lpips.LPIPS(net="alex", version="0.1", pretrained=True,
                        pnet_rand=False, eval_mode=True).eval()
    generator = torch.Generator().manual_seed(719)
    original = torch.rand(1, 3, 683, 1024, generator=generator) * 2 - 1
    noisy = (original + 0.2 * torch.randn(original.shape, generator=generator)).clamp(-1, 1)
    result = {
        "python": sys.executable,
        "python_version": sys.version,
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "lpips": "0.1.4",
        "cuda_available": torch.cuda.is_available(),
        "tensor_shape": list(original.shape),
        "weights": [],
        "measurements": [],
    }
    for path in [Path(torch.hub.get_dir()) / "checkpoints" / "alexnet-owt-7be5be79.pth",
                 Path(lpips.__file__).resolve().parent / "weights" / "v0.1" / "alex.pth"]:
        result["weights"].append({"path": str(path), "bytes": path.stat().st_size,
                                  "sha256": sha256(path)})
    for device in (["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]):
        model = model.to(device)
        x, y = original.to(device), noisy.to(device)
        with torch.inference_mode():
            model(x, x)
            if device == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            identity = model(x, x).item()
            distortion = model(x, y).item()
            if device == "cuda":
                torch.cuda.synchronize()
            seconds = time.perf_counter() - start
        result["measurements"].append({"device": device, "identity": identity,
                                        "distortion": distortion,
                                        "seconds_for_two_forwards": seconds})
        assert identity == 0.0 and distortion > 0
    result["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    output = HERE / "runtime_probe.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
