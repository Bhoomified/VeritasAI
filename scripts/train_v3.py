"""Run VeritasAI image training on a college workstation, without Kaggle credentials."""

import argparse
import hashlib
import os
from pathlib import Path
import platform
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
WEIGHT = "efficientnet_b0_rwightman-7f5810bc.pth"
EXPECTED = "7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--clip", action="store_true", help="Add frozen OpenAI CLIP ViT-B/32"
    )
    parser.add_argument("--data", type=Path)
    parser.add_argument("--work", type=Path)
    parser.add_argument(
        "--mode", choices=["smoke", "balanced", "full"], default="smoke"
    )
    parser.add_argument(
        "--stage", choices=["all", "prepare", "tune", "features"], default="all"
    )
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--cap", type=int)
    parser.add_argument("--holdout", action="append", default=[])
    parser.add_argument("--face-margin", type=float, default=1.25)
    parser.add_argument("--weights", type=Path, help="Offline torchvision B0 weights")
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check the selected Python and GPU without training",
    )
    args = parser.parse_args()
    print(platform.system(), platform.machine(), sys.version.split()[0], flush=True)
    import torch, torchvision, cv2

    gpu = torch.cuda.is_available()
    print(
        "Torch",
        torch.__version__,
        "torchvision",
        torchvision.__version__,
        "CUDA build",
        torch.version.cuda,
    )
    if gpu:
        print(
            torch.cuda.get_device_name(0),
            round(torch.cuda.mem_get_info()[0] / 2**30, 1),
            "GiB available",
        )
        # Run a kernel rather than assuming that a visible GPU is supported.
        print("CUDA kernel check", torch.ones(2, device="cuda").sum().item())
    elif args.require_cuda:
        parser.error(
            "No CUDA device usable in this Python. Run nvidia-smi and check your CUDA PyTorch installation."
        )
    else:
        print("CPU execution")
    if args.check:
        return
    if not args.data or not args.data.is_dir() or not args.work:
        parser.error("Supply --data INPUT_DIRECTORY and --work OUTPUT_DIRECTORY")
    if args.work.resolve().is_relative_to(args.data.resolve()):
        parser.error("Keep --work outside the input tree.")
    if args.cap is not None and args.cap < 1:
        parser.error("--cap must be positive")
    cv2.setNumThreads(1)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.weights:
        if hashlib.sha256(args.weights.read_bytes()).hexdigest() != EXPECTED:
            parser.error("Unexpected SHA-256 for torchvision B0")
        dest = Path(torch.hub.get_dir()) / "checkpoints" / WEIGHT
        dest.parent.mkdir(parents=True, exist_ok=True)
        if args.weights.resolve() != dest.resolve():
            shutil.copyfile(args.weights, dest)
    os.environ.setdefault("MPLBACKEND", "Agg")
    from ml.v3_train import train

    epochs = (
        args.epochs
        if args.epochs is not None
        else {"smoke": 0, "balanced": 3, "full": 15}[args.mode]
    )
    try:
        out = train(
            args.data,
            args.work,
            mode=args.mode,
            batch=args.batch,
            epochs=epochs,
            holdout=args.holdout,
            face_margin=args.face_margin,
            amp=gpu,
            stage=args.stage,
            cap=args.cap,
            clip=args.clip,
        )
    except torch.cuda.OutOfMemoryError:
        sys.exit(
            "CUDA memory exhausted. Close other GPU jobs and rerun with --batch 4 or --batch 1."
        )
    print("Output directory", out)
    if args.stage != "all":
        print(
            "Completed stage",
            args.stage,
            "only. Rerun with --stage all and the same settings to continue.",
        )


if __name__ == "__main__":
    main()
