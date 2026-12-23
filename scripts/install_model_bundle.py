"""Trusted administrator operation. Publish immutable directories via atomic symlinks."""

import argparse, os, sys, shutil, tempfile, zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ml.v3 import FILES, load_bundle, digest


def unpack(bundle, dest):
    with zipfile.ZipFile(bundle) as z:
        allowed = FILES | {"checksums.json"}
        if len(z.namelist()) != len(allowed) or set(z.namelist()) != allowed:
            raise ValueError("Missing, duplicate or unexpected archive path")
        for name in allowed:
            item = z.getinfo(name)
            if (
                item.file_size > (384 if name == "encoder.pt" else 8) * 1024**2
                or item.external_attr >> 28 == 10
            ):
                raise ValueError("Oversize or symlink")
            with z.open(name) as src, (dest / name).open("xb") as f:
                shutil.copyfileobj(src, f)


def install(root, bundle=None, sha=None):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    current = root / "current"
    old = root / "previous"
    if bundle:
        if sha and digest(bundle) != sha.lower():
            raise ValueError("Untrusted archive hash")
        release = Path(tempfile.mkdtemp(dir=root, prefix="release-"))
        try:
            unpack(bundle, release)
            load_bundle(release)
        except Exception:
            shutil.rmtree(release)
            raise
    else:
        release = old.resolve(strict=True)
        load_bundle(release)
    with tempfile.TemporaryDirectory(dir=root) as tmp:

        def publish(path, target):
            link = Path(tmp) / path.name
            link.symlink_to(target, target_is_directory=True)
            os.replace(link, path)

        if current.exists():
            publish(old, current.resolve())
        publish(current, release)
    return current


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--bundle", type=Path)
    g.add_argument("--rollback", action="store_true")
    parser.add_argument("--sha256")
    parser.add_argument("--root", default="checkpoints/veritasai_v3")
    a = parser.parse_args()
    print(install(a.root, a.bundle, a.sha256))
