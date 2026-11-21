#!/usr/bin/env python3
"""Convert the complete DCMamba-style Synapse slice pool to TAPE HDF5."""

import argparse
import shutil
from pathlib import Path

import h5py
import numpy as np


def load_npz(path: Path):
    with np.load(str(path)) as payload:
        if "image" not in payload or "label" not in payload:
            raise KeyError(f"{path} must contain image and label arrays; found {payload.files}")
        image = np.squeeze(np.asarray(payload["image"], dtype=np.float32))
        label = np.squeeze(np.asarray(payload["label"], dtype=np.int64))
    if image.ndim != 2 or label.ndim != 2 or image.shape != label.shape:
        raise ValueError(f"Invalid image/label shapes in {path}: {image.shape}, {label.shape}")
    image = np.nan_to_num(image, nan=0.0, posinf=0.0, neginf=0.0)
    lo, hi = float(image.min()), float(image.max())
    if lo < 0.0 or hi > 1.0:
        image = (image - lo) / max(hi - lo, 1e-8)
    if int(label.min()) < 0 or int(label.max()) > 8:
        raise ValueError(f"Unexpected labels in {path}: {np.unique(label)}")
    return image.astype(np.float32, copy=False), label.astype(np.int64, copy=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True, help="Directory containing all Synapse *.npz slices")
    parser.add_argument("--test_dir", required=True, help="Directory containing 12 independent *.npy.h5 test volumes")
    parser.add_argument("--output_dir", required=True, help="New dataset root consumed by train.py")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    test_dir = Path(args.test_dir)
    output_dir = Path(args.output_dir)
    slices_dir = output_dir / "data" / "slices"
    out_test_dir = output_dir / "test"
    npz_files = sorted(input_dir.glob("*.npz"))
    test_files = sorted(test_dir.glob("*.npy.h5"))
    if len(npz_files) != 2211:
        raise RuntimeError(f"Expected 2,211 DCMamba Synapse training slices, found {len(npz_files)} in {input_dir}")
    if len(test_files) != 12:
        raise RuntimeError(f"Expected 12 independent test volumes, found {len(test_files)} in {test_dir}")

    slices_dir.mkdir(parents=True, exist_ok=True)
    out_test_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for index, src in enumerate(npz_files, start=1):
        dst = slices_dir / (src.stem + ".h5")
        if not dst.is_file() or dst.stat().st_size == 0:
            image, label = load_npz(src)
            with h5py.File(str(dst), "w") as handle:
                handle.create_dataset("image", data=image, compression="lzf")
                handle.create_dataset("label", data=label, compression="lzf")
        manifest.append(src.stem)
        if index % 200 == 0 or index == len(npz_files):
            print(f"converted {index}/{len(npz_files)}", flush=True)

    color_map_src = output_dir.parent / "Synapsedata" / "all" / "color_map.txt"
    if color_map_src.is_file():
        shutil.copy2(color_map_src, output_dir / "color_map.txt")
    for src in test_files:
        shutil.copy2(src, out_test_dir / src.name)
    with (output_dir / "train_slices.list").open("w", encoding="utf-8") as handle:
        handle.write("\n".join(manifest) + "\n")
    print(f"train_slices={len(manifest)} test_volumes={len(test_files)} output={output_dir}", flush=True)


if __name__ == "__main__":
    main()
