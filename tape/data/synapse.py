import os
import re
import itertools
import random
from glob import glob
from typing import Optional, Tuple

import cv2
import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torch.utils.data.sampler import Sampler

class TwoStreamBatchSampler(Sampler):
    """Iterate two sets of indices"""

    def __init__(self, primary_indices, secondary_indices, batch_size, secondary_batch_size):
        self.primary_indices = primary_indices
        self.secondary_indices = secondary_indices
        self.secondary_batch_size = secondary_batch_size
        self.primary_batch_size = batch_size - secondary_batch_size

        assert len(self.primary_indices) >= self.primary_batch_size > 0
        assert len(self.secondary_indices) >= self.secondary_batch_size > 0

    def __iter__(self):
        primary_iter = iterate_once(self.primary_indices)
        secondary_iter = iterate_eternally(self.secondary_indices)
        return (
            primary_batch + secondary_batch
            for (primary_batch, secondary_batch) in zip(
                grouper(primary_iter, self.primary_batch_size),
                grouper(secondary_iter, self.secondary_batch_size),
            )
        )

    def __len__(self):
        return len(self.primary_indices) // self.primary_batch_size


def iterate_once(iterable):
    return np.random.permutation(iterable)


def iterate_eternally(indices):
    def infinite_shuffles():
        while True:
            yield np.random.permutation(indices)

    return itertools.chain.from_iterable(infinite_shuffles())


def grouper(iterable, n):
    args = [iter(iterable)] * n
    return zip(*args)


def _load_color_map(path: str):
    if not os.path.exists(path):
        return None

    txt = open(path, "r", encoding="utf-8", errors="ignore").read()
    pairs = re.findall(r"(\d+)\s*:\s*\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)", txt)
    if not pairs:
        return None

    color_map = {}
    for k, r, g, b in pairs:
        color_map[int(k)] = (int(r), int(g), int(b))
    return color_map


def _load_npz_image(path: str) -> np.ndarray:
    data = np.load(path)

    if isinstance(data, np.lib.npyio.NpzFile):
        if "image" in data:
            arr = data["image"]
        elif "arr_0" in data:
            arr = data["arr_0"]
        else:
            keys = list(data.keys())
            if len(keys) == 1:
                arr = data[keys[0]]
            else:
                raise KeyError(f"Cannot find image array in {path}, available keys={keys}")
    else:
        arr = data

    arr = np.asarray(arr)
    arr = np.squeeze(arr)

    if arr.ndim != 2:
        raise ValueError(f"Expected 2D image from {path}, got shape {arr.shape}")

    arr = arr.astype(np.float32, copy=False)
    if arr.max() > 1.0:
        arr = arr / 255.0

    return arr


def _load_label_png(path: str) -> np.ndarray:
    img = Image.open(path)

    # If mask is palette/grayscale/indexed, read directly.
    if img.mode in ("P", "L", "I", "I;16"):
        arr = np.array(img, dtype=np.int64)
    else:
        # Fallback: convert to grayscale class ids
        arr = np.array(img.convert("L"), dtype=np.int64)

    return arr


def is_valid_slice_h5(
    path: str,
    image_key: str = "image",
    label_key: str = "label",
) -> bool:
    """True when an on-disk slice .h5 has non-empty image and label datasets."""
    try:
        with h5py.File(path, "r") as f:
            if image_key not in f or label_key not in f:
                return False
            if int(f[image_key].size) <= 0 or int(f[label_key].size) <= 0:
                return False
        return True
    except (OSError, KeyError, ValueError, RuntimeError):
        return False


def _load_h5_sample(
    path: str,
    image_key: str = "image",
    label_key: str = "label",
):
    if not is_valid_slice_h5(path, image_key=image_key, label_key=label_key):
        with h5py.File(path, "r") as f:
            keys = list(f.keys())
        raise KeyError(
            f"{path}: need h5 datasets {image_key!r} and {label_key!r}, found {keys}"
        )
    with h5py.File(path, "r") as f:
        image = f[image_key][:]
        label = f[label_key][:]

    image = np.asarray(image)
    label = np.asarray(label)

    image = np.squeeze(image)
    label = np.squeeze(label)

    if image.ndim != 2:
        raise ValueError(f"Expected 2D image from {path}, got shape {image.shape}")
    if label.ndim != 2:
        raise ValueError(f"Expected 2D label from {path}, got shape {label.shape}")

    image = image.astype(np.float32, copy=False)
    if image.max() > 1.0:
        image = image / 255.0

    label = label.astype(np.int64, copy=False)
    return image, label


def _sanitize_synapse_arrays(
    image: np.ndarray,
    label: np.ndarray,
    num_classes: int,
    *,
    nan_clean_image: bool = True,
    clip_image_01: bool = True,
    fix_invalid_labels: bool = True,
) -> tuple:
    """In-place safe copies: finite image in [0,1], label ids in [0, num_classes-1]."""
    # np.asarray(..., copy=) requires NumPy>=2; np.array(..., copy=True) works on 1.x
    image = np.array(image, dtype=np.float32, copy=True)
    label = np.array(label, dtype=np.int64, copy=True)

    if nan_clean_image:
        np.nan_to_num(image, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    if clip_image_01:
        np.clip(image, 0.0, 1.0, out=image)

    if fix_invalid_labels and num_classes > 0:
        bad = (label < 0) | (label >= int(num_classes))
        if bad.any():
            label[bad] = 0

    return image, label


def _train_percentile_rescale_01(
    image: np.ndarray,
    p_low: float,
    p_high: float,
) -> np.ndarray:
    """Robust min–max to [0,1] using slice percentiles (train-time CT-style contrast)."""
    x = np.array(image, dtype=np.float32, copy=True)
    lo = float(np.percentile(x, p_low))
    hi = float(np.percentile(x, p_high))
    span = hi - lo
    if span < 1e-6:
        return np.clip(x, 0.0, 1.0)
    x = (x - lo) / span
    np.clip(x, 0.0, 1.0, out=x)
    return x


def _minority_roi_clahe_blend(
    image: np.ndarray,
    label: np.ndarray,
    minority_classes: tuple,
    min_pixels: int,
    roi_margin: int,
    clip_limit: float,
    blend: float,
) -> np.ndarray:
    """
    When any minority class has at least `min_pixels` voxels, run CLAHE on the
    bounding box (expanded by `roi_margin`) and blend with the original patch.
    Improves local contrast for small / low-contrast organs (e.g. gallbladder, pancreas).
    """
    if blend <= 0.0 or not minority_classes:
        return image
    label = np.asarray(label)
    if label.ndim != 2 or image.ndim != 2 or label.shape != image.shape:
        return image

    h, w = label.shape
    roi_mask = np.zeros((h, w), dtype=bool)
    for c in minority_classes:
        ci = int(c)
        mc = label == ci
        if int(mc.sum()) >= int(min_pixels):
            roi_mask |= mc

    if not roi_mask.any():
        return image

    out = np.array(image, dtype=np.float32, copy=True)

    ys, xs = np.nonzero(roi_mask)
    y0 = max(0, int(ys.min()) - int(roi_margin))
    y1 = min(h, int(ys.max()) + int(roi_margin) + 1)
    x0 = max(0, int(xs.min()) - int(roi_margin))
    x1 = min(w, int(xs.max()) + int(roi_margin) + 1)

    patch = out[y0:y1, x0:x1]
    ph, pw = patch.shape
    if ph < 2 or pw < 2:
        return image

    u8 = (np.clip(patch, 0.0, 1.0) * 255.0).astype(np.uint8)
    tg = int(max(4, min(16, min(ph, pw) // 4)))
    if tg % 2 == 0:
        tg += 1
    try:
        clahe = cv2.createCLAHE(
            clipLimit=float(clip_limit),
            tileGridSize=(tg, tg),
        )
        eq = clahe.apply(u8)
    except Exception:
        return image

    eq_f = eq.astype(np.float32) * (1.0 / 255.0)
    b = float(np.clip(blend, 0.0, 1.0))
    merged = np.clip(b * eq_f + (1.0 - b) * patch, 0.0, 1.0)
    out[y0:y1, x0:x1] = merged
    return out


def _find_h5_files(directory: str):
    if not os.path.isdir(directory):
        return []
    files = sorted(glob(os.path.join(directory, "*.h5")))
    return files


def _synapse_train_intensity_jitter(
    image: np.ndarray,
    contrast_range: tuple,
    brightness_range: tuple,
) -> np.ndarray:
    """Mild multiplicative contrast + additive brightness on ``[0,1]`` CT slices."""
    lo_c, hi_c = float(contrast_range[0]), float(contrast_range[1])
    lo_b, hi_b = float(brightness_range[0]), float(brightness_range[1])
    out = np.array(image, dtype=np.float32, copy=True)
    c = float(np.random.uniform(lo_c, hi_c))
    b = float(np.random.uniform(lo_b, hi_b))
    np.clip(out * c + b, 0.0, 1.0, out=out)
    return out


def _synapse_train_horizontal_flip_pair(
    image: np.ndarray,
    label: np.ndarray,
    prob: float,
) -> tuple:
    """Same left–right flip for image and label (train only)."""
    if prob <= 0.0 or float(np.random.random()) >= float(prob):
        return image, label
    return (
        np.ascontiguousarray(np.fliplr(image)),
        np.ascontiguousarray(np.fliplr(label)),
    )


def _pad_image_label_hw_multiple(
    image: torch.Tensor,
    label: torch.Tensor,
    multiple: int,
    image_fill: float = 0.0,
    label_fill: int = 0,
) -> tuple:
    """Pad ``image`` (C,H,W) and ``label`` (H,W) on bottom/right so H,W are multiples of ``multiple``."""
    if multiple is None or multiple <= 1:
        return image, label
    if image.dim() != 3:
        raise ValueError(f"image must be (C,H,W), got {tuple(image.shape)}")
    _, h, w = image.shape
    nh = ((h + multiple - 1) // multiple) * multiple
    nw = ((w + multiple - 1) // multiple) * multiple
    pad_h, pad_w = nh - h, nw - w
    if pad_h == 0 and pad_w == 0:
        return image, label
    image = F.pad(image, (0, pad_w, 0, pad_h), value=image_fill)
    label = F.pad(label.unsqueeze(0), (0, pad_w, 0, pad_h), value=float(label_fill)).squeeze(0).long()
    return image, label


class SynapsePNGDset(Dataset):
    """
    2D Synapse CT slices stored as .h5 with datasets ``image`` / ``label`` (overridable).

    - ``sanitize`` (default True): NaN/Inf cleanup on image, clip to [0,1], map invalid
      label ids outside ``[0, num_classes-1]`` to background 0.
    - ``train_percentile_norm``: on ``split=="train"`` only, robust [0,1] rescale using
      ``(p_low, p_high)`` percentiles before minority CLAHE (optional).
    - ``minority_preprocess``: ROI CLAHE blend when rare-class masks exceed ``minority_min_pixels``.
    - ``train_random_hflip_prob``: train-only horizontal flip probability (image + label together).
    - ``train_intensity_jitter``: train-only mild contrast / brightness jitter on the image.
    - ``pad_hw_to_multiple``: if set (e.g. 32), pad image/label on bottom/right so H and W are
      multiples of this value (helps U-Mamba / deep U-Net pooling on arbitrary slice sizes).
    """

    def __init__(
        self,
        base_dir: str,
        split: str = "all",
        transform=None,
        pairs=None,
        num_classes: int = 9,
        h5_image_key: str = "image",
        h5_label_key: str = "label",
        sanitize: bool = True,
        train_percentile_norm: bool = False,
        train_percentile_low: float = 0.5,
        train_percentile_high: float = 99.5,
        train_random_hflip_prob: float = 0.0,
        train_intensity_jitter: bool = False,
        train_intensity_contrast: tuple = (0.92, 1.08),
        train_intensity_brightness: tuple = (-0.04, 0.04),
        minority_preprocess: bool = False,
        minority_classes: tuple = (2, 6),
        minority_min_pixels: int = 50,
        minority_roi_margin: int = 28,
        minority_clahe_clip: float = 3.0,
        minority_blend: float = 0.52,
        pad_hw_to_multiple: Optional[int] = None,
        output_size: Optional[Tuple[int, int]] = None,
    ):
        self.base_dir = base_dir
        self.split = split.lower()
        self.transform = transform
        self.num_classes = int(num_classes)
        self.h5_image_key = str(h5_image_key)
        self.h5_label_key = str(h5_label_key)
        self.sanitize = bool(sanitize)
        self.train_percentile_norm = bool(train_percentile_norm)
        self.train_percentile_low = float(train_percentile_low)
        self.train_percentile_high = float(train_percentile_high)
        self.train_random_hflip_prob = min(1.0, max(0.0, float(train_random_hflip_prob)))
        self.train_intensity_jitter = bool(train_intensity_jitter)
        self.train_intensity_contrast = (
            float(train_intensity_contrast[0]),
            float(train_intensity_contrast[1]),
        )
        self.train_intensity_brightness = (
            float(train_intensity_brightness[0]),
            float(train_intensity_brightness[1]),
        )
        self.minority_preprocess = bool(minority_preprocess)
        nc = int(num_classes)
        self.minority_classes = tuple(
            int(c) for c in minority_classes if 0 <= int(c) < nc
        )
        self.minority_min_pixels = int(minority_min_pixels)
        self.minority_roi_margin = int(minority_roi_margin)
        self.minority_clahe_clip = float(minority_clahe_clip)
        self.minority_blend = float(minority_blend)
        self.pad_hw_to_multiple = int(pad_hw_to_multiple) if pad_hw_to_multiple is not None and int(pad_hw_to_multiple) > 1 else None
        self.output_size = tuple(int(v) for v in output_size) if output_size is not None else None

        self.color_map = _load_color_map(os.path.join(base_dir, "color_map.txt"))
        if self.color_map is None:
            self.color_map = _load_color_map(os.path.join(base_dir, "Synapsedata", "all", "color_map.txt"))

        if pairs is not None:
            self.pairs = list(pairs)
        else:
            data_dir = os.path.join(base_dir, "data")
            slices_dir = os.path.join(data_dir, "slices")

            if self.split == "train":
                h5_paths = _find_h5_files(slices_dir)
                if not h5_paths:
                    h5_paths = _find_h5_files(data_dir)
            elif self.split in ("val", "test", "all"):
                h5_paths = _find_h5_files(data_dir)
            else:
                raise ValueError(f"Unsupported split: {self.split}")

            if not h5_paths:
                raise FileNotFoundError(
                    f"No .h5 files found for split={self.split}. "
                    f"Checked: {slices_dir} and {data_dir}. "
                    f"Expected layout: train -> data/slices/*.h5, val/test -> data/*.h5 under base_dir={base_dir}. "
                    f"Convert NPZ with: python data_precessing.py (see input_dir/output_dir in __main__), "
                    f"or pass the correct --root_path / set SSL4MIS_DATA_ROOT."
                )

            self.pairs = []
            for p in h5_paths:
                stem = os.path.splitext(os.path.basename(p))[0]
                self.pairs.append({
                    "id": stem,
                    "image": p,
                    "label": p,
                })

        if len(self.pairs) == 0:
            raise FileNotFoundError(f"No data pairs found under {base_dir} for split={self.split}")

    def __repr__(self):
        return (
            f"{type(self).__name__}(split={self.split!r}, n={len(self.pairs)}, "
            f"num_classes={self.num_classes}, sanitize={self.sanitize}, "
            f"train_pct_norm={self.train_percentile_norm}, hflip_p={self.train_random_hflip_prob}, "
            f"int_jitter={self.train_intensity_jitter}, minority={self.minority_preprocess}, "
            f"pad_hw={self.pad_hw_to_multiple})"
        )

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        item = self.pairs[index]
        image_path = item["image"]
        label_path = item["label"]
        sample_id = item.get("id", os.path.splitext(os.path.basename(image_path))[0])

        if not image_path.endswith(".h5"):
            raise ValueError(f"Unsupported file type: {image_path}")

        image, label = _load_h5_sample(
            image_path,
            image_key=self.h5_image_key,
            label_key=self.h5_label_key,
        )

        if image.ndim != 2:
            raise ValueError(f"Unexpected image shape from {image_path}: {tuple(image.shape)}")
        if label.ndim != 2:
            raise ValueError(f"Label must be 2D, got {tuple(label.shape)} from {label_path}")

        if self.sanitize:
            image, label = _sanitize_synapse_arrays(
                image,
                label,
                self.num_classes,
                nan_clean_image=True,
                clip_image_01=True,
                fix_invalid_labels=True,
            )

        if (
            self.train_percentile_norm
            and self.split == "train"
            and self.train_percentile_high > self.train_percentile_low
        ):
            image = _train_percentile_rescale_01(
                image,
                self.train_percentile_low,
                self.train_percentile_high,
            )

        if (
            self.minority_preprocess
            and self.split == "train"
            and self.minority_classes
            and self.minority_blend > 0.0
        ):
            image = _minority_roi_clahe_blend(
                image,
                label,
                minority_classes=self.minority_classes,
                min_pixels=self.minority_min_pixels,
                roi_margin=self.minority_roi_margin,
                clip_limit=self.minority_clahe_clip,
                blend=self.minority_blend,
            )

        if self.split == "train":
            if self.train_intensity_jitter:
                image = _synapse_train_intensity_jitter(
                    image,
                    self.train_intensity_contrast,
                    self.train_intensity_brightness,
                )
            if self.train_random_hflip_prob > 0.0:
                image, label = _synapse_train_horizontal_flip_pair(
                    image, label, self.train_random_hflip_prob
                )

        image = torch.from_numpy(image).float()
        label = torch.from_numpy(label).long()

        if self.transform is not None:
            sample = self.transform(image=image.numpy(), mask=label.numpy())
            image = sample["image"]
            label = sample["mask"]

            if not torch.is_tensor(image):
                image = torch.from_numpy(np.asarray(image))
            if not torch.is_tensor(label):
                label = torch.from_numpy(np.asarray(label))

        if self.output_size is not None:
            image_4d = image.unsqueeze(0).unsqueeze(0) if image.dim() == 2 else image.unsqueeze(0)
            label_4d = label.unsqueeze(0).unsqueeze(0) if label.dim() == 2 else label.unsqueeze(0).unsqueeze(0)
            image = F.interpolate(image_4d.float(), size=self.output_size, mode="bilinear", align_corners=False)[0, 0]
            label = F.interpolate(label_4d.float(), size=self.output_size, mode="nearest")[0, 0].long()

        if image.dim() == 2:
            image = image.unsqueeze(0)
        elif image.dim() == 3 and image.shape[0] != 1:
            raise ValueError(f"Expected 1-channel image, got shape {tuple(image.shape)}")

        if label.dim() != 2:
            label = label.squeeze()

        if self.pad_hw_to_multiple is not None:
            image, label = _pad_image_label_hw_multiple(
                image, label, self.pad_hw_to_multiple, image_fill=0.0, label_fill=0
            )

        return {
            "image": image.float(),
            "label": label.long(),
            "id": sample_id,
        }


