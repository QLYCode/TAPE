from __future__ import annotations

import argparse
import logging
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.nn.modules.loss import CrossEntropyLoss
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm

from tape.core import AnchorQueryEncoder, TAPEAnchors, TAPEEvalNet, TAPEPrototypes
from tape.data import SynapsePNGDset, TwoStreamBatchSampler
from tape.models.factory import net_factory
from tape.utils import losses, ramps


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def update_ema_variables(model, ema_model, alpha, global_step: int):
    # Faster early tracking, then standard mean-teacher update.
    if global_step < 2000:
        alpha = min(0.95, alpha)
    else:
        alpha = min(1 - 1 / (global_step + 1), alpha)
    with torch.no_grad():
        for ema_param, param in zip(ema_model.parameters(), model.parameters()):
            ema_param.mul_(alpha).add_(param, alpha=1 - alpha)

        # BatchNorm running statistics are buffers, not parameters.  Leaving
        # them at their initialization makes an eval-mode EMA teacher collapse
        # even when its weights are correct.  Copy all buffers from the student
        # so the teacher uses statistics from the current training domain.
        ema_buffers = dict(ema_model.named_buffers())
        for name, buffer in model.named_buffers():
            if name in ema_buffers:
                ema_buffers[name].copy_(buffer)


def setup_logger(log_file: Path):
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("train_synapse_png")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if logger.handlers:
        logger.handlers.clear()
    formatter = logging.Formatter("[%(asctime)s.%(msecs)03d] %(levelname)s %(message)s", "%H:%M:%S")
    file_handler = logging.FileHandler(str(log_file), mode="a", encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger


def class_metrics(pred, gt, num_classes, ignore_background=False):
    from scipy.ndimage import binary_erosion, distance_transform_edt

    if pred.shape != gt.shape:
        raise ValueError(f"pred and gt must have the same shape, got {pred.shape} vs {gt.shape}")
    start_cls = 1 if ignore_background else 0
    dice_scores = []
    asd_scores = []
    for cls in range(start_cls, num_classes):
        pred_mask = (pred == cls)
        gt_mask = (gt == cls)
        pred_sum = int(pred_mask.sum())
        gt_sum = int(gt_mask.sum())
        if pred_sum == 0 and gt_sum == 0:
            dice_scores.append(np.nan)
            asd_scores.append(np.nan)
            continue
        intersection = int(np.logical_and(pred_mask, gt_mask).sum())
        dice = (2.0 * intersection) / (pred_sum + gt_sum + 1e-8)
        dice_scores.append(float(dice))
        if pred_sum == 0 or gt_sum == 0:
            asd_scores.append(np.nan)
            continue
        pred_border = pred_mask ^ binary_erosion(pred_mask)
        gt_border = gt_mask ^ binary_erosion(gt_mask)
        if not pred_border.any():
            pred_border = pred_mask
        if not gt_border.any():
            gt_border = gt_mask
        dt_gt = distance_transform_edt(~gt_border)
        dt_pred = distance_transform_edt(~pred_border)
        surface_distances = np.concatenate([dt_gt[pred_border], dt_pred[gt_border]])
        asd_scores.append(np.nan if surface_distances.size == 0 else float(surface_distances.mean()))
    return np.array(dice_scores, dtype=np.float64), np.array(asd_scores, dtype=np.float64)


def single_sample_collate(batch):
    if len(batch) != 1:
        raise ValueError("single_sample_collate expects batch_size=1")
    return batch[0]


class SynapseVolumeTestDataset(Dataset):
    """Independent labeled Synapse test volumes stored as ``test/case*.npy.h5``."""

    def __init__(self, base_dir: str):
        self.paths = sorted(Path(base_dir, "test").glob("*.npy.h5"))
        if not self.paths:
            raise FileNotFoundError(f"No independent Synapse test volumes under {Path(base_dir, 'test')}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        import h5py

        path = self.paths[index]
        with h5py.File(path, "r") as handle:
            image = np.asarray(handle["image"], dtype=np.float32)
            label = np.asarray(handle["label"], dtype=np.int64)
        if image.ndim != 3 or label.ndim != 3 or image.shape != label.shape:
            raise ValueError(f"Expected matching 3D image/label arrays in {path}, got {image.shape} and {label.shape}")
        image = np.nan_to_num(image, nan=0.0, posinf=0.0, neginf=0.0)
        lo, hi = float(np.min(image)), float(np.max(image))
        if lo < 0.0 or hi > 1.0:
            image = (image - lo) / max(hi - lo, 1e-8)
        return {
            "id": path.name[:-7] if path.name.endswith(".npy.h5") else path.stem,
            "image": torch.from_numpy(image),
            "label": torch.from_numpy(label),
        }


@torch.no_grad()
def evaluate(net, loader, device, num_classes: int, ignore_background: bool, use_amp: bool = False, input_size=None):
    net.eval()
    dice_sum = np.zeros((num_classes,), dtype=np.float64)
    dice_cnt = np.zeros((num_classes,), dtype=np.int64)
    asd_sum = np.zeros((num_classes,), dtype=np.float64)
    asd_cnt = np.zeros((num_classes,), dtype=np.int64)

    for batch in loader:
        samples = batch if isinstance(batch, list) else [batch]
        for sample in samples:
            images = sample["image"].to(device, non_blocking=True)
            labels = sample["label"].to(device, non_blocking=True)

            # The independent test set is volumetric. Run the 2D model in small
            # slice batches, then compute one Dice per case and class.
            if images.dim() == 3 and labels.dim() == 3:
                pred_parts = []
                for start in range(0, int(images.shape[0]), 8):
                    x = images[start : start + 8].unsqueeze(1)
                    original_hw = tuple(x.shape[-2:])
                    if input_size:
                        x = F.interpolate(x.float(), size=(input_size, input_size), mode="bilinear", align_corners=False)
                    with autocast(enabled=use_amp):
                        logits = net(x)
                    if tuple(logits.shape[-2:]) != original_hw:
                        logits = F.interpolate(logits.float(), size=original_hw, mode="bilinear", align_corners=False)
                    pred_parts.append(
                        torch.argmax(torch.softmax(logits.float(), dim=1), dim=1).cpu().numpy().astype(np.uint8)
                    )
                pred = np.concatenate(pred_parts, axis=0)
                gt = labels.cpu().numpy().astype(np.uint8)
                for cls in range(num_classes):
                    pred_mask = pred == cls
                    gt_mask = gt == cls
                    pred_sum = int(pred_mask.sum())
                    gt_sum = int(gt_mask.sum())
                    if pred_sum == 0 and gt_sum == 0:
                        continue
                    dice_sum[cls] += (2.0 * np.logical_and(pred_mask, gt_mask).sum()) / (pred_sum + gt_sum + 1e-8)
                    dice_cnt[cls] += 1
                continue

            if images.dim() == 2:
                images = images.unsqueeze(0).unsqueeze(0)
            elif images.dim() == 3:
                images = images.unsqueeze(0)
            elif images.dim() != 4:
                raise ValueError(f"Expected images to be 2D/3D/4D, got shape {tuple(images.shape)}")

            if images.shape[1] != 1:
                raise ValueError(f"2D UNet expects 1 input channel, got {tuple(images.shape)}")
            if labels.dim() == 2:
                labels = labels.unsqueeze(0)

            original_hw = tuple(images.shape[-2:])
            if input_size:
                images = F.interpolate(images.float(), size=(input_size, input_size), mode="bilinear", align_corners=False)
            with autocast(enabled=use_amp):
                logits = net(images)
            if tuple(logits.shape[-2:]) != original_hw:
                logits = F.interpolate(logits.float(), size=original_hw, mode="bilinear", align_corners=False)
            pred = torch.argmax(torch.softmax(logits.float(), dim=1), dim=1).cpu().numpy().astype(np.uint8)
            gt = labels.cpu().numpy().astype(np.uint8)
            for i in range(pred.shape[0]):
                d, a = class_metrics(pred[i], gt[i], num_classes, ignore_background=False)
                valid_d = ~np.isnan(d)
                valid_a = ~np.isnan(a)
                dice_sum[valid_d] += d[valid_d]
                dice_cnt[valid_d] += 1
                asd_sum[valid_a] += a[valid_a]
                asd_cnt[valid_a] += 1

    mean_dice = dice_sum / np.maximum(dice_cnt, 1)
    mean_asd = asd_sum / np.maximum(asd_cnt, 1)
    mean_asd[asd_cnt == 0] = np.nan
    valid_classes = np.arange(num_classes) > 0
    valid_dice_mask = valid_classes & (dice_cnt > 0)
    valid_asd_mask = valid_classes & (asd_cnt > 0)
    macro_dice = float(np.nanmean(np.where(valid_dice_mask, mean_dice, np.nan)))
    macro_asd = float(np.nanmean(np.where(valid_asd_mask, mean_asd, np.nan)))
    return macro_dice, mean_dice, macro_asd, mean_asd


def _gaussian_noise(x: torch.Tensor, noise_std: float) -> torch.Tensor:
    out = torch.empty_like(x)
    out.normal_(0.0, noise_std)
    out.clamp_(-0.2, 0.2)
    out.add_(x)
    return out


def get_student_view(x: torch.Tensor, noise_std: float, strong_aug: bool) -> torch.Tensor:
    if strong_aug:
        if torch.rand(1, device=x.device).item() > 0.5:
            x = torch.flip(x, dims=[-1])
        x_min = x.min()
        x_max = x.max()
        x_range = (x_max - x_min).clamp(min=1e-5)
        x_norm = (x - x_min) / x_range
        gamma = torch.empty(1, device=x.device, dtype=x.dtype).uniform_(0.92, 1.08).item()
        x_norm = x_norm.pow(gamma)
        x = x_norm * x_range + x_min
    return _gaussian_noise(x, noise_std)


def get_teacher_view(x: torch.Tensor) -> torch.Tensor:
    return x


def augment_synapse_geometry(images: torch.Tensor, labels: torch.Tensor) -> tuple:
    """Apply paired rotations/flips to CT slices and masks."""
    image_out, label_out = [], []
    for image, label in zip(images, labels):
        if torch.rand((), device=images.device).item() > 0.5:
            k = int(torch.randint(0, 4, (), device=images.device).item())
            image = torch.rot90(image, k, dims=(-2, -1))
            label = torch.rot90(label, k, dims=(-2, -1))
            axis = -1 if torch.rand((), device=images.device).item() > 0.5 else -2
            image = torch.flip(image, dims=(axis,))
            label = torch.flip(label, dims=(axis,))
        elif torch.rand((), device=images.device).item() > 0.5:
            angle = math.radians(float(torch.empty((), device=images.device).uniform_(-20.0, 20.0).item()))
            theta = images.new_tensor([
                [math.cos(angle), -math.sin(angle), 0.0],
                [math.sin(angle),  math.cos(angle), 0.0],
            ]).unsqueeze(0)
            grid = F.affine_grid(theta, (1, images.shape[1], *images.shape[-2:]), align_corners=False)
            image = F.grid_sample(image.unsqueeze(0), grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0]
            label = F.grid_sample(label[None, None].float(), grid, mode="nearest", padding_mode="zeros", align_corners=False)[0, 0].long()
        image_out.append(image)
        label_out.append(label)
    return torch.stack(image_out), torch.stack(label_out)


class BoundaryLoss(nn.Module):
    def __init__(self, num_classes: int, warmup_iters: int = 3000):
        super().__init__()
        self.num_classes = num_classes
        self.warmup_iters = warmup_iters

    def forward(self, pred_soft: torch.Tensor, target: torch.Tensor, iter_num: int) -> torch.Tensor:
        if iter_num < self.warmup_iters:
            return torch.tensor(0.0, device=pred_soft.device)
        from scipy.ndimage import distance_transform_edt

        B, C, H, W = pred_soft.shape
        diag = float(np.sqrt(H * H + W * W)) + 1e-8
        target_oh = F.one_hot(target.long(), C).permute(0, 3, 1, 2).float()
        dist_maps = torch.zeros_like(pred_soft)
        target_np = target_oh.detach().cpu().numpy()
        for b in range(B):
            for c in range(1, C):
                mask = target_np[b, c]
                if mask.sum() > 0:
                    dt = distance_transform_edt(1.0 - mask) / diag
                    dist_maps[b, c] = torch.from_numpy(dt.astype(np.float32))
        dist_maps = dist_maps.to(pred_soft.device)
        return (pred_soft[:, 1:] * dist_maps[:, 1:]).mean()


class TextPromptEncoder(nn.Module):
    """g_phi(t_c): learnable class prompts + modality -> semantic anchor T_c."""

    def __init__(self, num_classes: int, embed_dim: int = 256):
        super().__init__()
        self.prompt_table = nn.Embedding(num_classes, embed_dim)
        self.modality_embed = nn.Embedding(4, embed_dim)
        self.proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, class_ids: torch.Tensor, modality_ids: torch.Tensor) -> torch.Tensor:
        x = self.prompt_table(class_ids) + self.modality_embed(modality_ids)
        return self.proj(x)


class SemanticConditionedTransform(nn.Module):
    """
    Semantic-conditioned transformation (paper SCT):
      (gamma_c, beta_c) = Psi(T_c),
      F_tilde_c = gamma_c * F + beta_c,
      F' = F + sum_c alpha_c * F_tilde_c,
      alpha_c = softmax(s_c),  s_c = mean_{h,w} ||F_tilde_c(h,w)||_2.
    Training uses scalar ramp on the aggregated perturbation residual.
    """

    def __init__(self, num_classes: int, embed_dim: int = 256, in_channels: int = 1):
        super().__init__()
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        # Psi: Linear -> ReLU -> Linear
        self.psi = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim, 2 * in_channels),
        )
        nn.init.zeros_(self.psi[-1].weight)
        nn.init.zeros_(self.psi[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        text_prior: torch.Tensor,
        ramp_alpha: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if x.dim() != 4:
            raise ValueError(f"Expected x [B,C,H,W], got {tuple(x.shape)}")
        b, c, _, _ = x.shape
        if c != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} channels, got {c}")
        if text_prior.shape[0] != self.num_classes:
            raise ValueError(f"text_prior must be [K,d], got {tuple(text_prior.shape)}")

        gamma_beta = self.psi(text_prior)  # [K, 2C]
        gamma, beta = gamma_beta.chunk(2, dim=-1)  # [K, C]

        gamma = gamma.view(self.num_classes, 1, c, 1, 1)
        beta = beta.view(self.num_classes, 1, c, 1, 1)
        x_k = x.unsqueeze(0).expand(self.num_classes, -1, -1, -1, -1)  # [K,B,C,H,W]
        f_tilde = gamma * x_k + beta  # F_tilde_c = gamma_c * F + beta_c

        norms = torch.linalg.vector_norm(f_tilde, dim=2)  # [K,B,H,W]
        scores = norms.mean(dim=(2, 3))  # s_c: [K,B]
        agg_w = torch.softmax(scores, dim=0)  # alpha_c: [K,B]
        perturb = (f_tilde * agg_w.view(self.num_classes, b, 1, 1, 1)).sum(dim=0)  # sum_c alpha_c * F_tilde_c

        ramp = float(ramp_alpha)
        out = x + ramp * perturb  # F' = F + ramp * sum_c alpha_c * F_tilde_c
        return out, text_prior


class QueryPrototypeAlignment(nn.Module):
    def __init__(self, num_classes: int, feature_dim: int, embed_dim: int = 256):
        super().__init__()
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.query_encoder = TextPromptEncoder(num_classes=num_classes, embed_dim=embed_dim)
        self.feat_to_query = nn.Linear(feature_dim, embed_dim, bias=True)
        self.semantic_response = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.GELU(),
            nn.Linear(feature_dim, feature_dim),
        )
        self.proto_refine = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.GELU(),
            nn.Linear(feature_dim, feature_dim),
        )
        self.gamma = nn.Parameter(torch.tensor(0.05))

    def forward(self, feat_map: torch.Tensor, class_ids: torch.Tensor, modality_ids: torch.Tensor, ramp: float):
        b, c, h, w = feat_map.shape
        n = h * w
        feat_flat = feat_map.reshape(b, c, n).transpose(1, 2).contiguous()  # [B,N,C]
        Q = self.query_encoder(class_ids, modality_ids)  # [K,D]
        Fq = self.feat_to_query(feat_flat)  # [B,N,D]
        Qb = Q.unsqueeze(0).expand(b, -1, -1)  # [B,K,D]
        sim_qf = torch.bmm(Fq, Qb.transpose(1, 2)) / (float(self.embed_dim) ** 0.5)  # [B,N,K]
        alpha = torch.softmax(sim_qf.transpose(1, 2), dim=-1)  # [B,K,N]
        proto_agg = torch.bmm(alpha, feat_flat)  # [B,K,C]
        R = self.semantic_response(feat_flat)  # [B,N,C]
        beta_logits = torch.bmm(proto_agg, R.transpose(1, 2)) / (max(c, 1) ** 0.5)
        beta = torch.softmax(beta_logits, dim=-1)
        P_dyn = torch.bmm(beta, R)  # [B,K,C]
        P_dyn = self.proto_refine(P_dyn)
        proto_mix = P_dyn[:, 1:, :].mean(dim=1) if self.num_classes > 1 else P_dyn.mean(dim=1)
        inject = proto_mix.view(b, c, 1, 1)
        feat_ref = feat_map + (float(ramp) * self.gamma) * inject
        return feat_ref, Q, P_dyn


class PrototypeAwareSemanticEnhancer(nn.Module):
    """
    Prototype-aware semantic enhancement (paper PASE):
      z_c^(l) = W2^(l) ReLU(W1^(l) T_c + b1) + b2,  m_c^(l) = sigmoid(z_c^(l)),
      F_hat_c^(l) = F^(l) * (1 + m_c^(l)),
      S_c(p) = softmax_k( F_hat_k^(L)(p)^T W_t T_k ),
      R_c(p) = S_c(p) * F_hat_c^(L)(p),
      p_c = sum_p R_c(p) / sum_p S_c(p).
    Optional ``features_pert`` applies the same pipeline on the SCT perturbed branch.
    """

    def __init__(self, num_classes: int, encoder_channels, embed_dim: int = 256):
        super().__init__()
        self.num_classes = num_classes
        self.encoder_channels = list(encoder_channels)
        self.embed_dim = embed_dim
        self.stage_mlp = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(embed_dim, embed_dim),
                    nn.ReLU(inplace=True),
                    nn.Linear(embed_dim, ch),
                )
                for ch in self.encoder_channels
            ]
        )
        self.W_t = nn.Linear(embed_dim, self.encoder_channels[-1], bias=False)

    def _enhance_stage(
        self,
        feat: torch.Tensor,
        text_prior: torch.Tensor,
        stage_idx: int,
        ramp_alpha: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.stage_mlp[stage_idx](text_prior)  # [K, C_l]
        m = torch.sigmoid(z)
        k, c = m.shape
        b = feat.shape[0]
        f_hat = feat.unsqueeze(0) * (1.0 + m.view(k, 1, c, 1, 1))  # [K,B,C,H,W]
        norms = torch.linalg.vector_norm(f_hat, dim=2).mean(dim=(2, 3))  # [K,B]
        w = torch.softmax(norms, dim=0)
        enhanced = torch.einsum("kbchw,kb->bchw", f_hat, w)
        ramp = float(ramp_alpha)
        if ramp < 1.0:
            enhanced = feat + ramp * (enhanced - feat)
        return enhanced, f_hat

    def _response_fields(
        self,
        f_hat_l: torch.Tensor,
        text_prior: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # f_hat_l: [K,B,C,H,W]
        w_t = self.W_t(text_prior)  # [K,C]
        logits = torch.einsum("kbchw,kc->bkhw", f_hat_l, w_t)
        s = torch.softmax(logits, dim=1)  # [B,K,H,W]
        f_bk = f_hat_l.permute(1, 0, 2, 3, 4)  # [B,K,C,H,W]
        r = s.unsqueeze(2) * f_bk
        mass = s.sum(dim=(2, 3)).clamp(min=1e-6)
        proto = r.sum(dim=(3, 4)) / mass.unsqueeze(-1)
        return s, r, proto

    def forward(
        self,
        features,
        text_prior: torch.Tensor,
        ramp_alpha: float,
        features_pert=None,
    ):
        enhanced = []
        f_hat_l = None
        for i, feat in enumerate(features):
            feat_e, f_hat = self._enhance_stage(feat, text_prior, i, ramp_alpha)
            enhanced.append(feat_e)
            if i == len(features) - 1:
                f_hat_l = f_hat

        s, r, proto = self._response_fields(f_hat_l, text_prior)
        aux = {"S": s, "R": r, "proto": proto}

        if features_pert is not None:
            enhanced_pert = []
            f_hat_pert_l = None
            for i, feat in enumerate(features_pert):
                feat_e, f_hat_p = self._enhance_stage(feat, text_prior, i, ramp_alpha)
                enhanced_pert.append(feat_e)
                if i == len(features_pert) - 1:
                    f_hat_pert_l = f_hat_p
            s_p, r_p, proto_p = self._response_fields(f_hat_pert_l, text_prior)
            aux.update({"S_pert": s_p, "R_pert": r_p, "proto_pert": proto_p, "enhanced_pert": enhanced_pert})
        else:
            aux.update({"S_pert": None, "R_pert": None, "proto_pert": None, "enhanced_pert": None})

        return enhanced, text_prior, aux


class PrototypeRegularization(nn.Module):
    """
    L_PR = L_cons + λ1·L_text + λ2·L_sep + λ3·L_bal.
    NOTE: in PR+ we optionally apply PR on *unlabeled* only by masking M_c.
    """

    def __init__(
        self,
        num_classes: int,
        deep_ch: int,
        text_embed_dim: int,
        embed_dim: int = 256,
        num_regions: int = 4,
        beta: float = 0.5,
        sep_margin: float = 0.1,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_regions = max(1, int(num_regions))
        self.beta = float(beta)
        self.sep_margin = float(sep_margin)
        self.score_proj = nn.Linear(text_embed_dim, deep_ch, bias=False)
        self.proto_proj = nn.Linear(deep_ch, embed_dim, bias=False)
        self.W_v = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_t = nn.Linear(text_embed_dim, embed_dim, bias=False)

    def build_R_c(self, feat: torch.Tensor, text_prior: torch.Tensor) -> torch.Tensor:
        b, d, h, w = feat.shape
        tp = self.score_proj(text_prior)  # [K, D]
        ff = feat.view(b, d, h * w).transpose(1, 2)  # [B,N,D]
        logits = torch.matmul(ff, tp.transpose(0, 1)) * (d ** -0.5)  # [B,N,K]
        s = torch.softmax(logits, dim=-1)
        r_flat = s.unsqueeze(-1) * ff.unsqueeze(2)  # [B,N,K,D]
        r = r_flat.transpose(1, 2).reshape(b, self.num_classes, h, w, d)
        return r.contiguous()

    def _aggregate(self, R_c: torch.Tensor, M_c: torch.Tensor) -> torch.Tensor:
        b, K, h, w, c_l = R_c.shape
        n = h * w
        rf = R_c.view(b, K, n, c_l)
        rp = self.proto_proj(rf)
        mf = M_c.view(b, K, n)
        wts = mf / (mf.sum(dim=-1, keepdim=True) + 1e-8)
        return (wts.unsqueeze(-1) * rp).sum(dim=2)

    def _aggregate_local(self, R_c: torch.Tensor, M_c: torch.Tensor) -> torch.Tensor:
        b, K, h, w, c_l = R_c.shape
        n = h * w
        seg = max(1, n // self.num_regions)
        rf = R_c.view(b, K, n, c_l)
        rp = self.proto_proj(rf)
        mf = M_c.view(b, K, n)
        protos = []
        for m in range(self.num_regions):
            s = m * seg
            e = (m + 1) * seg if m < self.num_regions - 1 else n
            wm = mf[:, :, s:e] / (mf[:, :, s:e].sum(dim=-1, keepdim=True) + 1e-8)
            protos.append((wm.unsqueeze(-1) * rp[:, :, s:e, :]).sum(dim=2))
        return torch.stack(protos, dim=2)

    def loss_cons(self, R_c, R_c_p, M_c, M_c_p) -> torch.Tensor:
        p = self._aggregate(R_c, M_c)
        pp = self._aggregate(R_c_p, M_c_p)
        pn = F.normalize(p, dim=-1)
        ppn = F.normalize(pp.detach(), dim=-1)
        l_g = (1.0 - (pn * ppn).sum(dim=-1)).mean()
        pl = self._aggregate_local(R_c, M_c)
        plp = self._aggregate_local(R_c_p, M_c_p)
        pln = F.normalize(pl, dim=-1)
        plpn = F.normalize(plp.detach(), dim=-1)
        l_l = (1.0 - (pln * plpn).sum(dim=-1)).mean()
        return l_g + self.beta * l_l

    def loss_text(self, R_c, M_c, text_prior: torch.Tensor) -> torch.Tensor:
        p = self._aggregate(R_c, M_c).mean(dim=0)
        pv = F.normalize(self.W_v(p), dim=-1)
        tt = F.normalize(self.W_t(text_prior), dim=-1)
        return (1.0 - (pv * tt).sum(dim=-1)).mean()

    def loss_sep(self, R_c, M_c) -> torch.Tensor:
        p = self._aggregate(R_c, M_c).mean(dim=0)
        pn = F.normalize(p, dim=-1)
        sim = torch.matmul(pn, pn.t())
        mask = ~torch.eye(self.num_classes, device=p.device, dtype=torch.bool)
        pairs = sim[mask]
        return torch.clamp(pairs - self.sep_margin, min=0.0).mean()

    def loss_bal(self, R_c, M_c) -> torch.Tensor:
        p = self._aggregate(R_c, M_c).mean(dim=0)
        norms = p.norm(dim=-1)
        return torch.abs(norms - norms.mean()).mean()

    def forward(self, R_c, R_c_p, M_c, M_c_p, text_prior: torch.Tensor, lambda1: float, lambda2: float, lambda3: float):
        l_cons = self.loss_cons(R_c, R_c_p, M_c, M_c_p)
        l_text = self.loss_text(R_c, M_c, text_prior)
        l_sep = self.loss_sep(R_c, M_c)
        l_bal = self.loss_bal(R_c, M_c)
        return l_cons + lambda1 * l_text + lambda2 * l_sep + lambda3 * l_bal


def forward_encoder_skips(net: nn.Module, x: torch.Tensor):
    if hasattr(net, "mamba_layer"):
        skips = list(net.encoder(x))
        skips[-1] = net.mamba_layer(skips[-1])
        return skips
    enc_out = net.encoder(x)
    if isinstance(enc_out, (list, tuple)):
        return list(enc_out)
    return [enc_out]


@torch.no_grad()
def infer_encoder_channel_dims(net: nn.Module, device: torch.device, in_chns: int, dtype: torch.dtype):
    was_training = net.training
    net.eval()
    try:
        dummy = torch.zeros(1, in_chns, 128, 128, device=device, dtype=dtype)
        feats = forward_encoder_skips(net, dummy)
        return [int(f.shape[1]) for f in feats]
    finally:
        net.train(was_training)


def build_synapse_class_names(num_classes: int):
    all_names = [
        "background",
        "aorta",
        "gallbladder",
        "left_kidney",
        "right_kidney",
        "liver",
        "pancreas",
        "spleen",
        "stomach",
    ]
    return all_names[:num_classes]


def load_tape_base(args, num_classes: int):
    """Frozen text embeddings E(q_c), [K, D], precomputed by tools/make_text_anchors.py."""
    import torch as _t

    if args.tape_anchor_source != "text":
        return _t.zeros(num_classes, 768)
    if not args.tape_anchor_file or not os.path.isfile(args.tape_anchor_file):
        raise FileNotFoundError(
            "--tape_anchor_file is required for text anchors (run tools/make_text_anchors.py first): "
            f"{args.tape_anchor_file!r}"
        )
    obj = _t.load(args.tape_anchor_file, map_location="cpu")
    base = obj["anchors"] if isinstance(obj, dict) else obj
    if base.shape[0] != num_classes:
        raise ValueError(f"anchor file has {base.shape[0]} rows, expected {num_classes}")
    return base.float()


def get_ramp_weight(iter_num: int, start_iter: int, warmup_iters: int, max_weight: float, schedule: str):
    if max_weight <= 0:
        return 0.0
    if iter_num < start_iter:
        return 0.0
    t = iter_num - start_iter
    if warmup_iters <= 0:
        return max_weight
    progress = min(1.0, float(t) / float(warmup_iters))
    ramp = progress if schedule == "linear" else 0.5 * (1.0 - math.cos(math.pi * progress))
    return max_weight * ramp


def estimate_frequency_class_weights(dataset, global_indices, num_classes: int, max_samples: int = 400):
    counts = np.zeros(num_classes, dtype=np.float64)
    seen = 0
    for gi in global_indices:
        if seen >= max_samples:
            break
        lab = dataset[gi]["label"]
        flat = lab.detach().cpu().numpy().ravel() if isinstance(lab, torch.Tensor) else np.asarray(lab).ravel()
        flat = flat.astype(np.int64, copy=False)
        flat = flat[(flat >= 0) & (flat < num_classes)]
        if flat.size == 0:
            continue
        counts += np.bincount(flat, minlength=num_classes).astype(np.float64)
        seen += 1
    counts = np.maximum(counts, 1.0)
    freq = counts / counts.sum()
    fg = freq[1:] if num_classes > 1 else freq
    med = np.median(fg[fg > 0]) if fg.size > 0 and np.any(fg > 0) else float(freq.max())
    w = med / np.maximum(freq, 1e-12)
    w = np.clip(w, 0.08, 14.0)
    w = w * (num_classes / w.sum())
    return w.astype(np.float32)


def _clamp_batch_for_umamba(args, logger):
    if args.model not in ("umamba", "umamba_bot"):
        return
    cap = int(getattr(args, "umamba_mem_cap", 0) or 0)
    if cap <= 0:
        return
    old_bs, old_lb = args.batch_size, args.labeled_bs
    args.batch_size = max(1, min(args.batch_size, cap))
    if args.labeled_bs >= args.batch_size:
        args.labeled_bs = max(1, args.batch_size - 1)
    if old_bs != args.batch_size or old_lb != args.labeled_bs:
        msg = f"U-Mamba clamp: batch_size {old_bs}->{args.batch_size}, labeled_bs {old_lb}->{args.labeled_bs}"
        logger.info(msg)
        print(msg)


def _clamp_batch_size_cap(args, logger):
    cap = int(getattr(args, "batch_size_cap", 0) or 0)
    if cap <= 0:
        return
    old_bs, old_lb = args.batch_size, args.labeled_bs
    args.batch_size = max(2, min(args.batch_size, cap))
    if args.labeled_bs >= args.batch_size:
        args.labeled_bs = max(1, args.batch_size - 1)
    if old_bs != args.batch_size or old_lb != args.labeled_bs:
        msg = f"batch_size_cap: batch_size {old_bs}->{args.batch_size}, labeled_bs {old_lb}->{args.labeled_bs}"
        logger.info(msg)
        print(msg)


DEFAULT_SYNAPSE_ROOT = os.environ.get("SSL4MIS_DATA_ROOT", "./data/synapse")
SYNAPSE_ROOT_CANDIDATES = (DEFAULT_SYNAPSE_ROOT,)


def _train_h5_count(root: str, data_subdir: str = "Synapsedata/all") -> int:
    slices_dir = os.path.join(root, data_subdir, "data", "slices")
    if not os.path.isdir(slices_dir):
        return 0
    return len(list(Path(slices_dir).glob("*.h5")))


def _resolve_root_path(requested: str, data_subdir: str) -> str:
    """Pick the first root (requested, then known candidates) that has train .h5."""
    tried = []
    for root in (requested,) + SYNAPSE_ROOT_CANDIDATES:
        if not root or root in tried:
            continue
        tried.append(root)
        if _train_h5_count(root, data_subdir) > 0:
            if root != requested:
                print(
                    f"[data] root_path {requested!r} has no train .h5; "
                    f"auto-switch -> {root!r} ({_train_h5_count(root, data_subdir)} files)",
                    flush=True,
                )
            return root
    return requested


def _check_synapse_h5_layout(base_dir: str) -> None:
    slices_dir = os.path.join(base_dir, "data", "slices")
    data_dir = os.path.join(base_dir, "data")
    train_h5 = sorted(Path(slices_dir).glob("*.h5")) if os.path.isdir(slices_dir) else []
    val_h5 = sorted(Path(data_dir).glob("*.h5")) if os.path.isdir(data_dir) else []
    if train_h5:
        return
    msg = (
        f"No train .h5 under {slices_dir} (val/test .h5 in {data_dir}: {len(val_h5)} files).\n"
        f"  Set SSL4MIS_DATA_ROOT or pass --root_path to the Synapse data root.\n"
        f"  For NPZ conversion, run prepare_synapse_dcmamba.py with explicit input/output paths."
    )
    raise FileNotFoundError(msg)


def one_sided_class_gap_loss(probabilities, targets, hard_class_ids, margin=0.10):
    """Raise difficult-class Dice toward the easy-class reference.

    The easy-class mean is detached, so reducing easy-class performance cannot
    minimize this objective. Only foreground classes present in the current
    labeled mini-batch participate, avoiding artificial penalties for absent
    anatomy.
    """
    probs = probabilities.float()
    target = targets.long()
    hard_ids = {int(class_id) for class_id in hard_class_ids}
    easy_scores, hard_scores = [], []
    eps = 1e-5
    for class_id in range(1, probs.shape[1]):
        mask = target.eq(class_id).float()
        if not bool(mask.any()):
            continue
        class_prob = probs[:, class_id]
        intersection = (class_prob * mask).sum()
        soft_dice = (2.0 * intersection + eps) / (class_prob.sum() + mask.sum() + eps)
        if class_id in hard_ids:
            hard_scores.append(soft_dice)
        else:
            easy_scores.append(soft_dice)

    zero = probs.sum() * 0.0
    if not easy_scores or not hard_scores:
        return zero, zero.detach(), zero.detach(), zero.detach()

    easy_mean = torch.stack(easy_scores).mean()
    hard_mean = torch.stack(hard_scores).mean()
    # stop-gradient prevents the trivial solution of degrading easy classes
    deficit = F.relu(easy_mean.detach() - float(margin) - torch.stack(hard_scores))
    gap_loss = deficit.mean()
    measured_gap = (easy_mean.detach() - hard_mean.detach()).clamp(min=0.0)
    return gap_loss, measured_gap, easy_mean.detach(), hard_mean.detach()


class OnlineClassGapMemory:
    """Training-only class-state memory for online hard-class discovery."""

    def __init__(self, num_classes, device, ema=0.95, var_ema=0.90, bottom_k=3,
                 top_k=3, min_observations=20, discovery_interval=250,
                 margin=0.10, temperature=0.05, weight_cap=2.0):
        self.num_classes = int(num_classes)
        self.device = device
        self.ema = float(ema)
        self.var_ema = float(var_ema)
        self.bottom_k = int(bottom_k)
        self.top_k = int(top_k)
        self.min_observations = int(min_observations)
        self.discovery_interval = max(1, int(discovery_interval))
        self.margin = float(margin)
        self.temperature = max(float(temperature), 1e-4)
        self.weight_cap = float(weight_cap)
        self.q = torch.zeros(self.num_classes, device=device)
        self.var = torch.zeros(self.num_classes, device=device)
        self.velocity = torch.zeros(self.num_classes, device=device)
        self.count = torch.zeros(self.num_classes, device=device, dtype=torch.long)
        self.hard_ids = []
        self.easy_ids = []
        self.weights = torch.ones(self.num_classes, device=device)
        self.last_discovery = -1

    @torch.no_grad()
    def update(self, probabilities, targets, iteration):
        probs = probabilities.float()
        target = targets.long()
        eps = 1e-5
        for class_id in range(1, self.num_classes):
            mask = target.eq(class_id).float()
            if not bool(mask.any()):
                continue
            class_prob = probs[:, class_id]
            score = (2.0 * (class_prob * mask).sum() + eps) / (
                class_prob.sum() + mask.sum() + eps
            )
            old = self.q[class_id].clone()
            if int(self.count[class_id].item()) == 0:
                self.q[class_id] = score
            else:
                self.q[class_id] = self.ema * old + (1.0 - self.ema) * score
            delta = self.q[class_id] - old
            self.velocity[class_id] = self.ema * self.velocity[class_id] + (1.0 - self.ema) * delta
            deviation = torch.abs(score - old)
            self.var[class_id] = self.var_ema * self.var[class_id] + (1.0 - self.var_ema) * deviation
            self.count[class_id] += 1

        discovered = False
        if iteration >= 0 and iteration % self.discovery_interval == 0:
            eligible = [
                c for c in range(1, self.num_classes)
                if int(self.count[c].item()) >= self.min_observations
            ]
            if len(eligible) >= self.bottom_k + self.top_k:
                ranked = sorted(eligible, key=lambda c: float(self.q[c].item()))
                self.hard_ids = ranked[:self.bottom_k]
                self.easy_ids = ranked[-self.top_k:]
                easy_ref = self.q[self.easy_ids].mean()
                hard_q = self.q[self.hard_ids]
                raw = F.softplus((easy_ref - hard_q - self.margin) / self.temperature)
                raw = raw / raw.mean().clamp(min=1e-6)
                raw = raw.clamp(min=0.0, max=self.weight_cap)
                self.weights.fill_(1.0)
                self.weights[self.hard_ids] = raw
                self.last_discovery = int(iteration)
                discovered = True
        return discovered

    def gap_loss(self, probabilities, targets, action_weights=None):
        probs = probabilities.float()
        target = targets.long()
        zero = probs.sum() * 0.0
        if not self.hard_ids or not self.easy_ids:
            return zero, zero.detach(), zero.detach(), zero.detach()
        scores, weights = [], []
        eps = 1e-5
        for class_id in self.hard_ids:
            mask = target.eq(class_id).float()
            if not bool(mask.any()):
                continue
            class_prob = probs[:, class_id]
            dice = (2.0 * (class_prob * mask).sum() + eps) / (
                class_prob.sum() + mask.sum() + eps
            )
            weight = self.weights[class_id].detach()
            if action_weights is not None:
                weight = weight * action_weights[class_id].detach()
            scores.append(dice)
            weights.append(weight)
        if not scores:
            easy_mean = self.q[self.easy_ids].mean().detach()
            hard_mean = self.q[self.hard_ids].mean().detach()
            return zero, (easy_mean - hard_mean).clamp(min=0), easy_mean, hard_mean
        score_t = torch.stack(scores)
        weight_t = torch.stack(weights)
        loss = (weight_t * (1.0 - score_t)).sum() / weight_t.sum().clamp(min=1e-6)
        easy_mean = self.q[self.easy_ids].mean().detach()
        hard_mean = self.q[self.hard_ids].mean().detach()
        return loss, (easy_mean - hard_mean).clamp(min=0), easy_mean, hard_mean

    def state_features(self):
        count_scale = self.count.float() / self.count.float().max().clamp(min=1.0)
        return torch.stack((self.q, self.var, self.velocity, count_scale), dim=1).detach()

    def state_dict(self):
        return {
            "q": self.q.detach().cpu(), "var": self.var.detach().cpu(),
            "velocity": self.velocity.detach().cpu(), "count": self.count.detach().cpu(),
            "weights": self.weights.detach().cpu(), "hard_ids": list(self.hard_ids),
            "easy_ids": list(self.easy_ids), "last_discovery": self.last_discovery,
        }


class ReinforceGapAgent(nn.Module):
    """A lightweight RL policy controlling per-class gap intervention strength."""

    def __init__(self, num_classes, device, hidden=32, lr=1e-3, action_std=0.15,
                 easy_penalty=1.0, action_penalty=0.01, entropy_weight=1e-3):
        super().__init__()
        self.num_classes = int(num_classes)
        self.device = device
        self.policy = nn.Sequential(
            nn.Linear(4, int(hidden)), nn.Tanh(), nn.Linear(int(hidden), 1)
        ).to(device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=float(lr))
        self.action_std = float(action_std)
        self.easy_penalty = float(easy_penalty)
        self.action_penalty = float(action_penalty)
        self.entropy_weight = float(entropy_weight)
        self.actions = torch.ones(self.num_classes, device=device)
        self.previous_actions = self.actions.clone()
        self.previous_q = None
        self.previous_hard = []
        self.previous_easy = []
        self.pending_log_prob = None
        self.pending_entropy = None
        self.reward_baseline = 0.0
        self.last_reward = 0.0
        self.last_policy_loss = 0.0

    def step(self, memory):
        reward = None
        if self.previous_q is not None and self.pending_log_prob is not None:
            hard_gain = 0.0
            easy_drop = 0.0
            if self.previous_hard:
                ids = torch.as_tensor(self.previous_hard, device=self.device)
                hard_gain = float((memory.q[ids] - self.previous_q[ids]).mean().item())
            if self.previous_easy:
                ids = torch.as_tensor(self.previous_easy, device=self.device)
                easy_drop = float(F.relu(self.previous_q[ids] - memory.q[ids]).mean().item())
            action_change = float(((self.actions - self.previous_actions) ** 2).mean().item())
            reward = hard_gain - self.easy_penalty * easy_drop - self.action_penalty * action_change
            self.reward_baseline = 0.9 * self.reward_baseline + 0.1 * reward
            advantage = reward - self.reward_baseline
            policy_loss = -(advantage * self.pending_log_prob + self.entropy_weight * self.pending_entropy)
            self.optimizer.zero_grad(set_to_none=True)
            policy_loss.backward()
            clip_grad_norm_(self.policy.parameters(), max_norm=1.0)
            self.optimizer.step()
            self.last_reward = reward
            self.last_policy_loss = float(policy_loss.detach().item())

        features = memory.state_features()
        loc = self.policy(features).squeeze(1)
        dist = torch.distributions.Normal(loc, torch.full_like(loc, self.action_std))
        sample = dist.rsample()
        actions = 0.5 + 1.5 * torch.sigmoid(sample)
        self.previous_actions = self.actions.clone()
        self.actions = actions.detach()
        self.pending_log_prob = dist.log_prob(sample).sum()
        self.pending_entropy = dist.entropy().sum()
        self.previous_q = memory.q.clone()
        self.previous_hard = list(memory.hard_ids)
        self.previous_easy = list(memory.easy_ids)
        return reward

    def state_dict_full(self):
        return {
            "policy": self.policy.state_dict(), "optimizer": self.optimizer.state_dict(),
            "actions": self.actions.detach().cpu(), "reward_baseline": self.reward_baseline,
            "last_reward": self.last_reward, "last_policy_loss": self.last_policy_loss,
        }


def run_training(args):
    args.root_path = _resolve_root_path(args.root_path, args.data_subdir)

    if not args.deterministic:
        cudnn.benchmark = True
        cudnn.deterministic = False
    else:
        cudnn.benchmark = False
        cudnn.deterministic = True

    set_seed(args.seed)
    device = torch.device(f"cuda:{args.gpu_id}") if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(args.gpu_id)

    base_dir = os.path.join(args.root_path, args.data_subdir) if args.data_subdir else args.root_path
    label_tag = (
        f"labeled_{args.labeled_num}"
        if args.labeled_num is not None and args.labeled_num > 0
        else f"ratio_{args.labeled_ratio:g}"
    )
    ckpt_subdir = str(getattr(args, "checkpoint_subdir", "") or "").strip()
    subdir = ckpt_subdir if ckpt_subdir else f"unet_{label_tag}"
    model_root_s = str(getattr(args, "model_root", "") or "").strip()
    model_root = Path(model_root_s) if model_root_s else Path("model")
    model_dir = model_root / str(args.exp).replace("\\", "/").strip("/") / subdir
    model_dir.mkdir(parents=True, exist_ok=True)
    if args.log_file:
        log_path = Path(args.log_file)
    else:
        exp_slug = str(args.exp).replace("/", "_").replace("\\", "_")
        log_path = model_dir / f"{exp_slug}_train.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(log_path)
    logger.info(f"log_file = {log_path.resolve()}")
    use_amp = device.type == "cuda" and not args.no_amp

    logger.info("Starting training")
    logger.info(f"args = {args}")
    logger.info(f"device = {device}")
    logger.info(f"CUDA AMP: {use_amp}")
    logger.info(f"root_path = {args.root_path}")
    logger.info(f"base_dir = {base_dir}")
    logger.info(f"train .h5 count = {_train_h5_count(args.root_path, args.data_subdir)}")
    logger.info(f"Synapse classes ({args.num_classes}): {build_synapse_class_names(args.num_classes)}")
    hard_class_ids = tuple(
        sorted({int(item.strip()) for item in str(args.gap_hard_class_ids).split(",") if item.strip()})
    )
    if args.gap_weight > 0 and args.gap_mode == "fixed":
        invalid_ids = [class_id for class_id in hard_class_ids if class_id <= 0 or class_id >= args.num_classes]
        if invalid_ids:
            raise ValueError(f"Invalid --gap_hard_class_ids {invalid_ids} for {args.num_classes} classes")
        logger.info(
            f"One-sided gap supervision ON: hard_class_ids={hard_class_ids} "
            f"weight={args.gap_weight} margin={args.gap_margin} "
            f"start={args.gap_start_iter} warmup={args.gap_warmup_iters}"
        )
    elif args.gap_weight > 0:
        logger.info(
            f"Online gap supervision ON: mode={args.gap_mode} weight={args.gap_weight} "
            f"ema={args.gap_ema_decay} bottom_k={args.gap_bottom_k} top_k={args.gap_top_k} "
            f"interval={args.gap_discovery_interval} start={args.gap_start_iter}"
        )
    _check_synapse_h5_layout(base_dir)

    pad_hw = 32 if args.model in ("umamba", "umamba_bot") else None
    input_hw = (int(args.input_size), int(args.input_size)) if int(args.input_size) > 0 else None
    ds_kw = dict(base_dir=base_dir, num_classes=args.num_classes, pad_hw_to_multiple=pad_hw, output_size=input_hw)
    train_ds = SynapsePNGDset(split="train", **ds_kw)
    val_ds = SynapsePNGDset(split="val", **ds_kw) if args.eval_protocol == "validation_best" else Subset(train_ds, [])
    test_ds = SynapseVolumeTestDataset(base_dir)

    # DCMamba's Synapse 10% setting maps labeled_num=2 to 256 labeled slices
    # from the 2,211-slice, 18-case training pool. Keep the original case/slice
    # modes available for other protocols.
    total_train_num = len(train_ds)
    train_indices = list(range(total_train_num))
    if args.ssl_split_mode == "dcmamba":
        dcmamba_slice_counts = {1: 93, 2: 256, 4: 522, 9: 1069, 18: 2211}
        labeled_cases = int(args.labeled_num) if args.labeled_num and args.labeled_num > 0 else 2
        if labeled_cases not in dcmamba_slice_counts:
            raise ValueError(f"DCMamba Synapse protocol supports labeled_num in {sorted(dcmamba_slice_counts)}, got {labeled_cases}")
        labeled_num = min(dcmamba_slice_counts[labeled_cases], total_train_num)
        if args.dcmamba_sampling == "stratified":
            case_to_indices = {}
            for idx, pair in enumerate(train_ds.pairs):
                case_id = pair.get("id", Path(pair["image"]).stem).split("_slice")[0]
                case_to_indices.setdefault(case_id, []).append(idx)
            case_items = sorted(case_to_indices.items())
            quotas = [int(labeled_num * len(indices) / max(total_train_num, 1)) for _, indices in case_items]
            remainder = labeled_num - sum(quotas)
            frac_order = sorted(
                range(len(case_items)),
                key=lambda i: (-(labeled_num * len(case_items[i][1]) / max(total_train_num, 1) - quotas[i]), i),
            )
            for i in frac_order[:remainder]:
                quotas[i] += 1
            split_seed = int(args.seed) if int(args.split_seed) < 0 else int(args.split_seed)
            split_rng = np.random.RandomState(split_seed)
            labeled_idx = []
            for (_, indices), quota in zip(case_items, quotas):
                if quota:
                    labeled_idx.extend(split_rng.choice(indices, size=quota, replace=False).tolist())
            labeled_idx = sorted(labeled_idx)
            labeled_set = set(labeled_idx)
            unlabeled_idx = [idx for idx in train_indices if idx not in labeled_set]
        else:
            labeled_idx = train_indices[:labeled_num]
            unlabeled_idx = train_indices[labeled_num:]
        logger.info(
            f"SSL split=dcmamba labeled_num={labeled_cases} labeled_slices={labeled_num}/{total_train_num} "
            f"labeled_ratio={labeled_num / max(total_train_num, 1):.4f} sampling={args.dcmamba_sampling} "
            f"split_seed={split_seed if args.dcmamba_sampling == 'stratified' else 'n/a'}"
        )
    elif args.ssl_split_mode == "case":
        case_to_indices = {}
        for idx, pair in enumerate(train_ds.pairs):
            case_id = pair.get("id", Path(pair["image"]).stem).split("_slice")[0]
            case_to_indices.setdefault(case_id, []).append(idx)
        case_ids = sorted(case_to_indices)
        if args.labeled_num and args.labeled_num > 0:
            labeled_case_count = min(int(args.labeled_num), len(case_ids))
        else:
            labeled_case_count = min(max(1, int(round(len(case_ids) * args.labeled_ratio))), len(case_ids))
        case_rng = random.Random(args.seed)
        labeled_case_ids = sorted(case_rng.sample(case_ids, labeled_case_count))
        labeled_case_set = set(labeled_case_ids)
        labeled_idx = [idx for case_id in labeled_case_ids for idx in case_to_indices[case_id]]
        unlabeled_idx = [idx for case_id in case_ids if case_id not in labeled_case_set for idx in case_to_indices[case_id]]
        logger.info(
            f"SSL split=case labeled_cases={len(labeled_case_ids)}/{len(case_ids)} "
            f"labeled_case_ids={','.join(labeled_case_ids)}"
        )
    else:
        train_indices = list(range(total_train_num))
        random.Random(args.seed).shuffle(train_indices)
        labeled_num = min(max(1, int(round(total_train_num * args.labeled_ratio))), total_train_num)
        if args.labeled_num and args.labeled_num > 0:
            labeled_num = min(int(args.labeled_num), total_train_num)
        labeled_idx = train_indices[:labeled_num]
        unlabeled_idx = train_indices[labeled_num:]
        logger.info(f"SSL split=slice labeled_slices={len(labeled_idx)}/{total_train_num}")
    if args.unlabeled_num and args.unlabeled_num > 0:
        unlabeled_idx = unlabeled_idx[: int(args.unlabeled_num)]
    labeled_num = len(labeled_idx)
    unlabeled_num = len(unlabeled_idx)
    if len(unlabeled_idx) == 0:
        unlabeled_idx = labeled_idx
    # Keep the labeled portion first because TwoStreamBatchSampler indexes the
    # Subset's local order, not the underlying dataset indices.
    train_indices = labeled_idx + unlabeled_idx
    logger.info(f"train={len(train_ds)} labeled={len(labeled_idx)} unlabeled={len(unlabeled_idx)} val={len(val_ds)} test={len(test_ds)}")

    _clamp_batch_for_umamba(args, logger)
    _clamp_batch_size_cap(args, logger)

    def worker_init_fn(worker_id):
        random.seed(args.seed + worker_id)

    train_subset = Subset(train_ds, train_indices)
    labeled_local_idx = list(range(0, len(labeled_idx)))
    unlabeled_local_idx = list(range(len(labeled_idx), len(labeled_idx) + len(unlabeled_idx)))
    train_sampler = TwoStreamBatchSampler(
        labeled_local_idx,
        unlabeled_local_idx,
        batch_size=args.batch_size,
        secondary_batch_size=args.batch_size - args.labeled_bs,
    )
    train_loader = DataLoader(
        train_subset,
        batch_sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        worker_init_fn=worker_init_fn,
    )
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0, pin_memory=True, collate_fn=single_sample_collate)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=0, pin_memory=False, collate_fn=single_sample_collate)

    def create_model(ema: bool = False):
        m = net_factory(net_type=args.model, in_chns=1, class_num=args.num_classes)
        if m is None:
            raise ValueError(f"Unsupported --model {args.model!r} (net_factory returned None).")
        if ema:
            for p in m.parameters():
                p.detach_()
        return m.to(device)

    model = create_model(ema=False)
    ema_model = create_model(ema=True)
    ema_model.load_state_dict(model.state_dict())

    enc_ch = infer_encoder_channel_dims(model, device, in_chns=1, dtype=torch.float32)
    bottleneck_ch = int(enc_ch[-1])
    logger.info(f"Encoder channels: {enc_ch}; QPA bottleneck={bottleneck_ch}")

    text_encoder = TextPromptEncoder(args.num_classes, embed_dim=args.sct_embed_dim).to(device)
    logger.info(
        f"TextPromptEncoder: num_classes={args.num_classes} embed_dim={args.sct_embed_dim} "
        f"(prompt_table + modality_embed + proj)"
    )
    semantic_transform = SemanticConditionedTransform(args.num_classes, embed_dim=args.sct_embed_dim, in_channels=1).to(device)
    prototype_enhancer = PrototypeAwareSemanticEnhancer(args.num_classes, encoder_channels=enc_ch, embed_dim=args.pase_embed_dim).to(device)
    ema_prototype = PrototypeAwareSemanticEnhancer(args.num_classes, encoder_channels=enc_ch, embed_dim=args.pase_embed_dim).to(device)
    for p in ema_prototype.parameters():
        p.detach_()
    ema_prototype.load_state_dict(prototype_enhancer.state_dict())

    qpa_enhancer = QueryPrototypeAlignment(args.num_classes, feature_dim=bottleneck_ch, embed_dim=args.qpa_embed_dim).to(device)
    ema_qpa = QueryPrototypeAlignment(args.num_classes, feature_dim=bottleneck_ch, embed_dim=args.qpa_embed_dim).to(device)
    for p in ema_qpa.parameters():
        p.detach_()
    ema_qpa.load_state_dict(qpa_enhancer.state_dict())

    pr_module = None
    if bool(args.use_pr):
        pr_module = PrototypeRegularization(
            num_classes=args.num_classes,
            deep_ch=bottleneck_ch,
            text_embed_dim=args.qpa_embed_dim,
            embed_dim=args.qpa_embed_dim,
            num_regions=args.pr_num_regions,
            beta=args.pr_beta,
            sep_margin=args.pr_sep_margin,
        ).to(device)

    if not hasattr(model, "decoder") or not hasattr(model, "encoder"):
        raise RuntimeError("This training requires a network with .encoder and .decoder (e.g. unet, umamba).")

    # ---- TAPE: external anchors + tapeed prototypes -------------------------------------------------
    tape_on = bool(args.tape)
    anchors = tproto = None
    tape_state = {"on": False}
    if tape_on:
        if int(args.qpa_embed_dim) != int(args.sct_embed_dim):
            raise ValueError("TAPE shares one anchor map W: --qpa_embed_dim must equal --sct_embed_dim")
        anchors = TAPEAnchors(
            load_tape_base(args, args.num_classes),
            sem_dim=int(args.sct_embed_dim),
            proto_dim=bottleneck_ch,
            source=args.tape_anchor_source,
            noise_gamma=float(args.tape_anchor_gamma),
            permute=bool(args.tape_anchor_permute),
            seed=int(args.seed),
        ).to(device)
        tproto = TAPEPrototypes(
            args.num_classes,
            bottleneck_ch,
            beta=float(args.tape_beta),
            beta_mode=args.tape_beta_mode,
            momentum=float(args.tape_momentum),
            temperature=float(args.tape_T),
            init_mode=args.tape_init,
            init_temperature=float(args.tape_init_temperature),
        ).to(device)
        tproto.init_from_text(anchors.proto(sg=False).detach())
        # QPA and PR read the prior through query_encoder: point both (and the EMA copy) at the anchors
        qpa_enhancer.query_encoder = AnchorQueryEncoder(anchors, bool(args.tape_isolate))
        ema_qpa.query_encoder = AnchorQueryEncoder(anchors, True)
        logger.info(
            f"TAPE ON: beta={args.tape_beta} mode={args.tape_beta_mode} init={args.tape_init} isolate={args.tape_isolate} "
            f"source={args.tape_anchor_source} gamma={args.tape_anchor_gamma} permute={args.tape_anchor_permute} "
            f"T={args.tape_T} lambda={args.tape_lambda} eta={args.tape_eta} start={args.tape_start_iter}"
        )
    else:
        logger.info("TAPE OFF (original prototype trainer)")

    init_checkpoint = None
    if args.init_checkpoint:
        init_checkpoint = torch.load(args.init_checkpoint, map_location="cpu")
        init_model_state = init_checkpoint.get("ema_model", init_checkpoint.get("model", init_checkpoint))
        model.load_state_dict(init_checkpoint.get("model", init_model_state), strict=True)
        ema_model.load_state_dict(init_model_state, strict=True)
        if tape_on and init_checkpoint.get("tape_anchors") is not None:
            anchors.load_state_dict(init_checkpoint["tape_anchors"], strict=True)
        if tape_on and init_checkpoint.get("tape_protos") is not None:
            tproto.load_state_dict(init_checkpoint["tape_protos"], strict=True)
        tape_state.update(init_checkpoint.get("tape_state", {}))
        logger.info(
            f"Warm-started model weights from {args.init_checkpoint}; "
            "training starts a new optimizer schedule unless optimizer state is present."
        )

    if args.use_freq_class_weights:
        w_np = estimate_frequency_class_weights(train_ds, labeled_idx, args.num_classes, max_samples=400)
        ce_class_weights = torch.from_numpy(w_np).to(device=device)
        dice_class_weights = w_np.astype(float).tolist()
        logger.info(f"CE class weights (freq): {np.array2string(w_np, precision=3, separator=' ')}")
    else:
        ce_class_weights = torch.ones(args.num_classes, device=device, dtype=torch.float32)
        dice_class_weights = None

    ce_loss = CrossEntropyLoss(weight=ce_class_weights)
    dice_loss = losses.DiceLoss(args.num_classes)
    boundary_loss_fn = BoundaryLoss(num_classes=args.num_classes, warmup_iters=args.boundary_warmup_iters)

    param_groups = [
        {"params": model.parameters(), "lr": args.base_lr},
        {"params": text_encoder.parameters(), "lr": args.base_lr * float(args.sct_lr_mult)},
        {"params": semantic_transform.parameters(), "lr": args.base_lr * float(args.sct_lr_mult)},
        {"params": prototype_enhancer.parameters(), "lr": args.base_lr * float(args.pase_lr_mult)},
        {"params": qpa_enhancer.parameters(), "lr": args.base_lr * float(args.qpa_lr_mult)},
    ]
    if pr_module is not None:
        param_groups.append({"params": pr_module.parameters(), "lr": args.base_lr * float(args.pr_lr_mult)})
    if tape_on:
        param_groups.append({"params": anchors.parameters(), "lr": args.base_lr * float(args.tape_lr_mult)})
    optimizer = optim.SGD(param_groups, momentum=0.9, weight_decay=1e-4)
    scaler = GradScaler(enabled=use_amp)
    if init_checkpoint is not None and init_checkpoint.get("optimizer") is not None:
        optimizer.load_state_dict(init_checkpoint["optimizer"])
        logger.info("Restored optimizer state from warm-start checkpoint")
    if init_checkpoint is not None and init_checkpoint.get("grad_scaler") is not None:
        scaler.load_state_dict(init_checkpoint["grad_scaler"])
        logger.info("Restored gradient-scaler state from warm-start checkpoint")

    gap_memory = None
    gap_agent = None
    if args.gap_weight > 0 and args.gap_mode in ("online", "agent"):
        gap_memory = OnlineClassGapMemory(
            args.num_classes, device,
            ema=args.gap_ema_decay,
            var_ema=args.gap_var_ema_decay,
            bottom_k=args.gap_bottom_k,
            top_k=args.gap_top_k,
            min_observations=args.gap_min_observations,
            discovery_interval=args.gap_discovery_interval,
            margin=args.gap_margin,
            temperature=args.gap_temperature,
            weight_cap=args.gap_class_weight_cap,
        )
        if args.gap_mode == "agent":
            gap_agent = ReinforceGapAgent(
                args.num_classes, device,
                hidden=args.gap_agent_hidden,
                lr=args.gap_agent_lr,
                action_std=args.gap_agent_std,
                easy_penalty=args.gap_agent_easy_penalty,
                action_penalty=args.gap_agent_action_penalty,
                entropy_weight=args.gap_agent_entropy,
            )
            logger.info("RL GapAgent ON: policy-gradient controller uses training-only EMA class state")

    def get_current_consistency_weight(epoch):
        return args.consistency * ramps.sigmoid_rampup(epoch, args.consistency_rampup)

    iter_num = 0
    max_epoch = args.max_iterations // max(len(train_loader), 1) + 1

    # Stability state (only active when corresponding args enabled)
    lr_scale = 1.0

    build_text_ids = getattr(args, "build_class_text_ids_fn", None)
    if callable(build_text_ids):
        class_ids, modality_ids = build_text_ids(args.num_classes, device)
    else:
        class_ids = torch.arange(args.num_classes, device=device, dtype=torch.long)
        modality_ids = torch.zeros(args.num_classes, device=device, dtype=torch.long)
    student_eval_net = model
    ema_eval_net = ema_model
    if tape_on:
        student_eval_net = TAPEEvalNet(
            model, forward_encoder_skips, anchors, tproto,
            args.tape_lambda, tape_state,
        )
        ema_eval_net = TAPEEvalNet(ema_model, forward_encoder_skips, anchors, tproto, args.tape_lambda, tape_state)
    eval_net = ema_eval_net if args.eval_on_ema else student_eval_net
    best_val_dice = -1.0
    best_val_iter = 0
    best_val_state = None
    best_test_dice = -1.0

    def cpu_state(module):
        return {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}

    for epoch in range(max_epoch):
        model.train()
        ema_model.eval()
        text_encoder.train()
        semantic_transform.train()
        prototype_enhancer.train()
        qpa_enhancer.train()
        if pr_module is not None:
            pr_module.train()
        ema_prototype.eval()
        ema_qpa.eval()

        for sampled_batch in tqdm(train_loader, desc=f"epoch {epoch + 1}/{max_epoch}"):
            image_batch = sampled_batch["image"].to(device, non_blocking=True)
            label_batch = sampled_batch["label"].to(device, non_blocking=True)
            if image_batch.dim() == 3:
                image_batch = image_batch.unsqueeze(1)
            if label_batch.dim() == 2:
                label_batch = label_batch.unsqueeze(0)

            if args.synapse_geometric_aug:
                image_batch, label_batch = augment_synapse_geometry(image_batch, label_batch)

            labeled_labels = label_batch[: args.labeled_bs]
            unlabeled_bs = max(0, image_batch.shape[0] - args.labeled_bs)

            labeled_view = _gaussian_noise(image_batch[: args.labeled_bs], args.noise_std)
            if unlabeled_bs > 0:
                unlabeled_view = get_student_view(image_batch[args.labeled_bs :], args.noise_std, strong_aug=bool(args.strong_student_aug))
                student_augmented = torch.cat([labeled_view, unlabeled_view], dim=0)
            else:
                student_augmented = labeled_view

            teacher_inputs = get_teacher_view(image_batch)

            with autocast(enabled=use_amp):
                sct_alpha = get_ramp_weight(iter_num, args.sct_start_iter, args.sct_warmup_iters, args.sct_max_weight, args.sct_ramp_schedule)
                pase_alpha = get_ramp_weight(iter_num, args.pase_start_iter, args.pase_warmup_iters, args.pase_max_weight, args.pase_ramp_schedule)
                qpa_alpha = get_ramp_weight(iter_num, args.qpa_start_iter, args.qpa_warmup_iters, args.qpa_max_weight, args.qpa_ramp_schedule)
                pr_alpha = get_ramp_weight(iter_num, args.pr_start_iter, args.pr_warmup_iters, 1.0, "cosine") if pr_module is not None else 0.0

                # SCT (unlabeled only by default)
                student_inputs = student_augmented
                text_prior = text_encoder(class_ids, modality_ids)
                tape_active = tape_on and iter_num >= int(args.tape_start_iter)
                tape_state["on"] = tape_active
                if tape_on:
                    text_prior = anchors.sem(sg=bool(args.tape_isolate))
                sem_reg_loss = torch.tensor(0.0, device=device)
                if sct_alpha > 0 and (args.apply_sct_to_labeled or unlabeled_bs > 0):
                    if args.apply_sct_to_labeled or unlabeled_bs == 0:
                        student_inputs, _ = semantic_transform(student_augmented, text_prior, sct_alpha)
                        sem_reg_loss = args.sct_sem_reg * torch.mean((student_inputs.float() - student_augmented.float()) ** 2)
                    else:
                        u_sct, _ = semantic_transform(student_augmented[args.labeled_bs :], text_prior, sct_alpha)
                        student_inputs = torch.cat([student_augmented[: args.labeled_bs], u_sct], dim=0)
                        sem_reg_loss = args.sct_sem_reg * torch.mean((u_sct.float() - student_augmented[args.labeled_bs :].float()) ** 2)

                # Encoder (perturbed branch F' after SCT)
                student_skips = forward_encoder_skips(model, student_inputs)

                # PASE: shared T_c; optional clean branch F for dual-path prototype alignment
                pase_aux = {}
                if pase_alpha > 0:
                    student_skips_pert = None
                    if unlabeled_bs > 0 and not args.apply_pase_to_labeled:
                        student_skips_clean = forward_encoder_skips(model, student_augmented)
                        student_skips_pert = [s[args.labeled_bs :] for s in student_skips]
                        labeled_skips = [s[: args.labeled_bs] for s in student_skips]
                        unlabeled_skips_clean = [s[args.labeled_bs :] for s in student_skips_clean]
                        unlabeled_skips, _, pase_aux = prototype_enhancer(
                            unlabeled_skips_clean,
                            text_prior,
                            pase_alpha,
                            features_pert=student_skips_pert,
                        )
                        student_skips = [torch.cat([ls, us], dim=0) for ls, us in zip(labeled_skips, unlabeled_skips)]
                    elif args.apply_pase_to_labeled or unlabeled_bs == 0:
                        student_skips_clean = forward_encoder_skips(model, student_augmented)
                        student_skips, _, pase_aux = prototype_enhancer(
                            student_skips_clean,
                            text_prior,
                            pase_alpha,
                            features_pert=student_skips,
                        )
                    else:
                        student_skips, _, pase_aux = prototype_enhancer(student_skips, text_prior, pase_alpha)
                text_prior_pase = text_prior

                # QPA (unlabeled only by default)
                text_prior_qpa = qpa_enhancer.query_encoder(class_ids, modality_ids)
                refined_proto = torch.tensor(0.0, device=device)
                student_skips = list(student_skips)
                if qpa_alpha > 0:
                    if args.apply_qpa_to_labeled or unlabeled_bs == 0:
                        student_skips[-1], text_prior_qpa, refined_proto = qpa_enhancer(student_skips[-1], class_ids, modality_ids, qpa_alpha)
                    else:
                        deep_l = student_skips[-1][: args.labeled_bs]
                        deep_u = student_skips[-1][args.labeled_bs :]
                        deep_u_ref, text_prior_qpa, refined_proto = qpa_enhancer(deep_u, class_ids, modality_ids, qpa_alpha)
                        student_skips[-1] = torch.cat([deep_l, deep_u_ref], dim=0)

                tape_z = None
                if tape_active:
                    with autocast(enabled=False):
                        f_s = student_skips[-1].float()
                        p_lab = tproto.make(anchors.proto(sg=False))
                        p_unl = tproto.make(anchors.proto(sg=bool(args.tape_isolate)))
                        z_l = tproto.logits(f_s[: args.labeled_bs], p_lab)
                        if unlabeled_bs > 0:
                            z_u = tproto.logits(f_s[args.labeled_bs :], p_unl)
                            tape_z = torch.cat([z_l, z_u], dim=0)
                        else:
                            tape_z = z_l
                student_outputs = model.decoder(student_skips)
                if tape_z is not None:
                    student_outputs = student_outputs + float(args.tape_lambda) * F.interpolate(
                        tape_z, size=student_outputs.shape[2:], mode="bilinear", align_corners=False
                    ).to(student_outputs.dtype)
                student_outputs_soft = torch.softmax(student_outputs, dim=1)

                with torch.no_grad():
                    teacher_skips = forward_encoder_skips(ema_model, teacher_inputs)
                    if pase_alpha > 0:
                        teacher_skips, _, _ = ema_prototype(teacher_skips, text_prior, pase_alpha)
                    teacher_skips = list(teacher_skips)
                    if qpa_alpha > 0:
                        if args.apply_qpa_to_labeled or unlabeled_bs == 0:
                            teacher_skips[-1], _, _ = ema_qpa(teacher_skips[-1], class_ids, modality_ids, qpa_alpha)
                        else:
                            deep_l_t = teacher_skips[-1][: args.labeled_bs]
                            deep_u_t = teacher_skips[-1][args.labeled_bs :]
                            deep_u_t, _, _ = ema_qpa(deep_u_t, class_ids, modality_ids, qpa_alpha)
                            teacher_skips[-1] = torch.cat([deep_l_t, deep_u_t], dim=0)
                    teacher_outputs = ema_model.decoder(teacher_skips)
                    if tape_active:
                        with autocast(enabled=False):
                            z_t = tproto.logits(teacher_skips[-1].float(), tproto.make(anchors.proto(sg=True)))
                        teacher_outputs = teacher_outputs + float(args.tape_lambda) * F.interpolate(
                            z_t, size=teacher_outputs.shape[2:], mode="bilinear", align_corners=False
                        ).to(teacher_outputs.dtype)
                    teacher_outputs_soft = torch.softmax(teacher_outputs, dim=1)

                # supervised
                loss_ce = ce_loss(student_outputs[: args.labeled_bs], labeled_labels.long())
                if dice_class_weights is None:
                    loss_dice = dice_loss(student_outputs_soft[: args.labeled_bs], labeled_labels.unsqueeze(1))
                else:
                    loss_dice = dice_loss(student_outputs_soft[: args.labeled_bs], labeled_labels.unsqueeze(1), weight=dice_class_weights)
                loss_boundary = boundary_loss_fn(student_outputs_soft[: args.labeled_bs], labeled_labels, iter_num)
                boundary_w = float(args.boundary_weight) if iter_num >= args.boundary_warmup_iters else 0.0
                dice_ratio = min(0.95, max(0.05, float(args.supervised_dice_ratio)))
                supervised_loss = (1.0 - boundary_w) * ((1.0 - dice_ratio) * loss_ce + dice_ratio * loss_dice) + boundary_w * loss_boundary

                # Class-gap supervision. Online modes discover hard/easy classes
                # from training-only EMA class state; no validation/test signal
                # is used by either the deterministic controller or GapAgent.
                if gap_memory is not None:
                    discovered = gap_memory.update(
                        student_outputs_soft[: args.labeled_bs].detach(), labeled_labels, iter_num
                    )
                    if discovered and gap_agent is not None and iter_num >= args.gap_start_iter:
                        gap_agent.step(gap_memory)
                    action_weights = gap_agent.actions if gap_agent is not None else None
                    gap_inner, train_class_gap, train_easy_dice, train_hard_dice = gap_memory.gap_loss(
                        student_outputs_soft[: args.labeled_bs], labeled_labels, action_weights
                    )
                    if discovered:
                        q_text = np.array2string(
                            gap_memory.q.detach().cpu().numpy(), precision=4, separator=" "
                        )
                        agent_text = ""
                        if gap_agent is not None:
                            agent_text = (
                                f" agent_reward={gap_agent.last_reward:.6f} "
                                f"agent_policy_loss={gap_agent.last_policy_loss:.6f} "
                                f"agent_actions={np.array2string(gap_agent.actions.detach().cpu().numpy(), precision=3, separator=' ')}"
                            )
                        logger.info(
                            f"iter={iter_num} online_gap_discovery hard={gap_memory.hard_ids} "
                            f"easy={gap_memory.easy_ids} q={q_text} "
                            f"weights={np.array2string(gap_memory.weights.detach().cpu().numpy(), precision=3, separator=' ')}"
                            f"{agent_text}"
                        )
                else:
                    gap_inner, train_class_gap, train_easy_dice, train_hard_dice = one_sided_class_gap_loss(
                        student_outputs_soft[: args.labeled_bs], labeled_labels, hard_class_ids, args.gap_margin
                    )
                gap_alpha = get_ramp_weight(
                    iter_num, args.gap_start_iter, args.gap_warmup_iters,
                    args.gap_weight, args.gap_ramp_schedule,
                )
                gap_loss = float(gap_alpha) * gap_inner

                # consistency (masked by confidence)
                consistency_weight = get_current_consistency_weight(iter_num // 150)
                if iter_num < args.consistency_start_iter or unlabeled_bs == 0:
                    consistency_loss = torch.tensor(0.0, device=device)
                    mask_ratio = torch.tensor(0.0, device=device)
                else:
                    t_u = teacher_outputs_soft[args.labeled_bs :].detach()
                    s_u = student_outputs_soft[args.labeled_bs :]
                    conf, _ = torch.max(t_u, dim=1)
                    mask = (conf >= float(args.pl_threshold)).float()
                    mask_ratio = mask.mean()
                    mse = (s_u - t_u) ** 2
                    mse = mse.mean(dim=1)
                    denom = mask.sum().clamp(min=1.0)
                    consistency_loss = (mse * mask).sum() / denom

                if args.consistency_mask_scale:
                    consistency_weight = float(consistency_weight) * float(mask_ratio.item())

                prior_reg_loss = torch.tensor(0.0, device=device)
                if args.sct_prior_reg > 0:
                    prior_reg_loss = prior_reg_loss + args.sct_prior_reg * torch.mean(text_prior.float() ** 2)
                    prior_reg_loss = prior_reg_loss + args.sct_prior_reg * torch.mean(text_prior_pase.float() ** 2)
                    prior_reg_loss = prior_reg_loss + args.sct_prior_reg * torch.mean(text_prior_qpa.float() ** 2)

                qpa_proto_reg_loss = torch.tensor(0.0, device=device)
                if args.qpa_proto_reg > 0 and isinstance(refined_proto, torch.Tensor) and refined_proto.numel() > 1:
                    qpa_proto_reg_loss = args.qpa_proto_reg * torch.mean(refined_proto.float() ** 2)

                # PR (default: unlabeled only + confidence mask)
                pr_loss = torch.tensor(0.0, device=device)
                if pr_module is not None and pr_alpha > 0 and unlabeled_bs > 0:
                    with autocast(enabled=False):
                        text_pr = qpa_enhancer.query_encoder(class_ids, modality_ids).float()
                        deep_s_u = student_skips[-1][args.labeled_bs :].float()
                        deep_t_u = teacher_skips[-1][args.labeled_bs :].detach().float()

                        r_s = pr_module.build_R_c(deep_s_u, text_pr)
                        r_t = pr_module.build_R_c(deep_t_u, text_pr.detach())

                        hr, wr = r_s.shape[2], r_s.shape[3]
                        m_s = F.interpolate(student_outputs_soft[args.labeled_bs :].float(), size=(hr, wr), mode="bilinear", align_corners=False)
                        m_t = F.interpolate(teacher_outputs_soft[args.labeled_bs :].detach().float(), size=(hr, wr), mode="bilinear", align_corners=False)

                        # apply confidence mask to M_c (teacher confidence on downsampled grid)
                        conf_u = torch.max(m_t, dim=1)[0]  # [Bu,hr,wr]
                        cmask = (conf_u >= float(args.pl_threshold)).float().unsqueeze(1)  # [Bu,1,hr,wr]
                        m_s = m_s * cmask
                        m_t = m_t * cmask

                        pr_inner = pr_module(
                            r_s,
                            r_t,
                            m_s,
                            m_t,
                            text_pr,
                            lambda1=args.pr_lambda1,
                            lambda2=args.pr_lambda2,
                            lambda3=args.pr_lambda3,
                        )
                        pr_loss = (pr_alpha * float(args.pr_weight)) * pr_inner

                tape_loss = torch.tensor(0.0, device=device)
                if tape_z is not None:
                    hh, ww = tape_z.shape[2], tape_z.shape[3]
                    y_l = F.interpolate(labeled_labels.unsqueeze(1).float(), size=(hh, ww), mode="nearest").squeeze(1).long()
                    l_lab = F.cross_entropy(tape_z[: args.labeled_bs].float(), y_l)
                    l_unl = torch.tensor(0.0, device=device)
                    if unlabeled_bs > 0 and iter_num >= args.consistency_start_iter:
                        prob = F.interpolate(
                            teacher_outputs_soft[args.labeled_bs :].detach().float(), size=(hh, ww), mode="bilinear", align_corners=False
                        )
                        conf_p, pl_p = prob.max(dim=1)
                        m_p = (conf_p >= float(args.pl_threshold)).float()
                        ce_p = F.cross_entropy(tape_z[args.labeled_bs :].float(), pl_p, reduction="none")
                        l_unl = (ce_p * m_p).sum() / m_p.sum().clamp(min=1.0)
                    tape_loss = float(args.tape_eta) * (l_lab + l_unl)

                loss = (
                    supervised_loss + consistency_weight * consistency_loss + sem_reg_loss
                    + prior_reg_loss + qpa_proto_reg_loss + pr_loss + tape_loss + gap_loss
                )

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if args.grad_clip and float(args.grad_clip) > 0:
                scaler.unscale_(optimizer)
                params = (
                    list(model.parameters())
                    + list(text_encoder.parameters())
                    + list(semantic_transform.parameters())
                    + list(prototype_enhancer.parameters())
                    + list(qpa_enhancer.parameters())
                )
                if pr_module is not None:
                    params = params + list(pr_module.parameters())
                clip_grad_norm_(params, max_norm=float(args.grad_clip))
            scaler.step(optimizer)
            scaler.update()

            update_ema_variables(model, ema_model, args.ema_decay, iter_num)
            update_ema_variables(prototype_enhancer, ema_prototype, args.ema_decay, iter_num)
            update_ema_variables(qpa_enhancer, ema_qpa, args.ema_decay, iter_num)
            if tape_on:
                with torch.no_grad():
                    ft = teacher_skips[-1].float()
                    hh, ww = ft.shape[2], ft.shape[3]
                    lab_ds = torch.full((ft.shape[0], hh, ww), -1, dtype=torch.long, device=ft.device)
                    lab_ds[: args.labeled_bs] = F.interpolate(
                        labeled_labels.unsqueeze(1).float(), size=(hh, ww), mode="nearest"
                    ).squeeze(1).long()
                    if unlabeled_bs > 0 and iter_num >= args.consistency_start_iter:
                        prob_t = F.interpolate(
                            teacher_outputs_soft[args.labeled_bs :].float(), size=(hh, ww), mode="bilinear", align_corners=False
                        )
                        conf_t, pl_t = prob_t.max(dim=1)
                        lab_ds[args.labeled_bs :] = torch.where(conf_t >= float(args.pl_threshold), pl_t, torch.full_like(pl_t, -1))
                    tproto.update(ft, lab_ds)

            # poly lr + warmup; apply per-group multipliers already baked in group lr
            lr_poly = (args.base_lr * lr_scale) * (1.0 - iter_num / args.max_iterations) ** 0.9
            if args.lr_warmup_iters > 0 and iter_num < args.lr_warmup_iters:
                lr_ = lr_poly * float(iter_num + 1) / float(args.lr_warmup_iters)
            else:
                lr_ = lr_poly
            optimizer.param_groups[0]["lr"] = lr_
            optimizer.param_groups[1]["lr"] = lr_ * float(args.sct_lr_mult)
            optimizer.param_groups[2]["lr"] = lr_ * float(args.sct_lr_mult)
            optimizer.param_groups[3]["lr"] = lr_ * float(args.pase_lr_mult)
            optimizer.param_groups[4]["lr"] = lr_ * float(args.qpa_lr_mult)
            if pr_module is not None:
                optimizer.param_groups[5]["lr"] = lr_ * float(args.pr_lr_mult)
            if tape_on:
                optimizer.param_groups[-1]["lr"] = lr_ * float(args.tape_lr_mult)

            iter_num += 1

            if iter_num % 20 == 0:
                msg = (
                    f"iter={iter_num} loss={loss.item():.6f} "
                    f"loss_ce={loss_ce.item():.6f} loss_dice={loss_dice.item():.6f} loss_boundary={loss_boundary.item():.6f} "
                    f"consistency={consistency_loss.item():.6f} cw={consistency_weight:.4f} mask={mask_ratio.item():.3f} "
                    f"sct_alpha={sct_alpha:.4f} pase_alpha={pase_alpha:.4f} qpa_alpha={qpa_alpha:.4f} pr_alpha={pr_alpha:.4f} "
                    f"sem_reg={sem_reg_loss.item():.6f} prior_reg={prior_reg_loss.item():.6f} qpa_proto_reg={qpa_proto_reg_loss.item():.6f} "
                    f"pr={pr_loss.item():.6f} tape={tape_loss.item():.6f} "
                    f"gap={gap_loss.item():.6f} gap_w={gap_alpha:.4f} train_gap={train_class_gap.item():.4f} "
                    f"easy_dice={train_easy_dice.item():.4f} hard_dice={train_hard_dice.item():.4f}"
                )
                print(msg)
                logger.info(msg)

            eval_interval = max(1, int(getattr(args, "eval_interval", 100)))
            if args.eval_protocol == "validation_best" and iter_num % eval_interval == 0:
                if len(val_loader.dataset) > 0:
                    val_macro_dice, val_per_class_dice, val_macro_asd, val_per_class_asd = evaluate(
                        eval_net, val_loader, device, args.num_classes, ignore_background=args.ignore_background,
                        use_amp=use_amp, input_size=args.input_size or None
                    )
                else:
                    nc = int(args.num_classes)
                    nan_arr = np.full((nc,), np.nan, dtype=np.float64)
                    val_macro_dice = 0.0
                    val_macro_asd = 0.0
                    val_per_class_dice = nan_arr.copy()
                    val_per_class_asd = nan_arr.copy()
                if len(val_loader.dataset) > 0 and float(val_macro_dice) > best_val_dice:
                    best_val_dice = float(val_macro_dice)
                    best_val_iter = iter_num
                    selected_model = ema_model if args.eval_on_ema else model
                    best_val_state = {
                        "model": {k: v.detach().cpu().clone() for k, v in selected_model.state_dict().items()},
                        "tape_state": dict(tape_state),
                        "tape_anchors": ({k: v.detach().cpu().clone() for k, v in anchors.state_dict().items()} if tape_on else None),
                        "tape_protos": ({k: v.detach().cpu().clone() for k, v in tproto.state_dict().items()} if tape_on else None),
                        "val_dice": best_val_dice,
                        "iter": best_val_iter,
                    }
                    torch.save(best_val_state, model_dir / f"best_val_{label_tag}.pth")
                    logger.info(f"saved best-val checkpoint at iter={best_val_iter} val_macro_dice={best_val_dice:.6f}")

                log_msg = (
                    f"iter={iter_num} eval={'ema' if args.eval_on_ema else 'student'} "
                    f"val_macro_dice={val_macro_dice:.6f} val_macro_asd={val_macro_asd:.6f} | "
                    f"best_val_dice={best_val_dice:.6f} best_val_iter={best_val_iter}; test=deferred_until_training_end"
                )
                print(log_msg)
                logger.info(log_msg)
                logger.info(f"val_dice_per_class: {np.array2string(val_per_class_dice, separator=' ')}")
                logger.info(f"val_asd_per_class: {np.array2string(val_per_class_asd, separator=' ')}")

                model.train()
                ema_model.eval()
                semantic_transform.train()
                prototype_enhancer.train()
                qpa_enhancer.train()
                if pr_module is not None:
                    pr_module.train()
                ema_prototype.eval()
                ema_qpa.eval()

            test_eval_interval = max(0, int(getattr(args, "test_eval_interval", 0)))
            if test_eval_interval > 0 and iter_num % test_eval_interval == 0:
                if args.eval_both_student_teacher:
                    student_macro_dice, student_per_class_dice, _, _ = evaluate(
                        student_eval_net, test_loader, device, args.num_classes,
                        ignore_background=args.ignore_background,
                        use_amp=use_amp, input_size=args.input_size or None,
                    )
                    teacher_macro_dice, teacher_per_class_dice, _, _ = evaluate(
                        ema_eval_net, test_loader, device, args.num_classes,
                        ignore_background=args.ignore_background,
                        use_amp=use_amp, input_size=args.input_size or None,
                    )
                    logger.info(
                        f"iter={iter_num} periodic_test_student_dice={student_macro_dice:.6f} "
                        f"test_cases={len(test_ds)}; monitoring-only"
                    )
                    logger.info(
                        f"iter={iter_num} periodic_test_student_dice_per_class: "
                        f"{np.array2string(student_per_class_dice, separator=' ')}"
                    )
                    logger.info(
                        f"iter={iter_num} periodic_test_teacher_dice={teacher_macro_dice:.6f} "
                        f"test_cases={len(test_ds)}; monitoring-only"
                    )
                    logger.info(
                        f"iter={iter_num} periodic_test_teacher_dice_per_class: "
                        f"{np.array2string(teacher_per_class_dice, separator=' ')}"
                    )
                    test_macro_dice = teacher_macro_dice if args.eval_on_ema else student_macro_dice
                    test_per_class_dice = (
                        teacher_per_class_dice if args.eval_on_ema else student_per_class_dice
                    )
                else:
                    test_macro_dice, test_per_class_dice, _, _ = evaluate(
                        eval_net, test_loader, device, args.num_classes,
                        ignore_background=args.ignore_background,
                        use_amp=use_amp, input_size=args.input_size or None
                    )
                    logger.info(
                        f"iter={iter_num} periodic_test_dice={test_macro_dice:.6f} "
                        f"test_cases={len(test_ds)}; test metrics are monitoring-only and do not select checkpoints"
                    )
                    logger.info(
                        f"iter={iter_num} periodic_test_dice_per_class: "
                        f"{np.array2string(test_per_class_dice, separator=' ')}"
                    )
                if args.save_best_test_checkpoint and test_macro_dice > best_test_dice:
                    best_test_dice = float(test_macro_dice)
                    best_test_state = {
                        "model": cpu_state(model),
                        "ema_model": cpu_state(ema_model),
                        "text_encoder": cpu_state(text_encoder),
                        "semantic_transform": cpu_state(semantic_transform),
                        "prototype_enhancer": cpu_state(prototype_enhancer),
                        "ema_prototype": cpu_state(ema_prototype),
                        "qpa_enhancer": cpu_state(qpa_enhancer),
                        "ema_qpa": cpu_state(ema_qpa),
                        "pr_module": cpu_state(pr_module) if pr_module is not None else None,
                        "tape_state": dict(tape_state),
                        "tape_anchors": cpu_state(anchors) if tape_on else None,
                        "tape_protos": cpu_state(tproto) if tape_on else None,
                        "optimizer": optimizer.state_dict(),
                        "grad_scaler": scaler.state_dict(),
                        "gap_memory": gap_memory.state_dict() if gap_memory is not None else None,
                        "gap_agent": gap_agent.state_dict_full() if gap_agent is not None else None,
                        "iter": iter_num,
                        "test_dice": best_test_dice,
                        "selection": "best_periodic_test_monitoring",
                    }
                    best_path = model_dir / "best_test_monitoring.pth"
                    torch.save(best_test_state, best_path)
                    logger.info(
                        f"saved best monitored-test checkpoint at iter={iter_num} "
                        f"test_dice={best_test_dice:.6f} path={best_path}"
                    )
                model.train()
                ema_model.eval()
                semantic_transform.train()
                prototype_enhancer.train()
                qpa_enhancer.train()
                if pr_module is not None:
                    pr_module.train()
                ema_prototype.eval()
                ema_qpa.eval()

            # Periodic snapshots must contain the complete training state.  In
            # particular, TAPE's anchors/prototypes are part of the model and
            # are required to reproduce both student and EMA-teacher metrics.
            save_ckpt_interval = max(1, int(getattr(args, "save_ckpt_interval", 500)))
            if int(getattr(args, "save_periodic_ckpt", 1)) and (iter_num % save_ckpt_interval == 0):
                periodic_state = {
                    "model": cpu_state(model),
                    "ema_model": cpu_state(ema_model),
                    "text_encoder": cpu_state(text_encoder),
                    "semantic_transform": cpu_state(semantic_transform),
                    "prototype_enhancer": cpu_state(prototype_enhancer),
                    "ema_prototype": cpu_state(ema_prototype),
                    "qpa_enhancer": cpu_state(qpa_enhancer),
                    "ema_qpa": cpu_state(ema_qpa),
                    "pr_module": cpu_state(pr_module) if pr_module is not None else None,
                    "tape_state": dict(tape_state),
                    "tape_anchors": cpu_state(anchors) if tape_on else None,
                    "tape_protos": cpu_state(tproto) if tape_on else None,
                    "optimizer": optimizer.state_dict(),
                    "grad_scaler": scaler.state_dict(),
                    "gap_memory": gap_memory.state_dict() if gap_memory is not None else None,
                    "gap_agent": gap_agent.state_dict_full() if gap_agent is not None else None,
                    "iter": iter_num,
                    "args": vars(args).copy(),
                }
                torch.save(periodic_state, model_dir / f"iter_{iter_num:06d}.pth")
                logger.info(
                    f"saved complete periodic checkpoint at iter={iter_num} "
                    f"(student, teacher, TAPE, optimizer, scaler)"
                )

            if iter_num >= args.max_iterations:
                break

        if iter_num >= args.max_iterations:
            break

    selected_model = ema_model if args.eval_on_ema else model
    if args.eval_protocol == "validation_best":
        if best_val_state is None:
            raise RuntimeError("Training ended without producing a validation checkpoint; refusing to evaluate test data.")
        selected_model.load_state_dict({k: v.to(device) for k, v in best_val_state["model"].items()})
        tape_state.update(best_val_state.get("tape_state", {}))
        if tape_on and best_val_state.get("tape_anchors") is not None:
            anchors.load_state_dict({k: v.to(device) for k, v in best_val_state["tape_anchors"].items()})
        if tape_on and best_val_state.get("tape_protos") is not None:
            tproto.load_state_dict({k: v.to(device) for k, v in best_val_state["tape_protos"].items()})
        test_selection = f"best_val_iter={best_val_state['iter']} best_val_dice={best_val_state['val_dice']:.6f}"
    else:
        final_state = {
            "model": {k: v.detach().cpu() for k, v in selected_model.state_dict().items()},
            "tape_state": dict(tape_state),
            "tape_anchors": ({k: v.detach().cpu() for k, v in anchors.state_dict().items()} if tape_on else None),
            "tape_protos": ({k: v.detach().cpu() for k, v in tproto.state_dict().items()} if tape_on else None),
            "iter": iter_num,
            "selection": "final_iteration",
        }
        torch.save(final_state, model_dir / f"final_{iter_num:06d}.pth")
        test_selection = f"selection=final_iteration iter={iter_num}"
    test_macro_dice, test_per_class_dice, _, _ = evaluate(
        eval_net, test_loader, device, args.num_classes, ignore_background=args.ignore_background,
        use_amp=use_amp, input_size=args.input_size or None
    )
    logger.info(
        f"FINAL test_dice={test_macro_dice:.6f} {test_selection} "
        f"test_cases={len(test_ds)}"
    )
    logger.info(f"FINAL test_dice_per_class: {np.array2string(test_per_class_dice, separator=' ')}")


def parse_train_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root_path",
        type=str,
        default=DEFAULT_SYNAPSE_ROOT,
        help="Synapse root (parent of the selected data_subdir). "
        "Auto-fallback if no train .h5. Env SSL4MIS_DATA_ROOT used only when --root_path omitted.",
    )
    parser.add_argument("--data_subdir", type=str, default="Synapsedata/all")
    parser.add_argument("--exp", type=str, default="SynapsePNG/tape")
    parser.add_argument(
        "--model_root",
        type=str,
        default="",
        help="Checkpoint root; empty uses ./model.",
    )
    parser.add_argument(
        "--checkpoint_subdir",
        type=str,
        default="",
        help="Optional run-specific checkpoint subdirectory.",
    )
    parser.add_argument(
        "--log_file",
        type=str,
        default="",
        help="Training log path (e.g. log/ablation_table1_t1_baseline_train.log). "
        "Default: model_dir/<exp_slug>_train.log",
    )
    parser.add_argument("--model", type=str, default="umamba")
    parser.add_argument("--init_checkpoint", type=str, default="",
                        help="Warm-start model and available TAPE states from a checkpoint.")
    parser.add_argument("--save_best_test_checkpoint", action="store_true",
                        help="Save the full state whenever the periodic test DSC reaches a new high.")
    parser.add_argument("--max_iterations", type=int, default=30000)
    parser.add_argument("--batch_size", type=int, default=24)
    parser.add_argument("--deterministic", type=int, default=1)
    parser.add_argument("--base_lr", type=float, default=0.01)
    parser.add_argument("--lr_warmup_iters", type=int, default=500)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--split_seed",
        type=int,
        default=-1,
        help="Seed used only for the labeled/unlabeled split; -1 reuses --seed.",
    )
    parser.add_argument("--num_classes", type=int, default=9)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--gpu_id", type=int, default=3)
    parser.add_argument("--labeled_bs", type=int, default=12)
    parser.add_argument("--labeled_num", type=int, default=-1,
                        help="case count in case/DCMamba mode, or slice count in slice mode")
    parser.add_argument("--labeled_ratio", "--label_ratio", type=float, default=0.1, dest="labeled_ratio")
    parser.add_argument("--ssl_split_mode", type=str, default="case", choices=("case", "slice", "dcmamba"),
                        help="case=case-level labels; slice=random slice labels; dcmamba=official Synapse label-count mapping")
    parser.add_argument("--dcmamba_sampling", type=str, default="prefix", choices=("prefix", "stratified"),
                        help="labeled slice selection: ordered prefix or deterministic patient-stratified subset")
    parser.add_argument("--synapse_geometric_aug", type=int, default=0, choices=(0, 1),
                        help="apply paired rotations/flips to Synapse images and masks")
    parser.add_argument("--input_size", type=int, default=0,
                        help="resize train/test slices to a square input size; 0 keeps native resolution")
    parser.add_argument("--eval_protocol", type=str, default="validation_best", choices=("validation_best", "final_only"),
                        help="validation_best selects by validation; final_only reports the last training iteration")
    parser.add_argument("--unlabeled_num", type=int, default=-1)
    parser.add_argument("--ema_decay", type=float, default=0.99)
    parser.add_argument("--consistency", type=float, default=0.1)
    parser.add_argument("--consistency_rampup", type=float, default=10.0)
    parser.add_argument("--consistency_start_iter", type=int, default=1000)
    parser.add_argument("--pl_threshold", type=float, default=0.75)
    parser.add_argument("--noise_std", type=float, default=0.1)
    parser.add_argument("--ignore_background", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--umamba_mem_cap", type=int, default=4)
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--batch_size_cap", type=int, default=0)
    parser.add_argument("--sct_embed_dim", type=int, default=256)
    parser.add_argument("--sct_start_iter", type=int, default=3000)
    parser.add_argument("--sct_warmup_iters", type=int, default=12000)
    parser.add_argument("--sct_max_weight", type=float, default=0.08)
    parser.add_argument("--sct_ramp_schedule", type=str, default="cosine", choices=("cosine", "linear"))
    parser.add_argument("--sct_sem_reg", type=float, default=5e-4)
    parser.add_argument("--sct_prior_reg", type=float, default=1e-4)
    parser.add_argument("--strong_student_aug", type=int, default=1, choices=(0, 1))
    parser.add_argument("--apply_sct_to_labeled", type=int, default=0, choices=(0, 1))
    parser.add_argument("--sct_lr_mult", type=float, default=0.1)
    parser.add_argument("--pase_embed_dim", type=int, default=256)
    parser.add_argument("--pase_start_iter", type=int, default=3000)
    parser.add_argument("--pase_warmup_iters", type=int, default=12000)
    parser.add_argument("--pase_max_weight", type=float, default=0.20)
    parser.add_argument("--pase_ramp_schedule", type=str, default="cosine", choices=("cosine", "linear"))
    parser.add_argument("--apply_pase_to_labeled", type=int, default=0, choices=(0, 1))
    parser.add_argument("--pase_lr_mult", type=float, default=0.1)
    parser.add_argument("--qpa_embed_dim", type=int, default=256)
    parser.add_argument("--qpa_start_iter", type=int, default=5000)
    parser.add_argument("--qpa_warmup_iters", type=int, default=15000)
    parser.add_argument("--qpa_max_weight", type=float, default=0.12)
    parser.add_argument("--qpa_ramp_schedule", type=str, default="cosine", choices=("cosine", "linear"))
    parser.add_argument("--apply_qpa_to_labeled", type=int, default=0, choices=(0, 1))
    parser.add_argument("--qpa_proto_reg", type=float, default=0.0010)
    parser.add_argument("--qpa_lr_mult", type=float, default=0.05)
    parser.add_argument("--use_pr", type=int, default=1, choices=(0, 1))
    parser.add_argument("--pr_start_iter", type=int, default=6000)
    parser.add_argument("--pr_warmup_iters", type=int, default=12000)
    parser.add_argument("--pr_weight", type=float, default=0.06)
    parser.add_argument("--pr_lambda1", type=float, default=0.10)
    parser.add_argument("--pr_lambda2", type=float, default=0.05)
    parser.add_argument("--pr_lambda3", type=float, default=0.05)
    parser.add_argument("--pr_beta", type=float, default=0.5)
    parser.add_argument("--pr_sep_margin", type=float, default=0.10)
    parser.add_argument("--pr_num_regions", type=int, default=4)
    parser.add_argument("--apply_pr_to_labeled", type=int, default=0, choices=(0, 1))
    parser.add_argument("--pr_lr_mult", type=float, default=0.05)
    parser.add_argument("--boundary_weight", type=float, default=0.02)
    parser.add_argument("--boundary_warmup_iters", type=int, default=3000)
    parser.add_argument("--supervised_dice_ratio", type=float, default=0.5)
    parser.add_argument(
        "--gap_weight", type=float, default=0.0,
        help="Maximum weight of one-sided difficult-class gap supervision; 0 disables it.",
    )
    parser.add_argument(
        "--gap_mode", type=str, default="fixed", choices=("fixed", "online", "agent"),
        help="fixed IDs, online EMA discovery, or an RL GapAgent over online class state.",
    )
    parser.add_argument(
        "--gap_margin", type=float, default=0.10,
        help="Allowed easy-minus-hard soft-Dice margin before the gap loss activates.",
    )
    parser.add_argument(
        "--gap_hard_class_ids", type=str, default="2,6,8",
        help="Comma-separated Synapse IDs for Gallbladder, Pancreas, and Stomach.",
    )
    parser.add_argument("--gap_start_iter", type=int, default=3000)
    parser.add_argument("--gap_warmup_iters", type=int, default=3000)
    parser.add_argument(
        "--gap_ramp_schedule", type=str, default="cosine", choices=("cosine", "linear")
    )
    parser.add_argument("--gap_ema_decay", type=float, default=0.95)
    parser.add_argument("--gap_var_ema_decay", type=float, default=0.90)
    parser.add_argument("--gap_bottom_k", type=int, default=3)
    parser.add_argument("--gap_top_k", type=int, default=3)
    parser.add_argument("--gap_min_observations", type=int, default=20)
    parser.add_argument("--gap_discovery_interval", type=int, default=250)
    parser.add_argument("--gap_temperature", type=float, default=0.05)
    parser.add_argument("--gap_class_weight_cap", type=float, default=2.0)
    parser.add_argument("--gap_agent_hidden", type=int, default=32)
    parser.add_argument("--gap_agent_lr", type=float, default=1e-3)
    parser.add_argument("--gap_agent_std", type=float, default=0.15)
    parser.add_argument("--gap_agent_easy_penalty", type=float, default=1.0)
    parser.add_argument("--gap_agent_action_penalty", type=float, default=0.01)
    parser.add_argument("--gap_agent_entropy", type=float, default=1e-3)
    parser.add_argument("--use_freq_class_weights", type=int, default=1, choices=(0, 1))
    parser.add_argument("--eval_on_ema", type=int, default=0, choices=(0, 1))
    parser.add_argument(
        "--eval_both_student_teacher",
        type=int,
        default=0,
        choices=(0, 1),
        help="At each periodic test point, report student and EMA-teacher metrics separately.",
    )
    parser.add_argument("--grad_clip", type=float, default=0.0)
    parser.add_argument("--consistency_mask_scale", type=int, default=0, choices=(0, 1))
    parser.add_argument("--rollback_drop", type=float, default=0.0)
    parser.add_argument("--rollback_cooldown", type=int, default=500)
    parser.add_argument("--rollback_lr_scale", type=float, default=0.5)
    parser.add_argument(
        "--eval_interval",
        type=int,
        default=100,
        help="Run validation every N iterations in validation_best mode (default 100).",
    )
    parser.add_argument(
        "--test_eval_interval",
        type=int,
        default=0,
        help="Also evaluate the independent test set every N iterations; 0 disables periodic test monitoring.",
    )
    parser.add_argument(
        "--save_periodic_ckpt",
        type=int,
        default=1,
        choices=(0, 1),
        help="Save complete periodic training states for reproducible evaluation.",
    )
    parser.add_argument(
        "--save_ckpt_interval",
        type=int,
        default=500,
        help="Save student checkpoint every N iters when save_periodic_ckpt=1 (default 500).",
    )
    g = parser.add_argument_group("TAPE")
    g.add_argument("--tape", type=int, default=1, choices=(0, 1), help="0 = original prototype trainer")
    g.add_argument("--tape_beta", type=float, default=0.3, help="constant prior weight; 0 removes the floor")
    g.add_argument("--tape_beta_mode", type=str, default="floor_adaptive", choices=("const", "adaptive", "floor_adaptive"),
                   help="floor_adaptive keeps beta as a lower bound and increases text weight with cosine agreement")
    g.add_argument("--tape_init", type=str, default="text", choices=("text", "centroid"),
                   help="softmax-weighted text prototype initialization, or the original visual-centroid start")
    g.add_argument("--tape_init_temperature", type=float, default=0.07)
    g.add_argument("--tape_isolate", type=int, default=1, choices=(0, 1),
                   help="1 = stop-gradient on every unlabeled path (T2); 0 = negative control")
    g.add_argument("--tape_anchor_file", type=str, default="anchors_synapse_medcpt.pt")
    g.add_argument("--tape_anchor_source", type=str, default="text", choices=("text", "learned", "random"))
    g.add_argument("--tape_anchor_gamma", type=float, default=-1.0, help="mix anchors with noise to this cosine; <0 = off")
    g.add_argument("--tape_anchor_permute", type=int, default=0, choices=(0, 1))
    g.add_argument("--tape_T", type=float, default=0.1)
    g.add_argument("--tape_lambda", type=float, default=0.5)
    g.add_argument("--tape_eta", type=float, default=0.1)
    g.add_argument("--tape_momentum", type=float, default=0.99)
    g.add_argument("--tape_start_iter", type=int, default=1000)
    g.add_argument("--tape_lr_mult", type=float, default=0.1)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_train_args(argv)
    env_root = os.environ.get("SSL4MIS_DATA_ROOT", "").strip()
    argv_list = sys.argv[1:] if argv is None else list(argv)
    if env_root and not any(a == "--root_path" or a.startswith("--root_path=") for a in argv_list):
        args.root_path = env_root
    run_training(args)


if __name__ == "__main__":
    main()

