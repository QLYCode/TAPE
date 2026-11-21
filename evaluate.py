#!/usr/bin/env python3
"""Evaluate a TAPE student or EMA teacher from a complete checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from tape.core import TAPEAnchors, TAPEEvalNet, TAPEPrototypes
from tape.models import build_model
from train import SynapseVolumeTestDataset, evaluate, forward_encoder_skips, single_sample_collate


CLASS_NAMES = (
    "aorta",
    "gallbladder",
    "left_kidney",
    "right_kidney",
    "liver",
    "pancreas",
    "spleen",
    "stomach",
)


def build_tape_wrapper(model, checkpoint, arguments):
    anchor_state = checkpoint.get("tape_anchors")
    prototype_state = checkpoint.get("tape_protos")
    tape_state = checkpoint.get("tape_state", {})
    if not anchor_state or not prototype_state:
        return model

    base = anchor_state["base"]
    semantic_dim = anchor_state["W.weight"].shape[0]
    prototype_dim = anchor_state["to_proto.weight"].shape[0]
    anchors = TAPEAnchors(base, semantic_dim, prototype_dim)
    anchors.load_state_dict(anchor_state, strict=True)

    train_arguments = checkpoint.get("args", {})
    prototypes = TAPEPrototypes(
        num_classes=base.shape[0],
        dim=prototype_dim,
        beta=float(train_arguments.get("tape_beta", arguments.tape_beta)),
        beta_mode=train_arguments.get("tape_beta_mode", "floor_adaptive"),
        momentum=float(train_arguments.get("tape_momentum", 0.99)),
        temperature=float(train_arguments.get("tape_T", 0.1)),
        init_mode=train_arguments.get("tape_init", "text"),
    )
    prototypes.load_state_dict(prototype_state, strict=True)
    return TAPEEvalNet(
        model,
        forward_encoder_skips,
        anchors,
        prototypes,
        float(train_arguments.get("tape_lambda", arguments.tape_lambda)),
        tape_state,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--role", choices=("model", "ema_model"), default="ema_model")
    parser.add_argument("--backbone", choices=("umamba", "unet"), default="umamba")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--input-size", type=int, default=224)
    parser.add_argument("--num-classes", type=int, default=9)
    parser.add_argument("--tape-beta", type=float, default=0.1)
    parser.add_argument("--tape-lambda", type=float, default=0.1)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()

    device = torch.device(arguments.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    checkpoint = torch.load(arguments.checkpoint, map_location="cpu")
    if arguments.role not in checkpoint:
        raise KeyError(f"{arguments.checkpoint} has no {arguments.role!r} state")

    model = build_model(arguments.backbone, 1, arguments.num_classes)
    model.load_state_dict(checkpoint[arguments.role], strict=True)
    model = build_tape_wrapper(model, checkpoint, arguments).to(device)

    dataset = SynapseVolumeTestDataset(str(arguments.data_dir))
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0, collate_fn=single_sample_collate)
    macro, per_class, asd, _ = evaluate(
        model,
        loader,
        device,
        arguments.num_classes,
        ignore_background=True,
        use_amp=device.type == "cuda",
        input_size=arguments.input_size,
    )
    result = {
        "checkpoint": str(arguments.checkpoint),
        "role": arguments.role,
        "macro_dsc": float(macro),
        "per_class_dsc": dict(zip(CLASS_NAMES, map(float, per_class))),
        "per_class_asd": dict(zip(CLASS_NAMES, map(float, asd))),
    }
    print(json.dumps(result, indent=2))
    if arguments.output:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

