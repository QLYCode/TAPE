"""Precompute frozen text anchors E(q_c) for Synapse with MedCPT.

  python tools/make_text_anchors.py --out anchors_synapse_medcpt.pt

Class order = build_synapse_class_names() in the trainer:
  background, aorta, gallbladder, left_kidney, right_kidney, liver, pancreas, spleen, stomach
The descriptions below are written for this repo (location, shape, neighbours) and can be edited; keep one per class.
Needs `pip install transformers torch` and access to the Hugging Face hub (ncbi/MedCPT-Query-Encoder).
"""
import argparse

import torch

DESCRIPTIONS = [
    "background: tissue and air in an abdominal CT slice outside the eight target organs",
    "aorta: the large tubular artery running down in front of the spine, round in axial slices, left of the inferior vena cava",
    "gallbladder: a small pear-shaped sac under the liver, low-density fluid, next to the right lobe of the liver",
    "left kidney: a bean-shaped organ on the left side of the spine behind the peritoneum, below the spleen and stomach",
    "right kidney: a bean-shaped organ on the right side of the spine behind the peritoneum, below the liver",
    "liver: the largest abdominal organ, in the right upper abdomen below the diaphragm, homogeneous soft tissue",
    "pancreas: an elongated soft-tissue gland behind the stomach, crossing the spine in front of the splenic vein",
    "spleen: a crescent-shaped organ in the left upper abdomen, beside the stomach and above the left kidney",
    "stomach: a hollow organ in the left upper abdomen below the diaphragm, with a thick wall and gas or fluid inside",
]
NAMES = ["background", "aorta", "gallbladder", "left_kidney", "right_kidney", "liver", "pancreas", "spleen", "stomach"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="anchors_synapse_medcpt.pt")
    ap.add_argument("--model", default="ncbi/MedCPT-Query-Encoder")
    ap.add_argument("--max_length", type=int, default=64)
    args = ap.parse_args()

    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    enc = AutoModel.from_pretrained(args.model).eval()
    with torch.no_grad():
        batch = tok(DESCRIPTIONS, truncation=True, padding=True, return_tensors="pt", max_length=args.max_length)
        emb = enc(**batch).last_hidden_state[:, 0, :]  # [CLS] embedding, as in the MedCPT usage example
    torch.save({"anchors": emb.float().cpu(), "names": NAMES, "descriptions": DESCRIPTIONS, "model": args.model}, args.out)
    print("saved", args.out, tuple(emb.shape))


if __name__ == "__main__":
    main()

