"""Tether core: external anchors, tethered prototypes, and the glue used by the Synapse trainer.

Paper objects
  a_c = W E(q_c)                       external anchor (E frozen, precomputed; W learned)
  P_c = norm((1-beta) V_c + beta a_c)  tethered prototype
  T1  beta is a constant (no dependence on any model state)
  floor_adaptive  beta is a lower bound; the remaining weight follows text/visual agreement
  T2  W receives gradients only from labeled paths (sg on every unlabeled path)

Ablation switches (all in TetherAnchors / TetherPrototypes):
  beta = 0                 no floor (the prior is not mixed into P_c)
  beta_mode = "adaptive"   beta * clamp(cos(V_c, a_c), 0, 1): negative control for T1
  beta_mode = "floor_adaptive"  beta + (1-beta) * clamp(cos(V_c, a_c), 0, 1)
  isolate = False          no stop-gradient on unlabeled paths: negative control for T2
  source = "learned"       endogenous prior (trainable table, gradient from every path)
  source = "random"        fixed non-semantic prior
  permute = True           class-permuted prior
  noise_gamma = g          clean anchors mixed with noise to cosine g
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TetherAnchors(nn.Module):
    """a_c = W E(q_c). `sem(sg)` is the d-dimensional prior used by SCT/PASE/QPA/PR; `proto(sg)` lives in the
    prototype space. With sg=True every parameter is treated as constant, so unlabeled paths cannot move W (T2)."""

    def __init__(
        self,
        base: torch.Tensor,  # [K, D] precomputed frozen text embeddings (ignored when source != "text")
        sem_dim: int,
        proto_dim: int,
        source: str = "text",
        noise_gamma: float = -1.0,
        permute: bool = False,
        seed: int = 0,
    ):
        super().__init__()
        if source not in ("text", "learned", "random"):
            raise ValueError(f"source must be text|learned|random, got {source!r}")
        self.source = source
        k, d = base.shape
        g = torch.Generator().manual_seed(int(seed))
        x = F.normalize(base.float(), dim=-1)
        if source in ("random", "learned"):
            # non-semantic init: "random" keeps it fixed, "learned" trains it from scratch (endogenous prior)
            x = F.normalize(torch.randn(k, d, generator=g), dim=-1)
        if permute:
            perm = torch.randperm(k, generator=g)
            if torch.equal(perm, torch.arange(k)):
                perm = torch.roll(perm, 1)
            x = x[perm]
        if 0.0 <= noise_gamma < 1.0:
            noise = F.normalize(torch.randn(k, d, generator=g), dim=-1)
            x = F.normalize(noise_gamma * x + (1.0 - noise_gamma ** 2) ** 0.5 * noise, dim=-1)
        if source == "learned":
            self.table = nn.Parameter(x.clone())
            self.register_buffer("base", x.clone(), persistent=False)
        else:
            self.register_buffer("base", x)
            self.table = None
        self.W = nn.Linear(d, sem_dim, bias=False)
        self.to_proto = nn.Linear(sem_dim, proto_dim, bias=False)

    def _x(self) -> torch.Tensor:
        return self.table if self.table is not None else self.base

    def sem(self, sg: bool) -> torch.Tensor:
        a = self.W(self._x())
        return a.detach() if (sg and self.source != "learned") else a

    def proto(self, sg: bool) -> torch.Tensor:
        a = self.W(self._x())
        if sg and self.source != "learned":
            return F.linear(a.detach(), self.to_proto.weight.detach())
        return self.to_proto(a)


class AnchorQueryEncoder(nn.Module):
    """Drop-in for QPA's TextPromptEncoder: returns the anchors instead of a learned prompt table."""

    def __init__(self, anchors: TetherAnchors, isolate: bool):
        super().__init__()
        self._ref = [anchors]  # a list keeps the module out of this module's parameter tree
        self.isolate = bool(isolate)

    def forward(self, class_ids: torch.Tensor, modality_ids: torch.Tensor) -> torch.Tensor:
        return self._ref[0].sem(sg=self.isolate)


class TetherPrototypes(nn.Module):
    """Running visual centroids V_c (from labeled ground truth and confident teacher pixels, EMA) and the
    tethered prototype P_c. V_c is a buffer: it never carries gradients."""

    def __init__(self, num_classes: int, dim: int, beta: float, beta_mode: str = "floor_adaptive",
                 momentum: float = 0.99, temperature: float = 0.1, init_mode: str = "text",
                 init_temperature: float = 0.07):
        super().__init__()
        if beta_mode not in ("const", "adaptive", "floor_adaptive"):
            raise ValueError(beta_mode)
        if init_mode not in ("text", "centroid"):
            raise ValueError(init_mode)
        self.k, self.dim = int(num_classes), int(dim)
        self.beta = float(beta)
        self.beta_mode = beta_mode
        self.init_mode = init_mode
        self.init_temperature = float(init_temperature)
        self.momentum = float(momentum)
        self.T = float(temperature)
        self.register_buffer("V", torch.zeros(self.k, self.dim))
        self.register_buffer("seen", torch.zeros(self.k))

    @torch.no_grad()
    def init_from_text(self, text_proto: torch.Tensor) -> None:
        """Initialize visual prototypes from a softmax-weighted text prototype bank.

        Each class text vector attends over the class text bank, then the weighted
        vectors initialize V. The EMA updates replace this semantic initialization
        with image evidence during training.
        """
        if self.init_mode != "text":
            return
        if text_proto.shape != self.V.shape:
            raise ValueError(f"text prototypes must have shape {tuple(self.V.shape)}, got {tuple(text_proto.shape)}")
        text_proto = F.normalize(text_proto.float(), dim=-1)
        sim = text_proto @ text_proto.t()
        weights = torch.softmax(sim / max(self.init_temperature, 1e-6), dim=-1)
        self.V.copy_(F.normalize(weights @ text_proto, dim=-1))
        # Mark initialized classes so the semantic prior is available before the
        # first visual centroid update; `update` then tracks visual evidence by EMA.
        self.seen.fill_(1.0)

    @torch.no_grad()
    def update(self, feat: torch.Tensor, labels: torch.Tensor) -> None:
        """feat [B,C,h,w]; labels [B,h,w] long, -1 = unusable pixel."""
        f = feat.float().permute(0, 2, 3, 1).reshape(-1, feat.shape[1])
        y = labels.reshape(-1)
        keep = y >= 0
        if not bool(keep.any()):
            return
        f, y = f[keep], y[keep]
        onehot = F.one_hot(y, self.k).float()  # [N,K]
        cnt = onehot.sum(0)
        cen = (onehot.t() @ f) / cnt.clamp(min=1.0).unsqueeze(1)
        present = cnt > 0
        first = present & (self.seen == 0)
        upd = present & ~first
        self.V[first] = cen[first]
        self.V[upd] = self.momentum * self.V[upd] + (1.0 - self.momentum) * cen[upd]
        self.seen[present] = 1.0

    def weight(self, a: torch.Tensor) -> torch.Tensor:
        """beta_c, shape [K,1]. Constant under T1; state-dependent in the negative control."""
        if self.beta_mode == "const":
            return torch.full((self.k, 1), self.beta, device=a.device, dtype=a.dtype)
        vn = F.normalize(self.V, dim=-1)
        an = F.normalize(a.detach(), dim=-1)
        rho = (vn * an).sum(-1, keepdim=True).clamp(min=0.0, max=1.0)
        if self.beta_mode == "adaptive":
            return self.beta * rho
        return self.beta + (1.0 - self.beta) * rho

    def make(self, a: torch.Tensor) -> torch.Tensor:
        """P_c = norm((1-beta) V_c + beta a_c); a [K,dim]."""
        a = a.float()
        b = self.weight(a)
        vn = F.normalize(self.V, dim=-1)
        an = F.normalize(a, dim=-1)
        return F.normalize((1.0 - b) * vn + b * an, dim=-1)

    def logits(self, feat: torch.Tensor, proto: torch.Tensor) -> torch.Tensor:
        """z_{p,c} = cos(f_p, P_c) / T,  feat [B,C,h,w] -> [B,K,h,w]."""
        fn = F.normalize(feat.float(), dim=1)
        return torch.einsum("bchw,kc->bkhw", fn, proto.float()) / self.T


class TetherEvalNet(nn.Module):
    """Evaluation wrapper: logits = decoder(encoder(x)) + lambda * z, with the same P_c as in training."""

    def __init__(self, net: nn.Module, skips_fn, anchors: TetherAnchors, protos: TetherPrototypes,
                 lam: float, state: dict):
        super().__init__()
        self.net = net
        self._skips_fn = skips_fn
        self._anchors = [anchors]
        self._protos = [protos]
        self.lam = float(lam)
        self.state = state

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = self._skips_fn(self.net, x)
        out = self.net.decoder(skips)
        if self.state.get("on", False) and bool((self._protos[0].seen > 0).any()):
            with torch.no_grad():
                p = self._protos[0].make(self._anchors[0].proto(sg=True))
                z = self._protos[0].logits(skips[-1], p)
                z = F.interpolate(z, size=out.shape[2:], mode="bilinear", align_corners=False)
            out = out + self.lam * z.to(out.dtype)
        return out
