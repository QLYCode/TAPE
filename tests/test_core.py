import torch

from tape.core import TAPEAnchors, TAPEPrototypes


def test_tape_prototypes_are_normalized():
    base = torch.randn(4, 16)
    anchors = TAPEAnchors(base, sem_dim=8, proto_dim=8)
    prototypes = TAPEPrototypes(4, 8, beta=0.1, beta_mode="floor_adaptive")
    prototypes.init_from_text(anchors.proto(sg=True))
    result = prototypes.make(anchors.proto(sg=True))
    torch.testing.assert_close(result.norm(dim=-1), torch.ones(4), atol=1e-5, rtol=1e-5)


def test_floor_adaptive_weight_respects_floor():
    base = torch.randn(3, 12)
    anchors = TAPEAnchors(base, sem_dim=6, proto_dim=6)
    prototypes = TAPEPrototypes(3, 6, beta=0.2, beta_mode="floor_adaptive")
    prototypes.init_from_text(anchors.proto(sg=True))
    weights = prototypes.weight(anchors.proto(sg=True))
    assert torch.all(weights >= 0.2)
    assert torch.all(weights <= 1.0)

