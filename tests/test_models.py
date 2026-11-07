import numpy as np
import torch

from core import fusion as FU
from core.graph import pathway_adjacency, self_only_adjacency
from core.models import FusionGNN, FusionMLP, masked_weighted_bce

CLIN = 14


def _inputs(B=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, CLIN, generator=g), torch.randn(B, 1280, generator=g)


def test_output_shapes():
    xc, xr = _inputs()
    for m in (FusionMLP(CLIN), FusionGNN(CLIN, pathway_adjacency())):
        m.eval()
        assert m(xc, xr).shape == (8, 3)


def test_placeholder_path_works_without_image():
    xc, xr = _inputs()
    m = FusionGNN(CLIN, pathway_adjacency()).eval()
    out = m(xc, None)
    assert out.shape == (8, 3) and torch.isfinite(out).all()
    # no image == every image masked out
    assert torch.allclose(out, m(xc, xr, has_r=torch.zeros(8, dtype=torch.bool)), atol=1e-6)
    assert not torch.allclose(out, m(xc, xr))  # a real image changes the output


def test_missing_clinical_uses_placeholder():
    xc, xr = _inputs()
    m = FusionGNN(CLIN, pathway_adjacency()).eval()
    a = m(xc, xr, has_c=torch.zeros(8, dtype=torch.bool))
    b = m(xc * 100, xr, has_c=torch.zeros(8, dtype=torch.bool))
    assert torch.allclose(a, b, atol=1e-6)  # clinical values are ignored


def test_edge_masking_changes_output():
    xc, xr = _inputs()
    m = FusionGNN(CLIN, pathway_adjacency()).eval()
    base = m(xc, xr)
    A2 = m.A.clone()
    A2[1, 2] = 0  # drop DM->CKD
    out = m(xc, xr, adjacency=A2)
    assert not torch.allclose(base[:, 2], out[:, 2])  # CKD logit changes
    assert torch.allclose(base[:, 1], out[:, 1], atol=1e-6)  # DM has no incoming edges


def test_no_message_flows_when_A_is_zero():
    xc, xr = _inputs()
    m = FusionGNN(CLIN, self_only_adjacency()).eval()
    base = m(xc, xr)
    with torch.no_grad():
        for w in m.W_m:
            w.weight.add_(torch.randn_like(w.weight))  # scramble the message weights
    assert torch.allclose(base, m(xc, xr), atol=1e-6)  # only W_s acts
    mp = FusionGNN(CLIN, pathway_adjacency()).eval()
    b2 = mp(xc, xr)
    with torch.no_grad():
        for w in mp.W_m:
            w.weight.add_(torch.randn_like(w.weight))
    assert not torch.allclose(b2, mp(xc, xr))  # with edges, message weights matter


def test_edge_influence_has_four_edges_and_zero_for_disconnected():
    xc, xr = _inputs()
    m = FusionGNN(CLIN, pathway_adjacency()).eval()
    inf = m.edge_influence(xc, xr)
    assert set(inf) == {("DM", "CKD"), ("DM", "CVD"), ("CKD", "CVD"), ("CVD", "CKD")}
    assert all(v.shape == (8,) and v.abs().sum() > 0 for v in inf.values())


def test_modality_dropout_never_drops_both():
    xc, xr = _inputs(2000)
    m = FusionGNN(CLIN, pathway_adjacency()).train()
    m.phi[2].p = 0.0  # disable ordinary dropout so only modality dropout acts
    out = m.fuse(xc, xr, p_drop_c=0.5, p_drop_r=0.5)  # every row drops exactly one modality
    m.eval()
    only_c = m.fuse(xc, xr, has_r=torch.zeros(2000, dtype=torch.bool))
    only_r = m.fuse(xc, xr, has_c=torch.zeros(2000, dtype=torch.bool))
    both_missing = m.fuse(xc, xr, has_c=torch.zeros(2000, dtype=torch.bool), has_r=torch.zeros(2000, dtype=torch.bool))
    match_c = (out - only_c).abs().sum(1) < 1e-5
    match_r = (out - only_r).abs().sum(1) < 1e-5
    match_none = (out - both_missing).abs().sum(1) < 1e-5
    assert (match_c | match_r).all() and not match_none.any()
    assert 0.35 < match_c.float().mean() < 0.65


def test_masked_loss_ignores_missing_labels():
    logits = torch.zeros(4, 3)
    y = torch.tensor([[1., 0., float("nan")]] * 4)
    mask = (~torch.isnan(y)).float()
    loss = masked_weighted_bce(logits, y, mask, torch.ones(3))
    assert torch.isfinite(loss) and abs(loss.item() - 0.6931) < 1e-3


def test_train_run_smoke_all_variants():
    """Tiny synthetic data: every variant trains and returns the right shapes (plumbing only)."""
    r = np.random.default_rng(0)
    def split(n):
        xc = torch.tensor(r.normal(size=(n, CLIN)), dtype=torch.float32)
        y = (xc[:, :3] + torch.tensor(r.normal(size=(n, 3)), dtype=torch.float32) > 0).float()
        y[::7, 2] = float("nan")
        return {"x_c": xc, "x_r": torch.tensor(r.normal(size=(n, 1280)), dtype=torch.float32), "y": y}
    data = {"train": split(300), "val": split(100), "test": split(100)}
    fcfg = {"d": 16, "dropout": 0.2, "lr": 1e-3, "weight_decay": 1e-4, "batch_size": 64, "max_epochs": 3,
            "patience": 2, "p_drop_image": 0.2, "p_drop_clinical": 0.1}
    for v in FU.VARIANTS:
        out = FU.train_run(v, 1, data, fcfg)
        assert out["test_logits"].shape == (100, 3) and np.isfinite(out["best_val_auroc"])
