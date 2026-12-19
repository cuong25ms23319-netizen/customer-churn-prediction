"""SupCon loss and the SupCon-KD student of scripts/supcon_kd.py."""

import sys
from pathlib import Path

import numpy as np
import pytest
import xgboost  # noqa: F401  before torch (macOS OpenMP)

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import supcon_kd as S  # noqa: E402


def _z(n=12, d=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.nn.functional.normalize(torch.randn(n, d, generator=g), dim=1)


def _naive(z, y, tau, w=None):
    total, anchors = 0.0, 0
    for i in range(len(z)):
        others = [a for a in range(len(z)) if a != i]
        pos = [p for p in others if y[p] == y[i]]
        if not pos:
            continue
        denom = torch.logsumexp(torch.stack([z[i] @ z[a] / tau for a in others]), 0)
        wi = torch.tensor([1.0 if w is None else float(w[i, p]) for p in pos])
        terms = torch.stack([z[i] @ z[p] / tau - denom for p in pos])
        total += -(wi * terms).sum() / wi.sum()
        anchors += 1
    return total / anchors


def test_matches_the_definition():
    z, y = _z(), torch.tensor([0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0])
    assert S.supcon_loss(z, y, 0.1).item() == pytest.approx(_naive(z, y, 0.1).item(), abs=1e-5)


def test_teacher_weights_match_the_definition_and_vanish_for_large_sigma():
    z, y = _z(), torch.tensor([0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0])
    p = torch.linspace(0.05, 0.95, len(z))
    w = S.teacher_weights(p, 0.2)
    got = S.supcon_loss(z, y, 0.1, w).item()
    assert got == pytest.approx(_naive(z, y, 0.1, w).item(), abs=1e-5)
    flat = S.supcon_loss(z, y, 0.1, S.teacher_weights(p, 1e9)).item()
    assert flat == pytest.approx(S.supcon_loss(z, y, 0.1).item(), abs=1e-5)


def test_class_balanced_is_the_mean_of_the_class_means():
    z, y = _z(), torch.tensor([0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0])
    per_class = []
    for c in (0, 1):
        only = torch.zeros(len(z), len(z))
        only[y == c] = 1.0  # keep the anchors of one class
        per_class.append(S.supcon_loss(z, y, 0.1, only).item())
    got = S.supcon_loss(z, y, 0.1, class_balanced=True).item()
    assert got == pytest.approx(np.mean(per_class), abs=1e-5)


def test_no_positive_pair_gives_a_differentiable_zero():
    z = _z(2).requires_grad_()
    loss = S.supcon_loss(z, torch.tensor([0, 1]), 0.1)
    loss.backward()
    assert loss.item() == 0.0
    assert torch.isfinite(z.grad).all()


@pytest.mark.parametrize("labels", [[1, 1, 1, 1], [0, 1, 1, 1], [0, 0, 0, 1]])
def test_edge_batches_stay_finite(labels):
    z = _z(4).requires_grad_()
    loss = S.supcon_loss(z, torch.tensor(labels), 0.05, class_balanced=True)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(z.grad).all()


def test_identical_embeddings_do_not_overflow():
    z = torch.nn.functional.normalize(torch.ones(6, 4), dim=1).requires_grad_()
    loss = S.supcon_loss(z, torch.tensor([0, 0, 1, 1, 1, 0]), 0.01)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(z.grad).all()


def test_projection_head_is_not_part_of_the_served_network(monkeypatch):
    import dl_benchmark as base

    rng = np.random.default_rng(0)
    X = rng.normal(size=(160, 10)).astype(np.float32)
    y = (X[:, 0] + rng.normal(scale=0.5, size=160) > 0.6).astype(int)
    soft = (1 / (1 + np.exp(-2 * X[:, 0]))).astype(np.float32)
    kept = {}
    real = base.build

    def build(*args):
        kept["model"] = real(*args)
        return kept["model"]

    monkeypatch.setattr(base, "build", build)
    predict, encode, info = S.fit(X[:120], soft[:120], y[:120], X[120:], y[120:], [], 3,
                                  supcon="teacher_guided", lam=0.1, tau=0.1, sigma=0.2)  # fmt: skip
    plain = real("mlp_plr", 10, [], torch)
    plain.load_state_dict(kept["model"].state_dict())  # same keys: no projection head inside
    plain.eval()
    with torch.inference_mode():
        again = plain(torch.tensor(X[120:])).double().numpy()
    np.testing.assert_array_equal(predict(X[120:]), again)
    assert encode(X[120:]).shape == (40, 256)
    assert info["loss_supcon"] > 0 and np.isfinite(info["loss_fit"])


def test_without_supcon_the_student_is_the_v5_student():
    import distill_benchmark as dist

    rng = np.random.default_rng(1)
    X = rng.normal(size=(160, 10)).astype(np.float32)
    y = (X[:, 1] > 0.5).astype(int)
    soft = (1 / (1 + np.exp(-2 * X[:, 1]))).astype(np.float32)
    args = (X[:120], soft[:120])
    ours, _enc, _info = S.fit(*args, y[:120], X[120:], y[120:], [], 5)
    theirs = dist.fit_student(*args, X[120:], y[120:], [], 5)
    np.testing.assert_array_equal(ours(X[120:]), theirs(X[120:]))
