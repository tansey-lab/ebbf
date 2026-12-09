"""FlowInference ODE solver selection (infer.method / infer.steps)."""

import pytest
import torch

from ebbf.inference.infer import FlowInference

VELOCITY = torch.tensor([0.3, -0.2])


class _ConstantField(torch.nn.Module):
    """Constant velocity, zero noise logit; counts evaluations."""

    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, tx_pos, t, **kwargs):
        self.calls += 1
        v = VELOCITY.to(tx_pos).expand(tx_pos.shape[0], 2)
        return torch.cat([v, torch.zeros_like(tx_pos[:, :1])], dim=1)


def _batch():
    g = torch.Generator().manual_seed(0)
    seqlens = torch.tensor([5, 3])
    n = int(seqlens.sum())
    return {
        "tx_xy": torch.rand(n, 2, generator=g) * 2 - 1,
        "tx_seqlens": seqlens,
        "tx_gene_idx": torch.zeros(n, dtype=torch.long),
        "tx_idx": torch.arange(n),
        "patch_center": torch.tensor([[100.0, 50.0], [10.0, 20.0]]),
    }


def _flow_inference(**kw):
    model = _ConstantField()
    fi = FlowInference(
        patch_size=20.0,
        patch_padding=5.0,
        img_resolution=8,
        model=model,
        device=torch.device("cpu"),
        **kw,
    )
    return fi, model


@pytest.mark.parametrize(
    "kw",
    [
        {},
        {"method": "rk4", "steps": 10},
        {"method": "midpoint", "steps": 4},
        {"method": "euler", "steps": 3},
    ],
)
def test_methods_integrate_constant_field_exactly(kw):
    fi, _ = _flow_inference(**kw)
    batch = _batch()
    out = fi.flow(batch)
    center = torch.repeat_interleave(batch["patch_center"], batch["tx_seqlens"], dim=0)
    expected = 0.5 * fi.patch_size * (batch["tx_xy"] + VELOCITY) + center
    torch.testing.assert_close(out["tx_pos"], expected)
    torch.testing.assert_close(out["tx_noise_prob"], torch.full((2, 8), 0.5))


@pytest.mark.parametrize(
    "method,steps,per_step", [("rk4", 5, 4), ("midpoint", 10, 2), ("euler", 7, 1)]
)
def test_fixed_step_methods_use_a_fixed_number_of_evaluations(method, steps, per_step):
    fi, model = _flow_inference(method=method, steps=steps)
    fi.flow(_batch())
    ## solver evaluations plus at most two noise-head passes (t=0, t=1)
    assert per_step * steps <= model.calls <= per_step * steps + 2


@pytest.mark.parametrize(
    "kw",
    [{"method": "rk4"}, {"method": "rk4", "steps": 0}, {"steps": 10}, {"method": "nope"}],
)
def test_invalid_solver_settings_raise(kw):
    with pytest.raises(ValueError):
        _flow_inference(**kw)
