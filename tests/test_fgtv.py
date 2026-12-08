import torch

from timm.optim import FgTV, create_optimizer_v2
from timm.optim.fgtv import fgtv_alpha


def test_alpha_schedule_endpoints_and_monotonicity():
    assert abs(fgtv_alpha(0, 100) - 1.0) < 1e-6
    assert abs(fgtv_alpha(100, 100) - 0.1) < 1e-6
    values = [fgtv_alpha(t, 100) for t in range(101)]
    assert all(values[i] >= values[i + 1] - 1e-12 for i in range(100))


def test_alpha_requires_total_steps():
    try:
        fgtv_alpha(1, None)
    except ValueError:
        return
    raise AssertionError('fgtv_alpha should reject a missing total_steps')


def test_step_updates_matrix_and_vector_params():
    torch.manual_seed(0)
    weight = torch.nn.Parameter(torch.randn(16, 32))
    bias = torch.nn.Parameter(torch.randn(32))
    optimizer = FgTV([weight, bias], lr=1e-3, weight_decay=0.01, total_steps=10)

    weight_before = weight.detach().clone()
    bias_before = bias.detach().clone()
    for _ in range(3):
        weight.grad = torch.randn_like(weight)
        bias.grad = torch.randn_like(bias)
        optimizer.step()
        optimizer.zero_grad()

    assert not torch.equal(weight_before, weight)
    assert not torch.equal(bias_before, bias)
    assert optimizer.get_alpha() is not None


def test_factory_registration():
    model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.LayerNorm(16))
    optimizer = create_optimizer_v2(model, 'fgtv', lr=1e-3, weight_decay=0.05, total_steps=10)
    assert isinstance(optimizer, FgTV)
    assert optimizer.defaults['betas'] == (0.95, 0.999)
