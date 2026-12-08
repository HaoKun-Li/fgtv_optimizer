import torch

from timm.optim import FgTV, create_optimizer_v2
from timm.optim.fgtv import cosine_anneal_alpha


def test_alpha_schedule_endpoints_and_monotonicity():
    assert abs(cosine_anneal_alpha(1.0, 0.1, 0, 100, k_decay=3.0).item() - 1.0) < 1e-6
    assert abs(cosine_anneal_alpha(1.0, 0.1, 100, 100, k_decay=3.0).item() - 0.1) < 1e-6
    values = [cosine_anneal_alpha(1.0, 0.1, t, 100, k_decay=3.0).item() for t in range(101)]
    assert all(values[i] >= values[i + 1] - 1e-12 for i in range(100))


def test_step_updates_matrix_and_vector_params():
    torch.manual_seed(0)
    weight = torch.nn.Parameter(torch.randn(16, 32))
    bias = torch.nn.Parameter(torch.randn(32))
    optimizer = FgTV(
        [weight, bias],
        lr=1e-3,
        weight_decay=0.01,
        momentum=0.95,
        betas=(0.9, 0.999),
        alpha_schedule='cosine',
        total_steps=10,
    )

    weight_before = weight.detach().clone()
    bias_before = bias.detach().clone()
    for _ in range(3):
        weight.grad = torch.randn_like(weight)
        bias.grad = torch.randn_like(bias)
        optimizer.step()
        optimizer.zero_grad()

    assert not torch.equal(weight_before, weight)
    assert not torch.equal(bias_before, bias)


def test_factory_registration():
    model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.LayerNorm(16))
    optimizer = create_optimizer_v2(model, 'fgtv', lr=1e-3, weight_decay=0.05, total_steps=10)
    assert isinstance(optimizer, FgTV)
    assert optimizer.defaults['alpha_schedule'] == 'cosine'
