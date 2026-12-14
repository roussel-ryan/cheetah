import pytest
import torch

import cheetah


@pytest.mark.parametrize("strength", [0.0, 1.5, -1.5])
def test_exact_solenoid_split_and_gradients(strength, tmp_path):
    """Keep nonlinear transport differentiable, sliceable and serializable."""
    k = torch.tensor(strength, dtype=torch.float64, requires_grad=True)
    element = cheetah.Solenoid(
        length=torch.tensor(0.2, dtype=torch.float64),
        k=k,
        tracking_method="drift_kick_drift",
        name="sol",
    )
    particles = torch.tensor(
        [[1e-3, 2e-3, -3e-3, -1e-3, 2e-3, -0.01, 1.0]],
        dtype=torch.float64,
    )
    beam = cheetah.ParticleBeam(particles=particles, energy=torch.tensor(6e6).double())
    result = element(beam)
    split = cheetah.Segment(element.split(torch.tensor(0.1)))(beam)
    torch.testing.assert_close(
        result.particles, split.particles, atol=1e-14, rtol=1e-12
    )
    if strength == 0.0:
        drift = cheetah.Drift(length=element.length, tracking_method="drift_kick_drift")
        torch.testing.assert_close(result.particles, drift(beam).particles)
    result.x.sum().backward()
    assert torch.isfinite(k.grad)
    assert k.grad.abs() > 0.0
    path = tmp_path / "solenoid.json"
    cheetah.Segment([element]).to_lattice_json(str(path))
    restored = cheetah.Segment.from_lattice_json(str(path), dtype=torch.float64)
    torch.testing.assert_close(result.particles, restored(beam).particles)
    torch.testing.assert_close(beam.particles, particles)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_nonlinear_solenoid_vectorisation(device):
    """Batched strengths and offsets must agree with independent particle tracking."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    kwargs = {"device": device, "dtype": torch.float64}
    strengths = torch.tensor([0.0, 1.5, -1.5], **kwargs)
    offsets = torch.tensor([[0.0, 0.0], [1e-4, -2e-4], [-1e-4, 2e-4]], **kwargs)
    element = cheetah.Solenoid(
        length=torch.tensor(0.2, **kwargs),
        k=strengths,
        misalignment=offsets,
        tracking_method="drift_kick_drift",
    )
    beam = cheetah.ParticleBeam(
        particles=torch.tensor([[1e-3, 2e-3, -3e-3, 1e-3, 2e-3, 0.01, 1.0]], **kwargs),
        energy=torch.tensor(6e6, **kwargs),
        **kwargs,
    )
    batched = element(beam)
    for i in range(len(strengths)):
        scalar = cheetah.Solenoid(
            length=element.length,
            k=strengths[i],
            misalignment=offsets[i],
            tracking_method="drift_kick_drift",
        )
        torch.testing.assert_close(batched.particles[i], scalar(beam).particles)
