"""Independent particle-sum checks for longitudinal CIC/FFT wake tracking."""

import math

import pytest
import torch

from cheetah import Cavity, Dipole, Marker, ParameterBeam, ParticleBeam, Segment
from cheetah.utils.wakefields import (
    longitudinal_wake_potential,
    track_longitudinal_wake,
)


def test_causal_modes_against_particle_sum():
    """Resolve head/tail ordering, damping, phase, self wake and FFT padding."""
    positions = torch.tensor([0.0, 0.001, 0.003, 0.002], dtype=torch.float64)
    charges = torch.tensor([1.0, 2.0, 4.0, 3.0], dtype=torch.float64) * 1e-12
    modes = torch.tensor(
        [[2e14, 800.0, 300.0, 0.25], [1e14, 250.0, 900.0, 0.1]],
        dtype=torch.float64,
    )
    separation = positions[:, None] - positions[None, :]
    expected = torch.zeros_like(separation)
    for amplitude, damping, wave_number, phase in modes:
        expected += (
            amplitude
            * torch.exp(-damping * separation.clamp_min(0.0))
            * (2.0 * math.pi * phase - wave_number * separation).sin()
        )
    expected *= (separation > 0.0) + 0.5 * (separation == 0.0)
    # These particles lie exactly on nodes; the convolution has no binning error
    actual = longitudinal_wake_potential(positions, charges, modes, num_bins=3075)
    torch.testing.assert_close(actual, expected @ charges, rtol=1e-12, atol=1e-10)


def test_vectorised_wake_gradients():
    """Compare vectorised scans with scalar calls and finite-difference gradients."""
    positions = torch.tensor(
        [0.0, 0.00071, 0.00183, 0.003], dtype=torch.float64, requires_grad=True
    )
    charges = torch.full((4,), 1e-12, dtype=torch.float64, requires_grad=True)
    modes = torch.tensor(
        [[[2e14, 800.0, 300.0, 0.25]], [[1e14, 200.0, 500.0, 0.2]]],
        dtype=torch.float64,
        requires_grad=True,
    )
    actual = longitudinal_wake_potential(positions, charges, modes, 128)
    for index in range(2):
        torch.testing.assert_close(
            actual[index],
            longitudinal_wake_potential(positions, charges, modes[index], 128),
        )
    assert torch.autograd.gradcheck(
        lambda position, mode: longitudinal_wake_potential(
            position, charges, mode, 128
        ),
        (positions, modes),
        eps=1e-8,
        atol=1e-3,
        rtol=1e-3,
    )
    actual.sum().backward()
    assert torch.isfinite(charges.grad).all()
    assert torch.count_nonzero(charges.grad) == 4


def test_thin_kick_losses_coincident_particles_and_zero_charge():
    """Keep input/reference intact and exclude lost particles from the source."""
    particles = torch.zeros((3, 7), dtype=torch.float64)
    particles[:, 6] = 1.0
    beam = ParticleBeam(
        particles=particles,
        energy=torch.tensor(1e8, dtype=torch.float64),
        particle_charges=torch.tensor([1e-12, 2e-12, 3e-12], dtype=torch.float64),
        survival_probabilities=torch.tensor([1.0, 0.0, 1.0], dtype=torch.float64),
    )
    modes = torch.tensor([[2e14, 0.0, 0.0, 0.25]], dtype=torch.float64)
    outgoing = track_longitudinal_wake(beam, modes, 128)
    momentum = (beam.energy.square() - beam.species.mass_eV.square()).sqrt()
    torch.testing.assert_close(outgoing.p * momentum, torch.full((3,), -400.0).double())
    torch.testing.assert_close(outgoing.energy, beam.energy, rtol=0.0, atol=0.0)
    assert torch.equal(beam.particles, particles)
    beam.particle_charges.zero_()
    torch.testing.assert_close(
        track_longitudinal_wake(beam, modes, 128).particles,
        particles,
        rtol=0.0,
        atol=0.0,
    )


@pytest.mark.parametrize("num_bins", [1, True, 4.5])
def test_invalid_grid(num_bins):
    """Reject invalid grids before charge deposition."""
    with pytest.raises(ValueError, match="num_bins"):
        longitudinal_wake_potential(
            torch.zeros(2), torch.ones(2), torch.zeros((1, 4)), num_bins
        )


def test_broadcast_reference_energy_and_charge_scaling():
    """Allow energy scans without pre-expanding the particle or mode tensors."""
    particles = torch.zeros((3, 7), dtype=torch.float64)
    particles[:, 6] = 1.0
    beam = ParticleBeam(
        particles=particles,
        energy=torch.tensor([1e8, 2e8], dtype=torch.float64),
        particle_charges=torch.full((3,), 1e-12, dtype=torch.float64),
    )
    modes = torch.tensor([[2e14, 0.0, 0.0, 0.25]], dtype=torch.float64)
    first = track_longitudinal_wake(beam, modes, 128)
    beam.particle_charges *= 2
    second = track_longitudinal_wake(beam, modes, 128)
    momentum = (beam.energy.square() - beam.species.mass_eV.square()).sqrt()
    torch.testing.assert_close(
        first.p * momentum[:, None], torch.full((2, 3), -300.0).double()
    )
    torch.testing.assert_close(second.p, 2 * first.p)


def test_bmad_wake_broadcast_reference_energy():
    """Bmad coordinate conversion must expand particles for an energy scan."""
    beam = wake_beam()
    energies = torch.tensor([1e8, 2e8], dtype=torch.float64)
    batched = ParticleBeam(beam.particles, energies, beam.particle_charges)
    modes = torch.tensor([[2e14, 800.0, 0.0, 0.25]], dtype=torch.float64)
    output = track_longitudinal_wake(batched, modes, 128, convention="bmad")
    expected = torch.stack(
        [
            track_longitudinal_wake(
                ParticleBeam(beam.particles, energy, beam.particle_charges),
                modes,
                128,
                convention="bmad",
            ).particles
            for energy in energies
        ]
    )
    torch.testing.assert_close(output.particles, expected, atol=0.0, rtol=0.0)


def test_wake_grid_refinement():
    """Refining non-node-aligned particles approaches the causal particle sum."""
    positions = torch.tensor([0.0, 0.0007123, 0.002], dtype=torch.float64)
    charges = torch.full((3,), 1e-12, dtype=torch.float64)
    modes = torch.tensor([[2e14, 2000.0, 0.0, 0.25]], dtype=torch.float64)
    separation = positions[:, None] - positions[None, :]
    expected = (
        2e14
        * torch.exp(-2000.0 * separation.clamp_min(0.0))
        * ((separation > 0.0) + 0.5 * (separation == 0.0))
    ) @ charges
    coarse = longitudinal_wake_potential(positions, charges, modes, 128)
    fine = longitudinal_wake_potential(positions, charges, modes, 8192)
    assert torch.linalg.vector_norm(fine - expected) < (
        0.05 * torch.linalg.vector_norm(coarse - expected)
    )
    torch.testing.assert_close(fine, expected, rtol=2e-4, atol=0.0)


def wake_cavity(convention="energy"):
    """Create a small nonlinear cavity with length-scaled, serializable wakes."""
    return Cavity(
        length=torch.tensor(0.8, dtype=torch.float64),
        voltage=torch.tensor(1e7, dtype=torch.float64),
        frequency=torch.tensor(2.856e9, dtype=torch.float64),
        phase=torch.tensor(13.0, dtype=torch.float64),
        cavity_type="traveling_wave",
        tracking_method="drift_kick_drift",
        num_steps=8,
        wake=True,
        wake_modes=torch.tensor([[2e14, 800.0, 0.0, 0.25]], dtype=torch.float64),
        wake_scale_with_length=True,
        wake_num_bins=128,
        wake_convention=convention,
        wake_z_max=torch.tensor(0.01, dtype=torch.float64),
        name="cavity",
    )


def wake_beam():
    """Create a quiet bunch with finite longitudinal extent for wake/CSR tests."""
    particles = torch.zeros((16, 7), dtype=torch.float64)
    particles[:, 6] = 1.0
    particles[:, 4] = torch.linspace(-1e-3, 1e-3, 16, dtype=torch.float64)
    return ParticleBeam(
        particles,
        torch.tensor(1e8, dtype=torch.float64),
        torch.full((16,), 1e-11, dtype=torch.float64),
    )


@pytest.mark.parametrize("convention", ["energy", "bmad"])
def test_cavity_wake_midpoint_slices_and_serialization(convention, tmp_path):
    """Normal, sliced and restored tracking must all apply one physical wake."""
    cavity, beam = wake_cavity(convention), wake_beam()
    rf = cavity.clone()
    rf.wake = False
    middle = rf.track_slice(beam, 0.0, 0.5, beam.energy)
    modes = cavity.wake_modes.clone()
    modes[:, 0] *= cavity.length
    expected = rf.track_slice(
        track_longitudinal_wake(middle, modes, 128, convention=convention),
        0.5,
        1.0,
        beam.energy,
    )
    output = cavity(beam)
    torch.testing.assert_close(output.particles, expected.particles)
    for bounds in ([0.0, 0.5, 1.0], [0.0, 0.13, 0.37, 0.71, 0.9, 1.0]):
        sliced = beam
        for start, end in zip(bounds, bounds[1:]):
            sliced = cavity.track_slice(sliced, start, end, beam.energy)
        torch.testing.assert_close(
            sliced.particles, output.particles, atol=1e-13, rtol=1e-10
        )
    # The enum string must not be mistaken for an element reference
    lattice = Segment([cavity, Marker(name=convention)])
    path = tmp_path / "wake.json"
    lattice.to_lattice_json(str(path))
    restored = Segment.from_lattice_json(str(path), dtype=torch.float64)
    torch.testing.assert_close(restored(beam).particles, output.particles)
    torch.testing.assert_close(lattice.clone()(beam).particles, output.particles)
    assert restored.cavity.wake_modes.dtype == torch.float64
    assert restored.to(dtype=torch.float32).cavity.wake_modes.dtype == torch.float32
    assert (output.p - rf(beam).p).abs().max() > 1e-6


def test_combined_cavity_wake_and_csr():
    """CSR slicing retains the wake, produces an interaction and keeps gradients."""
    cavity, beam = wake_cavity("bmad"), wake_beam()
    lattice = Segment([cavity])
    expected = lattice(beam)
    for points in ([], [0.17, 0.5, 0.82]):
        actual = lattice.track_with_csr(beam, 12, 3, [points])
        torch.testing.assert_close(
            actual.particles, expected.particles, atol=1e-13, rtol=1e-10
        )
    cavity.length = torch.nn.Parameter(cavity.length)
    cavity.wake_modes = torch.nn.Parameter(cavity.wake_modes)
    lattice = Segment(
        [
            Dipole(
                torch.tensor(0.3, dtype=torch.float64),
                angle=torch.tensor(0.04, dtype=torch.float64),
                tracking_method="drift_kick_drift",
            ),
            cavity,
        ]
    )
    both = lattice.track_with_csr(beam, 12, 3)
    without_csr = lattice(beam)
    cavity.wake = False
    without_wake = lattice.track_with_csr(beam, 12, 3)
    assert (both.p - without_csr.p).abs().max() > 1e-9
    assert (both.p - without_wake.p).abs().max() > 1e-6
    gradients = torch.autograd.grad(both.p.mean(), (cavity.length, cavity.wake_modes))
    assert all(
        torch.isfinite(g).all() and torch.count_nonzero(g) > 0 for g in gradients
    )


def test_wake_configuration_errors_and_disabled_compatibility():
    """Unsupported configurations must never silently drop the collective kick."""
    cavity, beam = wake_cavity(), wake_beam()
    with pytest.raises(TypeError, match="ParticleBeam"):
        cavity(ParameterBeam.from_parameters())
    with pytest.raises(ValueError, match="collective"):
        cavity.first_order_transfer_map(beam.energy, beam.species)
    cavity.wake_z_max = torch.tensor(1e-5)
    with pytest.raises(ValueError, match="z_max"):
        cavity(beam)
    cavity.wake = False
    expected = cavity(beam)
    original = Cavity(
        **{
            feature: getattr(cavity, feature)
            for feature in cavity.defining_features
            if not feature.startswith("wake")
        }
    )
    torch.testing.assert_close(
        original(beam).particles, expected.particles, rtol=0.0, atol=0.0
    )
    cavity.wake = True
    cavity.tracking_method = "cavity"
    assert not cavity.is_skippable
    with pytest.raises(ValueError, match="drift_kick_drift"):
        cavity(beam)
