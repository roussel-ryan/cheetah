"""Tests for the experimental pyDFCSR 1D adapter."""

import numpy as np
import pytest
import torch
from scipy.constants import elementary_charge

import cheetah
from cheetah.utils import bmadx
from cheetah.utils.pydfcsr import PyDFCSR1D

csr1d = pytest.importorskip("pyDFCSR_2D.csr1d")


@pytest.fixture
def beam():
    particles = torch.zeros(128, 7, dtype=torch.float64)
    particles[:, 4] = torch.linspace(-3e-4, 3e-4, 128, dtype=torch.float64)
    particles[:, 5] = torch.linspace(-1e-4, 2e-4, 128, dtype=torch.float64)
    particles[:, 6] = 1
    return cheetah.ParticleBeam(
        particles,
        torch.tensor(1e9, dtype=torch.float64),
        torch.full((128,), 250e-12 / 128, dtype=torch.float64),
    )


def section():
    return cheetah.Segment(
        [
            cheetah.Dipole(
                length=torch.tensor(1.0, dtype=torch.float64),
                angle=torch.tensor(0.1, dtype=torch.float64),
                tracking_method="drift_kick_drift",
            ),
            cheetah.Drift(
                length=torch.tensor(0.5, dtype=torch.float64),
                tracking_method="drift_kick_drift",
            ),
        ]
    )


def test_split_geometry_preserves_original_bend():
    adapter = PyDFCSR1D(section().elements, [[0.5], []])
    name, start, length = adapter.pieces[1]
    middle = adapter.geometry.at(start, name)
    exit = adapter.geometry.at(start + length, name)
    drift_name, drift_start, _ = adapter.pieces[2]
    after = adapter.geometry.at(drift_start + 0.25, drift_name)
    assert middle["case"] == exit["case"] == "AB"
    assert middle["phi"] == pytest.approx(0.05)
    assert exit["phi"] == pytest.approx(0.1)
    assert after["case"] == "CD"
    assert after["phim"] == pytest.approx(0.1)
    assert after["x_R"] == pytest.approx(0.025)


@pytest.mark.parametrize(
    ("index", "fraction", "position", "name"),
    [(0, 0.5, 0.5, "0"), (0, 1.0, 1.0, "0"), (1, 0.5, 1.25, "1")],
)
def test_kick_matches_upstream_line_density_and_wake(
    beam, index, fraction, position, name
):
    adapter = PyDFCSR1D(section().elements, [[], []])
    length = torch.tensor(0.25, dtype=torch.float64)
    with torch.no_grad():
        result = adapter.kick(beam, None, index, fraction, length, 32, beam.energy)
        z, pz, p0c = bmadx.cheetah_to_bmad_z_pz(
            beam.tau, beam.p, beam.energy, beam.species.mass_eV.double()
        )
        grid, width, density, derivative = csr1d.line_density(
            z.numpy(), 32, beam.particle_charges.sum().item() / elementary_charge, nsmooth=0
        )
        geometry = adapter.geometry.at(position, name)
        wake = csr1d.wake_1d(grid, width, density, derivative, geometry)
        expected_pz = pz + torch.from_numpy(
            np.interp(z.numpy(), grid, wake) * length.item() / beam.energy.item()
        )
        actual_z, actual_pz, _ = bmadx.cheetah_to_bmad_z_pz(
            result.tau, result.p, result.energy, result.species.mass_eV.double()
        )
    torch.testing.assert_close(actual_z, z, atol=1e-18, rtol=1e-12)
    torch.testing.assert_close(actual_pz, expected_pz, atol=1e-15, rtol=1e-10)
    assert (actual_pz - pz).abs().max() > 1e-8
    torch.testing.assert_close(result.particle_charges, beam.particle_charges)
    torch.testing.assert_close(result.survival_probabilities, beam.survival_probabilities)


def test_backend_is_explicit_and_retains_native_default(beam):
    lattice = section()
    with torch.no_grad():
        default = lattice.track_with_csr(beam, 32, 1)
        native = lattice.track_with_csr(beam, 32, 1, csr_model="cheetah")
        alternative = lattice.track_with_csr(beam, 32, 1, csr_model="pydfcsr_1d")
    torch.testing.assert_close(default.particles, native.particles, rtol=0, atol=0)
    assert torch.isfinite(alternative.particles).all()
    assert (alternative.p - lattice.track(beam).p).abs().max() > 1e-8


def test_backend_rejects_unsupported_inputs(beam):
    lattice = section()
    with pytest.raises(ValueError, match="torch.no_grad"):
        lattice.track_with_csr(beam, 32, 1, csr_model="pydfcsr_1d")
    beam.particle_charges[0] *= 2
    with torch.no_grad(), pytest.raises(ValueError, match="equal nonzero"):
        lattice.track_with_csr(beam, 32, 1, csr_model="pydfcsr_1d")
    with torch.no_grad(), pytest.raises(ValueError, match="Unknown CSR model"):
        lattice.track_with_csr(beam, 32, 1, csr_model="unknown")


def test_before_bend_and_zero_charge_are_unchanged(beam):
    lattice = section()
    adapter = PyDFCSR1D([lattice.elements[1], lattice.elements[0]], [[], []])
    with torch.no_grad():
        assert adapter.kick(beam, None, 0, 0.5, torch.tensor(0.1), 32, beam.energy) is beam
        beam.particle_charges[:] = 0
        assert adapter.kick(beam, None, 1, 0.5, torch.tensor(0.1), 32, beam.energy) is beam


def test_losses_and_oversized_bend_allocation_are_rejected(beam):
    adapter = PyDFCSR1D(section().elements, [[], []])
    with torch.no_grad():
        beam.survival_probabilities[0] = 0
        with pytest.raises(ValueError, match="particle losses"):
            adapter.kick(beam, None, 0, 0.5, torch.tensor(0.1), 32, beam.energy)
        beam.survival_probabilities[0] = 1
        beam.particles[:, 4] *= 1e-10
        with pytest.raises(ValueError, match="one-million-cell safety limit"):
            adapter.kick(beam, None, 0, 0.5, torch.tensor(0.1), 32, beam.energy)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_backend_rejects_cuda(beam):
    with torch.no_grad(), pytest.raises(ValueError, match="CPU only"):
        section().to("cuda").track_with_csr(
            beam.to("cuda"), 32, 1, csr_model="pydfcsr_1d"
        )
