"""Checks for opt-in RF, dipole-fringe and sextupole particle integration."""

import pytest
import torch

import cheetah


def particle_beam(coordinates=None, species=None):
    """Create deterministic probes without collective effects."""
    if coordinates is None:
        coordinates = torch.tensor(
            [
                [1e-4, 2e-4, -1e-4, 1e-4, 1e-3, 0.006],
                [-2e-4, -1e-4, 1e-4, -2e-4, -1e-3, -0.006],
            ],
            dtype=torch.float64,
        )
    particles = torch.cat((coordinates, torch.ones_like(coordinates[..., :1])), -1)
    return cheetah.ParticleBeam(
        particles=particles,
        energy=torch.tensor(6e6, dtype=torch.float64),
        particle_charges=torch.zeros(coordinates.shape[-2], dtype=torch.float64),
        species=species,
    )


def cavity(**kwargs):
    """Build a short-step traveling-wave cavity for focused unit tests."""
    settings = {
        "length": torch.tensor(3.1, dtype=torch.float64),
        "active_length": torch.tensor(3.0, dtype=torch.float64),
        "voltage": torch.tensor(58e6, dtype=torch.float64),
        "phase": torch.tensor(10.0, dtype=torch.float64),
        "frequency": torch.tensor(2.856e9, dtype=torch.float64),
        "cavity_type": "traveling_wave",
        "tracking_method": "drift_kick_drift",
        "num_steps": 16,
        "name": "rf",
    }
    return cheetah.Cavity(**(settings | kwargs))


def bend(**kwargs):
    """Build a pure dipole with finite-gap, tilted, full fringes."""
    settings = {
        "length": torch.tensor(0.5, dtype=torch.float64),
        "angle": torch.tensor(0.15, dtype=torch.float64),
        "dipole_e1": torch.tensor(0.06, dtype=torch.float64),
        "dipole_e2": torch.tensor(0.09, dtype=torch.float64),
        "gap": torch.tensor(0.03, dtype=torch.float64),
        "gap_exit": torch.tensor(0.04, dtype=torch.float64),
        "fringe_integral": torch.tensor(0.4, dtype=torch.float64),
        "fringe_integral_exit": torch.tensor(0.45, dtype=torch.float64),
        "tilt": torch.tensor(0.1, dtype=torch.float64),
        "fringe_type": "full",
        "tracking_method": "drift_kick_drift",
        "name": "bend",
    }
    return cheetah.Dipole(**(settings | kwargs))


def sextupole(**kwargs):
    """Build a source-resolved nonlinear sextupole."""
    settings = {
        "length": torch.tensor(0.762, dtype=torch.float64),
        "k2": torch.tensor(-8.063, dtype=torch.float64),
        "tracking_method": "drift_kick_drift",
        "num_steps": 2,
        "name": "sext",
    }
    return cheetah.Sextupole(**(settings | kwargs))


def test_inactive_rf_is_exact_drift_even_when_grouped():
    """An RF-off cavity must keep nonlinear time of flight in both tracking paths."""
    element = cavity(voltage=torch.tensor(0.0, dtype=torch.float64))
    beam = particle_beam()
    expected = cheetah.Drift(length=element.length, tracking_method="drift_kick_drift")(
        beam
    )
    actual = element(beam)
    grouped = cheetah.Segment([element])(beam)
    torch.testing.assert_close(
        actual.particles, expected.particles, rtol=1e-10, atol=1e-13
    )
    torch.testing.assert_close(grouped.particles, actual.particles)
    assert not element.is_skippable


def test_nonlinear_rf_vectorisation_and_charge_sign():
    """Vectorised acceleration/deceleration and charge reversal use the same physics."""
    element = cavity(
        voltage=torch.tensor([[0.0], [58e6], [-1e6]], dtype=torch.float64),
        phase=torch.tensor([0.0, 10.0], dtype=torch.float64),
    )
    beam = particle_beam()
    saved = beam.particles.clone()
    actual = element(beam)
    assert actual.particles.shape == (3, 2, 2, 7)
    assert torch.isfinite(actual.particles).all()
    for i in range(3):
        for j in range(2):
            scalar = cavity(voltage=element.voltage[i, 0], phase=element.phase[j])
            torch.testing.assert_close(actual.particles[i, j], scalar(beam).particles)
    positrons = particle_beam(species=cheetah.Species("positron", dtype=torch.float64))
    reversed_charge = cavity(voltage=-element.voltage, phase=element.phase)(positrons)
    torch.testing.assert_close(actual.particles, reversed_charge.particles)
    torch.testing.assert_close(beam.particles, saved)
    torch.testing.assert_close(actual.s, beam.s + element.length)


def test_rf_gradients_and_linear_map():
    """Check differentiable physical settings and the integrator's actual Jacobian."""
    beam = particle_beam()

    def track(settings):
        """Use voltage in MeV to keep the finite-difference scales well conditioned."""
        return cavity(
            voltage=settings[0] * 1e6, phase=settings[1], active_length=settings[2]
        )(beam).particles

    settings = torch.tensor([58.0, 10.0, 3.0], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(track, (settings,), atol=1e-8, rtol=1e-4)
    element = cavity()
    matrix = element.first_order_transfer_map(beam.energy, beam.species)
    epsilon = 1e-7
    coordinates = torch.cat((torch.eye(6), -torch.eye(6))).to(torch.float64) * epsilon
    output = element(particle_beam(coordinates)).particles[:, :6]
    expected = ((output[:6] - output[6:]) / (2.0 * epsilon)).T
    torch.testing.assert_close(matrix[:6, :6], expected, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("factory", [cavity, bend, sextupole])
def test_nonlinear_elements_preserve_canonical_phase_space(factory):
    """Check the 6D symplectic relation, including reference-momentum rescaling."""
    element = factory()
    coordinates = particle_beam().particles[0, :6]

    def track(vector):
        """Track one particle with the physical RF or fringe Hamiltonian."""
        return element(particle_beam(vector[None])).particles[0, :6]

    jacobian = torch.func.jacrev(track)(coordinates)
    symplectic = torch.zeros((6, 6), dtype=torch.float64)
    for i, sign in ((0, 1.0), (2, 1.0), (4, -1.0)):
        symplectic[i, i + 1] = sign
        symplectic[i + 1, i] = -sign
    incoming = particle_beam()
    outgoing = element(incoming)
    mass = incoming.species.mass_eV
    normalization = (
        (incoming.energy.square() - mass.square())
        / (outgoing.energy.square() - mass.square())
    ).sqrt()
    torch.testing.assert_close(
        jacobian.T @ symplectic @ jacobian,
        symplectic * normalization,
        rtol=1e-8,
        atol=1e-8,
    )


def test_full_fringe_gradients_and_vectorisation():
    """Cover both curvature signs, unequal ends and smoothly differentiable settings."""
    beam = particle_beam()

    def track(settings):
        """Vary curvature, face angle and gap within the same physical model."""
        return bend(angle=settings[0], dipole_e1=settings[1], gap=settings[2])(
            beam
        ).particles

    settings = torch.tensor([0.15, 0.06, 0.03], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(track, (settings,), atol=1e-8, rtol=1e-4)
    angles = torch.tensor([0.15, -0.15], dtype=torch.float64)
    actual = bend(angle=angles)(beam)
    for i, angle in enumerate(angles):
        torch.testing.assert_close(
            actual.particles[i], bend(angle=angle)(beam).particles
        )
    torch.testing.assert_close(actual.energy, beam.energy)


@pytest.mark.parametrize("factory", [cavity, bend, sextupole])
def test_new_settings_survive_clone_and_json(factory, tmp_path):
    """Preserve opt-in modes, numerical resolution and unequal fringe parameters."""
    element = factory()
    filename = tmp_path / "nonlinear.json"
    cheetah.Segment([element]).to_lattice_json(filename)
    restored = cheetah.Segment.from_lattice_json(
        filename, dtype=torch.float64
    ).elements[0]
    expected = element(particle_beam()).particles
    for other in (element.clone(), restored):
        assert other.tracking_method == "drift_kick_drift"
        torch.testing.assert_close(other(particle_beam()).particles, expected)


@pytest.mark.parametrize("num_steps", [0, -1, 1.5, True])
@pytest.mark.parametrize("factory", [cavity, sextupole])
def test_invalid_nonlinear_resolution(num_steps, factory):
    """Reject unusable integration resolution instead of returning invalid particles."""
    with pytest.raises(ValueError, match="positive integer"):
        factory(num_steps=num_steps)


def test_unsupported_nonlinear_settings_fail_explicitly():
    """Reject unsupported beam types, standing waves and field gradients."""
    with pytest.raises(TypeError, match="ParticleBeam"):
        cavity()(cheetah.ParameterBeam.from_parameters())
    with pytest.raises(TypeError, match="ParticleBeam"):
        sextupole()(cheetah.ParameterBeam.from_parameters())
    with pytest.raises(ValueError, match="traveling_wave"):
        cavity(cavity_type="standing_wave")(particle_beam())
    with pytest.raises(ValueError, match="rest energy"):
        cavity(voltage=torch.tensor(-10e6, dtype=torch.float64))(particle_beam())
    with pytest.raises(ValueError, match="k1 = 0"):
        bend(k1=torch.tensor(0.1, dtype=torch.float64))(particle_beam())


@pytest.mark.parametrize("num_steps", [1, 2, 5])
def test_sextupole_kick_drift_kick_and_zero_strength(num_steps):
    """Check Bmad's kick locations, factorial convention and exact time of flight."""
    element = sextupole(num_steps=num_steps)
    beam = particle_beam()
    saved = beam.particles.clone()
    expected = beam.clone()
    drift = cheetah.Drift(
        length=element.length / num_steps, tracking_method="drift_kick_drift"
    )
    for _ in range(num_steps):
        for half in range(2):
            expected.px -= (
                element.k2
                * drift.length
                / 4.0
                * (expected.x.square() - expected.y.square())
            )
            expected.py += element.k2 * drift.length / 2.0 * expected.x * expected.y
            if half == 0:
                expected = drift(expected)
    actual = element(beam)
    torch.testing.assert_close(
        actual.particles, expected.particles, atol=1e-13, rtol=1e-10
    )
    torch.testing.assert_close(beam.particles, saved)
    torch.testing.assert_close(actual.energy, beam.energy)
    torch.testing.assert_close(actual.s, beam.s + element.length)
    torch.testing.assert_close(actual.particle_charges, beam.particle_charges)
    torch.testing.assert_close(
        actual.survival_probabilities, beam.survival_probabilities
    )
    element.k2 = torch.zeros_like(element.k2)
    expected = cheetah.Drift(length=element.length, tracking_method="drift_kick_drift")(
        beam
    )
    torch.testing.assert_close(
        element(beam).particles, expected.particles, atol=1e-13, rtol=1e-10
    )
    assert not element.is_skippable


def test_sextupole_vectorisation_gradients_and_alignment():
    """Preserve broadcasting, differentiability and local magnet coordinates."""
    beam = particle_beam()
    strengths = torch.tensor([[-8.0], [9.0]], dtype=torch.float64)
    lengths = torch.tensor([0.25, 0.5, 0.762], dtype=torch.float64)
    actual = sextupole(k2=strengths, length=lengths)(beam)
    assert actual.particles.shape == (2, 3, 2, 7)
    for i in range(2):
        for j in range(3):
            scalar = sextupole(k2=strengths[i, 0], length=lengths[j])
            torch.testing.assert_close(actual.particles[i, j], scalar(beam).particles)

    def track(settings):
        """Differentiate length, strength, tilt and both offsets."""
        return sextupole(
            length=settings[0],
            k2=settings[1],
            tilt=settings[2],
            misalignment=settings[3:],
        )(beam).particles

    settings = torch.tensor(
        [0.762, -8.0, 0.2, 1e-3, -2e-3], dtype=torch.float64, requires_grad=True
    )
    assert torch.autograd.gradcheck(track, (settings,), atol=1e-9, rtol=1e-4)
    local = beam.clone()
    cosine, sine = settings[2].cos(), settings[2].sin()
    x, y = beam.x - settings[3], beam.y - settings[4]
    local.x = cosine * x + sine * y
    local.y = -sine * x + cosine * y
    local.px = cosine * beam.px + sine * beam.py
    local.py = -sine * beam.px + cosine * beam.py
    output = sextupole(length=settings[0], k2=settings[1])(local)
    expected = output.clone()
    expected.x = cosine * output.x - sine * output.y + settings[3]
    expected.y = sine * output.x + cosine * output.y + settings[4]
    expected.px = cosine * output.px - sine * output.py
    expected.py = sine * output.px + cosine * output.py
    torch.testing.assert_close(track(settings), expected.particles)


def test_sextupole_merge_preserves_integration_steps():
    """Only equal step lengths can preserve the original nonlinear kick sequence."""
    first = sextupole(length=torch.tensor(0.25, dtype=torch.float64), num_steps=1)
    second = sextupole(length=torch.tensor(0.5, dtype=torch.float64), num_steps=2)
    merged = first.merge(second)
    assert merged is not None
    assert merged.num_steps == 3
    torch.testing.assert_close(
        merged(particle_beam()).particles,
        second(first(particle_beam())).particles,
        rtol=1e-10,
        atol=1e-13,
    )
    second.num_steps = 1
    assert first.merge(second) is None
