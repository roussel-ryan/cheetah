"""Differentiability, vectorisation and physical invariants of 1D CSR."""

import pytest
import torch

import cheetah
from cheetah.utils.csr import _CSRPath, csr_deposit


@pytest.fixture
def beam():
    """Create a small reproducible, nonsymmetric charged bunch."""
    generator = torch.Generator().manual_seed(20261212)
    particles = torch.randn(24, 7, generator=generator, dtype=torch.float64)
    particles *= torch.tensor([1e-5, 1e-6, 1e-5, 1e-6, 3e-4, 1e-5, 0.0])
    particles[:, 6] = 1.0
    return cheetah.ParticleBeam(
        particles,
        torch.tensor(1e9, dtype=torch.float64),
        torch.full((24,), 1e-10 / 24, dtype=torch.float64),
    )


def section(angle=0.1, length=1.0):
    """Construct a native bend followed by a drift with no hidden CSR state."""
    return cheetah.Segment(
        [
            cheetah.Dipole(
                torch.as_tensor(length, dtype=torch.float64),
                angle=(
                    angle
                    if isinstance(angle, torch.Tensor)
                    else torch.tensor(angle, dtype=torch.float64)
                ),
                tracking_method="drift_kick_drift",
            ),
            cheetah.Drift(
                torch.tensor(0.5, dtype=torch.float64),
                tracking_method="drift_kick_drift",
            ),
        ]
    )


def test_csr_reference_roll_preserves_tilted_geometry(beam):
    roll = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
    bend = section().elements[0]
    tilted = section()
    tilted.elements[0].tilt = roll
    tilted.elements.append(section(angle=-0.05).elements[0])
    rolled = cheetah.Segment(
        [
            cheetah.Patch(tilt=roll, dtype=torch.float64),
            bend,
            cheetah.Patch(tilt=-roll, dtype=torch.float64),
            cheetah.Drift(
                torch.tensor(0.5, dtype=torch.float64),
                tracking_method="drift_kick_drift",
            ),
            section(angle=-0.05).elements[0],
        ]
    )
    expected = tilted.track_with_csr(beam, 16, 2)
    actual = rolled.track_with_csr(beam, 16, 2)
    torch.testing.assert_close(
        actual.particles, expected.particles, atol=2e-13, rtol=1e-10
    )
    actual_gradient = torch.autograd.grad(actual.p.sum(), roll, retain_graph=True)[0]
    expected_gradient = torch.autograd.grad(expected.p.sum(), roll)[0]
    assert torch.isfinite(actual_gradient) and actual_gradient != 0
    torch.testing.assert_close(
        actual_gradient, expected_gradient, atol=1e-13, rtol=1e-7
    )
    no_csr = tilted.track(beam)
    assert (expected.p - no_csr.p).abs().max() > 1e-9


def test_csr_rejects_non_roll_patch(beam):
    patch = cheetah.Patch(pitch=torch.tensor([0.01, 0.0], dtype=torch.float64))
    with pytest.raises(ValueError, match="only pure reference-roll patches"):
        cheetah.Segment([patch, *section().elements]).track_with_csr(beam, 16, 2)


def test_csr_retains_thin_wake(beam):
    modes = torch.tensor([[2e14, 800.0, 300.0, 0.25]], dtype=torch.float64)
    wake = cheetah.LongitudinalWake(modes, wake_num_bins=1024, dtype=torch.float64)
    lattice = cheetah.Segment([wake])
    expected = lattice.track(beam)
    actual = lattice.track_with_csr(beam, 16, 2)
    torch.testing.assert_close(actual.particles, expected.particles)
    assert (actual.p - beam.p).abs().max() > 0


def test_cic_integrated_triangle(beam):
    """CIC quadrature must equal the exact bin-integrated triangular density."""
    z, q = beam.tau, beam.particle_charges
    grid, first, width = csr_deposit(z, q, 16)
    edges = first - width / 2 + torch.arange(17, dtype=z.dtype) * width
    u = ((edges[None, :] - z[:, None]) / width).clamp(-1.0, 1.0)
    cdf = torch.where(u < 0.0, (u + 1).square() / 2, 1 - (1 - u).square() / 2)
    expected = (cdf.diff(dim=-1) * q[:, None]).sum(dim=0)
    torch.testing.assert_close(grid, expected, atol=1e-24, rtol=1e-12)
    torch.testing.assert_close(grid.sum(), q.sum(), atol=1e-24, rtol=1e-12)
    assert grid[0] == grid[-1] == 0.0


def test_csr_vectorisation(beam):
    """Broadcast independent geometry and bunch axes without looping over batches."""
    angles = torch.tensor([[0.08], [-0.1]], dtype=torch.float64)
    lengths = torch.tensor([[0.8, 1.1]], dtype=torch.float64)
    particles = beam.particles.expand(3, 1, 1, 24, 7).clone()
    particles[..., 4] *= torch.tensor([0.8, 1.0, 1.2])[:, None, None, None]
    charges = beam.particle_charges * torch.tensor([0.5, 1.0, 2.0])[:, None, None, None]
    vector_beam = cheetah.ParticleBeam(particles, beam.energy, charges)
    output = section(angles, lengths).track_with_csr(vector_beam, 12, 2)
    assert output.particles.shape == (3, 2, 2, 24, 7)
    for i in range(3):
        for j in range(2):
            for k in range(2):
                scalar = cheetah.ParticleBeam(
                    particles[i, 0, 0], beam.energy, charges[i, 0, 0]
                )
                expected = section(angles[j, 0], lengths[0, k]).track_with_csr(
                    scalar, 12, 2
                )
                torch.testing.assert_close(
                    output.particles[i, j, k],
                    expected.particles,
                    rtol=1e-9,
                    atol=2e-14,
                )


@pytest.mark.parametrize("with_moments", [False, True])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA is unavailable"
            ),
        ),
    ],
)
def test_csr_cached_retardation_geometry(with_moments, device):
    lengths = torch.tensor(
        [[0.6, 1.1, 0.3], [0.8, 0.9, 0.6]], dtype=torch.float64, device=device
    )
    angles = torch.tensor(
        [[0.0, 0.12, -0.07], [0.04, -0.08, 0.03]], dtype=torch.float64, device=device
    )
    tilts = torch.tensor(
        [[0.0, 0.1, -0.05], [0.0, -0.2, 0.1]], dtype=torch.float64, device=device
    )
    path = _CSRPath(lengths, angles, tilts)
    observer = path.starts[..., 2] + path.chords[..., 2] / 2
    source = torch.stack(
        (-torch.ones_like(observer), path.starts[..., 0] + 0.1, observer - 0.05),
        dim=-1,
    )
    moments = None
    if with_moments:
        reference = path.at(observer[..., None])[2]
        shifted = path.theta - reference
        zero = torch.zeros_like(path.chords[..., :1])
        moments = (
            reference,
            torch.cat((zero, (shifted * path.chords).cumsum(-1)), -1),
            torch.cat(
                (
                    zero,
                    (
                        shifted.square() * path.chords
                        + 2 * path.arc_excess.diff(dim=-1)
                    ).cumsum(-1),
                ),
                -1,
            ),
        )
    with torch.no_grad():
        state = path.at(observer[..., None], moments)
        cache = state, path._observer_path_length(observer, state)
        expected = path.geometry(source, observer, moments)[:2]
        actual = path.geometry(
            source, observer, moments, observer_geometry=cache, derivatives=False
        )
        if with_moments and device == "cpu":
            gamma2 = torch.full((2, 1), 100.0**2, dtype=torch.float64, device=device)
            target = expected[0] / (2 * gamma2) + expected[1]
            lower = torch.minimum(
                torch.zeros_like(target), observer[..., None] - 4 * gamma2 * target
            )
            upper = observer[..., None].expand_as(lower)
            optimized = path._bisect(
                lower, upper, target, gamma2, observer, moments, cache
            )
            for _ in range(60):
                midpoint = (lower + upper) / 2
                distance, excess = path.geometry(
                    midpoint,
                    observer,
                    moments,
                    observer_geometry=cache,
                    derivatives=False,
                )
                residual = distance / (2 * gamma2) + excess - target
                lower = torch.where(residual > 0, midpoint, lower)
                upper = torch.where(residual > 0, upper, midpoint)
            torch.testing.assert_close(optimized, (lower + upper) / 2, rtol=0, atol=0)
            torch.testing.assert_close(optimized, source, rtol=0, atol=1e-10)
    for value, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(value, reference, rtol=0, atol=0)


def test_csr_retardation_geometry_with_gradients():
    lengths = torch.tensor([0.6, 1.1], dtype=torch.float64, requires_grad=True)
    angles = torch.tensor([0.02, 0.1], dtype=torch.float64, requires_grad=True)
    path = _CSRPath(lengths, angles)
    observer = path.starts[-2] + path.chords[-1] / 2
    source = torch.tensor([-0.5, 0.2, 0.8], dtype=torch.float64, requires_grad=True)
    expected = path.geometry(source, observer)[:2]
    actual = path.geometry(source, observer, derivatives=False)
    for value, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(value, reference, rtol=0, atol=0)
    variables = (lengths, angles, source)
    expected_grad = torch.autograd.grad(
        sum(value.sum() for value in expected), variables, retain_graph=True
    )
    actual_grad = torch.autograd.grad(sum(value.sum() for value in actual), variables)
    for value, reference in zip(actual_grad, expected_grad, strict=True):
        torch.testing.assert_close(value, reference, rtol=0, atol=0)


def test_csr_gradients(beam):
    """Check particle, charge, energy, bend-angle and length gradients numerically."""

    def run(particles, charge_scale, energy_scale, angle, length):
        """Use dimensionless optimisation variables and observable CSR-scale output."""
        scales = particles.new_tensor([1e-5, 1e-6, 1e-5, 1e-6, 3e-4, 1e-5, 1.0])
        incoming = cheetah.ParticleBeam(
            particles * scales,
            energy_scale * 1e9,
            beam.particle_charges * charge_scale,
        )
        output = section(angle, length).track_with_csr(incoming, 12, 2)
        return torch.stack((output.p.mean() * 1e6, output.p.square().mean() * 1e12))

    scales = beam.particles.new_tensor([1e-5, 1e-6, 1e-5, 1e-6, 3e-4, 1e-5, 1.0])
    inputs = (
        (beam.particles / scales).requires_grad_(),
        *[
            torch.tensor(value, dtype=torch.float64, requires_grad=True)
            for value in (1.0, 1.0, 0.1, 1.0)
        ],
    )
    assert torch.autograd.gradcheck(
        run, inputs, eps=2e-5, atol=2e-5, rtol=2e-3, fast_mode=True
    )
    gradients = torch.autograd.grad(run(*inputs).sum(), inputs)
    assert all(
        torch.isfinite(value).all() and (value != 0.0).any() for value in gradients
    )


def test_charge_and_history(beam):
    """CSR loses mean energy and its wake persists beyond the bend exit."""
    lattice = section()
    outputs = list(lattice.beam_along_segment_with_csr(beam, 16, 4))
    assert len(outputs) == 3
    assert outputs[-1].p.mean() < beam.p.mean()
    no_drift_csr = lattice.elements[1].track(outputs[1])
    assert (no_drift_csr.p - outputs[-1].p).abs().max() > 1e-8
    repeated = lattice.track_with_csr(beam, 16, 4)
    torch.testing.assert_close(
        repeated.particles, outputs[-1].particles, rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(repeated.particle_charges, beam.particle_charges)
    torch.testing.assert_close(
        repeated.survival_probabilities, beam.survival_probabilities
    )
    torch.testing.assert_close(repeated.energy, beam.energy)
    assert repeated.s == 1.5


def test_second_order_gradients(beam):
    """Implicit retarded-source derivatives also support higher-order optimisation."""

    def run(angle, length):
        """Return a scalar energy observable on the CSR scale."""
        return section(angle, length).track_with_csr(beam, 12, 2).p.mean() * 1e6

    inputs = tuple(
        torch.tensor(value, dtype=torch.float64, requires_grad=True)
        for value in (0.1, 1.0)
    )
    assert torch.autograd.gradgradcheck(
        run, inputs, eps=2e-5, atol=1e-3, rtol=2e-3, fast_mode=True
    )


def test_zero_charge_and_straight_line(beam):
    """Zero charge and straight paths cannot introduce CSR."""
    lattice = section()
    empty = cheetah.ParticleBeam(
        beam.particles, beam.energy, torch.zeros_like(beam.particle_charges)
    )
    torch.testing.assert_close(
        lattice.track_with_csr(empty, 12, 2).particles,
        lattice(empty).particles,
        atol=2e-14,
        rtol=1e-9,
    )
    straight = cheetah.Segment([lattice.elements[1]])
    torch.testing.assert_close(
        straight.track_with_csr(beam, 12, 2).particles,
        straight(beam).particles,
        atol=2e-14,
        rtol=1e-9,
    )


def test_survival_and_empty_batch(beam):
    """Lost particles do not radiate; empty batches remain independent."""
    particles = beam.particles.expand(2, 24, 7).clone()
    particles[1, :, :6] = 0.0
    charges = beam.particle_charges.expand(2, 24).clone()
    charges[1] = 0.0
    survival = torch.ones_like(charges)
    survival[0, -1] = 0.0
    incoming = cheetah.ParticleBeam(particles, beam.energy, charges, survival)
    output = section().track_with_csr(incoming, 12, 2)
    scalar = cheetah.ParticleBeam(particles[0, :-1], beam.energy, charges[0, :-1])
    expected = section().track_with_csr(scalar, 12, 2)
    torch.testing.assert_close(
        output.particles[0, :-1], expected.particles, atol=2e-14, rtol=1e-9
    )
    assert torch.isfinite(output.particles).all()
    torch.testing.assert_close(output.survival_probabilities, survival)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_dtype_and_repeat_backward(beam, dtype):
    """Internal float64 geometry preserves output dtype and reusable autograd graphs."""
    angle = torch.nn.Parameter(torch.tensor(0.1, dtype=dtype))
    lattice = section(angle).to(dtype=dtype)
    incoming = beam.to(dtype=dtype)
    for _ in range(2):
        output = lattice.track_with_csr(incoming, 12, 2)
        assert output.particles.dtype == dtype
        (gradient,) = torch.autograd.grad(output.p.mean(), angle)
        assert torch.isfinite(gradient) and gradient != 0.0


@pytest.mark.parametrize("num_bins,num_steps", [(4, 2), (True, 2), (12, 0), (12, 1.5)])
def test_invalid_resolution(beam, num_bins, num_steps):
    """Invalid grid sizes and integration counts must be reported explicitly."""
    with pytest.raises(ValueError):
        section().track_with_csr(beam, num_bins, num_steps)


def test_unsupported_inputs(beam):
    """Do not silently ignore unsupported geometries or collective-beam types."""
    with pytest.raises(TypeError, match="ParticleBeam"):
        section().track_with_csr(cheetah.ParameterBeam.from_parameters())
    lattice = section()
    lattice.elements[0].k1 = torch.tensor(0.2)
    with pytest.raises(ValueError, match="pure"):
        lattice.track_with_csr(beam)
    invalid = beam.clone()
    invalid.particles[:, 4] = 0.0
    with pytest.raises(ValueError, match="extent"):
        section().track_with_csr(invalid)
    invalid.particles[0, 0] = torch.nan
    with pytest.raises(ValueError, match="finite"):
        section().track_with_csr(invalid)
    rf = cheetah.Segment([cheetah.Cavity(length=torch.tensor(1.0))])
    with pytest.raises(ValueError, match="Cavity"):
        rf.track_with_csr(beam)


def test_straight_magnets_and_nested_segments(beam):
    """Aligned straight magnets receive upstream CSR without resetting history."""
    bend, drift = section().elements
    magnets = [
        cheetah.Quadrupole(
            torch.tensor(0.2, dtype=torch.float64),
            k1=torch.tensor(0.1, dtype=torch.float64),
            tracking_method="drift_kick_drift",
            dtype=torch.float64,
        ),
        cheetah.Sextupole(
            torch.tensor(0.1, dtype=torch.float64),
            k2=torch.tensor(0.2, dtype=torch.float64),
            tracking_method="drift_kick_drift",
            dtype=torch.float64,
        ),
    ]
    flat = cheetah.Segment([bend, *magnets, drift])
    nested = cheetah.Segment([cheetah.Segment([bend, *magnets]), drift])
    actual = nested.track_with_csr(beam, 12, 2)
    expected = flat.track_with_csr(beam, 12, 2)
    torch.testing.assert_close(actual.particles, expected.particles, rtol=0.0, atol=0.0)
    exits = list(flat.beam_along_segment_with_csr(beam, 12, 2))
    for index, magnet in enumerate(magnets, start=1):
        no_csr = magnet.track(exits[index])
        assert (no_csr.p - exits[index + 1].p).abs().max() > 1e-9


def test_fringes_and_saved_lattice(beam, tmp_path):
    """Slices retain entrance/exit fringes once and JSON needs no hidden CSR state."""
    bend = cheetah.RBend(
        length=torch.tensor(1.0, dtype=torch.float64),
        angle=torch.tensor(0.1, dtype=torch.float64),
        gap=torch.tensor(0.02, dtype=torch.float64),
        fringe_integral=torch.tensor(0.5, dtype=torch.float64),
        fringe_type="full",
        tracking_method="drift_kick_drift",
        dtype=torch.float64,
    )
    lattice = cheetah.Segment([cheetah.Marker(), bend, section().elements[1]])
    empty = cheetah.ParticleBeam(
        beam.particles, beam.energy, torch.zeros_like(beam.particle_charges)
    )
    torch.testing.assert_close(
        lattice.track_with_csr(empty, 12, 4).particles,
        lattice(empty).particles,
        atol=2e-14,
        rtol=1e-9,
    )
    filename = tmp_path / "csr.json"
    lattice.to_lattice_json(str(filename))
    restored = cheetah.Segment.from_lattice_json(str(filename), dtype=torch.float64)
    torch.testing.assert_close(
        restored.track_with_csr(beam, 12, 2).particles,
        lattice.track_with_csr(beam, 12, 2).particles,
        atol=2e-14,
        rtol=1e-9,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_csr(beam):
    """CSR deposition and retarded roots stay on CUDA and support backward."""
    lattice = section()
    expected = lattice.track_with_csr(beam, 12, 2)
    lattice = lattice.cuda()
    angle = torch.nn.Parameter(lattice.elements[0].angle.clone())
    lattice.elements[0].angle = angle
    incoming = beam.clone().cuda()
    actual = lattice.track_with_csr(incoming, 12, 2)
    torch.testing.assert_close(
        actual.particles.cpu(), expected.particles, rtol=1e-8, atol=2e-14
    )
    (gradient,) = torch.autograd.grad(actual.p.mean(), angle)
    assert gradient.device.type == "cuda" and torch.isfinite(gradient)


@pytest.mark.parametrize("points", [[0.1, 0.5, 0.9], [0.03, 0.211, 0.722, 0.99]])
def test_rf_slices_preserve_transport(beam, points):
    """Fractional RF transport keeps original kicks and physical lenses in batches."""
    cavity = cheetah.Cavity(
        length=torch.tensor([[2.0], [1.8]], dtype=torch.float64),
        active_length=torch.tensor([[1.4, 1.6]], dtype=torch.float64),
        cavity_type="traveling_wave",
        voltage=torch.tensor(1e8, dtype=torch.float64),
        phase=torch.tensor(23.0, dtype=torch.float64),
        frequency=torch.tensor(2.856e9, dtype=torch.float64),
        num_steps=10,
        tracking_method="drift_kick_drift",
        dtype=torch.float64,
    )
    output = beam
    bounds = [0.0, *points, 1.0]
    for start, end in zip(bounds, bounds[1:]):
        output = cavity.track_slice(output, start, end, beam.energy)
    expected = cavity(beam)
    torch.testing.assert_close(
        output.particles, expected.particles, atol=2e-14, rtol=1e-9
    )
    torch.testing.assert_close(output.energy, expected.energy, atol=0.0, rtol=0.0)
    empty = cheetah.ParticleBeam(
        beam.particles, beam.energy, torch.zeros_like(beam.particle_charges)
    )
    output = cheetah.Segment([cavity]).track_with_csr(empty, 12, 2, [points])
    torch.testing.assert_close(
        output.particles, expected.particles, atol=2e-14, rtol=1e-9
    )


def test_projected_csr_and_rf_gradients(beam):
    """Projected rolled geometry and RF retain finite first and second derivatives."""
    tilt = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
    voltage = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)
    lattice = section()
    lattice.elements[0].tilt = tilt
    cavity = cheetah.Cavity(
        length=torch.tensor(0.4, dtype=torch.float64),
        voltage=voltage * 1e9,
        cavity_type="traveling_wave",
        phase=torch.tensor(20.0, dtype=torch.float64),
        frequency=torch.tensor(2.856e9, dtype=torch.float64),
        num_steps=4,
        tracking_method="drift_kick_drift",
        dtype=torch.float64,
    )
    lattice = cheetah.Segment([*lattice.elements, cavity])
    output = lattice.track_with_csr(beam, 12, 2, [[], [], [0.31]])
    first = torch.autograd.grad(output.p.mean(), (tilt, voltage), create_graph=True)
    second = torch.autograd.grad(sum(first), (tilt, voltage))
    assert all(torch.isfinite(value) and value != 0.0 for value in (*first, *second))


def test_csr_split_plan_validation(beam):
    """Malformed source topology cannot silently change physical tracking."""
    for points in ([[]], [[0.5, 0.4], []], [[float("nan")], []], [[1.0], []]):
        with pytest.raises(ValueError, match="split_points"):
            section().track_with_csr(beam, 12, 2, points)


def test_csr_zero_length_drift(beam):
    """Zero-length imported drifts preserve the trajectory and downstream CSR."""
    lattice = section()
    expected = lattice.track_with_csr(beam, 12, 2)
    lattice.elements.insert(
        1, cheetah.Drift(length=torch.tensor(0.0, dtype=torch.float64))
    )
    actual = lattice.track_with_csr(beam, 12, 2)
    torch.testing.assert_close(actual.particles, expected.particles)


def test_csr_sextupole_source_pieces(beam):
    """Imported source-step counts must not multiply CSR slice integration counts."""
    parameters = {
        "k2": torch.tensor(2e4, dtype=torch.float64),
        "tracking_method": "drift_kick_drift",
        "dtype": torch.float64,
    }
    merged = cheetah.Sextupole(
        length=torch.tensor(0.4, dtype=torch.float64), num_steps=2, **parameters
    )
    pieces = [
        cheetah.Sextupole(
            length=torch.tensor(0.2, dtype=torch.float64), num_steps=1, **parameters
        )
        for _ in range(2)
    ]
    actual = cheetah.Segment([*section().elements, merged]).track_with_csr(
        beam, 12, 2, [[], [], [0.5]]
    )
    expected = cheetah.Segment([*section().elements, *pieces]).track_with_csr(
        beam, 12, 2
    )
    torch.testing.assert_close(actual.particles, expected.particles)


def test_csr_taylor_reference_axis(beam):
    """Opaque Taylor transport cannot silently displace the CSR reference orbit."""
    matrix = torch.eye(7, dtype=torch.float64)
    matrix[0, 6] = 1e-3
    element = cheetah.CustomTransferMap(
        matrix, length=torch.tensor(0.2, dtype=torch.float64)
    )
    with pytest.raises(ValueError, match="reference axis"):
        cheetah.Segment([element]).track_with_csr(beam, 12, 2)
