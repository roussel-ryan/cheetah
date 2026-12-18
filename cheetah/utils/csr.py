"""Differentiable, vectorised, unshielded 1D CSR on a planar reference trajectory.

The retarded-potential model and integrated wake follow Sagan et al.,
Phys. Rev. ST Accel. Beams 12, 040703 (2009), and Bmad's 1_dim convention.
Space charge, shielding, and the 3D CSR solver are not included.
"""

from collections.abc import Iterator, Sequence
from functools import lru_cache
from typing import TYPE_CHECKING

import torch
from scipy.constants import epsilon_0

from cheetah.utils import bmadx
from cheetah.utils.cloud_in_cell import cloud_in_cell_charge_deposition

if TYPE_CHECKING:
    from cheetah.accelerator.element import Element
    from cheetah.particles import ParticleBeam


def csr_deposit(
    z: torch.Tensor, charges: torch.Tensor, num_bins: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deposit Bmad's two-bin triangular macroparticles using integrated CIC.

    Inputs have shape ``(..., num_particles)``. Return bin charges, first bin
    centre, and bin width. Zero-charge particles do not set the grid extent.
    """
    if isinstance(num_bins, bool) or not isinstance(num_bins, int) or num_bins < 8:
        raise ValueError("CSR num_bins must be an integer of at least eight")
    z, charges = torch.broadcast_tensors(z, charges)
    if not torch.isfinite(z).all() or not torch.isfinite(charges).all():
        raise ValueError("CSR requires finite positions and charges")
    live = charges != 0.0
    if not live.any(dim=-1).all():
        raise ValueError("CSR deposition requires nonzero charge in every batch")
    lower = z.masked_fill(~live, torch.inf).amin(dim=-1)
    upper = z.masked_fill(~live, -torch.inf).amax(dim=-1)
    width = (upper - lower) * 1.0000001 / (num_bins - 5)
    if not (width > 0.0).all():
        raise ValueError("CSR requires nonzero longitudinal bunch extent")
    edge = (lower + upper - num_bins * width) / 2
    first = edge + width / 2
    # Integrating the linear CIC basis across a bin needs two subintervals.
    knot = (
        edge[..., None]
        + (((z - edge[..., None]) / width[..., None]).floor() + 0.5) * width[..., None]
    )
    left, right = z - width[..., None] / 2, z + width[..., None] / 2
    positions = torch.stack(((left + knot) / 2, (knot + right) / 2), dim=-1)
    weights = torch.stack((knot - left, right - knot), dim=-1) / width[..., None, None]
    grid = cloud_in_cell_charge_deposition(
        positions.flatten(-2).unsqueeze(-1),
        num_bins,
        torch.stack((edge, edge + num_bins * width), dim=-1).unsqueeze(-2),
        (charges[..., None] * weights).flatten(-2),
    )
    return grid, first, width


def _bisect_retarded_sources(
    lower: torch.Tensor,
    upper: torch.Tensor,
    target: torch.Tensor,
    gamma2: torch.Tensor,
    observer: torch.Tensor,
    reference: torch.Tensor,
    boundaries: torch.Tensor,
    path: torch.Tensor,
    prefixes: torch.Tensor,
    observer_state: tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ],
) -> torch.Tensor:
    """Solve the no-gradient retardation equation using packed path data."""
    ox, oz, oi1, oi2, oi, ol, oc, oh, path_length = observer_state
    for _ in range(60):
        source = (lower + upper) / 2
        index = torch.searchsorted(boundaries, source.contiguous(), right=True) - 1
        index = index.clamp(0, path.shape[-2] - 1)
        starts, slope, curvature, cubic, theta, position_x, position_z = path.gather(
            -2, index.unsqueeze(-1).expand(index.shape + (7,))
        ).unbind(-1)
        prefix1, prefix2 = prefixes.gather(
            -2, index.unsqueeze(-1).expand(index.shape + (2,))
        ).unbind(-1)
        local = source - starts
        offset = local * (slope + curvature * local / 2 + cubic * local.square() / 3)
        sine, cosine = theta.sin(), theta.cos()
        sx = position_x + local * sine + offset * cosine
        sz = position_z + local * cosine - offset * sine
        angle0 = theta + slope - reference
        si1 = (
            prefix1
            + angle0 * local
            + curvature * local.square() / 2
            + cubic * local**3 / 3
        )
        si2 = (
            prefix2
            + angle0.square() * local
            + angle0 * curvature * local.square()
            + (curvature.square() + 2 * angle0 * cubic) * local**3 / 3
            + curvature * cubic * local**4 / 2
            + cubic.square() * local**5 / 5
        )
        before = source < 0.0
        sx = torch.where(before, 0.0, sx)
        sz = torch.where(before, source, sz)
        si1 = torch.where(before, -reference * source, si1)
        si2 = torch.where(before, reference**2 * source, si2)
        index = torch.where(before, -1, index)
        dx, dz = ox - sx, oz - sz
        distance = torch.sqrt(dx.square() + dz.square())
        theta_l = torch.atan2(dx, dz)
        span = observer[..., None] - source
        relative_theta = theta_l - reference
        excess = (
            (oi2 - si2)
            - 2 * relative_theta * (oi1 - si1)
            + relative_theta.square() * span
        ) / 2
        same = (index == oi) & (index >= 0)
        ds = ol - local
        midpoint_curvature = oc + oh * (ol + local)
        excess = torch.where(
            same,
            midpoint_curvature.square() * ds**3 / 24 + oh.square() * ds**5 / 360,
            excess,
        )
        excess = torch.where(
            index < 0, path_length - oz - dx.square() / (distance + dz), excess
        )
        residual = distance / (2 * gamma2) + excess - target
        lower = torch.where(residual > 0.0, source, lower)
        upper = torch.where(residual > 0.0, upper, source)
    return (lower + upper) / 2


@lru_cache(maxsize=1)
def _compiled_bisect_retarded_sources():
    return torch.jit.script(_bisect_retarded_sources)


class _CSRPath:
    """Run-local planar chord splines, retaining differentiable magnet geometry."""

    def __init__(
        self,
        lengths: torch.Tensor,
        angles: torch.Tensor,
        tilts: torch.Tensor | None = None,
    ) -> None:
        """Construct centred quadratic chord splines from arc lengths and angles."""
        self.lengths, self.angles = torch.broadcast_tensors(
            lengths.to(torch.float64), angles.to(torch.float64)
        )
        if (self.angles.cumsum(-1).abs() >= torch.pi / 2).any():
            raise ValueError("CSR requires a forward-going small-angle reference path")
        half_angle = self.angles / 2
        small = half_angle.abs() < 1e-4
        safe_angle = torch.where(small, 1.0, half_angle)
        # torch.sinc has a nonfinite second derivative at exactly zero.
        self.chords = self.lengths * torch.where(
            small,
            1 - half_angle.square() / 6 + half_angle**4 / 120,
            safe_angle.sin() / safe_angle,
        )
        zero = torch.zeros_like(self.chords[..., :1])
        self.starts = torch.cat((zero, self.chords.cumsum(-1)), dim=-1)
        theta = self.angles.cumsum(-1) - self.angles / 2
        slope0, slope1 = -self.angles / 2, self.angles / 2
        if tilts is not None:
            tilts = torch.broadcast_to(tilts.double(), self.angles.shape)
            if tilts.requires_grad or (tilts != 0.0).any():
                rotation = torch.eye(
                    3, device=lengths.device, dtype=torch.float64
                ).expand(*self.angles.shape[:-1], 3, 3)
                chords, headings, entrances, exits = [], [], [], []
                for i in range(self.angles.shape[-1]):
                    angle, tilt = self.angles[..., i], tilts[..., i]
                    half = angle / 2
                    chord = self.chords[..., i]
                    displacement = torch.stack(
                        (
                            chord * half.sin() * tilt.cos(),
                            chord * half.sin() * tilt.sin(),
                            chord * half.cos(),
                        ),
                        -1,
                    )
                    displacement = (rotation @ displacement[..., None])[..., 0]
                    heading = torch.atan2(displacement[..., 0], displacement[..., 2])
                    entrance = torch.atan2(rotation[..., 0, 2], rotation[..., 2, 2])
                    axis = torch.stack(
                        (-tilt.sin(), tilt.cos(), torch.zeros_like(tilt)), -1
                    )
                    zero = torch.zeros_like(tilt)
                    cross = torch.stack(
                        (
                            zero,
                            zero,
                            axis[..., 1],
                            zero,
                            zero,
                            -axis[..., 0],
                            -axis[..., 1],
                            axis[..., 0],
                            zero,
                        ),
                        -1,
                    ).reshape(*tilt.shape, 3, 3)
                    turn = (
                        torch.eye(3, device=angle.device, dtype=angle.dtype)
                        * angle.cos()[..., None, None]
                        + axis[..., :, None]
                        * axis[..., None, :]
                        * (1 - angle.cos())[..., None, None]
                        + cross * angle.sin()[..., None, None]
                    )
                    rotation = rotation @ turn
                    exit = torch.atan2(rotation[..., 0, 2], rotation[..., 2, 2])
                    chords.append(displacement[..., [0, 2]].norm(dim=-1))
                    headings.append(heading)
                    entrances.append(entrance - heading)
                    exits.append(exit - heading)
                self.chords = torch.stack(chords, -1)
                self.starts = torch.cat((zero[..., None], self.chords.cumsum(-1)), -1)
                theta = torch.stack(headings, -1)
                slope0, slope1 = torch.stack(entrances, -1), torch.stack(exits, -1)
        self.theta = theta
        self.positions = torch.cat(
            (
                torch.zeros_like(self.chords[..., :1, None]).expand(
                    *self.chords.shape[:-1], 1, 2
                ),
                torch.stack(
                    (self.chords * theta.sin(), self.chords * theta.cos()), dim=-1
                ).cumsum(-2),
            ),
            dim=-2,
        )
        self.slope = slope0
        self.curvature = -2 * (2 * slope0 + slope1) / self.chords
        self.cubic = 3 * (slope0 + slope1) / self.chords.square()
        integral = (
            self.slope.square() * self.chords
            + self.slope * self.curvature * self.chords.square()
            + (self.curvature.square() + 2 * self.slope * self.cubic)
            * self.chords**3
            / 3
            + self.curvature * self.cubic * self.chords**4 / 2
            + self.cubic.square() * self.chords**5 / 5
        )
        zero = torch.zeros_like(self.chords[..., :1])
        self.int1 = torch.cat((zero, (theta * self.chords).cumsum(-1)), dim=-1)
        self.int2 = torch.cat(
            (
                zero,
                (self.chords * theta.square() + integral).cumsum(-1),
            ),
            dim=-1,
        )
        self.arc_excess = torch.cat((zero, (integral / 2).cumsum(-1)), dim=-1)

        self._bisection_data = None
        if self.chords.device.type == "cpu":
            with torch.no_grad():
                self._bisection_data = torch.stack(
                    (
                        self.starts[..., :-1],
                        self.slope,
                        self.curvature,
                        self.cubic,
                        self.theta,
                        self.positions[..., :-1, 0],
                        self.positions[..., :-1, 1],
                    ),
                    dim=-1,
                )

    def at(self, coordinate: torch.Tensor, moments: tuple | None = None) -> tuple:
        """Return position, tangent, integrated angle moments and element index."""
        batch = torch.broadcast_shapes(coordinate.shape[:-1], self.chords.shape[:-1])
        coordinate = coordinate.expand(*batch, coordinate.shape[-1])
        boundaries = self.starts.expand(*batch, self.starts.shape[-1]).contiguous()
        index = torch.searchsorted(boundaries, coordinate.contiguous(), right=True) - 1
        index = index.clamp(0, self.chords.shape[-1] - 1)

        def select(values: torch.Tensor) -> torch.Tensor:
            """Gather one geometry value per source or observer point."""
            return values.expand(*batch, values.shape[-1]).gather(-1, index)

        local = coordinate - select(self.starts[..., :-1])
        slope = select(self.slope)
        curvature = select(self.curvature)
        cubic = select(self.cubic)
        theta = select(self.theta)
        offset = local * (slope + curvature * local / 2 + cubic * local.square() / 3)
        tangent = theta + slope + curvature * local + cubic * local.square()
        x = (
            select(self.positions[..., :-1, 0])
            + local * theta.sin()
            + offset * theta.cos()
        )
        longitudinal = (
            select(self.positions[..., :-1, 1])
            + local * theta.cos()
            - offset * theta.sin()
        )
        reference, prefix1, prefix2 = (
            (0.0, self.int1, self.int2) if moments is None else moments
        )
        angle0 = theta + slope - reference
        int1 = (
            select(prefix1[..., :-1])
            + angle0 * local
            + curvature * local.square() / 2
            + cubic * local**3 / 3
        )
        int2 = (
            select(prefix2[..., :-1])
            + angle0.square() * local
            + angle0 * curvature * local.square()
            + (curvature.square() + 2 * angle0 * cubic) * local**3 / 3
            + curvature * cubic * local**4 / 2
            + cubic.square() * local**5 / 5
        )
        before = coordinate < 0.0
        return (
            torch.where(before, 0.0, x),
            torch.where(before, coordinate, longitudinal),
            torch.where(before, 0.0, tangent),
            torch.where(before, -reference * coordinate, int1),
            torch.where(before, reference**2 * coordinate, int2),
            torch.where(before, -1, index),
            local,
            curvature,
            theta,
            cubic,
        )

    def _observer_path_length(
        self, observer: torch.Tensor, state: tuple
    ) -> torch.Tensor:
        _, _, _, _, _, oi, ol, oc, _, oh = state
        observer_index = oi[..., 0]
        observer_slope = self.slope.gather(-1, observer_index[..., None])
        arc_excess = self.arc_excess.gather(-1, observer_index[..., None])
        arc_excess = (
            arc_excess
            + (
                observer_slope.square() * ol
                + observer_slope * oc * ol.square()
                + (oc.square() + 2 * observer_slope * oh) * ol**3 / 3
                + oc * oh * ol**4 / 2
                + oh.square() * ol**5 / 5
            )
            / 2
        )
        return observer[..., None] + arc_excess

    def geometry(
        self,
        source: torch.Tensor,
        observer: torch.Tensor,
        moments: tuple | None = None,
        *,
        observer_geometry: tuple | None = None,
        derivatives: bool = True,
    ) -> tuple:
        """Evaluate the retarded chord, path excess and endpoint angles stably."""
        sx, sz, st, si1, si2, index, local, curvature, theta, cubic = self.at(
            source, moments
        )
        if observer_geometry is None:
            observer_state = self.at(observer[..., None], moments)
        else:
            observer_state, _ = observer_geometry
        ox, oz, ot, oi1, oi2, oi, ol, oc, _, oh = observer_state
        dx, dz = ox - sx, oz - sz
        distance = torch.sqrt(dx.square() + dz.square())
        theta_l = torch.atan2(dx, dz)
        span = observer[..., None] - source
        relative_theta = theta_l if moments is None else theta_l - moments[0]
        excess = (
            (oi2 - si2)
            - 2 * relative_theta * (oi1 - si1)
            + relative_theta.square() * span
        ) / 2
        same = (index == oi) & (index >= 0)
        ds = ol - local
        midpoint_curvature = oc + oh * (ol + local)
        excess = torch.where(
            same,
            midpoint_curvature.square() * ds**3 / 24 + oh.square() * ds**5 / 360,
            excess,
        )
        if not derivatives:
            if observer_geometry is None:
                path_length = self._observer_path_length(observer, observer_state)
            else:
                _, path_length = observer_geometry
            excess = torch.where(
                index < 0, path_length - oz - dx.square() / (distance + dz), excess
            )
            return distance, excess
        theta_sl = torch.where(
            same, -midpoint_curvature * ds / 2 + oh * ds.square() / 6, st - theta_l
        )
        theta_lk = torch.where(
            same, -midpoint_curvature * ds / 2 - oh * ds.square() / 6, theta_l - ot
        )
        vx = theta.sin() + (st - theta) * theta.cos()
        vz = theta.cos() - (st - theta) * theta.sin()
        vx = torch.where(index < 0, 0.0, vx)
        vz = torch.where(index < 0, 1.0, vz)
        derivative_l = -(dx * vx + dz * vz) / distance
        derivative_theta = (-vx * dz + vz * dx) / distance.square()
        derivative_excess = -(st - theta_l).square() / 2 - derivative_theta * (
            oi1 - si1 - relative_theta * span
        )
        derivative_excess = torch.where(
            same,
            midpoint_curvature * oh * ds**3 / 12
            - midpoint_curvature.square() * ds.square() / 8
            - oh.square() * ds**4 / 72,
            derivative_excess,
        )
        path_length = self._observer_path_length(observer, observer_state)
        before = index < 0
        excess = torch.where(
            before, path_length - oz - dx.square() / (distance + dz), excess
        )
        derivative_excess = torch.where(
            before, -dx.square() / (distance * (distance + dz)), derivative_excess
        )
        return distance, excess, theta_sl, theta_lk, derivative_l, derivative_excess

    def _bisect(
        self,
        lower: torch.Tensor,
        upper: torch.Tensor,
        target: torch.Tensor,
        gamma2: torch.Tensor,
        observer: torch.Tensor,
        moments: tuple,
        observer_geometry: tuple,
    ) -> torch.Tensor:
        if torch.is_grad_enabled():
            raise RuntimeError("CSR bisection requires disabled gradients")
        if self._bisection_data is None:
            raise RuntimeError("Compiled CSR bisection requires a CPU path")
        reference, prefix1, prefix2 = moments
        state, path_length = observer_geometry
        ox, oz, _, oi1, oi2, oi, ol, oc, _, oh = state
        batch = torch.broadcast_shapes(lower.shape[:-1], self.chords.shape[:-1])
        boundaries = self.starts.expand(*batch, self.starts.shape[-1]).contiguous()
        path = self._bisection_data.expand(*batch, *self._bisection_data.shape[-2:])
        prefixes = torch.stack((prefix1[..., :-1], prefix2[..., :-1]), dim=-1)
        prefixes = prefixes.expand(*batch, *prefixes.shape[-2:])
        return _compiled_bisect_retarded_sources()(
            lower,
            upper,
            target,
            gamma2,
            observer,
            reference,
            boundaries,
            path,
            prefixes,
            (ox, oz, oi1, oi2, oi, ol, oc, oh, path_length),
        )

    def kernel(
        self,
        width: torch.Tensor,
        gamma: torch.Tensor,
        index: int,
        fraction: float,
        num_bins: int,
    ) -> torch.Tensor:
        """Compute bin-integrated causal CSR kernels including upstream transients."""
        angle = self.angles[..., index]
        length = self.lengths[..., index]
        a = angle * fraction
        # Bmad's s_ref_to_s_chord convention; atan(a)/a is regular at zero.
        safe_a = torch.where(a.abs() > 1e-8, a, 1.0)
        ratio = torch.where(a.abs() > 1e-8, safe_a.atan() / safe_a, 1 - a.square() / 3)
        local = torch.where(
            angle.abs() > 1e-5 * length,
            length * fraction * ratio,
            self.chords[..., index] * fraction,
        )
        observer = self.starts[..., index] + local
        reference = self.at(observer[..., None])[2]
        shifted = self.theta - reference
        zero = torch.zeros_like(self.chords[..., :1])
        moments = (
            reference,
            torch.cat((zero, (shifted * self.chords).cumsum(-1)), -1),
            torch.cat(
                (
                    zero,
                    (
                        shifted.square() * self.chords
                        + 2 * self.arc_excess.diff(dim=-1)
                    ).cumsum(-1),
                ),
                -1,
            ),
        )
        gamma2 = gamma.square()[..., None]
        target = width[..., None] * torch.arange(
            1, num_bins + 1, device=width.device, dtype=width.dtype
        )
        lower = torch.minimum(
            torch.zeros_like(target), observer[..., None] - 4 * gamma2 * target
        )
        upper = observer[..., None].expand_as(lower)
        # Solve the monotone retardation equation without retaining 60 iteration graphs.
        with torch.no_grad():
            observer_state = self.at(observer[..., None], moments)
            observer_geometry = (
                observer_state,
                self._observer_path_length(observer, observer_state),
            )
            if lower.device.type == "cpu":
                source = self._bisect(
                    lower, upper, target, gamma2, observer, moments, observer_geometry
                )
            else:
                for _ in range(60):
                    source = (lower + upper) / 2
                    distance, excess = self.geometry(
                        source,
                        observer,
                        moments,
                        observer_geometry=observer_geometry,
                        derivatives=False,
                    )
                    residual = distance / (2 * gamma2) + excess - target
                    lower = torch.where(residual > 0.0, source, lower)
                    upper = torch.where(residual > 0.0, upper, source)
                source = (lower + upper) / 2
        # Newton corrections recover implicit first and second derivatives of the root.
        for _ in range(2):
            distance, excess, _, _, derivative_l, derivative_excess = self.geometry(
                source, observer, moments
            )
            source = source - (distance / (2 * gamma2) + excess - target) / (
                derivative_l / (2 * gamma2) + derivative_excess
            )
        distance, excess, theta_sl, theta_lk, *_ = self.geometry(
            source, observer, moments
        )
        if (
            not torch.isfinite(source).all()
            or ((distance / (2 * gamma2) + excess - target).abs() > 1e-7 * target).any()
        ):
            raise ValueError("CSR retarded-source solver did not converge")
        wake = (
            -2
            * (
                excess / target
                + gamma2 * theta_sl * theta_lk / (1 + gamma2 * theta_sl.square())
            )
            / distance
        )
        integral = (wake[..., 1:] + wake[..., :-1]) * width[..., None] / 2
        effective_index = index if fraction != 0.0 else index - 1
        if effective_index < 0:
            first = torch.zeros_like(width)
        else:
            t = local if fraction != 0.0 else self.chords[..., effective_index]
            g = self.curvature[..., effective_index]
            h = self.cubic[..., effective_index]
            slope = self.slope[..., effective_index] + g * t + h * t.square()
            g = (g + 2 * h * t) / (1 + slope.square()).pow(1.5)
            within = source[..., 0] >= self.starts[..., effective_index]
            local_excess = (
                self.curvature[..., effective_index] + h * t
            ).square() * t**3 / 24 + h.square() * t**5 / 360
            local_path = t + local_excess
            boundary_z = t / (2 * gamma.square()) + local_excess
            path_length = torch.where(
                within, distance[..., 0] + excess[..., 0], local_path
            )
            separation = torch.where(within, width, boundary_z)
            first = (
                -(g * path_length / 2).square()
                + (2 * gamma.square() * separation / path_length).log() / gamma.square()
            )
            first = first + torch.where(
                within, 0.0, wake[..., 0] * (width - boundary_z)
            )
        return torch.cat((first[..., None], integral), dim=-1)


def csr_kick(
    beam: "ParticleBeam",
    path: _CSRPath,
    element_index: int,
    fraction: float,
    effect_length: torch.Tensor,
    num_bins: int = 64,
    reference_energy: torch.Tensor | None = None,
) -> "ParticleBeam":
    """Apply one 1D CSR momentum kick, preserving particle identity and metadata."""
    from cheetah.particles import ParticleBeam

    if not isinstance(beam, ParticleBeam):
        raise TypeError("CSR tracking requires a ParticleBeam")
    z, pz, p0c = bmadx.cheetah_to_bmad_z_pz(
        beam.tau.double(),
        beam.p.double(),
        beam.energy.double(),
        beam.species.mass_eV.double(),
    )
    charges = (
        beam.particle_charges.double().abs() * beam.survival_probabilities.double()
    )
    batch = torch.broadcast_shapes(
        z.shape[:-1], charges.shape[:-1], path.chords.shape[:-1], effect_length.shape
    )
    z, pz, charges = [
        value.expand(*batch, value.shape[-1]) for value in (z, pz, charges)
    ]
    active = charges.sum(-1) > 0.0
    if not active.any():
        return beam
    # Empty batch members use a grid only for shape; their deposited charge stays zero.
    grid_charges = torch.where(active[..., None], charges, torch.ones_like(charges))
    deposit_z = torch.where(
        active[..., None],
        z,
        torch.linspace(-1e-3, 1e-3, z.shape[-1], device=z.device, dtype=z.dtype),
    )
    grid, first, width = csr_deposit(deposit_z, grid_charges, num_bins)
    grid = torch.where(active[..., None], grid, 0.0)
    reference_energy = beam.energy if reference_energy is None else reference_energy
    gamma = reference_energy.double() / beam.species.mass_eV.double()
    kernel = path.kernel(width, gamma, element_index, fraction, num_bins)
    density_derivative = (
        torch.cat((torch.zeros_like(grid[..., :1]), grid.diff(dim=-1)), dim=-1)
        / width[..., None].square()
    )
    fft_size = 2 * num_bins
    wake = torch.fft.irfft(
        torch.fft.rfft(kernel, n=fft_size)
        * torch.fft.rfft(density_derivative, n=fft_size),
        n=fft_size,
    )[..., :num_bins]
    coefficient = effect_length.double() / (
        4 * torch.pi * epsilon_0 * reference_energy.double()
    )
    coordinate = (z - first[..., None]) / width[..., None]
    lower = coordinate.floor().long().clamp(0, num_bins - 2)
    weight = coordinate - lower
    kick = (1 - weight) * wake.gather(-1, lower) + weight * wake.gather(-1, lower + 1)
    kick = kick * coefficient[..., None]
    kick = torch.where(beam.survival_probabilities > 0.0, kick, 0.0)
    tau, delta, _ = bmadx.bmad_to_cheetah_z_pz(
        z, pz + kick, p0c, beam.species.mass_eV.double()
    )
    particles = beam.particles.expand(*batch, *beam.particles.shape[-2:])
    outgoing = torch.cat(
        (
            particles[..., :4],
            tau[..., None].to(particles),
            delta[..., None].to(particles),
            particles[..., 6:],
        ),
        dim=-1,
    )
    if not torch.isfinite(outgoing).all():
        raise ValueError("Nonfinite CSR tracking result")
    return ParticleBeam(
        particles=outgoing,
        energy=beam.energy,
        particle_charges=beam.particle_charges,
        survival_probabilities=beam.survival_probabilities,
        s=beam.s,
        species=beam.species,
    )


def _slice(element: "Element", start: float, end: float) -> "Element":
    """Construct a native transport slice without detaching its trainable tensors."""
    from cheetah.accelerator.dipole import Dipole
    from cheetah.accelerator.sextupole import Sextupole

    parameters = {key: getattr(element, key) for key in element.defining_features}
    parameters["length"] = element.length * (end - start)
    parameters["sanitize_name"] = False
    parameters["metadata"] = element.metadata
    cls = type(element)
    if isinstance(element, Sextupole):
        # Bmad applies one kick-drift-kick map to each CSR transport interval.
        parameters["num_steps"] = 1
    if isinstance(element, Dipole):
        cls = Dipole
        parameters.pop("rbend_e1", None)
        parameters.pop("rbend_e2", None)
        parameters["dipole_e1"] = element.dipole_e1
        parameters["dipole_e2"] = element.dipole_e2
        parameters["angle"] = element.angle * (end - start)
        entrance = start == 0.0 and element.fringe_at in ("entrance", "both")
        exit = end == 1.0 and element.fringe_at in ("exit", "both")
        parameters["fringe_at"] = (
            "both"
            if entrance and exit
            else ("entrance" if entrance else "exit" if exit else "neither")
        )
    return cls(**parameters)


def track_csr(
    elements: Sequence["Element"],
    incoming: "ParticleBeam",
    num_bins: int = 64,
    num_steps: int = 20,
    split_points: Sequence[Sequence[float]] | None = None,
    *,
    csr_model: str = "cheetah",
) -> Iterator["ParticleBeam"]:
    """Yield input and element exits with history-dependent CSR and native transport.

    ``split_points`` gives interior fractional source-piece boundaries for each
    flattened element. Every piece uses ``num_steps`` CSR intervals, preserving
    physical fringes and the original RF grid. Taylor maps receive no CSR kicks.
    Geometry and all particle operations broadcast across leading tensor axes.
    """
    from cheetah.accelerator.aperture import Aperture
    from cheetah.accelerator.bpm import BPM
    from cheetah.accelerator.cavity import Cavity
    from cheetah.accelerator.custom_transfer_map import CustomTransferMap
    from cheetah.accelerator.dipole import Dipole
    from cheetah.accelerator.drift import Drift
    from cheetah.accelerator.horizontal_corrector import HorizontalCorrector
    from cheetah.accelerator.marker import Marker
    from cheetah.accelerator.multipole import Multipole
    from cheetah.accelerator.patch import Patch
    from cheetah.accelerator.quadrupole import Quadrupole
    from cheetah.accelerator.screen import Screen
    from cheetah.accelerator.sextupole import Sextupole
    from cheetah.accelerator.solenoid import Solenoid
    from cheetah.accelerator.vertical_corrector import VerticalCorrector
    from cheetah.particles import ParticleBeam

    if not isinstance(incoming, ParticleBeam):
        raise TypeError("CSR tracking requires a ParticleBeam")
    if isinstance(num_steps, bool) or not isinstance(num_steps, int) or num_steps < 1:
        raise ValueError("CSR num_steps must be a positive integer")
    if isinstance(num_bins, bool) or not isinstance(num_bins, int) or num_bins < 8:
        raise ValueError("CSR num_bins must be an integer of at least eight")
    if csr_model not in ("cheetah", "pydfcsr_1d"):
        raise ValueError(f"Unknown CSR model: {csr_model}")
    if csr_model == "pydfcsr_1d":
        if incoming.particles.device.type != "cpu":
            raise ValueError("pyDFCSR 1D supports CPU only")
        if torch.is_grad_enabled():
            raise ValueError("pyDFCSR 1D requires tracking under torch.no_grad()")
        if incoming.species.name != "electron":
            raise ValueError("pyDFCSR 1D currently supports electrons only")
        if (
            incoming.particles.ndim != 2
            or incoming.energy.ndim != 0
            or incoming.particle_charges.ndim != 1
            or incoming.survival_probabilities.ndim != 1
        ):
            raise ValueError("pyDFCSR 1D does not support batched beams")
        if num_bins < 10:
            raise ValueError("pyDFCSR 1D requires at least ten bins")
    if incoming.particles.device.type == "mps":
        raise ValueError("CSR retarded geometry requires float64 (CPU or CUDA)")
    if incoming.species.name not in ("electron", "positron"):
        raise ValueError("CSR currently supports electron and positron beams")
    if (
        not torch.isfinite(incoming.particles).all()
        or not torch.isfinite(incoming.particle_charges).all()
        or not torch.isfinite(incoming.energy).all()
        or not torch.isfinite(incoming.survival_probabilities).all()
        or not (incoming.energy > incoming.species.mass_eV).all()
        or (incoming.survival_probabilities < 0.0).any()
        or (incoming.survival_probabilities > 1.0).any()
    ):
        raise ValueError(
            "CSR requires finite physical beam coordinates, energy and weights"
        )
    if split_points is None:
        split_points = [()] * len(elements)
    if len(split_points) != len(elements):
        raise ValueError("CSR split_points must match the flattened element count")
    lengths, angles, tilts = [], [], []
    reference_roll = torch.zeros_like(incoming.energy)
    for element, points in zip(elements, split_points, strict=True):
        if any(not 0.0 < point < 1.0 for point in points) or any(
            right <= left for left, right in zip(points, points[1:])
        ):
            raise ValueError(
                "CSR split_points must be strictly increasing inside (0, 1)"
            )
        if not torch.isfinite(element.length).all() or (element.length < 0.0).any():
            raise ValueError("CSR requires finite nonnegative element lengths")
        if (element.length == 0.0).all():
            if points:
                raise ValueError("CSR cannot split a zero-length element")
            if isinstance(element, Patch):
                if (
                    not torch.isfinite(element.tilt).all()
                    or (element.position_offset != 0.0).any()
                    or (element.pitch != 0.0).any()
                    or (element.time_offset != 0.0).any()
                    or (element.energy_offset != 0.0).any()
                ):
                    raise ValueError("CSR supports only pure reference-roll patches")
                reference_roll = reference_roll + element.tilt
                continue
            inactive_corrector = (
                isinstance(element, (HorizontalCorrector, VerticalCorrector))
                and (element.angle == 0.0).all()
            )
            centered_multipole = (
                isinstance(element, Multipole)
                and (element.polynom_a[..., 0] == 0.0).all()
                and (element.polynom_b[..., 0] == 0.0).all()
                and (element.misalignment == 0.0).all()
            )
            if (
                not isinstance(element, (Aperture, BPM, Drift, Marker, Screen))
                and not inactive_corrector
                and not centered_multipole
            ):
                raise ValueError(
                    f"CSR does not support zero-length {type(element).__name__}"
                )
            continue
        if not (element.length > 0.0).all():
            raise ValueError("CSR cannot mix zero and positive lengths in one batch")
        if not isinstance(
            element,
            (Dipole, Drift, Quadrupole, Sextupole, Solenoid, Cavity, CustomTransferMap),
        ):
            raise ValueError(f"CSR slicing does not support {type(element).__name__}")
        if isinstance(element, CustomTransferMap):
            if points:
                raise ValueError("CSR cannot split a Taylor transfer map")
            matrix = element.predefined_transfer_map
            if (
                not torch.isfinite(matrix).all()
                or (matrix[..., :6, 6] != 0.0).any()
                or (matrix[..., 6, :6] != 0.0).any()
                or (matrix[..., 6, 6] != 1.0).any()
            ):
                raise ValueError("CSR Taylor maps must preserve the reference axis")
        elif element.tracking_method != "drift_kick_drift":
            raise ValueError(
                "CSR requires native drift_kick_drift "
                f"{type(element).__name__} tracking"
            )
        if isinstance(element, Dipole) and (element.k1 != 0.0).any():
            raise ValueError("CSR requires pure dipoles")
        if isinstance(element, Dipole) and not (
            torch.isfinite(element.angle).all() and torch.isfinite(element.tilt).all()
        ):
            raise ValueError("CSR requires finite dipole angles and tilts")
        if hasattr(element, "misalignment") and (element.misalignment != 0.0).any():
            raise ValueError("CSR reference trajectory requires aligned magnets")
        bounds = (0.0, *points, 1.0)
        for start, end in zip(bounds, bounds[1:]):
            lengths.append(element.length * (end - start))
            angles.append(
                element.angle * (end - start)
                if isinstance(element, Dipole)
                else torch.zeros_like(element.length)
            )
            tilts.append(
                element.tilt + reference_roll
                if isinstance(element, Dipole)
                else torch.zeros_like(element.length)
            )
    yield incoming
    if not lengths:
        for element in elements:
            incoming = element.track(incoming)
            yield incoming
        return
    num_pieces = len(lengths)
    values = torch.broadcast_tensors(*lengths, *angles, *tilts)
    path = _CSRPath(
        torch.stack(values[:num_pieces], -1),
        torch.stack(values[num_pieces : 2 * num_pieces], -1),
        torch.stack(values[2 * num_pieces :], -1),
    )
    if csr_model == "pydfcsr_1d":
        from cheetah.utils.pydfcsr import PyDFCSR1D

        kick = PyDFCSR1D(elements, split_points).kick
    else:
        kick = csr_kick
    index = 0
    for element, points in zip(elements, split_points, strict=True):
        if (element.length == 0.0).all():
            incoming = element.track(incoming)
        elif isinstance(element, CustomTransferMap):
            incoming = element.track(incoming)
            index += 1
        else:
            entrance_energy = incoming.energy
            bounds = (0.0, *points, 1.0)
            for start, end in zip(bounds, bounds[1:]):
                energy0 = incoming.energy
                energy1 = (
                    entrance_energy
                    - element.voltage
                    * element.phase.deg2rad().cos()
                    * incoming.species.num_elementary_charges
                    * element.rf_fraction(end)
                    if isinstance(element, Cavity)
                    else energy0
                )
                step = (
                    path.lengths[..., index]
                    if csr_model == "pydfcsr_1d"
                    else path.chords[..., index]
                ) / num_steps
                incoming = kick(
                    incoming,
                    path,
                    index,
                    0.0,
                    step / 2,
                    num_bins,
                    energy0,
                )
                for part in range(num_steps):
                    left = start + (end - start) * part / num_steps
                    right = (
                        end
                        if part == num_steps - 1
                        else start + (end - start) * (part + 1) / num_steps
                    )
                    incoming = (
                        element.track_slice(incoming, left, right, entrance_energy)
                        if isinstance(element, Cavity)
                        else _slice(element, left, right).track(incoming)
                    )
                    fraction = (part + 1) / num_steps
                    incoming = kick(
                        incoming,
                        path,
                        index,
                        fraction,
                        step / 2 if part == num_steps - 1 else step,
                        num_bins,
                        energy0 + fraction * (energy1 - energy0),
                    )
                index += 1
        yield incoming
