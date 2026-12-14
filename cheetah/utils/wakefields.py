"""Differentiable longitudinal mode wakes, following the CIC/FFT approach of #729."""

import math
from typing import Literal

import torch

from cheetah.particles import ParticleBeam
from cheetah.utils.bmadx import bmad_to_cheetah_coords, cheetah_to_bmad_coords
from cheetah.utils.cloud_in_cell import cloud_in_cell_charge_deposition


def longitudinal_wake_potential(
    positions: torch.Tensor,
    charges: torch.Tensor,
    modes: torch.Tensor,
    num_bins: int = 8192,
) -> torch.Tensor:
    r"""Return the causal wake potential at particles, in volts.

    Positions increase from head to tail, in metres; charges are macroparticle
    charge magnitudes in coulombs. Modes have shape ``(..., num_modes, 4)``:
    amplitude [V/C], damping [1/m], wave number [rad/m], phase [turns].
    Each mode is ``A exp(-d s) sin(2 pi phi - k s)`` for ``s >= 0``.
    Thus ``phi=0.25`` gives a damped cosine, including the FACET-II fits.
    Amplitudes must already include any structure-length scaling.

    Leading dimensions are broadcast; the last position dimension is particles.
    CIC deposition and interpolation are piecewise differentiable. The zero-lag
    kernel is halved for the self wake. Refining ``num_bins`` resolves nearby
    particles and the shortest damping/oscillation scale, not just bunch length.
    """
    if isinstance(num_bins, bool) or not isinstance(num_bins, int) or num_bins < 4:
        raise ValueError("num_bins must be an integer of at least four")
    if positions.ndim < 1 or positions.shape[-1] == 0:
        raise ValueError("positions must contain at least one particle")
    if modes.ndim < 2 or modes.shape[-1] != 4 or modes.shape[-2] == 0:
        raise ValueError("modes must have shape (..., num_modes, 4)")
    if not all(torch.isfinite(value).all() for value in (positions, charges, modes)):
        raise ValueError("Wake positions, charges and modes must be finite")
    if (charges < 0.0).any() or (modes[..., 1] < 0.0).any():
        raise ValueError("Charge magnitudes and mode damping must be nonnegative")
    shape = torch.broadcast_shapes(
        positions.shape[:-1], charges.shape[:-1], modes.shape[:-2]
    )
    positions = positions.expand(*shape, positions.shape[-1])
    charges = charges.expand_as(positions)
    modes = modes.expand(*shape, *modes.shape[-2:])
    left = positions.amin(dim=-1, keepdim=True)
    span = positions.amax(dim=-1, keepdim=True) - left
    spacing = span.clamp_min(torch.finfo(positions.dtype).eps) / (num_bins - 3)
    origin = left - spacing
    extent = torch.stack(
        (origin - spacing / 2, origin + (num_bins - 0.5) * spacing), dim=-1
    )
    deposited = cloud_in_cell_charge_deposition(
        positions.unsqueeze(-1), num_bins, extent=extent, charges=charges
    )
    separations = spacing * torch.arange(
        num_bins, dtype=positions.dtype, device=positions.device
    )
    amplitude, damping, wave_number, phase = modes.unbind(dim=-1)
    kernel = (
        amplitude.unsqueeze(-1)
        * torch.exp(-damping.unsqueeze(-1) * separations.unsqueeze(-2))
        * torch.sin(
            2.0 * math.pi * phase.unsqueeze(-1)
            - wave_number.unsqueeze(-1) * separations.unsqueeze(-2)
        )
    ).sum(dim=-2)
    kernel = torch.cat((kernel[..., :1] / 2, kernel[..., 1:]), dim=-1)
    num_fft = 1 << (2 * num_bins - 2).bit_length()
    potential = torch.fft.irfft(
        torch.fft.rfft(deposited, n=num_fft) * torch.fft.rfft(kernel, n=num_fft),
        n=num_fft,
    )[..., :num_bins]
    coordinate = (positions - origin) / spacing
    index = coordinate.floor().long().clamp(0, num_bins - 2)
    fraction = coordinate - index
    return (1.0 - fraction) * potential.gather(-1, index) + fraction * potential.gather(
        -1, index + 1
    )


def track_longitudinal_wake(
    beam: ParticleBeam,
    modes: torch.Tensor,
    num_bins: int = 8192,
    *,
    convention: Literal["energy", "bmad"] = "energy",
    z_max: torch.Tensor | None = None,
) -> ParticleBeam:
    """Apply a thin longitudinal kick using integrated mode amplitudes.

    ``energy`` applies dE at fixed tau; ``bmad`` applies d(pc) at fixed Bmad z
    and samples the wake in -z. The latter is restricted to electrons/positrons.
    Reference energy and transverse momenta are unchanged. Optional ``z_max``
    limits the live bunch extent in the chosen wake coordinate, in metres.
    Lost-particle weights do not source the wake. Positive wake potentials
    decelerate particles of either charge sign; mixed-species beams are unsupported.
    """
    if not isinstance(beam, ParticleBeam):
        raise TypeError("Longitudinal wake tracking requires a ParticleBeam")
    if not (beam.energy > beam.species.mass_eV).all():
        raise ValueError("Wake tracking requires reference energy above rest energy")
    if convention not in ("energy", "bmad"):
        raise ValueError("Wake convention must be 'energy' or 'bmad'")
    if convention == "bmad":
        if beam.species.name not in ("electron", "positron"):
            raise ValueError("Bmad mode wakes require electrons or positrons")
        shape = torch.broadcast_shapes(beam.particles.shape[:-2], beam.energy.shape)
        coordinates, momentum = cheetah_to_bmad_coords(
            beam.particles.expand(*shape, *beam.particles.shape[-2:]),
            beam.energy,
            beam.species.mass_eV,
        )
        positions = -coordinates[..., 4]
    else:
        momentum = (beam.energy.square() - beam.species.mass_eV.square()).sqrt()
        positions = beam.tau
    if z_max is not None:
        if not (torch.isfinite(z_max) & (z_max > 0.0)).all():
            raise ValueError("Wake z_max must be finite and positive")
        live = beam.survival_probabilities > 0.0
        lower = positions.masked_fill(~live, torch.inf).amin(dim=-1)
        upper = positions.masked_fill(~live, -torch.inf).amax(dim=-1)
        if (upper - lower > z_max).any():
            raise ValueError("Live bunch exceeds the wake fit's z_max")
    potential = longitudinal_wake_potential(
        positions,
        beam.particle_charges.abs() * beam.survival_probabilities,
        modes,
        num_bins,
    )
    shape = torch.broadcast_shapes(potential.shape[:-1], beam.energy.shape)
    if convention == "bmad":
        coordinates = coordinates.expand(*shape, potential.shape[-1], 6).clone()
        coordinates[..., 5] = coordinates[..., 5] - potential / momentum.unsqueeze(-1)
        if not (coordinates[..., 5] > -1.0).all():
            raise ValueError("Wake kick produces nonpositive particle momentum")
        particles, _ = bmad_to_cheetah_coords(
            coordinates, momentum, beam.species.mass_eV
        )
    else:
        particles = beam.particles.expand(*shape, potential.shape[-1], 7).clone()
        particles[..., 5] = beam.p - abs(
            beam.species.num_elementary_charges
        ) * potential / momentum.unsqueeze(-1)
    if not (
        beam.energy.unsqueeze(-1) + particles[..., 5] * momentum.unsqueeze(-1)
        > beam.species.mass_eV
    ).all():
        raise ValueError("Wake kick reduces particle energy to or below rest energy")
    return ParticleBeam(
        particles=particles,
        energy=beam.energy,
        particle_charges=beam.particle_charges,
        survival_probabilities=beam.survival_probabilities,
        s=beam.s,
        species=beam.species,
    )
