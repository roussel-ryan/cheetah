"""Experimental CPU adapter for pyDFCSR's ultrarelativistic 1D CSR model."""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch
from scipy.constants import elementary_charge

from cheetah.utils import bmadx

if TYPE_CHECKING:
    from cheetah.accelerator.element import Element
    from cheetah.particles import ParticleBeam


class PyDFCSR1D:
    """Apply upstream pyDFCSR kernels using Cheetah transport and source pieces."""

    def __init__(
        self, elements: Sequence["Element"], split_points: Sequence[Sequence[float]]
    ) -> None:
        from cheetah.accelerator.dipole import Dipole
        from pyDFCSR_2D.csr1d import CSR1DGeometry, line_density, wake_1d

        self.line_density = line_density
        self.wake_1d = wake_1d
        config = {}
        distances = []
        pieces = []
        position = 0.0
        for i, (element, points) in enumerate(zip(elements, split_points, strict=True)):
            if element.length.ndim != 0:
                raise ValueError("pyDFCSR 1D does not support batched element geometry")
            length = element.length.item()
            if length == 0:
                continue
            name = str(i)
            if isinstance(element, Dipole) and element.angle.ndim != 0:
                raise ValueError("pyDFCSR 1D does not support batched bend angles")
            angle = element.angle.item() if isinstance(element, Dipole) else 0.0
            config[name] = {
                "type": "dipole" if isinstance(element, Dipole) else "drift",
                "L": length,
                "angle": angle,
            }
            for start, end in zip((0.0, *points), (*points, 1.0), strict=True):
                pieces.append((name, position + length * start, length * (end - start)))
            position += length
            distances.append(position)
        self.geometry = CSR1DGeometry(config, distances)
        self.pieces = pieces

    def kick(
        self,
        beam: "ParticleBeam",
        _path: object,
        element_index: int,
        fraction: float,
        effect_length: torch.Tensor,
        num_bins: int,
        reference_energy: torch.Tensor,
    ) -> "ParticleBeam":
        from cheetah.particles import ParticleBeam

        charges = beam.particle_charges.double()
        if not (beam.survival_probabilities == 1).all():
            raise ValueError("pyDFCSR 1D does not support particle losses")
        if (charges == 0).all():
            return beam
        if not (charges == charges[0]).all() or charges[0] == 0:
            raise ValueError("pyDFCSR 1D requires equal nonzero particle charges")
        name, start, length = self.pieces[element_index]
        geometry = self.geometry.at(start + fraction * length, name)
        if geometry["case"] == "none":
            return beam
        z, pz, p0c = bmadx.cheetah_to_bmad_z_pz(
            beam.tau.double(),
            beam.p.double(),
            beam.energy.double(),
            beam.species.mass_eV.double(),
        )
        positions = z.numpy()
        grid, width, density, derivative = self.line_density(
            positions, num_bins, charges.sum().abs().item() / elementary_charge, nsmooth=0
        )
        if geometry["case"] == "AB":
            weight_count = geometry["R"] * geometry["phi"] ** 3 / (24 * width)
            if not np.isfinite(weight_count) or weight_count > 1_000_000:
                raise ValueError(
                    "pyDFCSR 1D bend wake exceeds the one-million-cell safety limit"
                )
        wake = self.wake_1d(grid, width, density, derivative, geometry)
        kick = torch.from_numpy(
            np.interp(positions, grid, wake) * (effect_length.item() / reference_energy.item())
        )
        tau, delta, _ = bmadx.bmad_to_cheetah_z_pz(
            z, pz + kick, p0c, beam.species.mass_eV.double()
        )
        particles = torch.cat(
            (
                beam.particles[..., :4],
                tau[..., None].to(beam.particles),
                delta[..., None].to(beam.particles),
                beam.particles[..., 6:],
            ),
            dim=-1,
        )
        if not torch.isfinite(particles).all():
            raise ValueError("Nonfinite pyDFCSR 1D tracking result")
        return ParticleBeam(
            particles=particles,
            energy=beam.energy,
            particle_charges=beam.particle_charges,
            survival_probabilities=beam.survival_probabilities,
            s=beam.s,
            species=beam.species,
        )
