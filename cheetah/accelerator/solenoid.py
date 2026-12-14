from typing import Literal

import matplotlib.pyplot as plt
import torch
from matplotlib.patches import Rectangle

from cheetah.accelerator.element import Element
from cheetah.particles import Beam, ParticleBeam, Species
from cheetah.track_methods import misalignment_matrix
from cheetah.utils import (
    UniqueNameGenerator,
    bmadx,
    cache_transfer_map,
    compute_relativistic_factors,
    merge_element_names,
)

generate_unique_name = UniqueNameGenerator(prefix="unnamed_element")


class Solenoid(Element):
    """
    Solenoid magnet.

    Implemented according to A.W.Chao P74

    :param length: Length in meters.
    :param k: Normalised strength of the solenoid magnet B0/(2*Brho). B0 is the field
        inside the solenoid, Brho is the momentum of central trajectory.
    :param misalignment: Misalignment vector of the solenoid magnet in x- and
        y-directions.
    :param name: Unique identifier of the element.
    :param sanitize_name: Whether to sanitise the name to be a valid Python variable
        name. This is needed if you want to use the `segment.element_name` syntax to
        access the element in a segment. If `None` (default), a warning is raised for
        invalid names. Set to `True` to sanitise, or `False` to silence the warning.
    :param metadata: Dictionary of arbitrary, serialisable annotations attached to the
        element (e.g. control-system addresses or PVs). This information is *not* used
        in simulation and may contain any extra data the user wants to store along with
        the lattice. See :doc:`/getting_started/control_systems` for more information.
    :param device: Device on which to create the element's tensors.
    :param dtype: Data type of the element's tensors.
    :param tracking_method: `"linear"` or `"drift_kick_drift"`; the latter uses
        exact hard-edge particle transport, including chromaticity and time of flight.
    """

    supported_tracking_methods = ["linear", "drift_kick_drift"]

    def __init__(
        self,
        length: torch.Tensor,
        k: torch.Tensor | None = None,
        misalignment: torch.Tensor | None = None,
        name: str | None = None,
        sanitize_name: bool | None = None,
        metadata: dict | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        tracking_method: Literal["linear", "drift_kick_drift"] = "linear",
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__(
            name=name, sanitize_name=sanitize_name, metadata=metadata, **factory_kwargs
        )

        self.length = length
        self.tracking_method = tracking_method

        self.register_buffer_or_parameter(
            "k", k if k is not None else torch.tensor(0.0, **factory_kwargs)
        )
        self.register_buffer_or_parameter(
            "misalignment",
            (
                misalignment
                if misalignment is not None
                else torch.tensor((0.0, 0.0), **factory_kwargs)
            ),
        )

    @cache_transfer_map
    def first_order_transfer_map(
        self, energy: torch.Tensor, species: Species
    ) -> torch.Tensor:
        factory_kwargs = {"device": self.length.device, "dtype": self.length.dtype}

        gamma, _, _ = compute_relativistic_factors(energy, species.mass_eV)
        c = (self.length * self.k).cos()
        s = (self.length * self.k).sin()

        s_k = (self.length * self.k / torch.pi).sinc() * self.length

        vector_shape = torch.broadcast_shapes(
            self.length.shape, self.k.shape, energy.shape
        )

        r56 = self.length / (1 - gamma.square())

        R = torch.eye(7, **factory_kwargs).repeat((*vector_shape, 1, 1))
        R[..., 0, 0] = c.square()
        R[..., 0, 1] = c * s_k
        R[..., 0, 2] = s * c
        R[..., 0, 3] = s * s_k
        R[..., 1, 0] = -self.k * s * c
        R[..., 1, 1] = c.square()
        R[..., 1, 2] = -self.k * s.square()
        R[..., 1, 3] = s * c
        R[..., 2, 0] = -s * c
        R[..., 2, 1] = -s * s_k
        R[..., 2, 2] = c.square()
        R[..., 2, 3] = c * s_k
        R[..., 3, 0] = self.k * s.square()
        R[..., 3, 1] = -s * c
        R[..., 3, 2] = -self.k * s * c
        R[..., 3, 3] = c.square()
        R[..., 4, 5] = r56

        R = R.real

        R_entry, R_exit = misalignment_matrix(self.misalignment)
        R = R_exit @ R @ R_entry

        return R

    def track(self, incoming: Beam) -> Beam:
        """Track with the linear map or exact hard-edge solenoid transport."""
        if self.tracking_method == "linear":
            return super()._track_first_order(incoming)
        if self.tracking_method != "drift_kick_drift":
            raise ValueError(
                f"Invalid solenoid tracking method: {self.tracking_method}"
            )
        if not isinstance(incoming, ParticleBeam):
            raise TypeError("Nonlinear solenoid tracking requires a ParticleBeam")

        x = incoming.x - self.misalignment[..., 0, None]
        y = incoming.y - self.misalignment[..., 1, None]
        px, py = incoming.px, incoming.py
        k = self.k.unsqueeze(-1)
        z, pz, p0c = bmadx.cheetah_to_bmad_z_pz(
            incoming.tau, incoming.p, incoming.energy, incoming.species.mass_eV
        )
        mechanical_px, mechanical_py = px + k * y, py - k * x
        longitudinal_squared = (
            (1.0 + pz).square() - mechanical_px.square() - mechanical_py.square()
        )
        if not torch.all(longitudinal_squared > 0.0):
            raise ValueError("Nonpositive longitudinal momentum in solenoid")
        length_over_ps = self.length.unsqueeze(-1) / longitudinal_squared.sqrt()
        angle = k * length_over_ps
        cosine, sine = angle.cos(), angle.sin()
        sine_over_k = (angle / torch.pi).sinc() * length_over_ps
        u, v = cosine * x + sine_over_k * px, cosine * y + sine_over_k * py
        pu, pv = -k * sine * x + cosine * px, -k * sine * y + cosine * py
        x, y = cosine * u + sine * v, -sine * u + cosine * v
        px, py = cosine * pu + sine * pv, -sine * pu + cosine * pv

        # Mechanical transverse momentum sets the helical path length
        _, _, z = bmadx.track_a_drift(
            self.length,
            incoming.x,
            mechanical_px,
            incoming.y,
            mechanical_py,
            z,
            pz,
            p0c,
            incoming.species.mass_eV,
        )
        tau, _, _ = bmadx.bmad_to_cheetah_z_pz(z, pz, p0c, incoming.species.mass_eV)
        return ParticleBeam(
            particles=torch.stack(
                torch.broadcast_tensors(
                    x + self.misalignment[..., 0, None],
                    px,
                    y + self.misalignment[..., 1, None],
                    py,
                    tau,
                    incoming.p,
                    incoming.particles[..., 6],
                ),
                dim=-1,
            ),
            energy=incoming.energy,
            particle_charges=incoming.particle_charges,
            survival_probabilities=incoming.survival_probabilities,
            s=incoming.s + self.length,
            species=incoming.species,
        )

    @property
    def is_active(self) -> bool:
        return (self.k != 0).any().item()

    @property
    def is_skippable(self) -> bool:
        return self.tracking_method == "linear"

    def split(self, resolution: torch.Tensor) -> list[Element]:
        num_splits = (self.length.abs().max() / resolution).ceil().int()
        split_length = self.length / num_splits
        factory_kwargs = {"device": self.length.device, "dtype": self.length.dtype}
        return [
            Solenoid(
                length=split_length,
                k=self.k,
                misalignment=self.misalignment,
                tracking_method=self.tracking_method,
                name=f"{self.name}_split_{i}",
                sanitize_name=False,
                metadata=self.metadata,
                **factory_kwargs,
            )
            for i in range(num_splits)
        ]

    def merge(self, other: "Solenoid") -> "Solenoid | None":
        if (
            not self.misalignment.equal(other.misalignment)
            or self.tracking_method != other.tracking_method
        ):
            return None

        return self.__class__(
            length=self.length + other.length,
            k=(self.k * self.length + other.k * other.length)
            / (self.length + other.length),
            misalignment=self.misalignment,
            tracking_method=self.tracking_method,
            name=merge_element_names(self.name, other.name),
            sanitize_name=False,
            metadata={**other.metadata, **self.metadata},
            dtype=self.length.dtype,
            device=self.length.device,
        )

    def plot(
        self, s: float, vector_idx: tuple | None = None, ax: plt.Axes | None = None
    ) -> plt.Axes:
        ax = ax or plt.subplot(111)

        plot_s = s[vector_idx] if s.dim() > 0 else s
        plot_length = self.length[vector_idx] if self.length.dim() > 0 else self.length

        alpha = 1 if self.is_active else 0.2
        height = 0.8

        patch = Rectangle(
            (plot_s, 0), plot_length, height, color="tab:orange", alpha=alpha, zorder=2
        )
        ax.add_patch(patch)

    @property
    def defining_features(self) -> list[str]:
        return super().defining_features + [
            "length",
            "k",
            "misalignment",
            "tracking_method",
        ]
