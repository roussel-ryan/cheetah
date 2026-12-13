from typing import Literal

import matplotlib.pyplot as plt
import torch
from matplotlib.patches import Rectangle

from cheetah.accelerator.element import Element
from cheetah.particles import Beam, ParticleBeam, Species
from cheetah.track_methods import (
    base_ttensor,
    combined_rotation_misalignment_matrix,
    drift_matrix,
)
from cheetah.utils import (
    bmadx,
    cache_transfer_map,
    merge_element_names,
    squash_index_for_unavailable_dims,
)


class Sextupole(Element):
    """
    A sextupole element in a particle accelerator.

    :param length: Length in meters.
    :param k2: Sextupole strength in 1/m^3.
    :param misalignment: Transverse misalignment in x and y directions in meters.
    :param tilt: Tilt angle of the quadrupole in x-y plane in radians.
    :param tracking_method: Method to use for tracking through the element.
        Note: By default, the sextupole is created with linear tracking method so it
        will not have second order effects.
    :param num_steps: Number of symmetric kick-drift steps for nonlinear particles.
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
    """

    supported_tracking_methods = ["linear", "second_order", "drift_kick_drift"]

    def __init__(
        self,
        length: torch.Tensor,
        k2: torch.Tensor | None = None,
        misalignment: torch.Tensor | None = None,
        tilt: torch.Tensor | None = None,
        tracking_method: Literal[
            "linear", "second_order", "drift_kick_drift"
        ] = "second_order",
        name: str | None = None,
        sanitize_name: bool | None = None,
        metadata: dict | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        num_steps: int = 1,
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__(
            name=name, sanitize_name=sanitize_name, metadata=metadata, **factory_kwargs
        )

        self.length = length

        self.register_buffer_or_parameter(
            "k2", k2 if k2 is not None else torch.tensor(0.0, **factory_kwargs)
        )
        self.register_buffer_or_parameter(
            "misalignment",
            (
                misalignment
                if misalignment is not None
                else torch.tensor((0.0, 0.0), **factory_kwargs)
            ),
        )
        self.register_buffer_or_parameter(
            "tilt", tilt if tilt is not None else torch.tensor(0.0, **factory_kwargs)
        )

        self.tracking_method = tracking_method
        if (
            not isinstance(num_steps, int)
            or isinstance(num_steps, bool)
            or num_steps < 1
        ):
            raise ValueError("num_steps must be a positive integer")
        self.num_steps = num_steps

    @cache_transfer_map
    def first_order_transfer_map(
        self, energy: torch.Tensor, species: Species
    ) -> torch.Tensor:
        return drift_matrix(length=self.length, species=species, energy=energy)

    @cache_transfer_map
    def second_order_transfer_map(self, energy, species):
        zero = self.length.new_zeros(())

        T = base_ttensor(
            length=self.length,
            k1=zero,
            k2=self.k2,
            hx=zero,
            species=species,
            energy=energy,
        )

        # Fill the first-order transfer map into the second-order transfer map
        T[..., :, 6, :] = drift_matrix(
            length=self.length, species=species, energy=energy
        )

        # Apply misalignments and rotation to the entire second-order transfer map
        R_entry, R_exit = combined_rotation_misalignment_matrix(
            angle=self.tilt, misalignment=self.misalignment
        )
        T = torch.einsum(
            "...ij,...jkl,...kn,...lm->...inm", R_exit, T, R_entry, R_entry
        )

        return T

    def track(self, incoming: Beam) -> Beam:
        if self.tracking_method == "drift_kick_drift":
            if not isinstance(incoming, ParticleBeam):
                raise TypeError("Nonlinear sextupole tracking requires a ParticleBeam")
            return self._track_drift_kick_drift(incoming)
        return (
            self._track_second_order(incoming)
            if self.tracking_method == "second_order"
            else self._track_first_order(incoming)
        )

    def _track_drift_kick_drift(self, incoming: ParticleBeam) -> ParticleBeam:
        """Apply symmetric sextupole kicks and exact free flight in Bmad coordinates."""
        mass = incoming.species.mass_eV
        z, pz, momentum = bmadx.cheetah_to_bmad_z_pz(
            incoming.tau, incoming.p, incoming.energy, mass
        )
        x_offset, y_offset = self.misalignment.unbind(-1)
        x, px, y, py = bmadx.offset_particle_set(
            x_offset,
            y_offset,
            self.tilt,
            incoming.x,
            incoming.px,
            incoming.y,
            incoming.py,
        )
        step_length = self.length / self.num_steps
        strength = (self.k2 * step_length / 2.0).unsqueeze(-1)

        def kick(fraction):
            """Use the standard k2 convention, including its factorial."""
            nonlocal px, py
            px = px - fraction * strength * (x.square() - y.square())
            py = py + 2.0 * fraction * strength * x * y

        kick(0.5)
        for index in range(self.num_steps):
            x, y, z = bmadx.track_a_drift(
                step_length, x, px, y, py, z, pz, momentum, mass
            )
            kick(0.5 if index == self.num_steps - 1 else 1.0)
        x, px, y, py = bmadx.offset_particle_unset(
            x_offset, y_offset, self.tilt, x, px, y, py
        )
        tau, delta, energy = bmadx.bmad_to_cheetah_z_pz(z, pz, momentum, mass)
        coordinates = torch.broadcast_tensors(x, px, y, py, tau, delta)
        if not all(torch.isfinite(value).all() for value in coordinates):
            raise ValueError("Particle is outside the nonlinear sextupole map domain")
        return ParticleBeam(
            particles=torch.stack((*coordinates, torch.ones_like(coordinates[0])), -1),
            energy=energy,
            particle_charges=incoming.particle_charges,
            survival_probabilities=incoming.survival_probabilities,
            s=incoming.s + self.length,
            species=incoming.species,
        )

    @property
    def is_skippable(self) -> bool:
        return self.tracking_method == "linear"

    @property
    def is_active(self) -> bool:
        return (self.k2 != 0.0).any().item()

    def merge(self, other: "Sextupole") -> "Sextupole | None":
        """Merge only compatible integrators, preserving nonlinear kick positions."""
        if not (
            self.tracking_method == other.tracking_method
            and self.k2.equal(other.k2)
            and self.misalignment.equal(other.misalignment)
            and self.tilt.equal(other.tilt)
        ):
            return None
        if self.tracking_method == "drift_kick_drift" and not torch.equal(
            self.length / self.num_steps, other.length / other.num_steps
        ):
            return None

        return self.__class__(
            length=self.length + other.length,
            k2=self.k2,
            misalignment=self.misalignment,
            tilt=self.tilt,
            tracking_method=self.tracking_method,
            num_steps=self.num_steps + other.num_steps,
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

        plot_k2 = (
            self.k2[squash_index_for_unavailable_dims(vector_idx, self.k2.shape)]
            if len(self.k2.shape) > 0
            else self.k2
        )

        plot_s = (
            s[squash_index_for_unavailable_dims(vector_idx, s.shape)]
            if len(s.shape) > 0
            else s
        )
        plot_length = (
            self.length[squash_index_for_unavailable_dims(vector_idx, s.shape)]
            if len(self.length.shape) > 0
            else self.length
        )

        alpha = 1 if self.is_active else 0.2
        height = 0.8 * (plot_k2.sign() if self.is_active else 1)
        patch = Rectangle(
            (plot_s, 0), plot_length, height, color="tab:orange", alpha=alpha, zorder=2
        )
        ax.add_patch(patch)

    @property
    def defining_features(self) -> list[str]:
        return super().defining_features + [
            "length",
            "k2",
            "misalignment",
            "tilt",
            "num_steps",
        ]
