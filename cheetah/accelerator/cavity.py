import math
from typing import Literal

import matplotlib.pyplot as plt
import torch
from cheetah.accelerator.drift import Drift
from cheetah.accelerator.element import Element
from cheetah.particles import Beam, ParameterBeam, ParticleBeam, Species
from cheetah.track_methods import drift_matrix
from cheetah.utils import (
    UniqueNameGenerator,
    cache_transfer_map,
    compute_relativistic_factors,
)
from cheetah.utils.autograd import log1pdiv
from cheetah.utils.wakefields import track_longitudinal_wake
from matplotlib.patches import Rectangle
from scipy import constants

generate_unique_name = UniqueNameGenerator(prefix="unnamed_element")


class Cavity(Element):
    """
    Accelerating cavity in a particle accelerator.

    NOTE: When computing the gradient on cavities with exactly zero energy gain, it is
        possible that some gradient components are lost. This is unlikely to cause
        (therefore do not hesitate to have cavities with zero voltage in your lattice),
        but this note is here to make you aware of this possibility.

    :param length: Total element length in meters, including inactive end regions.
    :param voltage: Voltage of the cavity in volts. NOTE: This assumes the physical
        voltage. Positive voltage will accelerate electron-like particles.
        For particle with charge `n * e`, the energy gain on crest will be
        `n * voltage`.
    :param phase: Phase of the cavity in degrees.
    :param frequency: Frequency of the cavity in Hz.
    :param cavity_type: Type of the cavity. Traveling-wave transverse transport uses
        exact reference momenta, including at non-ultrarelativistic energies.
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
    :param active_length: Active RF length in meters. If provided, it must be positive
        and no greater than `length`. The remaining length is split into equal entrance
        and exit drifts. If `None`, the full `length` is active, preserving the existing
        model.
    :param tracking_method: ``"cavity"`` preserves the legacy transport.
        ``"drift_kick_drift"`` uses symplectic traveling-wave particle tracking,
        including phase slip, exact time of flight, and RF fringe kicks.
    :param num_steps: Number of active-body integration steps for particle tracking.
    :param wake: Enable a longitudinal mode wake at the physical cavity midpoint.
        Requires traveling-wave ``drift_kick_drift`` particle tracking.
    :param wake_modes: Tensor ``(..., num_modes, 4)`` containing amplitude [V/C],
        damping [1/m], wave number [rad/m] and phase [turns]. The causal kernel is
        ``A exp(-d s) sin(2 pi phi - k s)``. Independent of RF frequency.
    :param wake_num_bins: CIC/FFT grid size. Refine to check numerical convergence.
    :param wake_scale_with_length: Multiply mode amplitudes by the total cavity
        length. When enabled, supplied amplitudes have units V/C/m.
    :param wake_convention: ``energy`` applies an energy kick at fixed tau;
        ``bmad`` applies a momentum kick at fixed Bmad z for electrons/positrons.
        ``bmad_20260508`` is an opt-in compatibility mode that normalizes the
        wake with the physical cavity exit reference momentum, reproducing the
        observed behavior of Bmad 20260508. It is not the direct physical kick.
        ``bmad_20260508_post_midpoint`` uses the reference momentum after an
        RF kick at the midpoint, when present. It is a separately opt-in
        compatibility approximation tested on LCLS K21_3C.
        ``bmad_20260508_source`` derives the wake reference from source RF
        bookkeeping using ``wake_reference_position``, without cavity-name rules.
    :param wake_z_max: Optional positive maximum live bunch extent in metres.
    :param wake_reference_position: Source bookkeeping position relative to the
        physical cavity entrance [m], required by ``bmad_20260508_source``.
        This selects the reference momentum, not the physical kick location.
        Reconvert after changing source geometry or placement. Source-compatible
        bookkeeping requires float64 geometry; the physical default is unchanged.
    """

    supported_tracking_methods = ["cavity", "drift_kick_drift"]

    def __init__(
        self,
        length: torch.Tensor,
        voltage: torch.Tensor | None = None,
        phase: torch.Tensor | None = None,
        frequency: torch.Tensor | None = None,
        cavity_type: Literal["standing_wave", "traveling_wave"] = "standing_wave",
        name: str | None = None,
        sanitize_name: bool | None = None,
        metadata: dict | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        active_length: torch.Tensor | None = None,
        tracking_method: Literal["cavity", "drift_kick_drift"] = "cavity",
        num_steps: int = 256,
        wake: bool = False,
        wake_modes: torch.Tensor | None = None,
        wake_num_bins: int = 8192,
        wake_scale_with_length: bool = False,
        wake_convention: Literal[
            "energy",
            "bmad",
            "bmad_20260508",
            "bmad_20260508_post_midpoint",
            "bmad_20260508_source",
        ] = "energy",
        wake_z_max: torch.Tensor | None = None,
        wake_reference_position: torch.Tensor | None = None,
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__(
            name=name, sanitize_name=sanitize_name, metadata=metadata, **factory_kwargs
        )

        self.length = length
        if active_length is None:
            self.register_buffer("active_length", None)
        else:
            self.register_buffer_or_parameter("active_length", active_length)

        self.register_buffer_or_parameter(
            "voltage",
            voltage if voltage is not None else torch.tensor(0.0, **factory_kwargs),
        )
        self.register_buffer_or_parameter(
            "phase",
            phase if phase is not None else torch.tensor(0.0, **factory_kwargs),
        )
        self.register_buffer_or_parameter(
            "frequency",
            frequency if frequency is not None else torch.tensor(0.0, **factory_kwargs),
        )

        self.cavity_type = cavity_type
        self.tracking_method = tracking_method
        if (
            not isinstance(num_steps, int)
            or isinstance(num_steps, bool)
            or num_steps < 1
        ):
            raise ValueError("num_steps must be a positive integer")
        self.num_steps = num_steps
        for feature, value in (
            ("wake_modes", wake_modes),
            ("wake_z_max", wake_z_max),
            ("wake_reference_position", wake_reference_position),
        ):
            if value is None:
                self.register_buffer(feature, None)
            else:
                self.register_buffer_or_parameter(feature, value)
        self.wake = wake
        self.wake_num_bins = wake_num_bins
        self.wake_scale_with_length = wake_scale_with_length
        self.wake_convention = wake_convention
        if self.wake:
            self._validate_wake()

    def _validate_wake(self) -> None:
        """Reject unsupported settings, including configurations changed after init."""
        if (
            self.tracking_method != "drift_kick_drift"
            or self.cavity_type != "traveling_wave"
        ):
            raise ValueError("Cavity wakes require traveling_wave drift_kick_drift")
        if (
            self.wake_modes is None
            or self.wake_modes.ndim < 2
            or self.wake_modes.shape[-1] != 4
            or self.wake_modes.shape[-2] == 0
        ):
            raise ValueError("wake=True requires wake_modes shaped (..., num_modes, 4)")
        if (
            isinstance(self.wake_num_bins, bool)
            or not isinstance(self.wake_num_bins, int)
            or self.wake_num_bins < 4
        ):
            raise ValueError("wake_num_bins must be an integer of at least four")
        if self.wake_convention not in (
            "energy",
            "bmad",
            "bmad_20260508",
            "bmad_20260508_post_midpoint",
            "bmad_20260508_source",
        ):
            raise ValueError("Unsupported wake_convention")
        if self.wake_convention == "bmad_20260508_source":
            position = self.wake_reference_position
            active = self.length if self.active_length is None else self.active_length
            if position is None:
                raise ValueError(
                    "Source wake bookkeeping requires wake_reference_position"
                )
            if any(
                value.dtype != torch.float64
                for value in (position, self.length, active)
            ):
                raise ValueError("Source wake bookkeeping requires float64 geometry")
            if not torch.all(
                torch.isfinite(position) & (position >= 0.0) & (position <= self.length)
            ):
                raise ValueError("wake_reference_position must lie within the cavity")

    def _bmad_wake_reference_fraction(self) -> torch.Tensor:
        """Reproduce Bmad's position-based RF index, including boundary roundoff."""
        active = self.length if self.active_length is None else self.active_length
        step_length = active * (1.0 / self.num_steps)
        relative = (
            self.wake_reference_position - 0.5 * (self.length - active)
        ) / step_length
        index = torch.where(relative <= 0.0, 0.0, relative.trunc() + 1.0)
        return ((index - 0.5) / self.num_steps).clamp(0.0, 1.0)

    def _apply_wake(
        self, incoming: ParticleBeam, entrance_energy: torch.Tensor
    ) -> ParticleBeam:
        """Apply the integrated physical-cavity wake once, independent of slicing."""
        modes = self.wake_modes
        if self.wake_scale_with_length:
            modes = torch.cat(
                (
                    modes[..., :1] * self.length[..., None, None],
                    modes[..., 1:].expand(
                        *torch.broadcast_shapes(modes.shape[:-2], self.length.shape),
                        modes.shape[-2],
                        3,
                    ),
                ),
                dim=-1,
            )
        convention = self.wake_convention
        if convention in (
            "bmad_20260508",
            "bmad_20260508_post_midpoint",
            "bmad_20260508_source",
        ):
            mass = incoming.species.mass_eV
            gain = -(
                self.voltage
                * self.phase.deg2rad().cos()
                * incoming.species.num_elementary_charges
            )
            exit_energy = entrance_energy + gain
            if not torch.all(torch.isfinite(exit_energy) & (exit_energy > mass)):
                raise ValueError("Cavity exit reference energy must exceed rest energy")
            wake_reference_energy = incoming.energy
            if convention == "bmad_20260508_source":
                wake_reference_energy = (
                    entrance_energy + gain * self._bmad_wake_reference_fraction()
                )
            elif (
                convention == "bmad_20260508_post_midpoint" and self.num_steps % 2 == 0
            ):
                wake_reference_energy = wake_reference_energy + gain / self.num_steps
            if not torch.all(
                torch.isfinite(wake_reference_energy) & (wake_reference_energy > mass)
            ):
                raise ValueError("Wake reference energy must exceed rest energy")
            midpoint_momentum = (wake_reference_energy.square() - mass.square()).sqrt()
            exit_momentum = (exit_energy.square() - mass.square()).sqrt()
            scale = midpoint_momentum / exit_momentum
            modes = torch.cat(
                (
                    modes[..., :1] * scale[..., None, None],
                    modes[..., 1:].expand(
                        *torch.broadcast_shapes(modes.shape[:-2], scale.shape),
                        modes.shape[-2],
                        3,
                    ),
                ),
                dim=-1,
            )
            convention = "bmad"
        return track_longitudinal_wake(
            incoming,
            modes,
            self.wake_num_bins,
            convention=convention,
            z_max=self.wake_z_max,
        )

    @property
    def is_active(self) -> bool:
        return (self.voltage != 0).any().item()

    @property
    def is_skippable(self) -> bool:
        return self.tracking_method == "cavity" and not self.is_active and not self.wake

    @cache_transfer_map
    def first_order_transfer_map(
        self, energy: torch.Tensor, species: Species
    ) -> torch.Tensor:
        if self.wake:
            raise ValueError("A collective cavity wake cannot be represented by a map")
        if self.tracking_method == "drift_kick_drift":

            def track_coordinates(coordinates):
                """Linearise the same integrator used for nonlinear particles."""
                particles = torch.cat((coordinates, coordinates.new_ones(1)))[None]
                beam = ParticleBeam(particles=particles, energy=energy, species=species)
                return self._track_drift_kick_drift(beam).particles[..., 0, :6]

            coordinates = energy.new_zeros(6)
            jacobian = torch.func.jacrev(track_coordinates)(coordinates)
            matrix = jacobian.new_zeros((*jacobian.shape[:-2], 7, 7))
            matrix[..., :6, :6] = jacobian
            matrix[..., 6, 6] = 1.0
            return matrix
        matrix = self._cavity_rmatrix(energy, species)
        if self.active_length is None:
            return matrix
        end_length = (self.length - self.active_length) / 2.0
        outgoing_energy = (
            energy
            - self.voltage * self.phase.deg2rad().cos() * species.num_elementary_charges
        )
        return (
            drift_matrix(end_length, outgoing_energy, species)
            @ matrix
            @ drift_matrix(end_length, energy, species)
        )

    def track(self, incoming: Beam) -> Beam:
        """Track through the active RF region and any symmetric inactive end drifts."""
        if self.wake:
            self._validate_wake()
            if not isinstance(incoming, ParticleBeam):
                raise TypeError("Cavity wake tracking requires a ParticleBeam")
            return self.track_slice(incoming, 0.0, 1.0, incoming.energy)
        if self.tracking_method == "drift_kick_drift":
            if not isinstance(incoming, ParticleBeam):
                raise TypeError("Nonlinear cavity tracking requires a ParticleBeam")
            return self._track_drift_kick_drift(incoming)
        if self.active_length is None:
            return self._track_active(
                incoming,
                self.length,
                self.first_order_transfer_map(incoming.energy, incoming.species),
            )
        matrix = self._cavity_rmatrix(incoming.energy, incoming.species)
        drift = Drift(length=(self.length - self.active_length) / 2.0)
        outgoing = self._track_active(drift.track(incoming), self.active_length, matrix)
        return drift.track(outgoing)

    def rf_fraction(self, fraction: float) -> torch.Tensor:
        """Return the reference voltage fraction before a fractional slice endpoint."""
        if not 0.0 <= fraction <= 1.0:
            raise ValueError("RF slice fraction must be between zero and one")
        active = self.length if self.active_length is None else self.active_length
        if fraction == 1.0:
            return active.new_ones(())
        coordinate = (self.length * fraction - (self.length - active) / 2) / active
        return ((coordinate * self.num_steps).ceil() - 0.5).clamp(
            0.0, float(self.num_steps)
        ) / self.num_steps

    def track_slice(
        self,
        incoming: ParticleBeam,
        start: float,
        end: float,
        entrance_energy: torch.Tensor,
    ) -> ParticleBeam:
        """Track original RF slices; apply any midpoint wake in (start, end] once."""
        if self.tracking_method != "drift_kick_drift":
            raise ValueError("RF slicing requires drift_kick_drift tracking")
        if not 0.0 <= start < end <= 1.0:
            raise ValueError("RF slicing requires 0 <= start < end <= 1")
        if self.wake:
            self._validate_wake()
            if not isinstance(incoming, ParticleBeam):
                raise TypeError("Cavity wake tracking requires a ParticleBeam")
            if start < 0.5 <= end:
                incoming = self._track_drift_kick_drift(
                    incoming, start=start, end=0.5, entrance_energy=entrance_energy
                )
                incoming = self._apply_wake(incoming, entrance_energy)
                if end == 0.5:
                    return incoming
                start = 0.5
        return self._track_drift_kick_drift(
            incoming, start=start, end=end, entrance_energy=entrance_energy
        )

    def _track_drift_kick_drift(
        self,
        incoming: ParticleBeam,
        *,
        start: float = 0.0,
        end: float = 1.0,
        entrance_energy: torch.Tensor | None = None,
    ) -> ParticleBeam:
        """Integrate the traveling-wave Hamiltonian in energy/time coordinates."""
        if self.cavity_type != "traveling_wave":
            raise ValueError("Nonlinear cavity tracking requires traveling_wave")
        active = self.length if self.active_length is None else self.active_length
        if not torch.all(
            torch.isfinite(self.length)
            & torch.isfinite(active)
            & (active > 0.0)
            & (active <= self.length)
        ):
            raise ValueError("active_length must satisfy 0 < active_length <= length")
        mass = incoming.species.mass_eV
        energy = incoming.energy.unsqueeze(-1)
        if not torch.all(energy > mass):
            raise ValueError("Cavity entrance energy must exceed the rest energy")
        momentum = (energy.square() - mass.square()).sqrt()
        x, y, tau = incoming.x, incoming.y, incoming.tau
        px, py = incoming.px * momentum, incoming.py * momentum
        deviation = incoming.p * momentum
        voltage = (-self.voltage * incoming.species.num_elementary_charges).unsqueeze(
            -1
        )
        phase = self.phase.deg2rad().unsqueeze(-1)
        wave_number = (
            2.0 * torch.pi * self.frequency / constants.speed_of_light
        ).unsqueeze(-1)
        gradient = voltage / active.unsqueeze(-1)
        end_length = ((self.length - active) / 2.0).unsqueeze(-1)
        step_length = (active / self.num_steps).unsqueeze(-1)
        step_voltage = voltage / self.num_steps

        def drift(distance):
            """Advance exact free flight, avoiding subtraction of nearly equal times."""
            nonlocal x, y, tau
            particle_energy = energy + deviation
            longitudinal_squared = (
                particle_energy.square() - mass.square() - px.square() - py.square()
            )
            if not torch.all((particle_energy > mass) & (longitudinal_squared > 0.0)):
                raise ValueError(
                    "Cavity particle has nonpositive longitudinal momentum"
                )
            longitudinal = longitudinal_squared.sqrt()
            reference_momentum = (energy.square() - mass.square()).sqrt()
            difference = (
                -mass.square() * deviation * (2.0 * energy + deviation)
                + energy.square() * (px.square() + py.square())
            ) / (
                (particle_energy * reference_momentum + energy * longitudinal)
                * longitudinal
                * reference_momentum
            )
            x = x + distance * px / longitudinal
            y = y + distance * py / longitudinal
            tau = tau + distance * difference

        def fringe(sign):
            """Apply the canonical RF lens and its associated transverse energy kick."""
            nonlocal px, py, deviation
            particle_phase = phase - wave_number * tau
            lens = sign * gradient * particle_phase.cos() / 2.0
            px = px - lens * x
            py = py - lens * y
            deviation = deviation + (
                sign
                * gradient
                * wave_number
                * particle_phase.sin()
                * (x.square() + y.square())
                / 4.0
            )

        def kick(fraction):
            """Advance reference energy and particle energy deviation together."""
            nonlocal energy, deviation
            half_slip = wave_number * tau / 2.0
            deviation = deviation + (
                2.0
                * fraction
                * step_voltage
                * (phase - half_slip).sin()
                * half_slip.sin()
            )
            energy = energy + fraction * step_voltage * phase.cos()
            if not torch.all(energy > mass):
                raise ValueError("Cavity exit energy must exceed the rest energy")

        if entrance_energy is None:
            drift(end_length)
            fringe(1.0)
            kick(0.5)
            for index in range(self.num_steps):
                drift(step_length)
                kick(0.5 if index == self.num_steps - 1 else 1.0)
        else:
            left = (self.length * start).unsqueeze(-1)
            right = (self.length * end).unsqueeze(-1)
            cursor = left
            first = max(
                0, int(((left - end_length) / step_length).floor().min().item())
            )
            last = min(
                self.num_steps,
                int(((right - end_length) / step_length).ceil().max().item()),
            )
            for index in range(first, last + 1):
                position = end_length + index * step_length
                stop = position.maximum(left).minimum(right)
                drift(stop - cursor)
                cursor = stop
                apply = (position >= left) & ((position < right) | (end == 1.0))
                if index == 0:
                    fringe(apply.to(energy))
                kick(apply * (0.5 if index in (0, self.num_steps) else 1.0))
                if index == self.num_steps:
                    fringe(-apply.to(energy))
            drift(right - cursor)
        # Use the exact reference endpoint instead of accumulating rounding error
        outgoing_energy = (
            incoming.energy if entrance_energy is None else entrance_energy
        ) - (
            self.voltage
            * self.phase.deg2rad().cos()
            * incoming.species.num_elementary_charges
            * (1.0 if entrance_energy is None else self.rf_fraction(end))
        )
        energy = outgoing_energy.unsqueeze(-1)
        if entrance_energy is None:
            fringe(-1.0)
            drift(end_length)
        outgoing_momentum = (energy.square() - mass.square()).sqrt()
        coordinates = torch.broadcast_tensors(
            x,
            px / outgoing_momentum,
            y,
            py / outgoing_momentum,
            tau,
            deviation / outgoing_momentum,
        )
        return ParticleBeam(
            particles=torch.stack((*coordinates, torch.ones_like(coordinates[0])), -1),
            energy=outgoing_energy,
            particle_charges=incoming.particle_charges,
            survival_probabilities=incoming.survival_probabilities,
            s=incoming.s + self.length * (end - start),
            species=incoming.species,
        )

    def _track_active(
        self, incoming: Beam, length: torch.Tensor, tm: torch.Tensor
    ) -> Beam:
        """Track the active RF region using its existing nonlinear cavity model."""
        gamma0, igamma2, beta0 = compute_relativistic_factors(
            incoming.energy, incoming.species.mass_eV
        )

        phi = self.phase.deg2rad()

        if isinstance(incoming, ParameterBeam):
            outgoing_mu = (tm @ incoming.mu.unsqueeze(-1)).squeeze(-1)
            outgoing_cov = tm @ incoming.cov @ tm.mT
        else:  # ParticleBeam
            outgoing_particles = incoming.particles @ tm.mT
        delta_energy = (
            self.voltage * phi.cos() * incoming.species.num_elementary_charges * -1
        )

        T566 = 1.5 * length * igamma2 / beta0.pow(3)
        T556 = self.length.new_zeros(())
        T555 = self.length.new_zeros(())

        k = 2.0 * torch.pi * self.frequency / constants.speed_of_light
        outgoing_energy = incoming.energy + delta_energy
        gamma1, _, beta1 = compute_relativistic_factors(
            outgoing_energy, incoming.species.mass_eV
        )

        if isinstance(incoming, ParameterBeam):
            outgoing_mu[..., 5] = incoming.mu[..., 5] * incoming.energy * beta0 / (
                outgoing_energy * beta1
            ) + self.voltage * beta0 / (outgoing_energy * beta1) * (
                (-incoming.mu[..., 4] * beta0 * k + phi).cos() - phi.cos()
            )
            outgoing_cov[..., 5, 5] = incoming.cov[..., 5, 5]
        else:  # ParticleBeam
            outgoing_particles[..., 5] = incoming.particles[
                ..., 5
            ] * incoming.energy.unsqueeze(-1) * beta0.unsqueeze(-1) / (
                outgoing_energy.unsqueeze(-1) * beta1.unsqueeze(-1)
            ) + self.voltage.unsqueeze(
                -1
            ) * beta0.unsqueeze(
                -1
            ) / (
                outgoing_energy.unsqueeze(-1) * beta1.unsqueeze(-1)
            ) * (
                (
                    -incoming.particles[..., 4] * beta0.unsqueeze(-1) * k.unsqueeze(-1)
                    + phi.unsqueeze(-1)
                ).cos()
                - phi.cos().unsqueeze(-1)
            )

        dgamma = self.voltage / incoming.species.mass_eV

        # TODO: Branch stays in for now because no proper limit exists and would
        # probably require a different model altogether.
        if (delta_energy > 0).any():
            T566 = (
                length
                * (beta0.pow(3) * gamma0.pow(3) - beta1.pow(3) * gamma1.pow(3))
                / (
                    2.0
                    * beta0
                    * beta1.pow(3)
                    * gamma0
                    * (gamma0 - gamma1)
                    * gamma1.pow(3)
                )
            )
            T556 = (
                beta0
                * k
                * length
                * dgamma
                * gamma0
                * (beta1.pow(3) * gamma1.pow(3) + beta0 * (gamma0 - gamma1.pow(3)))
                * phi.sin()
                / (beta1.pow(3) * gamma1.pow(3) * (gamma0 - gamma1).square())
            )
            T555 = (
                beta0.square()
                * k.square()
                * length
                * dgamma
                / 2.0
                * (
                    dgamma
                    * (
                        2.0 * gamma0 * gamma1.pow(3) * (beta0 * beta1.pow(3) - 1.0)
                        + gamma0.square()
                        + 3.0 * gamma1.square()
                        - 2.0
                    )
                    / (beta1.pow(3) * gamma1.pow(3) * (gamma0 - gamma1).pow(3))
                    * phi.sin().square()
                    - (gamma1 * gamma0 * (beta1 * beta0 - 1.0) + 1.0)
                    / (beta1 * gamma1 * (gamma0 - gamma1).square())
                    * phi.cos()
                )
            )

        if isinstance(incoming, ParameterBeam):
            outgoing_mu[..., 4] = outgoing_mu[..., 4] + (
                T566 * incoming.mu[..., 5].square()
                + T556 * incoming.mu[..., 4] * incoming.mu[..., 5]
                + T555 * incoming.mu[..., 4].square()
            )
            outgoing_cov[..., 4, 4] = (
                T566 * incoming.cov[..., 5, 5].square()
                + T556 * incoming.cov[..., 4, 5] * incoming.cov[..., 5, 5]
                + T555 * incoming.cov[..., 4, 4].square()
            )
            outgoing_cov[..., 4, 5] = (
                T566 * incoming.cov[..., 5, 5].square()
                + T556 * incoming.cov[..., 4, 5] * incoming.cov[..., 5, 5]
                + T555 * incoming.cov[..., 4, 4].square()
            )
            outgoing_cov[..., 5, 4] = outgoing_cov[..., 4, 5]
        else:  # ParticleBeam
            outgoing_particles[..., 4] = outgoing_particles[..., 4] + (
                T566.unsqueeze(-1) * incoming.particles[..., 5].square()
                + T556.unsqueeze(-1)
                * incoming.particles[..., 4]
                * incoming.particles[..., 5]
                + T555.unsqueeze(-1) * incoming.particles[..., 4].square()
            )

        if isinstance(incoming, ParameterBeam):
            outgoing = ParameterBeam(
                mu=outgoing_mu,
                cov=outgoing_cov,
                energy=outgoing_energy,
                total_charge=incoming.total_charge,
                s=incoming.s + length,
                species=incoming.species,
                device=outgoing_mu.device,
                dtype=outgoing_mu.dtype,
            )
            return outgoing
        else:  # ParticleBeam
            outgoing = ParticleBeam(
                particles=outgoing_particles,
                energy=outgoing_energy,
                particle_charges=incoming.particle_charges,
                survival_probabilities=incoming.survival_probabilities,
                s=incoming.s + length,
                species=incoming.species,
                device=outgoing_particles.device,
                dtype=outgoing_particles.dtype,
            )
            return outgoing

    def _cavity_rmatrix(self, energy: torch.Tensor, species: Species) -> torch.Tensor:
        """Produces an R-matrix for a cavity when it is on, i.e. voltage > 0.0."""
        assert torch.all(energy > 0), "Initial energy must be larger than 0"
        factory_kwargs = {"device": self.length.device, "dtype": self.length.dtype}
        length = self.length if self.active_length is None else self.active_length
        if self.active_length is not None and not torch.all(
            torch.isfinite(length)
            & (length > 0.0)
            & (length <= self.length)
            & torch.isfinite(self.length)
        ):
            raise ValueError(
                "active_length must be finite and satisfy 0 < active_length <= length"
            )

        phi = self.phase.deg2rad()
        effective_voltage = -self.voltage * species.num_elementary_charges
        delta_energy = effective_voltage * phi.cos()

        Ei = energy / species.mass_eV
        dE = delta_energy / species.mass_eV
        Ef = Ei + dE
        Ep = dE / length  # Derivative of the energy

        k = 2 * torch.pi * self.frequency / constants.speed_of_light

        if self.cavity_type == "standing_wave":
            alpha = (
                math.sqrt(0.125)
                * effective_voltage
                / energy
                * log1pdiv(delta_energy / energy)
            )
            beta0 = (1 - Ei.square().reciprocal()).sqrt()
            beta1 = (1 - Ef.square().reciprocal()).sqrt()

            r11 = alpha.cos() - math.sqrt(2.0) * phi.cos() * alpha.sin()
            r12 = (alpha / torch.pi).sinc() * log1pdiv(delta_energy / energy) * length
            r21 = -(
                effective_voltage
                / ((energy + delta_energy) * math.sqrt(2.0) * length)
                * (0.5 + phi.cos().square())
                * alpha.sin()
            )

            r22 = Ei / Ef * (alpha.cos() + math.sqrt(2.0) * phi.cos() * alpha.sin())

            # TODO: Branch stays in for now because no proper limit exists and would
            # probably require a different model altogether.
            r55 = 1.0 + (
                k
                * length
                * beta0
                * phi.tan()
                * (Ei * Ef * (beta0 * beta1 - 1) + 1)
                / (beta1 * Ef * dE)
            ).where(dE != 0.0, 0.0)
            r56 = -length / (Ef.square() * Ei * beta1) * (Ef + Ei) / (beta1 + beta0)
            r65 = k * phi.sin() * effective_voltage / (beta1 * (energy + delta_energy))
            r66 = Ei / Ef * beta0 / beta1

        elif self.cavity_type == "traveling_wave":
            # Reference paper: Rosenzweig and Serafini, PhysRevE, Vol.49, p.1599,(1994)
            assert torch.all(Ei > 1.0) and torch.all(
                Ef > 1.0
            ), "Traveling-wave entrance and exit energies must exceed the rest energy"
            Pi = (Ei.square() - 1.0).sqrt()
            Pf = (Ef.square() - 1.0).sqrt()
            log_ratio_slope = (1.0 + (Ei + Ef) / (Pi + Pf)) / (Ei + Pi)
            vector_shape = torch.broadcast_shapes(
                length.shape, dE.shape, Ei.shape, Ef.shape
            )

            M_body = torch.eye(2, **factory_kwargs).repeat((*vector_shape, 1, 1))
            # Stable form of `L * Pi * log((Ef + Pf) / (Ei + Pi)) / dE`
            M_body[..., 0, 1] = (
                length * Pi * log_ratio_slope * log1pdiv(dE * log_ratio_slope)
            )
            M_body[..., 1, 1] = Pi / Pf

            M_f_entry = torch.eye(2, **factory_kwargs).repeat((*vector_shape, 1, 1))
            M_f_entry[..., 1, 0] = -Ep / (2 * Pi)

            M_f_exit = torch.eye(2, **factory_kwargs).repeat((*vector_shape, 1, 1))
            M_f_exit[..., 1, 0] = Ep / (2 * Pf)

            M_combined = M_f_exit @ M_body @ M_f_entry

            r11 = M_combined[..., 0, 0]
            r12 = M_combined[..., 0, 1]
            r21 = M_combined[..., 1, 0]
            r22 = M_combined[..., 1, 1]
            r55 = self.length.new_ones(())
            r56 = self.length.new_zeros(())
            r65 = k * torch.sin(phi) * effective_voltage / (energy + delta_energy)
            # Preserve the existing longitudinal model
            r66 = Ei / Ef * (1.0 + 0.5 * (dE / Ei).log1p())
        else:
            raise ValueError(f"Invalid cavity type: {self.cavity_type}")

        # Make sure that all matrix elements have the same shape
        r11, r12, r21, r22, r55, r56, r65, r66 = torch.broadcast_tensors(
            r11, r12, r21, r22, r55, r56, r65, r66
        )

        R = torch.eye(7, **factory_kwargs).repeat((*r11.shape, 1, 1))
        R[..., 0, 0] = r11
        R[..., 0, 1] = r12
        R[..., 1, 0] = r21
        R[..., 1, 1] = r22
        R[..., 2, 2] = r11
        R[..., 2, 3] = r12
        R[..., 3, 2] = r21
        R[..., 3, 3] = r22
        R[..., 4, 4] = r55
        R[..., 4, 5] = r56
        R[..., 5, 4] = r65
        R[..., 5, 5] = r66

        return R

    def plot(
        self, s: float, vector_idx: tuple | None = None, ax: plt.Axes | None = None
    ) -> plt.Axes:
        ax = ax or plt.subplot(111)

        plot_s = s[vector_idx] if s.dim() > 0 else s
        plot_length = self.length[vector_idx] if self.length.dim() > 0 else self.length

        alpha = 1 if self.is_active else 0.2
        height = 0.4

        patch = Rectangle(
            (plot_s, 0), plot_length, height, color="gold", alpha=alpha, zorder=2
        )
        ax.add_patch(patch)

    @property
    def defining_features(self) -> list[str]:
        return super().defining_features + [
            "length",
            "voltage",
            "phase",
            "frequency",
            "cavity_type",
            "active_length",
            "num_steps",
            "wake",
            "wake_modes",
            "wake_num_bins",
            "wake_scale_with_length",
            "wake_convention",
            "wake_z_max",
            "wake_reference_position",
        ]
