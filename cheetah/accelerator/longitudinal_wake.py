from typing import Literal

import torch

from cheetah.accelerator.marker import Marker
from cheetah.particles import Beam, ParticleBeam, Species
from cheetah.utils.wakefields import track_longitudinal_wake


class LongitudinalWake(Marker):
    """Thin collective wake with integrated mode amplitudes.

    :param wake_modes: Tensor ``(..., num_modes, 4)`` of amplitude [V/C],
        damping [1/m], wave number [rad/m], and phase [turns].
    :param wake_num_bins: CIC/FFT grid size.
    :param wake_convention: ``energy`` for an energy kick at fixed tau, or
        ``bmad`` for a momentum kick at fixed Bmad z.
    :param wake_z_max: Optional maximum live bunch extent in metres.
    :param wake: Enable the wake.
    """

    def __init__(
        self,
        wake_modes: torch.Tensor,
        wake_num_bins: int = 8192,
        wake_convention: Literal["energy", "bmad"] = "energy",
        wake_z_max: torch.Tensor | None = None,
        wake: bool = True,
        name: str | None = None,
        sanitize_name: bool | None = None,
        metadata: dict | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__(
            name=name,
            sanitize_name=sanitize_name,
            metadata=metadata,
            device=device,
            dtype=dtype,
        )
        if (
            wake_modes.ndim < 2
            or wake_modes.shape[-1] != 4
            or wake_modes.shape[-2] == 0
        ):
            raise ValueError("wake_modes must have shape (..., num_modes, 4)")
        if (
            isinstance(wake_num_bins, bool)
            or not isinstance(wake_num_bins, int)
            or wake_num_bins < 4
        ):
            raise ValueError("wake_num_bins must be an integer of at least four")
        if wake_convention not in ("energy", "bmad"):
            raise ValueError("Unsupported wake_convention")
        self.register_buffer_or_parameter("wake_modes", wake_modes)
        if wake_z_max is None:
            self.register_buffer("wake_z_max", None)
        else:
            self.register_buffer_or_parameter("wake_z_max", wake_z_max)
        self.wake_num_bins = wake_num_bins
        self.wake_convention = wake_convention
        self.wake = wake

    @property
    def is_skippable(self) -> bool:
        return not self.wake

    def first_order_transfer_map(
        self, energy: torch.Tensor, species: Species
    ) -> torch.Tensor:
        if self.wake:
            raise ValueError("A collective wake cannot be represented by a map")
        return super().first_order_transfer_map(energy, species)

    def track(self, incoming: Beam) -> Beam:
        if not self.wake:
            return incoming.clone()
        if not isinstance(incoming, ParticleBeam):
            raise TypeError("Longitudinal wake tracking requires a ParticleBeam")
        return track_longitudinal_wake(
            incoming,
            self.wake_modes,
            self.wake_num_bins,
            convention=self.wake_convention,
            z_max=self.wake_z_max,
        )

    @property
    def defining_features(self) -> list[str]:
        return super().defining_features + [
            "wake_modes",
            "wake_num_bins",
            "wake_convention",
            "wake_z_max",
            "wake",
        ]
