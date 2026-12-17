.. Documents accelerator subpackage

Accelerator
===========

.. automodule:: accelerator.aperture
    :members:
    :undoc-members:

.. automodule:: accelerator.bpm
    :members:
    :undoc-members:

.. automodule:: accelerator.cavity
    :members:
    :undoc-members:

.. automodule:: accelerator.combined_corrector
    :members:
    :undoc-members:

.. automodule:: accelerator.custom_transfer_map
    :members:
    :undoc-members:

.. automodule:: accelerator.dipole
    :members:
    :undoc-members:

.. automodule:: accelerator.drift
    :members:
    :undoc-members:

.. automodule:: accelerator.element
    :members:
    :undoc-members:

.. automodule:: accelerator.horizontal_corrector
    :members:
    :undoc-members:

.. automodule:: accelerator.longitudinal_wake
    :members:
    :undoc-members:

.. automodule:: accelerator.marker
    :members:
    :undoc-members:

.. automodule:: accelerator.patch
    :members:
    :undoc-members:

.. automodule:: accelerator.quadrupole
    :members:
    :undoc-members:

.. automodule:: accelerator.rbend
    :members:
    :undoc-members:

.. automodule:: accelerator.screen
    :members:
    :undoc-members:

.. automodule:: accelerator.segment
    :members:
    :undoc-members:

.. automodule:: accelerator.sextupole
    :members:
    :undoc-members:

.. automodule:: accelerator.solenoid
    :members:
    :undoc-members:

.. automodule:: accelerator.space_charge_kick
    :members:
    :undoc-members:

.. automodule:: accelerator.transverse_deflecting_cavity
    :members:
    :undoc-members:

.. automodule:: accelerator.undulator
    :members:
    :undoc-members:

.. automodule:: accelerator.vertical_corrector
    :members:
    :undoc-members:

Longitudinal cavity wakes
------------------------

``Cavity(wake=True, wake_modes=...)`` applies a thin longitudinal wake at the
physical cavity midpoint during ordinary element and segment tracking.
Currently this requires ``cavity_type="traveling_wave"``,
``tracking_method="drift_kick_drift"`` and a ``ParticleBeam``. Unsupported
tracking methods and collective transfer-map requests raise an error rather
than dropping the wake.

Each row of ``wake_modes`` contains amplitude, damping, wave number and phase:
``A exp(-d s) sin(2 pi phi - k s)`` for nonnegative head-to-tail separation.
The units are V/C, 1/m, rad/m and turns. With ``wake_scale_with_length=True``,
amplitudes instead have units V/C/m and are multiplied by the physical cavity
length. These modes are independent of the accelerating RF frequency.

``wake_convention="energy"`` (default) applies an energy kick at fixed tau.
``wake_convention="bmad"`` uses Bmad's short-range mode convention: momentum
kick at fixed z, sampled in -z, for electrons/positrons.
``wake_convention="bmad_20260508"`` is an opt-in cavity normalization
compatibility mode, not the direct physical wake calculation.
``wake_convention="bmad_20260508_post_midpoint"`` is a separate opt-in
approximation that uses the reference momentum after an RF kick at the midpoint,
if present. It has been tested locally against Bmad 20260508 for LCLS K21_3C;
it is not a generally validated Bmad convention.
``wake_z_max`` optionally rejects a live bunch longer than the fitted domain.
Refine ``wake_num_bins`` to check CIC/FFT discretisation; its default is not
a convergence guarantee for a particular wake fit.

All wake settings survive cloning and LatticeJSON round trips, and mode
tensors follow device/dtype moves and support autograd. ``wake=False`` retains
the original RF transport. ``Segment.track_with_csr`` retains enabled wakes
exactly once at each cavity midpoint, even across source or CSR slice
boundaries; no separate wake kick should be inserted by the caller.
``LongitudinalWake`` applies the same integrated mode kick at a zero-length
location, for example a resistive-wall wake marker. Its amplitudes must already
include any source scaling. It is also retained during CSR tracking.
