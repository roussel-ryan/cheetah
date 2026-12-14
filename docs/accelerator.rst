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
``wake_z_max`` optionally rejects a live bunch longer than the fitted domain.
Refine ``wake_num_bins`` to check CIC/FFT discretisation; its default is not
a convergence guarantee for a particular wake fit.

All wake settings survive cloning and LatticeJSON round trips, and mode
tensors follow device/dtype moves and support autograd. ``wake=False`` retains
the original RF transport. ``Segment.track_with_csr`` retains enabled wakes
exactly once at each cavity midpoint, even across source or CSR slice
boundaries; no separate wake kick should be inserted by the caller.
