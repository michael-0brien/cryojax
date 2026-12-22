import numpy as np
import pytest
import scipy
from cryojax.constants import lorentz_factor_from_kilovolts, wavelength_from_kilovolts


_VOLTAGES = [80.0, 100.0, 120.0, 200.0, 300.0, 400.0]


def _rounded_wavelength(voltage_in_kilovolts):
    """The wavelength `cryojax` used to compute, as cisTEM does: Equation 2.5 of
    Spence, High-resolution electron microscopy, with rounded constants."""
    voltage = 1000.0 * voltage_in_kilovolts
    return 12.2639 / np.sqrt(voltage + 0.97845e-6 * voltage**2)


@pytest.mark.parametrize("voltage", _VOLTAGES)
def test_wavelength_agrees_with_the_rounded_formula(voltage):
    """The exact wavelength is the rounded one up to its rounding, and longer."""
    wavelength = float(wavelength_from_kilovolts(voltage))
    rounded = _rounded_wavelength(voltage)
    assert 0.0 < wavelength / rounded - 1.0 < 3e-5


@pytest.mark.parametrize("voltage", _VOLTAGES)
def test_wavelength_is_planck_over_the_relativistic_momentum(voltage):
    """`h / p`, with `p = m0 c sqrt(gamma^2 - 1)` from the Lorentz factor."""
    gamma = float(lorentz_factor_from_kilovolts(voltage))
    momentum = (
        scipy.constants.electron_mass
        * scipy.constants.speed_of_light
        * np.sqrt(gamma**2 - 1.0)
    )
    np.testing.assert_allclose(
        float(wavelength_from_kilovolts(voltage)),
        1e10 * scipy.constants.Planck / momentum,
        rtol=1e-12,
    )
