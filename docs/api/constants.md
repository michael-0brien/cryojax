# Physical constants

Physical constants and unit conversions for simulating cryo-EM images.

## Scattering factor parameters

Tabulated parameters of electron scattering factors, used to approximate the electrostatic potential of atoms.

::: cryojax.constants.PengScatteringFactorParameters

---

!!! warning

    Only electron scattering factors for elements found in PDB files (e.g. proteins, DNA/RNA,
    small molecules) are supported when instantiating atom scattering factor parameters. These are the following `atomic_numbers`:

        - 1: Hydrogen
        - 6: Carbon
        - 7: Nitrogen
        - 8: Oxygen
        - 9: Fluorine
        - 11: Sodium
        - 12: Magnesium
        - 15: Phosphorus
        - 16: Sulfur
        - 17: Chlorine
        - 19: Potassium
        - 20: Calcium
        - 25: Manganese
        - 26: Iron
        - 27: Cobalt
        - 29: Copper
        - 30: Zinc

    If `atomic_numbers` contains values not in this list, scattering
    factor parameters returned yield `numpy.nan` values or an
    index out of bounds error. To check if
    `atomic_numbers` is a valid array, use
    [`cryojax.constants.check_atomic_numbers_supported`][].

---

::: cryojax.constants.check_atomic_numbers_supported


## Physical units

::: cryojax.constants.wavelength_from_kilovolts

---

::: cryojax.constants.lorentz_factor_from_kilovolts

---

::: cryojax.constants.interaction_constant_from_kilovolts



## Converting between common conventions

::: cryojax.constants.b_factor_to_variance

---

::: cryojax.constants.variance_to_b_factor
