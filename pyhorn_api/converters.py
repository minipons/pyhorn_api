"""Backwards-compatible re-exports of schema→core conversion helpers.

The conversion logic lives on the schema classes as ``.to_core()`` methods
(defined in pyhorn_api/schemas.py).  This module re-exports the old symbols
so that any external code that imports from here keeps working.

Usage (new code):
    driver = req.driver.to_core()
    horn   = req.horn.to_core()

Usage (legacy / backwards-compatible):
    from pyhorn_api.converters import to_driver_specs, to_horn_geometry
    driver = to_driver_specs(req.driver)
    horn   = to_horn_geometry(req.horn)
"""

from pyhorn_api.schemas import (
    DriverSpecsIn,
    HornGeometryIn,
    PassiveRadiatorIn,
    VentedBoxIn,
)

#: Re-exported helpers — delegates to the schema's ``to_core()`` method.
to_driver_specs = DriverSpecsIn.to_core
to_horn_geometry = HornGeometryIn.to_core
