"""Bridge from gain_skeletons calibration specs to xradio schema classes."""

from schema_synthesis.synthesis import (
    coord_schema,
    dataset_schema,
    flag_array_schema,
    param_array_schema,
    registry_schemas,
)

__all__ = [
    "coord_schema",
    "dataset_schema",
    "flag_array_schema",
    "param_array_schema",
    "registry_schemas",
]
