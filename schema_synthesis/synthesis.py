"""Synthesise xradio schema classes from gain_skeletons calibration specs.

The two sides of the bridge:

* ``gain_skeletons`` (CalTablesJK) declares calibration types as *data*:
  :class:`~gain_skeletons.spec.CalSpec` objects holding
  :class:`~gain_skeletons.spec.ParamSpec` parameters, which
  :func:`~gain_skeletons.builder.make_gain_xds` interprets to build datasets.

* ``xradio`` declares dataset schemas as *code*: annotated classes passed
  through :func:`~xradio.schema.bases.xarray_dataset_schema` and
  :func:`~xradio.schema.bases.xarray_dataarray_schema`, in the style of
  ``xradio.measurement_set.schema`` and ``xradio.calibration_set.schema``.

This module turns the former into the latter. Given a CalSpec it generates
the schema classes that the sketch in ``xradio/calibration_set/schema.py``
writes by hand -- compare ``FringeJonesXds`` there with
``dataset_schema("fringe_fit")`` here. The generated classes are real xradio
schemas: they can be checked against datasets with
:func:`xradio.schema.check.check_dataset`, and their constructors build
schema-conforming datasets. Every dataset ``make_gain_xds`` produces
validates against the schema generated from the same CalSpec.

Correspondence, per CalSpec:

* each ParamSpec becomes one ``@xarray_dataarray_schema`` class, carrying
  exactly the axes the parameter declares and its ``units`` as a literal
  attribute;
* the single FLAG becomes one array schema over the spec's axes less
  :data:`gain_skeletons.builder.UNFLAGGED_AXES`;
* the CalSpec becomes one ``@xarray_dataset_schema`` class with one
  ``Dataof`` field per parameter plus FLAG, one ``Coordof`` field per axis,
  and the builder's dataset attributes (``cal_type``,
  ``direction_dependent``, ``jones_structure``, ``description``).

Coordinate schemas mirror what ``gain_skeletons.axes`` actually writes
rather than reusing the MSv4 coordinate arrays: the MSv4 ``FrequencyArray``,
for instance, requires measure-valued ``reference_frequency`` and
``spectral_window_name`` attributes that the gain_skeletons demonstrator
does not produce. Where the attribute vocabularies overlap (time,
frequency) they follow the MSv4 spelling.
"""

from __future__ import annotations

import dataclasses
import functools
import re
from typing import Literal, Optional

import numpy

from gain_skeletons.builder import FLAG_NAME, UNFLAGGED_AXES
from gain_skeletons.registry import get_spec, list_cal_types
from gain_skeletons.spec import CalSpec, ParamSpec
from xradio.schema.bases import xarray_dataarray_schema, xarray_dataset_schema
from xradio.schema.typing import Attr, Coordof, Data, Dataof

_MISSING = dataclasses.MISSING


def _camel(name: str) -> str:
    """Convert a snake_case name to CamelCase for a class name.

    Args:
        name: A name such as "fringe_fit" or "DISP_DELAY".

    Returns:
        The CamelCase form, such as "FringeFit" or "DispDelay".
    """
    return "".join(part.capitalize() for part in re.split(r"[_\W]+", name) if part)


def _dims_type(axes: tuple[str, ...]):
    """Build the dimensions half of a Data annotation.

    Args:
        axes: Axis names, in canonical order.

    Returns:
        A ``tuple[Literal[...], ...]`` type suitable for ``Data[dims, dtype]``.
    """
    if not axes:
        return tuple[()]
    return tuple[tuple(Literal[axis] for axis in axes)]


def _make_class(name: str, doc: str, fields) -> type:
    """Create a plain annotated class, ready for an xradio schema decorator.

    Args:
        name: Class name (also used as qualname).
        doc: Class docstring. Must be non-empty: the xradio schema extractor
            calls inspect.cleandoc on it unconditionally.
        fields: Sequence of (field name, annotation, default) triples, where
            a default of dataclasses.MISSING means the field is required.
            Required fields must precede defaulted ones, as for a dataclass.

    Returns:
        The new class, not yet decorated.
    """
    annotations = {}
    namespace = {"__doc__": doc, "__module__": __name__, "__annotations__": annotations}
    for field_name, annotation, default in fields:
        annotations[field_name] = annotation
        if default is not _MISSING:
            namespace[field_name] = default
    cls = type(name, (), namespace)
    cls.__qualname__ = name
    return cls


# Field triples for each axis's coordinate schema, mirroring the coordinate
# factories in gain_skeletons.axes: same dtype, same attributes. Attributes
# whose value is fixed are literals with defaults; attributes whose value
# varies per dataset (integration_time, reference_frequency, channel_width)
# are required plain floats.
_COORD_FIELDS = {
    "time": (
        ("data", Data[Literal["time"], numpy.float64], _MISSING),
        ("integration_time", Attr[float], _MISSING),
        ("type", Attr[Literal["time"]], "time"),
        ("units", Attr[Literal["s"]], "s"),
        ("scale", Attr[Literal["utc"]], "utc"),
        ("format", Attr[Literal["unix"]], "unix"),
    ),
    "frequency": (
        ("data", Data[Literal["frequency"], numpy.float64], _MISSING),
        ("reference_frequency", Attr[float], _MISSING),
        ("channel_width", Attr[float], _MISSING),
        ("type", Attr[Literal["spectral_coord"]], "spectral_coord"),
        ("units", Attr[Literal["Hz"]], "Hz"),
        ("observer", Attr[Literal["topo"]], "topo"),
    ),
    "antenna_name": (
        ("data", Data[Literal["antenna_name"], str], _MISSING),
        ("long_name", Optional[Attr[str]], "Antenna name"),
    ),
    "direction": (
        ("data", Data[Literal["direction"], numpy.int64], _MISSING),
        ("long_name", Optional[Attr[str]], "Direction index"),
    ),
    "receptor_label": (
        ("data", Data[Literal["receptor_label"], str], _MISSING),
        ("long_name", Optional[Attr[str]], "Receptor label"),
    ),
    "parameter_label": (
        ("data", Data[Literal["parameter_label"], str], _MISSING),
        ("long_name", Optional[Attr[str]], "Parameter label"),
    ),
}


@functools.lru_cache(maxsize=None)
def coord_schema(axis: str) -> type:
    """Return the coordinate array schema class for one axis.

    One class exists per axis, shared by every generated schema that uses
    the axis, so Coordof references across generated datasets agree.

    Args:
        axis: A canonical axis name, such as "time" or "parameter_label".

    Returns:
        An ``@xarray_dataarray_schema`` class for the axis's coordinate.

    Raises:
        KeyError: If the axis is not a known canonical axis.
    """
    fields = _COORD_FIELDS[axis]
    cls = _make_class(
        f"{_camel(axis)}CoordArray",
        f"Model of the ``{axis}`` coordinate, generated to match "
        f"``gain_skeletons.axes.{axis}`` coordinate factories.",
        fields,
    )
    return xarray_dataarray_schema(cls)


def param_array_schema(spec: CalSpec, param: ParamSpec) -> type:
    """Generate the data array schema for one calibration parameter.

    Args:
        spec: The calibration type the parameter belongs to, used for
            naming and documentation.
        param: The parameter to describe.

    Returns:
        An ``@xarray_dataarray_schema`` class with exactly the axes the
        parameter declares, its dtype, and its units as a literal attribute.
    """
    dtype = numpy.dtype(param.dtype).type
    fields = [("data", Data[_dims_type(param.axes), dtype], _MISSING)]
    fields += [(axis, Coordof[coord_schema(axis)], _MISSING) for axis in param.axes]
    fields.append(("units", Attr[Literal[param.units]], param.units))
    cls = _make_class(
        f"{_camel(spec.name)}{_camel(param.name)}Array",
        f"Calibration parameter ``{param.name}`` of calibration type "
        f"``{spec.name}``, in ``{param.units}``. Generated from its ParamSpec.",
        fields,
    )
    cls = xarray_dataarray_schema(cls)
    cls.__param_spec__ = param
    return cls


def flag_array_schema(spec: CalSpec) -> type:
    """Generate the FLAG array schema for a calibration type.

    The flag covers every axis some parameter uses, less the component axes
    (gain_skeletons.builder.UNFLAGGED_AXES): a flag marks a whole solution
    bad, so it never carries receptor_label or parameter_label.

    Args:
        spec: The calibration type.

    Returns:
        An ``@xarray_dataarray_schema`` class for the boolean flag.
    """
    flag_axes = tuple(axis for axis in spec.axes if axis not in UNFLAGGED_AXES)
    fields = [("data", Data[_dims_type(flag_axes), bool], _MISSING)]
    fields += [(axis, Coordof[coord_schema(axis)], _MISSING) for axis in flag_axes]
    fields.append(("long_name", Optional[Attr[str]], "Solution flag"))
    cls = _make_class(
        f"{_camel(spec.name)}FlagArray",
        f"Solution flag for calibration type ``{spec.name}``. True or "
        "nonzero marks the whole solution bad.",
        fields,
    )
    return xarray_dataarray_schema(cls)


def dataset_schema(spec: CalSpec | str) -> type:
    """Generate the dataset schema class for a calibration type.

    This is the generated counterpart of a hand-written class such as
    ``xradio.calibration_set.schema.FringeJonesXds``: one Dataof field per
    parameter, one FLAG, one Coordof field per axis, and the dataset
    attributes the gain_skeletons builder writes.

    Args:
        spec: A CalSpec, or the name of a registered calibration type.

    Returns:
        An ``@xarray_dataset_schema`` class. Datasets built by
        ``make_gain_xds`` from the same spec conform to it, and calling the
        class constructs a conforming ``xarray.Dataset``.

    Raises:
        KeyError: If spec is a name that is not registered.
    """
    spec = get_spec(spec) if isinstance(spec, str) else spec

    fields = []
    for param in spec.parameters:
        fields.append((param.name, Dataof[param_array_schema(spec, param)], _MISSING))
    fields.append((FLAG_NAME, Dataof[flag_array_schema(spec)], _MISSING))
    for axis in spec.axes:
        fields.append((axis, Coordof[coord_schema(axis)], _MISSING))

    fields.append(("cal_type", Attr[Literal[spec.name]], spec.name))
    fields.append(("direction_dependent", Attr[bool], spec.direction_dependent))
    # The builder omits these attributes rather than writing null values, so
    # a spec without them yields a schema without the fields.
    if spec.jones_structure is not None:
        fields.append(
            ("jones_structure", Attr[Literal[spec.jones_structure]], spec.jones_structure)
        )
    if spec.description:
        fields.append(("description", Attr[str], spec.description))

    doc = f"Calibration dataset schema for calibration type ``{spec.name}``."
    if spec.description:
        doc += f"\n\n{spec.description}"
    doc += "\n\nGenerated from its gain_skeletons CalSpec."

    cls = _make_class(f"{_camel(spec.name)}Xds", doc, fields)
    cls = xarray_dataset_schema(cls)
    cls.__cal_spec__ = spec
    return cls


@functools.lru_cache(maxsize=None)
def _registry_dataset_schema(name: str) -> type:
    """Cached dataset schema for one registered calibration type."""
    return dataset_schema(name)


def registry_schemas() -> dict[str, type]:
    """Generate dataset schema classes for every registered calibration type.

    Returns:
        Registry name to generated ``@xarray_dataset_schema`` class. Classes
        are cached, so repeated calls return the same objects.
    """
    return {name: _registry_dataset_schema(name) for name in list_cal_types()}
