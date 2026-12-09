"""Tests for the gain_skeletons -> xradio schema bridge.

The structural expectations below restate the shapes of a few calibration
types independently of the registry, in the same spirit as CalTablesJK's
tests: the generated schemas are checked against a statement of intent, not
against the code that produced them.
"""

import unittest

import numpy

from gain_skeletons.builder import make_gain_xds
from gain_skeletons.registry import list_cal_types
from xradio.schema.check import check_dataset
from xradio.schema.dataclass import xarray_dataclass_to_dataset_schema

from schema_synthesis import dataset_schema, registry_schemas


def _issues(xds, schema_cls):
    return check_dataset(xds, schema_cls)


class TestRegistryValidation(unittest.TestCase):
    def test_every_registry_dataset_validates(self):
        for name, schema_cls in registry_schemas().items():
            with self.subTest(cal_type=name):
                issues = _issues(make_gain_xds(name), schema_cls)
                self.assertEqual(len(issues), 0, str(issues))

    def test_size_overrides_still_validate(self):
        schema_cls = dataset_schema("bandpass")
        xds = make_gain_xds("bandpass", n_time=2, n_antenna=3, n_frequency=5)
        self.assertEqual(len(_issues(xds, schema_cls)), 0)

    def test_circular_receptors_still_validate(self):
        schema_cls = dataset_schema("antenna_gain")
        xds = make_gain_xds("antenna_gain", receptor_labels=("R", "L"))
        self.assertEqual(len(_issues(xds, schema_cls)), 0)


class TestStructure(unittest.TestCase):
    """Expected shapes, restated independently of registry.py."""

    def test_fringe_fit_schema_structure(self):
        schema = xarray_dataclass_to_dataset_schema(dataset_schema("fringe_fit"))

        polarised = ["time", "antenna_name", "frequency", "receptor_label"]
        unpolarised = ["time", "antenna_name", "frequency"]
        expected = {
            "PHASE": (polarised, "<f8", "deg"),
            "DELAY": (polarised, "<f8", "s"),
            "RATE": (polarised, "<f8", "s/s"),
            "DISP_DELAY": (unpolarised, "<f8", "s"),
            "FLAG": (unpolarised, "|b1", None),
        }
        data_vars = {var.name: var for var in schema.data_vars}
        self.assertEqual(list(data_vars), list(expected))
        for name, (dims, dtype, units) in expected.items():
            var = data_vars[name]
            self.assertEqual(var.dimensions, [dims], name)
            self.assertEqual(var.dtypes, [dtype], name)
            attrs = {attr.name: attr for attr in var.attributes}
            if units is None:
                self.assertNotIn("units", attrs, name)
            else:
                self.assertEqual(attrs["units"].default, units, name)
                self.assertEqual(attrs["units"].literal, [units], name)

        self.assertEqual([coord.name for coord in schema.coordinates], polarised)

    def test_antenna_positions_flag_has_no_parameter_axis(self):
        schema = xarray_dataclass_to_dataset_schema(dataset_schema("antenna_positions"))
        data_vars = {var.name: var for var in schema.data_vars}
        self.assertEqual(
            data_vars["ANTENNA_POSITION_OFFSET"].dimensions,
            [["time", "antenna_name", "parameter_label"]],
        )
        self.assertEqual(data_vars["FLAG"].dimensions, [["time", "antenna_name"]])

    def test_dataset_attributes(self):
        schema = xarray_dataclass_to_dataset_schema(dataset_schema("bandpass"))
        attrs = {attr.name: attr for attr in schema.attributes}
        self.assertEqual(attrs["cal_type"].literal, ["bandpass"])
        self.assertEqual(attrs["direction_dependent"].default, False)
        self.assertEqual(attrs["jones_structure"].literal, ["diagonal"])
        self.assertIn("description", attrs)

    def test_no_jones_structure_field_when_spec_has_none(self):
        schema = xarray_dataclass_to_dataset_schema(dataset_schema("opacity"))
        attr_names = [attr.name for attr in schema.attributes]
        self.assertNotIn("jones_structure", attr_names)

    def test_ionosphere_is_direction_dependent(self):
        schema = xarray_dataclass_to_dataset_schema(dataset_schema("ionosphere"))
        attrs = {attr.name: attr for attr in schema.attributes}
        self.assertEqual(attrs["direction_dependent"].default, True)
        self.assertEqual(
            [coord.name for coord in schema.coordinates],
            ["direction", "time", "antenna_name"],
        )


class TestConstruction(unittest.TestCase):
    def test_generated_class_constructs_conforming_dataset(self):
        schema_cls = dataset_schema("fringe_fit")
        xds = make_gain_xds("fringe_fit")
        rebuilt = schema_cls(
            PHASE=xds.PHASE,
            DELAY=xds.DELAY,
            RATE=xds.RATE,
            DISP_DELAY=xds.DISP_DELAY,
            FLAG=xds.FLAG,
            time=xds.time,
            antenna_name=xds.antenna_name,
            frequency=xds.frequency,
            receptor_label=xds.receptor_label,
        )
        self.assertEqual(sorted(rebuilt.data_vars), sorted(xds.data_vars))
        self.assertEqual(rebuilt.attrs["cal_type"], "fringe_fit")
        self.assertEqual(len(_issues(rebuilt, schema_cls)), 0)


class TestViolationsDetected(unittest.TestCase):
    def setUp(self):
        self.schema_cls = dataset_schema("fringe_fit")
        self.xds = make_gain_xds("fringe_fit")

    def test_missing_flag(self):
        self.assertGreater(
            len(_issues(self.xds.drop_vars("FLAG"), self.schema_cls)), 0
        )

    def test_wrong_units(self):
        bad = self.xds.copy(deep=True)
        bad["PHASE"].attrs["units"] = "cycles"
        self.assertGreater(len(_issues(bad, self.schema_cls)), 0)

    def test_wrong_dtype(self):
        bad = self.xds.copy(deep=True)
        bad["DELAY"] = bad["DELAY"].astype(numpy.float32)
        self.assertGreater(len(_issues(bad, self.schema_cls)), 0)

    def test_wrong_cal_type(self):
        bad = self.xds.copy(deep=True)
        bad.attrs["cal_type"] = "bandpass"
        self.assertGreater(len(_issues(bad, self.schema_cls)), 0)

    def test_transposed_dimensions(self):
        bad = self.xds.copy(deep=True)
        bad["PHASE"] = bad["PHASE"].transpose(
            "receptor_label", "frequency", "antenna_name", "time"
        )
        self.assertGreater(len(_issues(bad, self.schema_cls)), 0)

    def test_schema_of_one_type_rejects_another(self):
        self.assertGreater(
            len(_issues(make_gain_xds("bandpass"), self.schema_cls)), 0
        )


class TestRegistryCoverage(unittest.TestCase):
    def test_registry_schemas_covers_every_type(self):
        self.assertEqual(tuple(registry_schemas()), list_cal_types())

    def test_registry_schemas_are_cached(self):
        first = registry_schemas()
        second = registry_schemas()
        for name in first:
            self.assertIs(first[name], second[name])


if __name__ == "__main__":
    unittest.main()
