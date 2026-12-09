In the xradio project there is a schema for data, in the form of
executable Python code, so that data can be checked against it:

/LocalProjects/WorkingCopies/ngCasa/NRAO/xradio/src/xradio/measurement_set/schema.py

We also need calibration data stored in similar data structures with a
similar schema. 

There is a sketch of an implementation of this in 
/LocalProjects/WorkingCopies/ngCasa/NRAO/xradio/src/xradio/calibration_set/schema.py

Jon Kenyon made a sketch of a set of calibration tables that *doesn't*
go via the schema language of the above two schemas here:

/home/small/LocalProjects/WorkingCopies/3rdPartyRepos/CalTablesJK

What I want is code that bridges the gap. Specifically, something that
generates python objects in the spirit of the two schema.py files,
starting with the definitions in:

CalTablesJK/src/gain_skeletons/

## Implementation

The bridge lives in `schema_synthesis/synthesis.py`. Given a
`gain_skeletons.spec.CalSpec` (or registry name) it dynamically generates
annotated classes and passes them through xradio's
`xarray_dataarray_schema` / `xarray_dataset_schema` decorators, yielding
the same kind of schema classes that `calibration_set/schema.py` writes by
hand (compare its `FringeJonesXds` with `dataset_schema("fringe_fit")`).
Datasets built by `gain_skeletons.builder.make_gain_xds` validate against
the schema generated from the same CalSpec.

Coordinate schemas mirror `gain_skeletons.axes` rather than reusing the
MSv4 coordinate arrays, because the MSv4 ones require measure-valued
attributes (e.g. `FrequencyArray.reference_frequency`) that the
gain_skeletons demonstrator does not write.

## Environment and commands

No local venv; use the `caljk` conda env (has xarray/numpy/zarr but
neither project installed) with both source trees on PYTHONPATH:

```bash
export PYTHONPATH=/home/small/LocalProjects/WorkingCopies/ngCasa/NRAO/xradio/src:/home/small/LocalProjects/WorkingCopies/3rdPartyRepos/CalTablesJK/src
PY=/home/small/miniconda310/envs/caljk/bin/python

# Test suite (unittest; pytest is not installed in caljk)
$PY -m unittest discover -s tests -v

# Demo: print generated schemas and validate the whole registry
$PY -m schema_synthesis
```

A harmless `UserWarning` about the MSv2 converter (missing dask) is
emitted when importing xradio from this working copy.
