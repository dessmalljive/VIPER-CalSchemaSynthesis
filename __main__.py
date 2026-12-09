"""Demo: generate xradio schemas for every registered calibration type,
print their structure, and validate them against datasets built by
gain_skeletons.builder.make_gain_xds.

Run with:
    python -m schema_synthesis
"""

from gain_skeletons.builder import make_gain_xds
from xradio.schema.check import check_dataset
from xradio.schema.dataclass import xarray_dataclass_to_dataset_schema

from schema_synthesis import registry_schemas


def main() -> None:
    schemas = {}
    for name, cls in registry_schemas().items():
        schema = xarray_dataclass_to_dataset_schema(cls)
        issues = check_dataset(make_gain_xds(name), cls)
        verdict = "OK" if len(issues) == 0 else f"{len(issues)} issue(s)"
        print(f"{name} -> {cls.__name__} [{verdict}]")
        for var in schema.data_vars:
            units = next(
                (attr.default for attr in var.attributes if attr.name == "units"),
                None,
            )
            unit_str = f" [{units}]" if units is not None else ""
            print(f"  {var.name}({', '.join(var.dimensions[0])})"
                  f" {var.dtypes[0]}{unit_str}")
        for attr in schema.attributes:
            print(f"  attr {attr.name} = {attr.default!r}")
        if len(issues):
            print(issues)
        print()
        schemas[name] = schema
        return schemas


if __name__=='__main__':
    schemas = main()

if __name__ == "__main__":
    main()
