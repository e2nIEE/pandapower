# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

__all__ = [
    "DeserializationNotAllowed",
    "FromSerializable",
    "FromSerializableRegistry",
    "JSONSerializableClass",
    "PPJSONDecoder",
    "PPJSONEncoder",
    "controller_to_serializable",
    "coords_to_df",
    "decrypt_string",
    "df_to_coords",
    "dicts_to_pandas",
    "encrypt_string",
    "from_dict_of_dfs",
    "get_raw_data_from_pickle",
    "isinstance_partial",
    "mkdirs_if_not_existent",
    "pp_hook",
    "restore_all_dtypes",
    "to_dict_of_dfs",
    "to_dict_with_coord_transform",
    "to_serializable",
    "transform_net_with_df_and_geo",
    "with_signature",
]

import copy
import importlib
import io
import json
import logging
import numbers
import os
import sys
import types
import weakref
from ast import literal_eval
from enum import Enum
from functools import partial, singledispatch
from importlib.util import find_spec
from inspect import _findclass, isclass  # type: ignore[attr-defined]
from typing import ClassVar
from warnings import warn

import geojson
import networkx
import numpy
import numpy as np
import pandas as pd
import pandas.errors
from deepdiff.diff import DeepDiff
from networkx.readwrite import json_graph
from numpy import allclose, equal, generic, isnan, ndarray
from numpy import any as anynp

from pandapower.auxiliary import _preserve_dtypes, get_free_id, soft_dependency_error
from pandapower.network import pandapowerNet
from pandapower.network_structure import get_std_type_structure_dict

if find_spec("pandas") and find_spec("pandas.testing"):
    from pandas.testing import assert_frame_equal, assert_series_equal
else:
    from pandas.util.testing import assert_frame_equal, assert_series_equal  # type: ignore[no-redef,import-not-found]

if find_spec("cryptography"):
    from cryptography.fernet import Fernet  # type: ignore

    cryptography_INSTALLED = True
else:
    cryptography_INSTALLED = False

if find_spec("hashlib"):
    import hashlib

    hashlib_INSTALLED = True
else:
    hashlib_INSTALLED = False

if find_spec("base64"):
    import base64

    base64_INSTALLED = True
else:
    base64_INSTALLED = False

if find_spec("zlib"):
    import zlib

    zlib_INSTALLED = True
else:
    zlib_INSTALLED = False

if find_spec("geopandas"):
    import geopandas

    GEOPANDAS_INSTALLED = True
else:
    GEOPANDAS_INSTALLED = False

if find_spec("shapely"):
    import shapely.geometry

    SHAPELY_INSTALLED = True
else:
    SHAPELY_INSTALLED = False

logger = logging.getLogger(__name__)


MODULE_RENAMES = {
    # Support for pandapower networks older than version 4.0
    #  (these renames can be removed once support for older networks is dropped):
    "pandapower.control.controller.DERController.DERControl": "pandapower.control.controller.DERController.der_control",
    "pandapower.control.controller.DERController.DERBasics": "pandapower.control.controller.DERController.der_basics",
    "pandapower.control.controller.DERController.PQVAreas": "pandapower.control.controller.DERController.pqv_areas",
    "pandapower.control.controller.DERController.QModels": "pandapower.control.controller.DERController.q_models",
    "pandapower.control.controller.trafo.ContinuousTapControl": "pandapower.control.controller.trafo.continuous_tap_control",
    "pandapower.control.controller.trafo.DiscreteTapControl": "pandapower.control.controller.trafo.discrete_tap_control",
    "pandapower.control.controller.trafo.TapDependentImpedance": "pandapower.control.controller.trafo.tap_dependent_impedance",
    "pandapower.control.controller.trafo.VmSetTapControl": "pandapower.control.controller.trafo.vm_set_tap_control",
}


def coords_to_df(value, geotype="line"):
    columns = ["x", "y", "coords"] if geotype == "bus" else ["coords"]
    geo = pd.DataFrame(columns=columns, index=value.index)
    if "coords" in value.columns and any(~value.coords.isnull()):
        k = max(len(v) for v in value.coords.values)
        v = numpy.empty((len(value), k * 2))
        v.fill(numpy.nan)
        for i, idx in enumerate(value.index):
            # get coords and convert them to x1, y1, x2, y2...
            coords = value.at[idx, "coords"]
            if coords is None:
                continue
            v[i, : len(coords) * 2] = numpy.array(coords).flatten()
        geo = pd.DataFrame(v, index=value.index)
        geo.columns = [f"{w}{i}" for i in range(k) for w in "xy"]
    if geotype == "bus":
        geo["x"] = value["x"].values
        geo["y"] = value["y"].values
    return geo


def to_dict_of_dfs(
    net, include_results=False, include_std_types=True, include_parameters=True, include_empty_tables=True
):
    dodfs = {}
    dtypes = []
    parameters = {}  # pd.DataFrame(columns=["parameter"])
    for item, value in net.items():
        # don't save internal variables and results (if not explicitly specified)
        if item.startswith("_") or (item.startswith("res") and not include_results):
            continue
        elif item == "std_types":
            if not include_std_types:
                continue
            std_type_structure_dict = get_std_type_structure_dict()
            for t in net.std_types:  # which are ["line", "trafo", "trafo3w", "fuse"]
                if net.std_types[t]:  # avoid empty Excel sheets for std_types if empty
                    type_df = pd.DataFrame(net.std_types[t]).T
                    if t == "fuse":
                        for c in type_df.columns:
                            type_df[c] = type_df[c].apply(lambda x: str(x) if isinstance(x, list) else x)
                    std_type_structure = std_type_structure_dict[t]
                    for el in std_type_structure:
                        if el in type_df.columns:
                            type_df[el] = type_df[el].astype(std_type_structure[el])
                    dodfs[f"{t}_std_types"] = type_df
            continue
        elif item == "profiles":
            for t in net.profiles:  # which could be e.g. "sgen", "gen", "load", ...
                if net.profiles[t].shape[0]:  # avoid empty Excel sheets for std_types if empty
                    dodfs[f"{t}_profiles"] = pd.DataFrame(net.profiles[t])
            continue
        elif item == "user_pf_options":
            if len(value) > 0:
                dodfs["user_pf_options"] = pd.DataFrame(value, index=[0])
            continue
        elif isinstance(value, (int, float, bool, str, numbers.Number)):
            # attributes of primitive types are just stored in a DataFrame "parameters"
            parameters[item] = value
            continue
        elif not isinstance(value, pd.DataFrame):
            logger.warning(f"Could not serialize net.{item}")
            continue

        # value is pandas DataFrame
        if not include_empty_tables and value.empty:
            continue

        if item == "bus_geodata":
            geo = coords_to_df(value, geotype="bus")
            if GEOPANDAS_INSTALLED and isinstance(value, geopandas.GeoDataFrame):
                geo["geometry"] = [s.to_wkt() for s in net.bus_geodata.geometry.values]
            dodfs[item] = geo
        elif item == "line_geodata":
            geo = coords_to_df(value, geotype="line")
            if GEOPANDAS_INSTALLED and isinstance(value, geopandas.GeoDataFrame):
                geo["geometry"] = [s.to_wkt() for s in net.line_geodata.geometry.values]
            dodfs[item] = geo
        elif "object" in value.columns:
            columns = [c for c in value.columns if c != "object"]
            tab = value[columns].copy()
            tab["object"] = value["object"].apply(lambda x: json.dumps(x, cls=PPJSONEncoder, indent=2))
            tab = tab[value.columns]
            if "recycle" in tab.columns:
                tab["recycle"] = tab["recycle"].apply(json.dumps)
            dodfs[item] = tab
        elif item == "q_capability_characteristic":
            item_dtypes = value.dtypes.astype(str).to_dict()
            columns = [c for c in value.columns if item_dtypes[c] != "object"]
            to_json_columns = [c for c in value.columns if item_dtypes[c] == "object"]
            tab = value[columns].copy()
            for to_json_col in to_json_columns:
                tab[to_json_col] = value[to_json_col].apply(lambda x: json.dumps(x, cls=PPJSONEncoder, indent=2))
            tab = tab[value.columns]
            dodfs[item] = tab
        elif "geo" in value.columns:
            columns = [c for c in value.columns if c != "geo"]
            tab = value[columns].copy()
            tab["geo"] = value["geo"].apply(lambda x: json.dumps(x, cls=PPJSONEncoder, indent=2))
            tab = tab[value.columns]
            dodfs[item] = tab
        else:
            dodfs[item] = value
        # save dtypes
        for column, dtype in value.dtypes.items():
            dtypes.append((item, column, str(dtype)))
    dodfs["dtypes"] = pd.DataFrame(dtypes, columns=["element", "column", "dtype"])
    if include_parameters and len(parameters) > 0:
        dodfs["parameters"] = pd.DataFrame(parameters, index=[0])
    return dodfs


def dicts_to_pandas(json_dict):
    warn(
        "This function is deprecated and will be removed in a future release.\r\n"
        "Please resave your grid using the current pandapower version.",
        DeprecationWarning,
    )
    pd_dict = {}
    for k in sorted(json_dict):
        if isinstance(json_dict[k], dict):
            pd_dict[k] = pd.DataFrame.from_dict(json_dict[k], orient="columns")
            if pd_dict[k].shape[0] == 0:  # skip empty dataframes
                continue
            if pd_dict[k].index[0].isdigit():
                pd_dict[k].set_index(pd_dict[k].index.astype(numpy.int64), inplace=True)
        else:
            raise UserWarning("The network is an old version or corrupt. Try to use the old load function")
    return pd_dict


def df_to_coords(net: pandapowerNet, item, table):
    # converts dataframe to coords in net
    num_points = len(table.columns) // 2
    net[item] = pd.DataFrame(index=table.index, columns=net[item].columns)
    if item == "bus_geodata":
        num_points -= 1
        net[item].loc[:, ["x", "y"]] = table.loc[:, ["x", "y"]]

    for i in table.index:
        coords = table.loc[i]
        # for i, coords in table.iterrows():
        coord = [
            (coords[f"x{nr:.0f}"], coords[f"y{nr:.0f}"]) for nr in range(num_points) if pd.notnull(coords[f"x{nr:.0f}"])
        ]
        if len(coord):
            net[item].loc[i, "coords"] = coord


def from_dict_of_dfs(dodfs, net=None, add_basic_std_types=True):
    if net is None:
        net = pandapowerNet(name="", add_stdtypes=add_basic_std_types)
    for item, table in dodfs.items():
        if item == "dtypes":
            continue
        elif item == "parameters":
            for c in dodfs["parameters"].columns:
                val = dodfs["parameters"].at[0, c]
                if isinstance(val, (bool, np.bool_)):
                    val = bool(val)
                net[c] = val
                if c == "name" and pd.isnull(net[c]):
                    net[c] = ""
            continue
        elif item in ["line_geodata", "bus_geodata"]:
            pass
        #    table = table.rename_axis(net[item].index.name)
        #    df_to_coords(net, item, table)
        elif item.endswith("_std_types"):
            # when loaded from Excel, the lists in the DataFrame cells are strings -> we want to convert them back
            # to lists here. There is probably a better way to deal with it.
            item_name = item.replace("_std_types", "")
            if item_name not in net:
                for c in table.columns:
                    table[c] = table[c].apply(
                        lambda x: json.loads(x) if isinstance(x, str) and x.startswith("[") else x
                    )
            # remove nan from std_types dicts
            net["std_types"][item_name] = {
                name: {k: v for k, v in tab.items() if not isinstance(v, float) or pd.notnull(v)}
                for name, tab in table.T.to_dict().items()
            }
            continue  # don't go into try…except
        elif item.endswith("_profiles"):
            if "profiles" not in net:
                net["profiles"] = {}
            table = table.rename_axis(None)
            net["profiles"][item[:-9]] = table
            continue  # don't go into try…except
        elif item == "user_pf_options":
            net["user_pf_options"] = dict(zip(table.columns, table.values[0]))
            continue  # don't go into try…except
        else:
            for json_column in ("object", "recycle", "q_max_characteristic", "q_min_characteristic"):
                if json_column in table.columns:
                    table[json_column] = table[json_column].apply(lambda x: json.loads(x, cls=PPJSONDecoder))
            if not isinstance(table.index, pd.MultiIndex):
                name = net[item].index.name if item in net else None
                table = table.rename_axis(name)
            net[item] = table
            # convert geodata to geojson
            if item in ["bus", "line"] and "geo" in table.columns:
                table.geo = table.geo.mask(table.geo == '"<NA>"', pd.NA)
                table.geo = table.geo.apply(lambda x: geojson.loads(x, cls=PPJSONDecoder) if pd.notna(x) else x)
                if item == "bus":
                    _warn_non_point_bus_geo(table.geo)
        # set the index to be Int
        try:
            net[item] = net[item].set_index(net[item].index.astype(np.int64))
        except (TypeError, ValueError):
            # TypeError or ValueError: if not int index (e.g. str)
            pass
    if "dtypes" in dodfs:
        restore_all_dtypes(net, dodfs["dtypes"])
    elif "dtypes" in net:
        restore_all_dtypes(net, net["dtypes"])
    return net


def _geo_type(geo) -> str | None:
    """Return the geojson type of a geodata entry, given as an object or as its string representation."""
    if isinstance(geo, str):
        try:
            geo = json.loads(geo)
        except ValueError:
            return None
    return geo.get("type") if isinstance(geo, dict) else None


def _is_missing(value) -> bool:
    """True for None, NaN and pd.NA. A list or another container is not a missing value."""
    return value is None or (pd.api.types.is_scalar(value) and bool(pd.isna(value)))


def _warn_non_point_bus_geo(geo: pd.Series) -> None:
    """Log a warning for bus geodata that is not a geojson Point, as create_bus does for coords."""
    not_point = [idx for idx, g in geo.items() if not _is_missing(g) and _geo_type(g) != "Point"]
    if not_point:
        logger.warning(
            f"The geodata of the buses {not_point} is not a geojson Point. There is no support for other"
            " geodata on a bus. Some functionality might not work as intended. Use at your own risk."
        )


def restore_all_dtypes(net: pandapowerNet, dtypes):
    for _, v in dtypes.iterrows():
        try:
            if v["dtype"] == "object":
                c = net[v.element][v.column]
                net[v.element][v.column] = numpy.where(c.isnull(), None, c)
            net[v.element][v.column] = net[v.element][v.column].astype(v["dtype"])
        except KeyError:
            pass
        except pandas.errors.IntCastingNaNError:
            logger.info(f"could not convert dtype in {v.element}: {v.column}")


def to_dict_with_coord_transform(net: pandapowerNet, point_geo_columns, line_geo_columns):
    save_net = {}
    for key, item in net.items():
        if hasattr(item, "columns") and "geometry" in item.columns:
            # we convert shapely-objects to primitive data-types on a deepcopy
            item = copy.deepcopy(item)
            if key in point_geo_columns and not isinstance(item.geometry.values[0], tuple):
                item["geometry"] = item.geometry.apply(lambda x: (x.x, x.y))
            elif key in line_geo_columns and not isinstance(item.geometry.values[0], list):
                item["geometry"] = item.geometry.apply(lambda x: list(x.coords))

        save_net[key] = (
            {"DF": item.to_dict("split"), "dtypes": dict(zip(item.columns, item.dtypes))}
            if isinstance(item, pd.DataFrame)
            else item
        )
    return save_net


def get_raw_data_from_pickle(filename):
    if hasattr(filename, "read"):
        net = pd.read_pickle(filename)
    elif not os.path.isfile(filename):
        raise UserWarning(f"File {filename} does not exist!!")
    else:
        with open(filename, "rb") as f:
            net = pd.read_pickle(f)
    return net


def transform_net_with_df_and_geo(net: pandapowerNet, point_geo_columns, line_geo_columns):
    try:
        epsg = net.gis_epsg_code
    except AttributeError:
        epsg = None

    for key, item in net.items():
        if isinstance(item, dict) and "DF" in item:
            df_dict = item["DF"]
            if "columns" in df_dict:
                # make sure the index is Int
                try:
                    df_index = pd.Index(df_dict["index"], dtype=numpy.int64)
                except TypeError:
                    df_index = df_dict["index"]
                if GEOPANDAS_INSTALLED and "geometry" in df_dict["columns"] and epsg is not None:
                    # convert primitive data-types to shapely-objects
                    if key in point_geo_columns:
                        data = {"x": [row[0] for row in df_dict["data"]], "y": [row[1] for row in df_dict["data"]]}
                        geo = [shapely.geometry.Point(row[2][0], row[2][1]) for row in df_dict["data"]]
                    elif key in line_geo_columns:
                        data = {"coords": [row[0] for row in df_dict["data"]]}
                        geo = [shapely.geometry.LineString(row[1]) for row in df_dict["data"]]

                    net[key] = geopandas.GeoDataFrame(data, crs=f"epsg:{epsg}", geometry=geo, index=df_index)
                else:
                    net[key] = pd.DataFrame(columns=df_dict["columns"], index=df_index, data=df_dict["data"])
            else:
                net[key] = pd.DataFrame.from_dict(df_dict)
                if "columns" in item:
                    net[key] = net[key].reindex(item["columns"], axis=1)

            if "dtypes" in item and ("columns" not in df_dict or "geometry" not in df_dict["columns"]):
                try:
                    # only works with pandas 0.19 or newer
                    net[key] = net[key].astype(item["dtypes"])
                except Exception:  # noqa: BLE001
                    # works with pandas <0.19
                    for column in net[key].columns:
                        net[key][column] = net[key][column].astype(item["dtypes"][column])


def isinstance_partial(obj, cls):
    # this function shall make sure that for the given classes, no default string functions are
    # used, but the registered ones (to_serializable registry)
    if isinstance(obj, (pandapowerNet, tuple, numpy.floating)):
        return False
    return isinstance(obj, cls)


class DeserializationNotAllowed(Exception):
    """Raised when deserialization of a type is blocked by the security allowlist."""


# builtins names that pandapower serializes (json_tuple/set/frozenset/complex), excluding unsafe `builtins` like eval, exec, type
_SAFE_BUILTIN_NAMES = frozenset({"complex", "tuple", "set", "frozenset"})


def _is_safe_to_deserialize(module_name, class_name, class_):
    """
    True if this (module, name) is an explicitly permitted non-JSONSerializableClass type.

    Covers the types produced by pandapower's to_serializable registry:
      builtins  — complex, tuple, set, frozenset
      numpy     — numpy.array constructor (a C function, not a class) + all numpy.generic subclasses
      pandas    — pd.Index and its subclasses (RangeIndex, Int64Index, DatetimeIndex, …)
    """
    if module_name == "builtins":
        return class_name in _SAFE_BUILTIN_NAMES
    if module_name == "numpy":
        # numpy.array is a C function (not a class) used to reconstruct ndarrays
        if class_name == "array":
            return True
        # int8/16/32/64, uint*, float16/32/64, complex64/128, bool_, etc.
        return isclass(class_) and issubclass(class_, numpy.generic)
    if module_name.startswith("pandas"):
        return isclass(class_) and issubclass(class_, pd.Index)
    # Enums from unknown modules could have a custom __new__ that executes arbitrary code.
    return bool(module_name.startswith("pandapower") and isclass(class_) and issubclass(class_, Enum))


class PPJSONEncoder(json.JSONEncoder):
    def __init__(self, isinstance_func=isinstance_partial, **kwargs):
        super().__init__(**kwargs)
        self.isinstance_func = isinstance_func

    def iterencode(self, o, _one_shot=False):
        """Encode the given object and yield each string
        representation as available.

        For example::

            for chunk in JSONEncoder().iterencode(bigobject):
                mysocket.write(chunk)

        """
        if self.check_circular:
            markers = {}
        else:
            markers = None
        if self.ensure_ascii:
            _encoder = json.encoder.encode_basestring_ascii
        else:
            _encoder = json.encoder.encode_basestring

        def floatstr(
            o,
            allow_nan=self.allow_nan,
            _repr=float.__repr__,
            _inf=json.encoder.INFINITY,
            _neginf=-json.encoder.INFINITY,
        ):
            # Check for specials.  Note that this type of test is processor
            # and/or platform-specific, so do tests which don't depend on the
            # internals.

            if pd.isna(o):
                text = "NaN"
            elif o == _inf:
                text = "Infinity"
            elif o == _neginf:
                text = "-Infinity"
            else:
                return _repr(o)

            if not allow_nan:
                raise ValueError("Out of range float values are not JSON compliant: " + repr(o))

            return text

        if self.indent is None or isinstance(self.indent, str):
            indent = self.indent
        else:
            indent = " " * self.indent

        _iterencode = json.encoder._make_iterencode(
            markers,
            self.default,
            _encoder,
            indent,
            floatstr,
            self.key_separator,
            self.item_separator,
            self.sort_keys,
            self.skipkeys,
            _one_shot,
            isinstance=self.isinstance_func,
        )
        return _iterencode(o, 0)

    def default(self, o):
        try:
            s = to_serializable(o)
        except TypeError:
            pass
        else:
            return s
        # Let the base class default method raise the TypeError
        return super().default(o)


class FromSerializable:
    def __init__(self):
        self.class_name = "class_name"
        self.module_name = "module_name"
        self.registry = {}

    def __get__(self, instance, owner):
        if instance is None:
            return self
        class_module = getattr(instance, self.class_name), getattr(instance, self.module_name)
        if class_module not in self.registry:
            _class = (class_module[0], "")
            _module = ("", class_module[1])
            if (_class in self.registry) and (_module in self.registry):
                logger.error(
                    f"the saved object {class_module} is ambiguous. There are at least two possibilites to decode the "
                    f"object"
                )
            elif _class in self.registry:
                class_module = _class
            elif _module in self.registry:
                class_module = _module
            else:
                class_module = ("", "")
        method = self.registry[class_module]
        return method.__get__(instance, owner)

    def register(self, class_name="", module_name=""):
        def decorator(method):
            self.registry[(class_name, module_name)] = method
            return method

        return decorator


class FromSerializableRegistry:
    from_serializable = FromSerializable()
    class_name = ""
    module_name = ""
    omit_modules = ""

    def __init__(self, obj, d, pp_hook_funct, ignore_unknown_objects=False, omit_modules=None, skip_checks=False):
        self.obj = obj
        self.d = d
        self.pp_hook = pp_hook_funct
        self.ignore_unknown_objects = ignore_unknown_objects
        self.omit_modules = omit_modules
        self.skip_checks = skip_checks

    @from_serializable.register(class_name="Series", module_name="pandas.core.series")
    @from_serializable.register(class_name="Series", module_name="pandas")
    def Series(self):
        is_multiindex = self.d.pop("is_multiindex", False)
        index_name = self.d.pop("index_name", None)
        index_names = self.d.pop("index_names", None)
        ser = pd.read_json(io.StringIO(self.obj), precise_float=True, **self.d)

        # restore index name and Multiindex
        if index_name is not None:
            ser.index.name = index_name
        if is_multiindex:
            try:
                if len(ser) == 0:
                    ser.index = pd.MultiIndex.from_frame(pd.DataFrame(columns=index_names, dtype=np.int64))
                else:
                    ser.index = pd.MultiIndex.from_tuples(pd.Series(ser.index).apply(literal_eval).tolist())
            except Exception:  # noqa: BLE001
                logger.warning("Converting index to multiindex failed.")
            else:
                if index_names is not None:
                    ser.index.names = index_names

        return ser

    @from_serializable.register(class_name="DataFrame", module_name="pandas.core.frame")
    @from_serializable.register(class_name="DataFrame", module_name="pandas")
    def DataFrame(self):
        is_multiindex = self.d.pop("is_multiindex", False)
        is_multicolumn = self.d.pop("is_multicolumn", False)
        index_name = self.d.pop("index_name", None)
        index_names = self.d.pop("index_names", None)
        column_name = self.d.pop("column_name", None)
        column_names = self.d.pop("column_names", None)

        obj = self.obj
        if isinstance(obj, str) and (not os.path.isabs(obj) or not obj.endswith(".json")):
            obj = io.StringIO(obj)

        df = pd.read_json(obj, precise_float=True, convert_axes=False, **self.d)

        if not df.shape[0] or self.d.get("orient", False) == "columns":
            try:
                df.set_index(df.index.astype(numpy.int64), inplace=True)
            except (ValueError, TypeError, AttributeError):
                logger.debug("failed setting index to int")
        if self.d.get("orient", False) == "columns":
            try:
                df.columns = df.columns.astype(numpy.int64)
            except (ValueError, TypeError, AttributeError):
                logger.debug("failed setting columns to int")

        # restore index name and Multiindex
        if index_name is not None:
            df.index.name = index_name
        if column_name is not None:
            df.columns.name = column_name
        if is_multiindex:
            try:
                if len(df) == 0:
                    df.index = pd.MultiIndex.from_frame(pd.DataFrame(columns=index_names, dtype=np.int64))
                else:
                    df.index = pd.MultiIndex.from_tuples(pd.Series(df.index).apply(literal_eval).tolist())
                # slower alternative code:
                # df.index = pd.MultiIndex.from_tuples([literal_eval(idx) for idx in df.index])
            except Exception:  # noqa: BLE001
                logger.warning("Converting index to multiindex failed.")
            else:
                if index_names is not None:
                    df.index.names = index_names
        if is_multicolumn:
            try:
                if len(df) == 0:
                    df.columns = pd.MultiIndex.from_frame(pd.DataFrame(columns=column_names, dtype=np.int64))
                else:
                    df.columns = pd.MultiIndex.from_tuples(pd.Series(df.columns).apply(literal_eval).tolist())
            except Exception:  # noqa: BLE001
                logger.warning("Converting columns to multiindex failed.")
            else:
                if column_names is not None:
                    df.columns.names = column_names

        if "geo" in df.columns:
            df["geo"] = df["geo"].dropna().apply(json.dumps).apply(geojson.loads)

        # the columns select_dtypes(include="object") returns on pandas 3, without its deprecation warning:
        # object columns and default "str" columns (NaN as missing value), not "string" columns (pd.NA)
        obj_cols = [
            col
            for col, dtype in df.dtypes.items()
            if dtype == object or (isinstance(dtype, pd.StringDtype) and dtype.na_value is not pd.NA)
        ]
        for col in obj_cols:
            df[col] = df[col].apply(
                partial(
                    self.pp_hook,
                    ignore_unknown_objects=self.ignore_unknown_objects,
                    omit_modules=self.omit_modules,
                    skip_checks=self.skip_checks,
                )
            )
            df[col] = df[col].astype(dtype="object")
            df.loc[pd.isnull(df[col]), col] = None
        return df

    # removing the pandapower.auxiliary registration is not possible otherwise old networks cannot be loaded anymore
    @from_serializable.register(class_name="pandapowerNet", module_name="pandapower.network")
    @from_serializable.register(class_name="pandapowerNet", module_name="pandapower.auxiliary")
    def to_pandapower_net(self):
        from pandapower.file_io import from_json_string

        if isinstance(self.obj, str):  # backwards compatibility
            return from_json_string(self.obj)
        else:
            if self.empty_dict_like_object is None:
                net = pandapowerNet(name="from_serializable")
                del net["format_version"]  # remove default format version to avoid issue when loading older networks
            else:
                net = self.empty_dict_like_object
            net.update(self.obj)
            return net

    @from_serializable.register(class_name="MultiGraph", module_name="networkx")
    def networkx(self):
        mg = json_graph.adjacency_graph(self.obj, attrs={"id": "json_id", "key": "json_key"})
        edges = []
        for n1, n2, e in mg.edges:
            attr = {k: v for k, v in mg.get_edge_data(n1, n2, key=e).items() if k not in ("json_id", "json_key")}
            attr["key"] = e
            edges.append((n1, n2, attr))
        mg.clear_edges()
        for n1, n2, ed in edges:
            mg.add_edge(n1, n2, **ed)
        return mg

    @from_serializable.register(class_name="SplineCharacteristic", module_name="pandapower.control.util.characteristic")
    def splinecharacteristic(self):
        if isinstance(self.obj, str):
            from pandapower.control.util.characteristic import SplineCharacteristic

            my_hook = partial(
                self.pp_hook,
                ignore_unknown_objects=self.ignore_unknown_objects,
                omit_modules=self.omit_modules,
                skip_checks=self.skip_checks,
            )

            dt = json.loads(self.obj)
            index = my_hook(dt["index"])
            x_vals = my_hook(dt["x_vals"])
            y_vals = my_hook(dt["y_vals"])

            kwarg = {}
            if "kwargs" in dt:
                for ind, val in dt["kwargs"].items():
                    kwarg[ind] = my_hook(val)

            interpolator_kind = "interp1d"
            if "interpolator_kind" in dt:
                interpolator_kind = dt["interpolator_kind"]

            sc = SplineCharacteristic(
                net=None,
                x_values=x_vals,
                y_values=y_vals,
                interpolator_kind=interpolator_kind,
                table="characteristic",
                **kwarg,
            )
            sc.index = index

            return sc

    @from_serializable.register(
        class_name="LogSplineCharacteristic", module_name="pandapower.control.util.characteristic"
    )
    def logsplinecharacteristic(self):
        if isinstance(self.obj, str):
            from pandapower.control.util.characteristic import LogSplineCharacteristic

            my_hook = partial(
                self.pp_hook,
                ignore_unknown_objects=self.ignore_unknown_objects,
                omit_modules=self.omit_modules,
                skip_checks=self.skip_checks,
            )
            dt = json.loads(self.obj)
            index = my_hook(dt["index"])
            x_vals = my_hook(dt["_x_vals"])
            y_vals = my_hook(dt["_y_vals"])

            kwarg = {}
            if "kwargs" in dt:
                for ind, val in dt["kwargs"].items():
                    kwarg[ind] = my_hook(val)

            interpolator_kind = "Pchip"
            if "interpolator_kind" in dt:
                interpolator_kind = dt["interpolator_kind"]

            lsc = LogSplineCharacteristic(
                net=None,
                x_values=x_vals,
                y_values=y_vals,
                interpolator_kind=interpolator_kind,
                table="characteristic",
                **kwarg,
            )
            lsc._x_vals = x_vals
            lsc._y_vals = y_vals
            lsc.index = index
            return lsc

    @from_serializable.register(class_name="method")
    def method(self):
        logger.warning("deserializing of method not implemented")
        return self.obj

    @from_serializable.register(class_name="function")
    def function(self):
        if not self.skip_checks:
            module = importlib.import_module(self.module_name)
            if not hasattr(module, self.obj):  # in case a function is a lambda or is not defined
                raise UserWarning(
                    f"Could not find the definition of the function {self.obj} in the module {module.__name__}"
                )
            class_ = getattr(module, self.obj)  # works
            return class_
        else:
            logger.warning(
                f"Deserialization of function {self.obj} is blocked, if you trust the source of the json file,"
                f"set skip_checks=True to allow deserialization of objects."
            )
            return self.obj

    @from_serializable.register(class_name="bool", module_name="numpy")
    def bool_handling(self):
        return bool(self.obj)

    @from_serializable.register(class_name="array", module_name="numpy")
    def array_handling(self):
        my_hook = partial(
            self.pp_hook,
            ignore_unknown_objects=self.ignore_unknown_objects,
            omit_modules=self.omit_modules,
            skip_checks=self.skip_checks,
        )

        return np.array([my_hook(x) for x in self.obj])

    @from_serializable.register()
    def rest(self):
        if not self.skip_checks:
            if self.class_name == "exec":
                logger.warning(
                    f"Deserialization of object {self.obj} is blocked, if you trust the source of the json file,"
                    f"set skip_checks=True to allow deserialization of objects."
                )
                raise ValueError(f"class {self.class_name} is not allowed in pandapowerNet!")

            if self.module_name == "os":
                logger.warning(
                    f"Deserialization of object {self.obj} is blocked, if you trust the source of the json file,"
                    f"set skip_checks=True to allow deserialization of objects."
                )
                raise ValueError(f"module {self.module_name} not allowed in pandapowerNet!")

        if self.module_name in MODULE_RENAMES:
            logger.warning(f"found legacy module name in json: {self.module_name}")
            self.module_name = MODULE_RENAMES[self.module_name]

        try:
            module = importlib.import_module(self.module_name)
        except ModuleNotFoundError:
            if self.ignore_unknown_objects:
                warn(f"Module {self.module_name} not found. Returning object as is.")
                return json.loads(self.obj)
            else:
                raise
        try:
            class_ = getattr(module, self.class_name)
        except AttributeError:
            if self.ignore_unknown_objects:
                warn(f"Class {self.class_name} not found in module {self.module_name}. Returning object as is.")
                return json.loads(self.obj)
            else:
                raise
        if isclass(class_) and issubclass(class_, JSONSerializableClass):
            if isinstance(self.obj, str):
                self.obj = json.loads(
                    self.obj,
                    cls=PPJSONDecoder,
                    object_hook=partial(
                        pp_hook,
                        ignore_unknown_objects=self.ignore_unknown_objects,
                        omit_modules=self.omit_modules,
                        skip_checks=self.skip_checks,
                    ),
                )
                # backwards compatibility
            if "net" in self.obj:
                del self.obj["net"]
            return class_.from_dict(self.obj)
        else:
            # only permit the specific primitive types pandapower serializes
            if not _is_safe_to_deserialize(self.module_name, self.class_name, class_):
                msg = f"Deserializing '{self.module_name}.{self.class_name}' is not allowed"
                raise DeserializationNotAllowed(msg)
            return class_(self.obj, **self.d)

    @from_serializable.register(class_name="GeoDataFrame", module_name="geopandas.geodataframe")
    def geoDataFrame(self):
        if GEOPANDAS_INSTALLED:
            fs = json.loads(self.obj)
            # for some reason, the id is not parsed as dataframe id, this is a workaround
            if isinstance(fs, dict) and fs.get("type") == "FeatureCollection":
                features_lst = fs["features"]
            else:
                raise TypeError("not a FeatureCollection")
            for i, feat in enumerate(features_lst):
                fs["features"][i]["properties"]["id"] = feat["id"]

            df = geopandas.GeoDataFrame.from_features(fs, crs=self.d["crs"])
            if "id" in df:
                df.set_index(df["id"].values.astype(numpy.int64), inplace=True)
                df.drop(columns=["id"], inplace=True)
            else:
                df.set_index(df.index.values.astype(numpy.int64), inplace=True)
            df = df.reindex(columns=self.d["columns"])

            # df.astype changes geodataframe to dataframe -> _preserve_dtypes fixes it
            _preserve_dtypes(df, dtypes=self.d["dtype"])
            return df
        else:
            return self.obj

    @from_serializable.register(module_name="shapely")
    def shapely(self):
        if SHAPELY_INSTALLED:
            return shapely.geometry.shape(self.obj)
        else:
            return self.obj


class PPJSONDecoder(json.JSONDecoder):
    def __init__(self, **kwargs):
        # net = pandapowerNet(name="")
        deserialize_pandas = kwargs.pop("deserialize_pandas", True)
        empty_dict_like_object = kwargs.pop("empty_dict_like_object", None)
        registry_class = kwargs.pop("registry_class", FromSerializableRegistry)
        ignore_unknown_objects = kwargs.pop("ignore_unknown_objects", False)
        omit_tables = kwargs.pop("omit_tables", None)
        omit_modules = kwargs.pop("omit_modules", None)
        super_kwargs = {
            "object_hook": partial(
                pp_hook,
                deserialize_pandas=deserialize_pandas,
                empty_dict_like_object=empty_dict_like_object,
                registry_class=registry_class,
                ignore_unknown_objects=ignore_unknown_objects,
                omit_tables=omit_tables,
                omit_modules=omit_modules,
                skip_checks=kwargs.pop("skip_checks", False),
            )
        }
        super_kwargs.update(kwargs)
        super().__init__(**super_kwargs)


def pp_hook(
    d,
    deserialize_pandas=True,
    empty_dict_like_object=None,
    registry_class=FromSerializableRegistry,
    ignore_unknown_objects=False,
    omit_tables=None,
    omit_modules=None,
    skip_checks=False,
):
    try:
        if omit_tables is not None:
            for ot in omit_tables:
                if ot in d:
                    d[ot].drop(d[ot].index, inplace=True)
        if "_module" in d and "_class" in d:
            if omit_modules is not None:
                for om in omit_modules:
                    if om in d["_module"]:
                        return None
            if "pandas" in d["_module"] and not deserialize_pandas:
                return json.dumps(d)
            elif "_object" in d:
                obj = d.pop("_object")
            elif "_state" in d:
                obj = d["_state"]
                if "_init" in obj:
                    del obj["_init"]
                return obj  # backwards compatibility
            else:
                obj = {key: val for key, val in d.items() if key not in ["_module", "_class"]}
            fs = registry_class(
                obj, d, pp_hook, ignore_unknown_objects, omit_modules=omit_modules, skip_checks=skip_checks
            )

            fs.class_name = d.pop("_class", "")
            fs.module_name = d.pop("_module", "")
            fs.empty_dict_like_object = empty_dict_like_object
            return fs.from_serializable()
        else:
            return d
    except TypeError:
        logger.debug(f"Loading your grid raised a TypeError. {d} raised this exception")
        return d


def encrypt_string(s, key, compress=True):
    missing_packages = numpy.array(["cryptography", "hashlib", "base64"])[
        ~numpy.array([cryptography_INSTALLED, hashlib_INSTALLED, base64_INSTALLED])
    ]
    if len(missing_packages):
        soft_dependency_error(str(sys._getframe().f_code.co_name) + "()", missing_packages)
    key_base = hashlib.sha256(key.encode())
    key = base64.urlsafe_b64encode(key_base.digest())
    cipher_suite = Fernet(key)

    s = s.encode()
    if compress:
        import zlib

        s = zlib.compress(s)
    s = cipher_suite.encrypt(s)
    s = s.decode()
    return s


def decrypt_string(s, key):
    missing_packages = numpy.array(["cryptography", "hashlib", "base64"])[
        ~numpy.array([cryptography_INSTALLED, hashlib_INSTALLED, base64_INSTALLED])
    ]
    if len(missing_packages):
        soft_dependency_error(str(sys._getframe().f_code.co_name) + "()", missing_packages)
    key_base = hashlib.sha256(key.encode())
    key = base64.urlsafe_b64encode(key_base.digest())
    cipher_suite = Fernet(key)

    s = s.encode()
    s = cipher_suite.decrypt(s)
    if zlib_INSTALLED:
        s = zlib.decompress(s)
    s = s.decode()
    return s


class JSONSerializableClass:
    json_excludes: ClassVar[list[str]] = ["self", "__class__"]

    def __init__(self, **kwargs):
        pass

    def to_json(self):
        """
        Each controller should have this method implemented. The resulting json string should be
        readable by the controller's from_json function and by the function add_ctrl_from_json in
        control_handler.
        """
        return json.dumps(self.to_dict(), cls=PPJSONEncoder)

    def to_dict(self):
        def consider_callable(value):
            if callable(value) and value.__class__ in (types.MethodType, types.FunctionType):
                if value.__class__ == types.MethodType and _findclass(value) is not None:
                    return with_signature(value, value.__name__, obj_module=_findclass(value))
                return with_signature(value, value.__name__)
            return value

        d = {key: consider_callable(val) for key, val in self.__dict__.items() if key not in self.json_excludes}
        return d

    def add_to_net(
        self, net, element, index=None, column="object", overwrite=False, preserve_dtypes=False, fill_dict=None
    ):
        if net is None:
            return None
        if element not in net:
            net[element] = pd.DataFrame(columns=[column])
        if index is None:
            index = get_free_id(net[element])
        if index in net[element].index.values:
            obj = net[element].object.at[index]
            if overwrite or not isinstance(obj, JSONSerializableClass):
                logger.info(f"Updating {element} with index {index}")
            else:
                raise UserWarning(f"{element} with index {index} already exists")

        dtypes = None
        if preserve_dtypes:
            dtypes = net[element].dtypes

        if fill_dict is not None:
            for k, v in fill_dict.items():
                net[element].at[index, k] = v
        net[element].at[index, column] = self

        if preserve_dtypes:
            _preserve_dtypes(net[element], dtypes)

        return index

    def equals(self, other):
        # todo: can this method be removed?
        warn(
            "JSONSerializableClass: the attribute 'equals' is deprecated "
            "and will be removed in the future. Use the '__eq__' method instead, "
            "by directly comparing the objects 'a == b'. "
            "To check if two variables point to the same object, use 'a is b'",
            DeprecationWarning,
        )

        logger.warning(
            "JSONSerializableClass: the attribute 'equals' is deprecated "
            "and will be removed in the future. Use the '__eq__' method instead, "
            "by directly comparing the objects 'a == b'. "
            "To check if two variables point to the same object, use 'a is b'"
        )

        class UnequalityFound(Exception):
            pass

        def check_equality(obj1, obj2):
            if isinstance(obj1, (ndarray, generic)) or isinstance(obj2, (ndarray, generic)):
                unequal = True
                if equal(obj1, obj2) or anynp(isnan(obj1)) and allclose(obj1, obj2, atol=0, rtol=0, equal_nan=True):
                    unequal = False
                if unequal:
                    raise UnequalityFound
            elif not isinstance(obj2, type(obj1)):
                raise UnequalityFound
            elif isinstance(obj1, pandapowerNet):
                pass
            elif isinstance(obj1, pd.DataFrame):
                if len(obj1) > 0:
                    try:
                        assert_frame_equal(obj1, obj2)
                    except Exception:  # noqa: BLE001
                        raise UnequalityFound
            elif isinstance(obj2, pd.Series):
                if len(obj1) > 0:
                    try:
                        assert_series_equal(obj1, obj2)
                    except Exception:  # noqa: BLE001
                        raise UnequalityFound
            elif isinstance(obj1, dict):
                check_dictionary_equality(obj1, obj2)
            elif pd.notna(obj1) or pd.notna(obj2):
                if callable(obj1):
                    check_callable_equality(obj1, obj2)
                elif obj1 != obj2:
                    try:
                        if not (isnan(obj1) and isnan(obj2)):
                            raise UnequalityFound
                    except Exception:  # noqa: BLE001
                        raise UnequalityFound

        def check_dictionary_equality(obj1, obj2):
            if set(obj1.keys()) != set(obj2.keys()):
                raise UnequalityFound
            for key in obj1:
                if key != "_init":
                    check_equality(obj1[key], obj2[key])

        def check_callable_equality(obj1, obj2):
            if isinstance(obj1, weakref.ref) and isinstance(obj2, weakref.ref):
                return
            if str(obj1) != str(obj2):
                raise UnequalityFound

        if isinstance(other, self.__class__):
            try:
                check_equality(self.__dict__, other.__dict__)
                return True
            except UnequalityFound:
                return False
        else:
            return False

    @classmethod
    def from_dict(cls, d):
        obj = JSONSerializableClass.__new__(cls)
        obj.__dict__.update(d)
        return obj

    @classmethod
    def from_json(cls, json_string):
        d = json.loads(json_string, cls=PPJSONDecoder)
        return cls.from_dict(d)

    def __eq__(self, other):
        """
        comparing class name and attributes instead of class object address directly.
        This allows more flexibility,
        e.g. when the class definition is moved to a different module.
        Checking isinstance(other, self.__class__) for an early return without calling DeepDiff.
        There is still a risk that the implementation details of the methods can differ
        if the classes are from different modules.
        The comparison is based on comparing dictionaries of the classes.
        To this end, the dictionary comparison library deepdiff is used for recursive comparison.
        """
        if self.__class__.__name__ != other.__class__.__name__:
            return False
        else:
            d = DeepDiff(
                self.__dict__,
                other.__dict__,
                ignore_nan_inequality=True,
                significant_digits=6,
                math_epsilon=1e-6,
                ignore_private_variables=False,
            )
            return len(d) == 0

    def __hash__(self):
        # for now, we use the address of the object for hash, but we can change it in the future
        # to be based on the attributes e.g. with DeepHash or similar
        return hash(id(self))


def with_signature(obj, val, obj_module=None, obj_class=None):
    if obj_module is None:
        obj_module = obj.__module__.__str__()
    if obj_class is None:
        obj_class = obj.__class__.__name__
    d = {"_module": obj_module, "_class": obj_class, "_object": val}
    if hasattr(obj, "dtype"):
        d.update({"dtype": str(obj.dtype)})
    return d


@singledispatch
def to_serializable(obj):
    logger.debug("standard case")
    return str(obj)


@to_serializable.register(pandapowerNet)
def json_pandapowernet(obj):
    logger.debug("pandapowerNet")
    net_dict = {k: item for k, item in obj.items() if not k.startswith("_")}
    for k, item in net_dict.items():
        if isinstance(item, str) and "_module" in item:
            net_dict[k] = json.loads(item)
    d = with_signature(obj, net_dict)
    return d


@to_serializable.register(pd.DataFrame)
def json_dataframe(obj):
    logger.debug("DataFrame")
    orient = (
        "split"
        if not isinstance(obj.index, pd.MultiIndex) and not isinstance(obj.columns, pd.MultiIndex)
        else "columns"
    )
    json_string = obj.to_json(orient=orient, default_handler=to_serializable, double_precision=15)
    d = with_signature(obj, json_string)
    d["orient"] = orient
    if len(obj.columns) > 0 and isinstance(obj.columns[0], str):
        d["dtype"] = obj.dtypes.astype("str").to_dict()

    # store index name (to covert by pandas with orient "split" or "columns" (and totally not with
    # Multiindex))
    if obj.index.name is not None:
        d["index_name"] = obj.index.name
    if obj.columns.name is not None:
        d["column_name"] = obj.columns.name
    if isinstance(obj.index, pd.MultiIndex) and set(obj.index.names) != {None}:
        d["index_names"] = obj.index.names
    if isinstance(obj.columns, pd.MultiIndex) and set(obj.columns.names) != {None}:
        d["column_names"] = obj.columns.names

    # store info that index is of type Multiindex originally
    d["is_multiindex"] = isinstance(obj.index, pd.MultiIndex)
    d["is_multicolumn"] = isinstance(obj.columns, pd.MultiIndex)

    return d


@to_serializable.register(Enum)
def json_enum(obj):
    return with_signature(
        obj,
        obj.value,
        obj_module=obj.__class__.__module__,
        obj_class=obj.__class__.__name__,
    )


if GEOPANDAS_INSTALLED:

    @to_serializable.register(geopandas.GeoDataFrame)
    def json_geodataframe(obj):
        logger.debug("GeoDataFrame")
        d = with_signature(obj, obj.to_json())
        d.update({"dtype": obj.dtypes.astype("str").to_dict(), "crs": obj.crs, "columns": obj.columns})
        return d


@to_serializable.register(pd.Series)
def json_series(obj):
    logger.debug("Series")
    orient = "split" if not isinstance(obj.index, pd.MultiIndex) else "index"
    d = with_signature(obj, obj.to_json(orient=orient, default_handler=to_serializable, double_precision=15))
    d.update({"dtype": str(obj.dtypes), "orient": orient, "typ": "series"})

    # store index name (to covert by pandas with orient "split" or "columns" (and totally not with
    # Multiindex))
    if obj.index.name is not None:
        d["index_name"] = obj.index.name
    if isinstance(obj.index, pd.MultiIndex) and set(obj.index.names) != {None}:
        d["index_names"] = obj.index.names

    # store info that index is of type Multiindex originally
    d["is_multiindex"] = isinstance(obj.index, pd.MultiIndex)

    return d


@to_serializable.register(numpy.ndarray)
def json_array(obj):
    logger.debug("ndarray")
    d = with_signature(obj, list(obj), obj_module="numpy", obj_class="array")
    return d


@to_serializable.register(numpy.integer)
def json_npint(obj):
    logger.debug("integer")
    d = with_signature(obj, int(obj), obj_module="numpy")
    d.pop("dtype")
    return d


@to_serializable.register(numpy.floating)
def json_npfloat(obj):
    logger.debug("floating")
    if numpy.isnan(obj):
        d = with_signature(obj, str(obj), obj_module="numpy")
    else:
        d = with_signature(obj, float(obj), obj_module="numpy")
    d.pop("dtype")
    return d


@to_serializable.register(numpy.bool_)
def json_npbool(obj):
    logger.debug("boolean")
    d = with_signature(obj, "true" if obj else "false", obj_module="numpy")
    d.pop("dtype")
    return d


@to_serializable.register(numbers.Number)
def json_num(obj):
    logger.debug("numbers.Number")
    return str(obj)


@to_serializable.register(complex)
def json_complex(obj):
    logger.debug("complex")
    d = with_signature(obj, str(obj), obj_module="builtins", obj_class="complex")
    d.pop("dtype")
    return d


@to_serializable.register(pd.Index)
def json_pdindex(obj):
    logger.debug("pd.Index")
    return with_signature(obj, list(obj), obj_module="pandas")


@to_serializable.register(bool)
def json_bool(obj):
    logger.debug("bool")
    return "true" if obj else "false"


@to_serializable.register(tuple)
def json_tuple(obj):
    logger.debug("tuple")
    d = with_signature(obj, list(obj), obj_module="builtins", obj_class="tuple")
    return d


@to_serializable.register(set)
def json_set(obj):
    logger.debug("set")
    d = with_signature(obj, list(obj), obj_module="builtins", obj_class="set")
    return d


@to_serializable.register(frozenset)
def json_frozenset(obj):
    logger.debug("frozenset")
    d = with_signature(obj, list(obj), obj_module="builtins", obj_class="frozenset")
    return d


@to_serializable.register(networkx.Graph)
def json_networkx(obj):
    logger.debug("nx graph")
    json_string = json_graph.adjacency_data(obj, attrs={"id": "json_id", "key": "json_key"})
    d = with_signature(obj, json_string, obj_module="networkx")
    return d


@to_serializable.register(JSONSerializableClass)
def controller_to_serializable(obj):
    logger.debug("JSONSerializableClass")
    d = with_signature(obj, obj.to_json())
    return d


def mkdirs_if_not_existent(dir_to_create):
    already_exist = os.path.isdir(dir_to_create)
    os.makedirs(dir_to_create, exist_ok=True)
    return not already_exist


if SHAPELY_INSTALLED:

    @to_serializable.register(shapely.geometry.LineString)
    def json_linestring(obj):
        logger.debug("shapely linestring")
        json_string = shapely.geometry.mapping(obj)
        d = with_signature(obj, json_string, obj_module="shapely")
        return d

    @to_serializable.register(shapely.geometry.Point)
    def json_point(obj):
        logger.debug("shapely Point")
        json_string = shapely.geometry.mapping(obj)
        d = with_signature(obj, json_string, obj_module="shapely")
        return d

    @to_serializable.register(shapely.geometry.Polygon)
    def json_polygon(obj):
        logger.debug("shapely Polygon")
        json_string = shapely.geometry.mapping(obj)
        d = with_signature(obj, json_string, obj_module="shapely")
        return d
