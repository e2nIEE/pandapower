# -*- coding: utf-8 -*-

# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.


# Additional copyright for modified code by Brendan Curran-Johnson (ADict class):
# Copyright (c) 2013 Brendan Curran-Johnson
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
# (https://github.com/bcj/AttrDict/blob/master/LICENSE.txt)

import copy
import numbers
import warnings
from collections.abc import MutableMapping, Iterable, Collection
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as version_str
from typing import (
    Any,
    Literal,
    Type,
    TypeVar,
    overload,
    Final,
)

import numpy as np
from numpy.typing import NDArray
import pandas as pd
from pandas.api.types import is_numeric_dtype, is_string_dtype, is_object_dtype
import pandera.typing as pdt
import scipy as sp
from geojson import loads, GeoJSON
from packaging.version import Version

from pandapower.pypower.idx_brch import F_BUS, T_BUS, BR_STATUS
from pandapower.pypower.idx_brch_dc import DC_BR_STATUS, DC_F_BUS, DC_T_BUS
from pandapower.pypower.idx_bus import BUS_I, BUS_TYPE, NONE, PD, QD, VM, VA, REF, PQ, VMIN, VMAX, PV
from pandapower.pypower.idx_bus_dc import DC_VMAX, DC_VMIN, DC_BUS_I, DC_BUS_TYPE, DC_NONE, DC_REF, DC_B2B
from pandapower.pypower.idx_gen import PMIN, PMAX, QMIN, QMAX
from pandapower.pypower.idx_ssc import SSC_STATUS, SSC_BUS, SSC_INTERNAL_BUS
from pandapower.pypower.idx_tcsc import TCSC_STATUS, TCSC_F_BUS, TCSC_T_BUS
from pandapower.pypower.idx_vsc import VSC_STATUS, VSC_BUS, VSC_INTERNAL_BUS, VSC_BUS_DC, VSC_INTERNAL_BUS_DC, \
    VSC_BUS_DC_MINUS

try:
    from lightsim2grid.newtonpf import newtonpf_new as newtonpf_ls

    lightsim2grid_available = True
except ImportError:
    lightsim2grid_available = False

import logging

try:
    from geopandas import GeoSeries
    from shapely import from_geojson

    geopandas_available = True
except ImportError:
    geopandas_available = False


PyPowerNetwork = dict[str, Any]
NumpyDType = TypeVar("NumpyDType", bound=np.generic, covariant=True)

logger = logging.getLogger(__name__)


T = TypeVar("T")


def log_to_level(
    msg: str,
    passed_logger: logging.Logger,
    level: Literal["error", "warning", "info", "debug", "UserWarning"] | None
) -> None:
    if level == "error":
        passed_logger.error(msg)
    elif level == "warning":
        passed_logger.warning(msg)
    elif level == "info":
        passed_logger.info(msg)
    elif level == "debug":
        passed_logger.debug(msg)
    elif level == "UserWarning":
        raise UserWarning(msg)
    elif level is None:
        pass


def version_check(
    package_name: str,
    level: Literal["error", "warning", "info", "debug", "UserWarning"] = "UserWarning",
    ignore_not_installed: bool = False
) -> None:
    minimum_version = {'plotly': "3.1.1",
                       'numba': "0.25",
                       }
    if ignore_not_installed and package_name not in minimum_version.keys():
        return

    try:
        version = version_str(package_name)
        if Version(version) < Version(minimum_version.get(package_name, '0.0.0')):
            log_to_level((
                f"{package_name} version {version} is no longer supported by pandapower.\r\n"
                f"Please upgrade your installation. Possibly it can be done via "
                f"'pip install --upgrade {package_name}'."), logger, level)
    except PackageNotFoundError:
        if ignore_not_installed:
            raise PackageNotFoundError(
                f"Python package '{package_name}', is needed.\r\nPlease install it. "
                f"Possibly it can be installed via 'pip install {package_name}'.")


try:
    from numba import jit

    try:
        version_check("numba")
        NUMBA_INSTALLED = True
    except UserWarning:
        msg = 'The numba version is too old.\n'
        log_to_level(msg, logger, 'warning')
        NUMBA_INSTALLED = False
except ImportError:
    from .pf.no_numba import jit

    NUMBA_INSTALLED = False


def soft_dependency_error(fct_name: str, required_packages: str | Iterable[str]) -> None:
    required_packages = required_packages if isinstance(required_packages, str) else \
        "','".join(required_packages)
    error_msg = "\n".join([
        "Some pandapower functionality use optional python packages.",
        f"{fct_name} requires '{required_packages}' which could not all be imported.",
        'To install pandapower with all optional dependencies, type `pip install pandapower["all"]`.'
    ])
    raise ImportError(error_msg)


def warn_and_fix_parameter_renaming(
    old_parameter_name: str,
    new_parameter_name: str,
    new_parameter: T,
    default_value: T,
    category: Type[Warning] = DeprecationWarning,
    **kwargs: T
) -> T:
    if old_parameter_name in kwargs:
        warnings.warn("Parameter '%s' has been renamed to '%s'." % (
            old_parameter_name, new_parameter_name), category=category)
        if new_parameter == default_value:
            return kwargs.pop(old_parameter_name)
    return new_parameter


class ADict(dict[str, Any], MutableMapping[str, Any]):
    _allow_invalid_attributes: bool

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)

        # to prevent overwrite of internal attributes by new keys
        # see _valid_name()
        self._setattr('_allow_invalid_attributes', False)

    def _build(self, obj: T, **kwargs: Any) -> T:
        """
        We only want dict like elements to be treated as recursive AttrDicts.
        """
        return obj

    # --- taken from AttrDict

    def __getstate__(self) -> tuple[dict[str, Any], bool]:
        return self.copy(), self._allow_invalid_attributes

    def __dir__(self) -> list[str]:
        return list(self.keys())

    def __setstate__(self, state: tuple[dict[str, Any], bool]) -> None:
        mapping, allow_invalid_attributes = state
        self.update(mapping)
        self._setattr('_allow_invalid_attributes', allow_invalid_attributes)

    @classmethod
    def _constructor(cls, mapping: dict[str, Any]) -> "ADict":
        return cls(mapping)

    # --- taken from MutableAttr

    def _setattr(self, key: str, value: Any) -> None:
        """
        Add an attribute to the object, without attempting to add it as
        a key to the mapping (i.e. internals)
        """
        super(MutableMapping, self).__setattr__(key, value)

    def __setattr__(self, key: str, value: Any) -> None:
        """
        Add an attribute.

        key: The name of the attribute
        value: The attributes contents
        """
        if self._valid_name(key):
            self[key] = value
        elif getattr(self, '_allow_invalid_attributes', True):
            super(MutableMapping, self).__setattr__(key, value)
        else:
            raise TypeError(
                "'{cls}' does not allow attribute creation.".format(
                    cls=self.__class__.__name__
                )
            )

    def _delattr(self, key: str) -> None:
        """
        Delete an attribute from the object, without attempting to
        remove it from the mapping (i.e. internals)
        """
        super(MutableMapping, self).__delattr__(key)

    def __delattr__(self, key: str, force: bool = False) -> None:
        """
        Delete an attribute.

        key: The name of the attribute
        """
        if self._valid_name(key):
            del self[key]
        elif getattr(self, '_allow_invalid_attributes', True):
            super(MutableMapping, self).__delattr__(key)
        else:
            raise TypeError(
                "'{cls}' does not allow attribute deletion.".format(
                    cls=self.__class__.__name__
                )
            )

    def __call__(self, key: str) -> Any:
        """
        Dynamically access a key-value pair.

        key: A key associated with a value in the mapping.

        This differs from __getitem__, because it returns a new instance
        of an Attr (if the value is a Mapping object).
        """
        if key not in self:
            raise AttributeError(
                "'{cls} instance has no attribute '{name}'".format(
                    cls=self.__class__.__name__, name=key
                )
            )

        return self._build(self[key])

    def __getattr__(self, key: str) -> Any:
        """
        Access an item as an attribute.
        """
        if key not in self or not self._valid_name(key):
            raise AttributeError(
                "'{cls}' instance has no attribute '{name}'".format(
                    cls=self.__class__.__name__, name=key
                )
            )

        return self._build(self[key])

    def __deepcopy__(self, memo: dict[int, Any]) -> "ADict":
        """
        overloads the deepcopy function of pandapower if at least one DataFrame with column
        "object" is in net

        in addition, line geodata can contain mutable objects like lists, and it is also treated
        specially

        reason: some of these objects contain a reference to net which breaks the default deepcopy
        function. Also, the DataFrame doesn't deepcopy its elements if geodata changes in the
        lists, it affects both net instances
        This fix was introduced in pandapower 2.2.1

        """
        deep_columns = {'object', 'coords', 'geometry'}
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result
        for k, v in self.items():
            if isinstance(v, pd.DataFrame) and not set(v.columns).isdisjoint(deep_columns):
                if k not in result:
                    result[k] = v.__class__(index=v.index, columns=v.columns)
                for col in v.columns:
                    if col in deep_columns:
                        result[k][col] = v[col].apply(lambda x: copy.deepcopy(x, memo))
                    else:
                        result[k][col] = copy.deepcopy(v[col], memo)
                _preserve_dtypes(result[k], v.dtypes)
            else:
                setattr(result, k, copy.deepcopy(v, memo))

        result._setattr('_allow_invalid_attributes', self._allow_invalid_attributes)
        return result

    @classmethod
    def _valid_name(cls, key: Any) -> bool:
        """
        Check whether a key is a valid attribute name.

        A key may be used as an attribute if:
         * It is a string
         * The key doesn't overlap with any class attributes (for Attr,
            those would be 'get', 'items', 'keys', 'values', 'mro', and
            'register').
        """
        return (
                isinstance(key, str) and
                not hasattr(cls, key)
        )


class pandapowerNet(ADict):
    """
    pandapowerNet constructor
    given dict needs to contain the pandapower network dataframes, for example use classmethod create_dataframes
    """
    bus: pd.DataFrame
    load: pd.DataFrame
    sgen: pd.DataFrame
    motor: pd.DataFrame
    asymmetric_load: pd.DataFrame
    asymmetric_sgen: pd.DataFrame
    storage: pd.DataFrame
    gen: pd.DataFrame
    switch: pd.DataFrame
    shunt: pd.DataFrame
    svc: pd.DataFrame
    ssc: pd.DataFrame
    ext_grid: pd.DataFrame
    line: pd.DataFrame
    trafo: pd.DataFrame
    trafo3w: pd.DataFrame
    impedance: pd.DataFrame
    tcsc: pd.DataFrame
    dcline: pd.DataFrame
    ward: pd.DataFrame
    xward: pd.DataFrame
    measurement: pd.DataFrame
    pwl_cost: pd.DataFrame
    poly_cost: pd.DataFrame
    characteristic: pd.DataFrame
    controller: pd.DataFrame
    group: pd.DataFrame
    line_geodata: pd.DataFrame
    bus_geodata: pd.DataFrame
    res_bus: pd.DataFrame
    res_line: pd.DataFrame
    res_trafo: pd.DataFrame
    res_trafo3w: pd.DataFrame
    res_impedance: pd.DataFrame
    res_ext_grid: pd.DataFrame
    res_load: pd.DataFrame
    res_motor: pd.DataFrame
    res_sgen: pd.DataFrame
    res_storage: pd.DataFrame
    res_shunt: pd.DataFrame
    res_gen: pd.DataFrame
    res_ward: pd.DataFrame
    res_xward: pd.DataFrame
    res_dcline: pd.DataFrame
    res_asymmetric_load: pd.DataFrame
    res_asymmetric_sgen: pd.DataFrame
    res_switch: pd.DataFrame
    res_tcsc: pd.DataFrame
    res_svc: pd.DataFrame
    res_ssc: pd.DataFrame
    res_bus_est: pd.DataFrame
    res_line_est: pd.DataFrame
    res_trafo_est: pd.DataFrame
    res_trafo3w_est: pd.DataFrame
    res_impedance_est: pd.DataFrame
    res_switch_est: pd.DataFrame
    res_bus_sc: pd.DataFrame
    res_line_sc: pd.DataFrame
    res_trafo_sc: pd.DataFrame
    res_trafo3w_sc: pd.DataFrame
    res_ext_grid_sc: pd.DataFrame
    res_gen_sc: pd.DataFrame
    res_sgen_sc: pd.DataFrame
    res_switch_sc: pd.DataFrame
    res_bus_3ph: pd.DataFrame
    res_line_3ph: pd.DataFrame
    res_trafo_3ph: pd.DataFrame
    res_ext_grid_3ph: pd.DataFrame
    res_shunt_3ph: pd.DataFrame
    res_load_3ph: pd.DataFrame
    res_sgen_3ph: pd.DataFrame
    res_storage_3ph: pd.DataFrame
    res_asymmetric_load_3ph: pd.DataFrame
    res_asymmetric_sgen_3ph: pd.DataFrame
    _empty_res_bus: pd.DataFrame
    _empty_res_ext_grid: pd.DataFrame
    _empty_res_line: pd.DataFrame
    _empty_res_trafo: pd.DataFrame
    _empty_res_load: pd.DataFrame
    _empty_res_asymmetric_load: pd.DataFrame
    _empty_res_asymmetric_sgen: pd.DataFrame
    _empty_res_motor: pd.DataFrame
    _empty_res_sgen: pd.DataFrame
    _empty_res_shunt: pd.DataFrame
    _empty_res_svc: pd.DataFrame
    _empty_res_ssc: pd.DataFrame
    _empty_res_switch: pd.DataFrame
    _empty_res_impedance: pd.DataFrame
    _empty_res_tcsc: pd.DataFrame
    _empty_res_dcline: pd.DataFrame
    _empty_res_ward: pd.DataFrame
    _empty_res_xward: pd.DataFrame
    _empty_res_trafo_3ph: pd.DataFrame
    _empty_res_trafo3w: pd.DataFrame
    _empty_res_bus_3ph: pd.DataFrame
    _empty_res_ext_grid_3ph: pd.DataFrame
    _empty_res_line_3ph: pd.DataFrame
    _empty_res_asymmetric_load_3ph: pd.DataFrame
    _empty_res_asymmetric_sgen_3ph: pd.DataFrame
    _empty_res_storage: pd.DataFrame
    _empty_res_storage_3ph: pd.DataFrame
    _empty_res_gen: pd.DataFrame
    _empty_res_protection: pd.DataFrame
    _empty_res_load_3ph: pd.DataFrame
    _empty_res_sgen_3ph: pd.DataFrame

    version: str
    format_version: str
    converged: bool
    OPF_converged: bool
    name: str
    f_hz: float
    sn_mva: float
    std_types: dict[str, Any]
    user_pf_options: dict[str, Any]
    _ppc: PyPowerNetwork | None
    _ppc0: PyPowerNetwork | None
    _ppc1: PyPowerNetwork | None
    _ppc2: PyPowerNetwork | None
    _is_elements: pd.DataFrame | None
    _pd2ppc_lookups: dict[str, Any]

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        if isinstance(args[0], self.__class__):
            net = args[0]
            self.clear()
            self.update(**copy.deepcopy(net))

        for key in self:
            if isinstance(self[key], list) and len(self[key]) == 1:
                self[key] = self[key][0]

    @classmethod
    def create_dataframes(cls, data):
        for key in data: #TODO: change index dtype to np.uint32
            if isinstance(data[key], dict):
                data[key] = pd.DataFrame(columns=data[key].keys(), index=pd.Index([], dtype=np.int64)).astype(data[key])
        return data

    def __repr__(self) -> str:  # pragma: no cover
        """
        See Also
        --------
        count_elements
        """
        par = []
        res = []
        for et in list(self.keys()):
            if not et.startswith("_") and isinstance(self[et], pd.DataFrame) and len(self[et]) > 0:
                n_rows = self[et].shape[0]
                if 'res_' in et:
                    res.append(f"   - {et} ({n_rows} element{plural_s(n_rows)})")
                elif et == 'group':
                    n_groups = len(set(self[et].index))
                    par.append(f"   - {et} ({n_groups} group{plural_s(n_groups)}, {n_rows} row{plural_s(n_rows)})")
                else:
                    par.append(f"   - {et} ({n_rows} element{plural_s(n_rows)})")
        res_cost = [" and the following result values:",
                    "   - %s" % "res_cost"] if "res_cost" in self.keys() else []
        if not len(par) + len(res):
            return "This pandapower network is empty"
        if len(res):
            res = [" and the following results tables:"] + res
        lines = ["This pandapower network includes the following parameter tables:"] + \
                par + res + res_cost
        return "\n".join(lines)


@pd.api.extensions.register_series_accessor("geojson")
class GeoAccessor:
    """
    pandas Series accessor for the geo column. It facilitates the use of geojson strings.
    NaN entrys are dropped using the accessor!
    """

    def __init__(self, pandas_obj: "pdt.Series[str]") -> None:
        self._validate(pandas_obj)
        self._obj = pandas_obj

    @staticmethod
    def _validate(obj: "pdt.Series[str]") -> None:
        try:
            if not obj.dropna().apply(loads).apply(isinstance, args=(GeoJSON,)).all():
                raise AttributeError("Can only use .geojson accessor with geojson string values!")
        except Exception as e:
            raise AttributeError(f"Can only use .geojson accessor with geojson string values!: {e}")
        if not geopandas_available:
            soft_dependency_error("GeoAccessor", "geopandas")

    @staticmethod
    def _extract_coords(x: GeoJSON) -> NDArray[np.float64] | list[NDArray[np.float64]]:
        if x["type"] == "Point":
            return np.array(x["coordinates"])
        return [np.array(y) for y in x["coordinates"]]

    @property
    def _coords(self):
        """
        Extracts the geometry coordinates from the GeoJSON strings.
        It is not recommended to use the standalone coordinates.
        Important informations like the crs or latlon/lonlat are lost as a result.
        """
        return self._obj.dropna().apply(loads).apply(self._extract_coords)

    @property
    def as_geo_obj(self) -> pdt.Series[GeoJSON]:
        """
        Loads the GeoJSON objects.
        """
        return self._obj.dropna().apply(loads)

    @property
    def type(self) -> pdt.Series[str]:
        """
        Extracts the geometry type of the GeoJSON string.
        """
        return self._obj.dropna().apply(loads).apply(lambda x: str(x["type"]))

    @property
    def as_shapely_obj(self) -> pdt.Series:
        """
        Converts the GeoJSON strings to shapely geometrys.
        """
        return self._obj.dropna().apply(from_geojson)

    @property
    def as_geoseries(self) -> "GeoSeries":
        """
        Converts the PandasSeries to a GeoSeries with shapely geometrys.
        """
        return GeoSeries(self._obj.dropna().pipe(from_geojson), crs=4326, index=self._obj.dropna().index)

    def __getattr__(self, item: str) -> Any:
        """
        Enables access to all methods or attribute calls from a GeoSeries.
        """
        geoms = self.as_geoseries
        if hasattr(geoms, item):
            geoms_item = getattr(geoms, item)
            if callable(geoms_item):
                def wrapper(*args, **kwargs):
                    return geoms_item(*args, **kwargs)

                return wrapper
            else:
                return geoms_item
        raise AttributeError(f"'GeoAccessor' object has no attribute '{item}'")


def plural_s(number: int | float) -> str:
    return "" if number == 1 else "s"


EtType = Literal["b", "l", "t", "t3", "i"]
ElementType = Literal["bus", "line", "trafo", "trafo3w", "impedance"]


@overload
def ets_to_element_types(ets: None = None) -> pdt.Series[ElementType]: ...


@overload
def ets_to_element_types(ets: EtType) -> ElementType: ...


@overload
def ets_to_element_types(ets: list[EtType]) -> list[ElementType]: ...


def ets_to_element_types(
    ets: EtType | list[EtType] | None = None
) -> pdt.Series[ElementType] | ElementType | list[ElementType]:
    ser = pd.Series(["bus", "line", "trafo", "trafo3w", "impedance"],
                    index=["b", "l", "t", "t3", "i"])
    if ets is None:
        return ser
    elif isinstance(ets, str):
        return ser.at[ets]
    else:
        return list(ser.loc[ets])


@overload
def element_types_to_ets(element_types: None = None) -> pdt.Series[EtType]: ...


@overload
def element_types_to_ets(element_types: ElementType) -> EtType: ...


@overload
def element_types_to_ets(element_types: list[ElementType]) -> list[EtType]: ...


def element_types_to_ets(element_types: ElementType | list[ElementType] | None = None) -> pdt.Series[EtType] | EtType | list[EtType]:
    ser1 = ets_to_element_types()
    ser2 = pd.Series(ser1.index, index=list(ser1))
    if element_types is None:
        return ser2
    elif isinstance(element_types, str):
        return ser2.at[element_types]
    else:
        return list(ser2.loc[element_types])


def empty_defaults_per_dtype(dtype: np.dtype[Any]) -> Any:
    if is_numeric_dtype(dtype):
        return np.nan
    elif is_object_dtype(dtype):
        return None
    elif is_string_dtype(dtype):
        return ""
    else:
        raise NotImplementedError(f"{dtype=} is not implemented in _empty_defaults()")


def _preserve_dtypes(df: pd.DataFrame, dtypes: pdt.Series[np.dtype[Any]]) -> None:
    for item, dtype in list(dtypes.items()):
        if df.dtypes.at[item] != dtype:
            if (dtype == bool or dtype == np.bool_) and np.any(df[item].isnull()):
                raise UserWarning(f"Encountered NaN value(s) in a boolean column {item}! "
                                  f"NaN are casted to True by default, which can lead to errors. "
                                  f"Replace NaN values with True or False first.")
            try:
                df[item] = df[item].astype(dtype)
            except ValueError:
                df[item] = df[item].astype(float)


def get_free_id(df: pd.DataFrame) -> np.int64:
    """
    Returns next free ID in a dataframe
    """
    index_values = df.index.get_level_values(0) if isinstance(df.index, pd.MultiIndex) else df.index.values
    return np.int64(0) if len(df) == 0 else index_values.max() + 1


class ppException(Exception):
    """
    General pandapower custom parent exception.
    """
    pass


class AlgorithmUnknown(ppException):
    """
    Exception being raised in case optimal powerflow did not converge.
    """
    pass


class LoadflowNotConverged(ppException):
    """
    Exception being raised in case loadflow did not converge.
    """
    pass


class ControllerNotConverged(ppException):
    """
    Exception being raised in case a controller does not converge.
    """
    pass


class NetCalculationNotConverged(ppException):
    """
    Exception being raised in case a controller does not converge.
    """
    pass


class OPFNotConverged(ppException):
    """
    Exception being raised in case optimal powerflow did not converge.
    """
    pass


def _sum_by_group(
    bus: NDArray[np.int64], first_val: NDArray[np.float64], second_val: NDArray[np.float64]
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]:
    order: NDArray[np.int64] = np.argsort(bus)
    bus = bus[order]
    index: NDArray[bool] = np.ones(len(bus), 'bool')
    index[:-1] = bus[1:] != bus[:-1]
    bus = bus[index]
    first_val = first_val[order]
    first_val.cumsum(out=first_val)
    first_val = first_val[index]
    first_val[1:] = first_val[1:] - first_val[:-1]
    second_val = second_val[order]
    second_val.cumsum(out=second_val)
    second_val = second_val[index]
    second_val[1:] = second_val[1:] - second_val[:-1]
    return bus, first_val, second_val


def _sum_by_group_nvals(
    bus: NDArray[np.int64], *vals: NDArray[np.float64]
) -> tuple[NDArray[np.float64], ...]:
    order = np.argsort(bus)
    bus = bus[order]
    index: NDArray = np.ones(len(bus), 'bool')
    index[:-1] = bus[1:] != bus[:-1]
    bus = bus[index]
    newvals = tuple(np.zeros((len(vals), len(bus))))
    for val, newval in zip(vals, newvals):
        val = val[order]
        val.cumsum(out=val)
        val = val[index]
        val[1:] = val[1:] - val[:-1]
        newval[:] = val
        # Returning vals keeps the original array dimensions, which causes an error if more than one element is
        # connected to the same bus. Instead, we create a second tuple of arrays on which we map the results.
        # Todo: Check if this workaround causes no problems
    return (bus,) + newvals


@overload
def get_indices(
    selection: NDArray[np.int64], lookup: dict[str, dict[np.int64, np.int64]], fused_indices: Literal[False] = False
) -> NDArray[np.int64]: ...


@overload
def get_indices(
    selection: NDArray[np.int64], lookup: dict[np.int64, np.int64], fused_indices: Literal[True] = True
) -> NDArray[np.int64]: ...


def get_indices(
    selection: NDArray[np.int64], lookup: dict[np.int64, np.int64] | dict[str, dict[np.int64, np.int64]], fused_indices: bool = True
) -> NDArray[np.int64]:
    """
    Helper function during pd2mpc conversion. It resolves the mapping from a
    given selection of indices to the actual indices, using a dict lookup being
    passed as well.

    :param selection: Indices we want to select
    :param lookup: The mapping itself
    :param fused_indices: Flag which way the conversion is working.
    :return:
    """
    if fused_indices:
        return np.array([lookup[k] for k in selection], dtype=np.int64)
    else:
        return np.array([lookup["before_fuse"][k] for k in selection], dtype=np.int64)  # type: ignore[index]


def _get_values(
    source: NDArray[np.float64], selection: NDArray[np.int64], lookup: dict[np.int64, np.int64]
) -> NDArray[np.float64]:
    """
    Returns values for a selection of values after a lookup.

    :param source: The array of values to select from.
    :param selection: An array of keys, for the selection.
    :param lookup: The mapping to resolve actual indices of the
    value array from the selection.
    :return:
    """
    v = np.zeros(len(selection))
    for i, k in enumerate(selection):
        v[i] = source[lookup[np.int64(k)]]
    return v


def ensure_iterability(var: Collection[T] | T, len_: int | None = None) -> Collection[T]:
    """
    Ensures iterability of a variable (and also the length if given).

    Parameters:
        var: any Collection or element
        len_: expected length of the return value

    Returns:
        var if var is a Collection or list of var with length len_ (1 by default)

    Raises:
        ValueError: if len_ is passed together with a collection and length of collection does not match

    Example:
        >>> ensure_iterability([1, 2])
        [1, 2]
        >>> ensure_iterability(1)
        [1]
        >>> ensure_iterability("Hi")
        ["Hi"]
        >>> ensure_iterability([1, 2], len_=2)
        [1, 2]
        >>> ensure_iterability([1, 2], len_=3)
        ValueError("Length of variable differs from 3.")
    """
    if isinstance(var, str) or not isinstance(var, Collection):  # str is subclass of collection thus the separate check
        len_ = len_ or 1
        var = [var] * len_
    if len_ is not None and len(var) != len_:
        raise ValueError(f"Length of variable differs from {len_}.")
    return var


@overload
def read_from_net(
    net: pandapowerNet,
    element: str,
    index: np.int64,
    variable: str,
    flag: Literal["auto", "single_index", "all_index", "loc", "object"],
) -> Any: ...

@overload
def read_from_net(
    net: pandapowerNet,
    element: str,
    index: NDArray[np.int64],
    variable: str,
    flag: Literal["auto", "single_index", "all_index", "loc", "object"],
) -> NDArray[Any]: ...


def read_from_net(
    net: pandapowerNet,
    element: str,
    index: np.int64 | NDArray[np.int64],
    variable: str,
    flag: Literal["auto", "single_index", "all_index", "loc", "object"] = 'auto'
) -> Any:
    """
    Reads values from the specified element table at the specified index in the column according to the specified variable
    Chooses the method to read based on flag

    Parameters
    ----------
    net
    element : str
        element table in pandapower net; can also be a results table
    index : int or array_like
        index of the element table where values are read from
    variable : str
        column of the element table
    flag : str
        defines which underlying function to use, can be one of ['auto', 'single_index', 'all_index', 'loc', 'object']

    Returns
    -------
    values
        the values of the variable for the element table according to the index
    """
    if flag == "single_index":
        return _read_from_single_index(net, element, variable, index)
    elif flag == "all_index":
        return _read_from_all_index(net, element, variable)
    elif flag == "loc":
        return _read_with_loc(net, element, variable, index)
    elif flag == "object":
        return _read_from_object_attribute(net, element, variable, index)
    elif flag == "auto":
        auto_flag, auto_variable = _detect_read_write_flag(net, element, index, variable)
        return read_from_net(net, element, index, auto_variable, auto_flag)
    else:
        raise NotImplementedError("read: flag must be one of ['auto', 'single_index', 'all_index', 'loc', 'object']")


@overload
def write_to_net(
    net: pandapowerNet,
    element: str,
    index: np.int64,
    variable: str,
    values: Any,
    flag: Literal["auto", "single_index", "all_index", "loc", "object"] = 'auto'
) -> None: ...


@overload
def write_to_net(
    net: pandapowerNet,
    element: str,
    index: NDArray[np.int64],
    variable: str,
    values: NDArray[Any],
    flag: Literal["auto", "single_index", "all_index", "loc", "object"] = 'auto'
) -> None: ...


def write_to_net(
    net: pandapowerNet,
    element: str,
    index: np.int64 | NDArray[np.int64],
    variable: str,
    values: Any | NDArray[np.int64],
    flag: Literal["auto", "single_index", "all_index", "loc", "object"] = 'auto'
) -> None:
    """
    Writes values to the specified element table at the specified index in the column according to the specified variable
    Chooses the method to write based on flag

    Parameters
    ----------
    net
    element : str
        element table in pandapower net
    index : int or array_like
        index of the element table where values are written to
    variable : str
        column of the element table
    flag : str
        defines which underlying function to use, can be one of ['auto', 'single_index', 'all_index', 'loc', 'object']

    Returns
    -------
    None
    """
    # write functions faster, depending on type of element_index
    if flag == "single_index":
        _write_to_single_index(net, element, index, variable, values)
    elif flag == "all_index":
        _write_to_all_index(net, element, variable, values)
    elif flag == "loc":
        _write_with_loc(net, element, index, variable, values)
    elif flag == "object":
        _write_to_object_attribute(net, element, index, variable, values)
    elif flag == "auto":
        auto_flag, auto_variable = _detect_read_write_flag(net, element, index, variable)
        write_to_net(net, element, index, auto_variable, values, auto_flag)
    else:
        raise NotImplementedError("write: flag must be one of ['auto', 'single_index', 'all_index', 'loc', 'object']")


def _detect_read_write_flag(
    net: pandapowerNet, element: str, index: Any, variable: str
) -> tuple[Literal["single_index", "all_index", "loc", "object"], str]:
    if variable.startswith('object'):
        # write to object attribute
        return "object", variable.split(".")[1]
    elif isinstance(index, numbers.Number):
        # use .at if element_index is integer for speedup
        return "single_index", variable
    # commenting this out for now, see issue 609
    # elif net[element].index.equals(Index(index)):
    #     # use : indexer if all elements are in index
    #     return "all_index", variable
    else:
        # use common .loc
        return "loc", variable


# read functions:
def _read_from_single_index(net: pandapowerNet, element: str, variable: str, index: np.int64) -> Any:
    return net[element].at[index, variable]


def _read_from_all_index(net: pandapowerNet, element: str, variable: str) -> NDArray[Any]:
    return net[element].loc[:, variable].values


def _read_with_loc(net: pandapowerNet, element: str, variable: str, index: NDArray[np.int64]) -> NDArray[Any]:
    return net[element].loc[index, variable].values


@overload
def _read_from_object_attribute(
    net: pandapowerNet, element: str, variable: str, index: np.int64
) -> Any: ...


@overload
def _read_from_object_attribute(
    net: pandapowerNet, element: str, variable: str, index: NDArray[np.int64]
) -> NDArray[Any]: ...


def _read_from_object_attribute(
    net: pandapowerNet, element: str, variable: str, index: np.int64 | NDArray[np.int64]
) -> Any | NDArray[Any]:
    if hasattr(index, '__iter__') and len(index) > 1:  # type: ignore[arg-type]
        values = np.empty(shape=index.shape)
        for i, idx in enumerate(index):
            values[i] = getattr(net[element]["object"].at[idx], variable)
    else:
        values = getattr(net[element]["object"].at[index], variable)
    return values


# write functions:
def _write_to_single_index(net: pandapowerNet, element: str, index: np.int64, variable: str, values: Any) -> None:
    net[element].at[index, variable] = values


def _write_to_all_index(net: pandapowerNet, element: str, variable: str, values: NDArray[Any]) -> None:
    net[element].loc[:, variable] = values


def _write_with_loc(net: pandapowerNet, element: str, index: NDArray[np.int64], variable: str, values: NDArray[Any]) -> None:
    net[element].loc[index, variable] = values


def _write_to_object_attribute(
    net: pandapowerNet, element: str, index: np.int64 | NDArray[np.int64], variable: str, values: Any | NDArray[Any]
) -> None:
    if hasattr(index, '__iter__') and len(index) > 1:  # type: ignore[arg-type]
        for idx, val in zip(index, values):
            setattr(net[element]["object"].at[idx], variable, val)
    else:
        setattr(net[element]["object"].at[index], variable, values)


def _set_isolated_nodes_out_of_service(
    ppc: PyPowerNetwork, bus_not_reachable: NDArray[bool], dc: bool = False
) -> tuple[NDArray[bool], int, int, PyPowerNetwork]:
    isolated_nodes = np.nonzero(bus_not_reachable)[0]
    if len(isolated_nodes) > 0:
        logger.debug("There are isolated buses in the network! (%i nodes in the PPC)" % len(isolated_nodes))
        # set buses in ppc out of service
        if dc:
            ppc['bus_dc'][isolated_nodes, DC_BUS_TYPE] = DC_NONE
            pus = qus = 0  # DC loads / sgens not implemented
        else:
            ppc['bus'][isolated_nodes, BUS_TYPE] = NONE

            pus = abs(ppc['bus'][isolated_nodes, PD] * 1e3).sum()
            qus = abs(ppc['bus'][isolated_nodes, QD] * 1e3).sum()
            if pus > 0 or qus > 0:
                logger.debug("%.0f kW active and %.0f kVar reactive power are unsupplied" % (pus, qus))
    else:
        pus = qus = 0

    return isolated_nodes, pus, qus, ppc


def _check_connectivity_opf(ppc: PyPowerNetwork) -> tuple[NDArray[bool], int, int]:
    """
    Checks if the ppc contains isolated buses and changes slacks to PV nodes if multiple slacks are
    in net.
    :param ppc: pypower case file
    :return:
    """
    br_status = ppc['branch'][:, BR_STATUS].astype(bool)
    nobranch = ppc['branch'][br_status, :].shape[0]
    nobus = ppc['bus'].shape[0]
    bus_from = ppc['branch'][br_status, F_BUS].real.astype(np.int64)
    bus_to = ppc['branch'][br_status, T_BUS].real.astype(np.int64)
    slacks = ppc['bus'][ppc['bus'][:, BUS_TYPE] == 3, BUS_I].astype(np.int64)

    adj_matrix = sp.sparse.coo_matrix((np.ones(nobranch),
                                       (bus_from, bus_to)),
                                      shape=(nobus, nobus))

    bus_not_reachable = np.ones(ppc["bus"].shape[0], dtype=bool)
    slack_set = set(slacks)
    for slack in slacks:
        if ppc['bus'][slack, BUS_TYPE] == PV:
            continue
        reachable = sp.sparse.csgraph.breadth_first_order(adj_matrix, slack, False, False)
        bus_not_reachable[reachable] = False
        reach_set = set(reachable)
        intersection = slack_set & reach_set
        if len(intersection) > 1:
            # if slack is in reachable other slacks are connected to this one. Set it to Gen bus
            demoted_slacks = list(intersection - {slack})
            ppc['bus'][demoted_slacks, BUS_TYPE] = PV
            logger.warning("Multiple connected slacks in one area found. This would probably lead "
                           "to non-convergence of the OPF. Therefore, all but one slack (ext_grid)"
                           " were changed to gens. To avoid undesired behaviour, rather convert the"
                           " slacks to gens yourself and set slack=True for only one of them.")

    isolated_nodes, pus, qus, ppc = _set_isolated_nodes_out_of_service(ppc, bus_not_reachable)
    return isolated_nodes, pus, qus


def _check_connectivity(ppc: PyPowerNetwork) -> tuple[NDArray[bool], int, int, NDArray[bool], int, int]:
    """
    Checks if the ppc contains isolated buses. If yes this isolated buses are set out of service
    :param ppc: pypower case file
    :return:
    """
    br_status = ppc['branch'][:, BR_STATUS].astype(bool)
    nobranch = ppc['branch'][br_status, :].shape[0]
    nobus = ppc['bus'].shape[0]
    bus_from = ppc['branch'][br_status, F_BUS].real.astype(np.int64)
    bus_to = ppc['branch'][br_status, T_BUS].real.astype(np.int64)
    slacks = ppc['bus'][ppc['bus'][:, BUS_TYPE] == REF, BUS_I]
    tcsc_status = ppc["tcsc"][:, TCSC_STATUS].real.astype(bool)
    notcsc = ppc["tcsc"][tcsc_status, :].shape[0]
    bus_from_tcsc = ppc["tcsc"][tcsc_status, TCSC_F_BUS].real.astype(np.int64)
    bus_to_tcsc = ppc["tcsc"][tcsc_status, TCSC_T_BUS].real.astype(np.int64)
    ssc_status = ppc["ssc"][:, SSC_STATUS].real.astype(bool)
    nossc = ppc["ssc"][ssc_status, :].shape[0]
    bus_from_ssc = ppc["ssc"][ssc_status, SSC_BUS].real.astype(np.int64)
    bus_to_ssc = ppc["ssc"][ssc_status, SSC_INTERNAL_BUS].real.astype(np.int64)
    vsc_status = ppc["vsc"][:, VSC_STATUS].real.astype(bool)
    novsc = ppc["vsc"][vsc_status, :].shape[0]
    bus_from_vsc = ppc["vsc"][vsc_status, VSC_BUS].real.astype(np.int64)
    bus_to_vsc = ppc["vsc"][vsc_status, VSC_INTERNAL_BUS].real.astype(np.int64)

    # we create a "virtual" bus thats connected to all slack nodes and start the connectivity
    # search at this bus
    bus_from = np.hstack([bus_from, bus_from_tcsc, bus_from_ssc, bus_from_vsc, slacks])
    bus_to = np.hstack([bus_to, bus_to_tcsc, bus_to_ssc, bus_to_vsc, np.ones(len(slacks)) * nobus])
    nolinks = nobranch + notcsc + nossc + novsc + len(slacks)

    adj_matrix = sp.sparse.coo_matrix((np.ones(nolinks), (bus_from, bus_to)), shape=(nobus + 1, nobus + 1))

    reachable = sp.sparse.csgraph.breadth_first_order(adj_matrix, nobus, False, False)
    # TODO: the former impl. excluded ppc buses that are already oos, but is this necessary ?
    # if so: bus_not_reachable = np.hstack([ppc['bus'][:, BUS_TYPE] != 4, np.array([False])])
    bus_not_reachable = np.ones(ppc["bus"].shape[0] + 1, dtype=bool)
    bus_not_reachable[reachable] = False
    isolated_nodes, pus, qus, ppc = _set_isolated_nodes_out_of_service(ppc, bus_not_reachable)

    # DC system
    nobus_dc = ppc['bus_dc'].shape[0]
    if nobus_dc > 0:
        bus_from_vsc_dc = ppc["vsc"][vsc_status, VSC_INTERNAL_BUS_DC].real.astype(np.int64)
        bus_to_vsc_dc = ppc["vsc"][vsc_status, VSC_BUS_DC].real.astype(np.int64)

        br_dc_status = ppc['branch_dc'][:, DC_BR_STATUS].astype(bool)
        nobranch_dc = ppc['branch_dc'][br_dc_status, :].shape[0]
        slacks_dc = ppc['bus_dc'][(ppc['bus_dc'][:, DC_BUS_TYPE] == DC_REF) |
                                  (ppc['bus_dc'][:, DC_BUS_TYPE] == DC_B2B), BUS_I]

        bus_from_dc = ppc['branch_dc'][br_dc_status, DC_F_BUS].real.astype(np.int64)
        bus_to_dc = ppc['branch_dc'][br_dc_status, DC_T_BUS].real.astype(np.int64)

        # minus terminal of bipolar VSC (-1 for VSC connected to ground):
        vsc_minus_dc = ppc["vsc"][vsc_status, VSC_BUS_DC_MINUS].real.astype(np.int64)
        bus_from_vsc_minus_dc = bus_from_vsc_dc[vsc_minus_dc >= 0]
        bus_to_vsc_minus_dc = vsc_minus_dc[vsc_minus_dc >= 0]

        bus_from_dc = np.hstack([bus_from_dc, bus_from_vsc_dc, bus_from_vsc_minus_dc, slacks_dc])
        bus_to_dc = np.hstack([bus_to_dc, bus_to_vsc_dc, bus_to_vsc_minus_dc, np.ones(len(slacks_dc)) * nobus_dc])
        nolinks_dc = nobranch_dc + novsc + len(bus_to_vsc_minus_dc) + len(slacks_dc)

        adj_matrix_dc = sp.sparse.coo_matrix((np.ones(nolinks_dc), (bus_from_dc, bus_to_dc)),
                                             shape=(nobus_dc + 1, nobus_dc + 1))

        reachable_dc = sp.sparse.csgraph.breadth_first_order(adj_matrix_dc, nobus_dc, False, False)
        bus_dc_not_reachable = np.ones(ppc["bus_dc"].shape[0] + 1, dtype=bool)
        bus_dc_not_reachable[reachable_dc] = False
        isolated_nodes_dc, pus_dc, qus_dc, ppc = _set_isolated_nodes_out_of_service(ppc, bus_dc_not_reachable, dc=True)
    else:
        isolated_nodes_dc, pus_dc, qus_dc = np.array([], dtype=np.int64), 0, 0

    return isolated_nodes, pus, qus, isolated_nodes_dc, pus_dc, qus_dc


def _subnetworks(ppc: PyPowerNetwork) -> list[list[int]]:
    """
    Return a list of lists of the connected buses of the network
    :param ppc: pypower case file
    :return:
    """
    br_status = ppc['branch'][:, BR_STATUS].astype(bool)
    oos_bus = ppc['bus'][:, BUS_TYPE] == NONE
    nobranch = ppc['branch'][br_status, :].shape[0]
    nobus = ppc['bus'].shape[0]
    bus_from = ppc['branch'][br_status, F_BUS].real.astype(np.int64)
    bus_to = ppc['branch'][br_status, T_BUS].real.astype(np.int64)
    # Note BUS_TYPE is never REF when the generator is out of service.
    slacks = ppc['bus'][ppc['bus'][:, BUS_TYPE] == REF, BUS_I]

    adj_matrix = sp.sparse.csr_matrix((np.ones(nobranch), (bus_from, bus_to)),
                                      shape=(nobus, nobus))

    # Set out of service buses to have no connections (*=0 instead of =0 to avoid sparcity warning).
    mask = np.ones(nobus, dtype=bool)
    mask[oos_bus] = False
    adj_matrix = adj_matrix.multiply(mask[:, None])
    adj_matrix = adj_matrix.multiply(mask[None, :])

    traversed_buses = set()
    subnets = []
    for slack in slacks:
        if slack in traversed_buses:
            continue
        reachable = sp.sparse.csgraph.breadth_first_order(
            adj_matrix, slack, directed=False, return_predecessors=False)
        traversed_buses |= set(reachable)
        subnets.append(list(reachable))
    return subnets


def _python_set_elements_oos(
    ti: NDArray[np.int64], tis: NDArray[bool], bis: NDArray[bool], lis: NDArray[bool]
) -> None:  # pragma: no cover
    for i in range(len(ti)):
        if tis[i] and bis[ti[i]]:
            lis[i] = True


def _python_set_isolated_buses_oos(bus_in_service: NDArray[bool], ppc_bus_isolated: NDArray[bool],
                                   bus_lookup: NDArray[np.int64]):  # pragma: no cover
    for k in range(len(bus_in_service)):
        if ppc_bus_isolated[bus_lookup[k]]:
            bus_in_service[k] = False


try:
    get_values = jit(nopython=True, cache=True)(_get_values)
    set_elements_oos = jit(nopython=True, cache=True)(_python_set_elements_oos)
    set_isolated_buses_oos = jit(nopython=True, cache=True)(_python_set_isolated_buses_oos)
except RuntimeError:
    get_values = jit(nopython=True, cache=False)(_get_values)
    set_elements_oos = jit(nopython=True, cache=False)(_python_set_elements_oos)
    set_isolated_buses_oos = jit(nopython=True, cache=False)(_python_set_isolated_buses_oos)


def _select_is_elements_numba(
    net: pandapowerNet,
    isolated_nodes: NDArray[np.int64] | None = None,
    isolated_nodes_dc: NDArray[np.int64] | None = None,
    sequence: str | None = None,
) -> dict[str, NDArray[np.int64]]:
    """
    Selects in-service elements in the grid (both AC and DC) based on the network's state
    and sets this information in the internal lookups.
    If provided, isolated buses (AC and DC) are additionally considered as not in service.
    The function sets elements out of service based on their direct connectivity to
    in-service buses, and also based on controllability flags in 'load', 'sgen', and 'storage'
    during optimal power flow (OPF) mode.

    Parameters:
    -----------
    net : pandapowerNet
        The grid data structure containing information about the buses, loads, lines, etc.

    isolated_nodes : list or ndarray, optional (default=None)
        List or array of isolated nodes (AC) in the network. If provided, the isolated nodes are
        set as out of service.

    isolated_nodes_dc : list or ndarray, optional (default=None)
        List or array of isolated nodes (DC) in the network. If provided, the isolated DC nodes are
        set as out of service.

    sequence : str, optional (default=None)
        Used when multi-sequence data is present in the network (like in fault studies).
        If provided, it selects the specific sequence data in the network.

    Returns:
    --------
    is_elements : dict
        A dictionary containing boolean arrays or lists representing the in-service state
        of various elements (like 'load', 'gen', 'line', etc.) in the network.

    Notes:
    ------
    1. The function checks and considers both AC and DC elements in the grid.
    2. If the grid has VSC elements and auxiliary lookup data, the isolated auxiliary buses
       for the VSC elements are also set out of service.
    """
    # is missing sgen_controllable and load_controllable
    if len(net.bus) > 0:  # preparing for the possibility of not having any AC buses but just DC
        max_bus_idx: NDArray = np.max(net["bus"].index.values)
        bus_in_service = np.zeros(max_bus_idx + 1, dtype=bool)
        bus_in_service[net["bus"].index.values] = net["bus"]["in_service"].values.astype(bool)
    else:
        bus_in_service = np.array([], dtype=bool)
    if len(net.bus_dc) > 0:
        max_bus_dc_idx: NDArray = np.max(net["bus_dc"].index.values)
        bus_dc_in_service: NDArray = np.zeros(max_bus_dc_idx + 1, dtype=bool)
        bus_dc_in_service[net["bus_dc"].index.values] = net["bus_dc"]["in_service"].values.astype(bool)
    else:
        bus_dc_in_service = np.array([], dtype=bool)
    if isolated_nodes_dc is not None and len(isolated_nodes_dc) > 0:
        ppc = net["_ppc"]
        ppc_bus_dc_isolated = np.zeros(ppc["bus_dc"].shape[0], dtype=bool)
        ppc_bus_dc_isolated[isolated_nodes_dc] = True
        set_isolated_buses_oos(bus_dc_in_service, ppc_bus_dc_isolated, net["_pd2ppc_lookups"]["bus_dc"])
    if isolated_nodes is not None and len(isolated_nodes) > 0:
        ppc = net["_ppc"] if sequence is None else net["_ppc%s" % sequence]
        ppc_bus_isolated = np.zeros(ppc["bus"].shape[0], dtype=bool)
        ppc_bus_isolated[isolated_nodes] = True
        set_isolated_buses_oos(bus_in_service, ppc_bus_isolated, net["_pd2ppc_lookups"]["bus"])
    #    mode = net["_options"]["mode"]
    elements_ac = ["load", "motor", "sgen", "asymmetric_load", "asymmetric_sgen", "gen",
                   "ward", "xward", "shunt", "ext_grid", "storage", "svc", "ssc", "vsc"]  # ,"impedance_load"
    elements_dc = ["vsc", "load_dc", "source_dc"]
    is_elements = dict()
    for element_table_list, bus_table, bis in zip((elements_ac, elements_dc), ("bus", "bus_dc"), (bus_in_service, bus_dc_in_service)):
        for element_table in element_table_list:
            num_elements = len(net[element_table].index)
            element_in_service: NDArray = np.zeros(num_elements, dtype=bool)
            if num_elements > 0:
                element_df = net[element_table]
                set_elements_oos(element_df[bus_table].values, element_df["in_service"].values, bis, element_in_service)
            # load, sgen, storage only in elements_ac so this will only be executed once:
            if net["_options"]["mode"] == "opf" and element_table in ["load", "sgen", "storage"]:
                if "controllable" in net[element_table]:
                    controllable = net[element_table].controllable.fillna(False).values.astype(bool)
                    controllable_in_service = controllable & element_in_service
                    if controllable_in_service.any():
                        is_elements["%s_controllable" % element_table] = controllable_in_service
                        element_in_service = element_in_service & ~controllable_in_service
            # if element_table has both bus and bus_dc e.g. "vsc":
            is_elements[element_table] = is_elements.get(element_table, True) & element_in_service

    if len(net.vsc) > 0 and "aux" in net["_pd2ppc_lookups"] and "vsc" in net["_pd2ppc_lookups"]["aux"]:
        # reasoning: it can be that there are isolated DC buses. But they are only discovered
        # after the connectivity check. Afterwards, the connected VSC elements are set out of service
        # But after this happens, the VSC element auxiliary buses must be set out of service, too
        # This does not happen because for that we would need to perform another connectivity check
        # So we do it by hand here:
        vsc_aux_isolated = net["_pd2ppc_lookups"]["aux"]["vsc"][~is_elements["vsc"]]
        # vsc_aux_isolated = net["_pd2ppc_lookups"]["aux"]["vsc"][~is_elements["vsc"] |
        #                    ppc_bus_isolated[net["_pd2ppc_lookups"]["aux"]["vsc"]] |
        #                    ppc_bus_isolated[net._ppc["vsc"][:, VSC_BUS].astype(np.int64)]]
        net._ppc["bus"][vsc_aux_isolated, BUS_TYPE] = NONE  # type: ignore[index]

        # if there are no in service VSC that define the DC slack node, we must change the DC slack to type P
        bus_dc_slack = net._ppc["bus_dc"][:, DC_BUS_TYPE] == DC_REF  # type: ignore[index]
        bus_dc_with_vsc = np.r_[
            net._ppc["vsc"][is_elements["vsc"], VSC_BUS_DC],  # type: ignore[index]
            net._ppc["vsc"][is_elements["vsc"], VSC_INTERNAL_BUS_DC]  # type: ignore[index]
        ]
        bus_dc_to_change = bus_dc_slack & (~np.isin(net._ppc["bus_dc"][:, DC_BUS_I], bus_dc_with_vsc))  # type: ignore[index]
        # TODO: changing this will also delete all voltage sources but there seems to be a problem
        #net._ppc["bus_dc"][bus_dc_to_change, DC_BUS_TYPE] = DC_P

        # if the AC bus is defined as REF only because it is connected to a vsc, and the vsc is out of service,
        # it cannot be a REF bus any more
        bus_ac_slack = net._ppc["bus"][:, BUS_TYPE] == REF  # type: ignore[index]
        bus_ac_with_vsc = net._ppc["vsc"][is_elements["vsc"], VSC_BUS]  # type: ignore[index]
        bus_ac_to_change = (bus_ac_slack & (~np.isin(net._ppc["bus"][:, BUS_I], bus_ac_with_vsc)) &  # type: ignore[index]
                            (~np.isin(net._ppc["bus"][:, BUS_I], net._ppc["internal"]["ac_slack_buses"])))  # type: ignore[index]
        # changing just to PQ is OK because the setting of type PV happens later in build_gen
        net._ppc["bus"][bus_ac_to_change, BUS_TYPE] = PQ  # type: ignore[index]

    is_elements["bus_is_idx"] = net["bus"].index.values[bus_in_service[net["bus"].index.values]]
    is_elements["bus_dc_is_idx"] = net["bus_dc"].index.values[bus_dc_in_service[net["bus_dc"].index.values]]
    is_elements["line_is_idx"] = net["line"].index[net["line"].in_service.values]
    is_elements["line_dc_is_idx"] = net["line_dc"].index[net["line_dc"].in_service.values]
    return is_elements


def _add_ppc_options(
    net: pandapowerNet,
    calculate_voltage_angles: bool,
    trafo_model: Literal["t", "pi"],
    check_connectivity: bool,
    mode: Literal["opf", "pf", "pf_3ph", "sc", "nx", "se", "dc"],
    switch_rx_ratio: int,
    enforce_p_lims: bool,
    enforce_q_lims: bool,
    recycle: dict[str, bool | pd.Series] | None,
    delta: float = 1e-10,
    voltage_depend_loads: bool = False,
    trafo3w_losses: Literal["hv", "lv", "star"] = "hv",
    init_vm_pu: Literal["flat", "results"] | float = 1.0,
    init_va_degree: Literal["dc", "flat", "results"] | float = 0,
    p_lim_default: float = 1e9,
    q_lim_default: float = 1e9,
    neglect_open_switch_branches: bool = False,
    consider_line_temperature: bool = False,
    distributed_slack: bool = False,
    tdpf: bool = False,
    tdpf_update_r_theta: bool = True,
    tdpf_delay_s: float | None = None,
) -> None:
    """
    creates dictionary for pf, opf and short circuit calculations from input parameters.
    """
    # if recycle is None:
    #     recycle = dict(trafo=False, bus_pq=False, bfsw=False)

    init_results = (isinstance(init_vm_pu, str) and (init_vm_pu == "results")) or \
                   (isinstance(init_va_degree, str) and (init_va_degree == "results"))

    options = {
        "calculate_voltage_angles": calculate_voltage_angles,
        "trafo_model": trafo_model,
        "check_connectivity": check_connectivity,
        "mode": mode,
        "switch_rx_ratio": switch_rx_ratio,
        "enforce_p_lims": enforce_p_lims,
        "enforce_q_lims": enforce_q_lims,
        "recycle": recycle,
        "voltage_depend_loads": voltage_depend_loads,
        "consider_line_temperature": consider_line_temperature,
        "tdpf": tdpf,
        "tdpf_update_r_theta": tdpf_update_r_theta,
        "tdpf_delay_s": tdpf_delay_s,
        "distributed_slack": distributed_slack,
        "delta": delta,
        "trafo3w_losses": trafo3w_losses,
        "init_vm_pu": init_vm_pu,
        "init_va_degree": init_va_degree,
        "init_results": init_results,
        "p_lim_default": p_lim_default,
        "q_lim_default": q_lim_default,
        "neglect_open_switch_branches": neglect_open_switch_branches,
    }
    _add_options(net, options)


def _check_bus_index_and_print_warning_if_high(net: pandapowerNet, n_max: int = int(1e7)) -> None:
    max_bus = max(net.bus.index.values)
    if max_bus >= n_max > len(net["bus"]):
        logger.warning("Maximum bus index is high (%i). You should avoid high bus indices because "
                       "of perfomance reasons. Try resetting the bus indices with the toolbox "
                       "function create_continuous_bus_index()" % max_bus)


def _check_gen_index_and_print_warning_if_high(net: pandapowerNet, n_max: int = int(1e7)) -> None:
    if net.gen.empty:
        return
    max_gen = max(net.gen.index.values)
    if max_gen >= n_max > len(net["gen"]):
        logger.warning("Maximum generator index is high (%i). You should avoid high generator "
                       "indices because of perfomance reasons. Try resetting the bus indices with "
                       "the toolbox function create_continuous_elements_index()" % max_gen)


def _add_pf_options(
    net: pandapowerNet,
    tolerance_mva: float | None,
    trafo_loading: Literal["current", "power"],
    numba: bool,
    ac: bool,
    algorithm: Literal["nr", "iwamoto_nr", "bfsw", "gs", "fdxb", "fdbx", "lp"] | None,
    max_iteration: int | Literal["auto"] | None,
    **kwargs: Any,
) -> None:
    """
    creates dictionary for pf, opf and short circuit calculations from input parameters.
    """

    options = {
        "tolerance_mva": tolerance_mva,
        "trafo_loading": trafo_loading,
        "numba": numba,
        "ac": ac,
        "algorithm": algorithm,
        "max_iteration": max_iteration
    }

    options.update(kwargs)  # update options with some algorithm-specific parameters
    _add_options(net, options)


def _add_opf_options(
    net: pandapowerNet,
    trafo_loading: Literal["current", "power"],
    ac: bool,
    v_debug: bool = False,
    **kwargs: Any,
) -> None:
    """
    creates dictionary for pf, opf and short circuit calculations from input parameters.
    """
    options = {
        "trafo_loading": trafo_loading,
        "ac": ac,
        "v_debug": v_debug
    }

    options.update(kwargs)  # update options with some algorithm-specific parameters
    _add_options(net, options)


def _add_sc_options(
    net: pandapowerNet,
    fault: Literal["1ph", "2ph", "3ph"],
    case: Literal["max", "min"],
    lv_tol_percent: int,
    tk_s: float,
    topology: Literal["auto", "meshed", "radial"],
    r_fault_ohm: float,
    x_fault_ohm: float,
    kappa: bool,
    ip: bool,
    ith: bool,
    branch_results: bool,
    kappa_method: Literal["B", "C"],
    return_all_currents: bool,
    inverse_y: bool,
    use_pre_fault_voltage: bool,
) -> None:
    """
    creates dictionary for pf, opf and short circuit calculations from input parameters.
    """
    options = {
        "fault": fault,
        "case": case,
        "lv_tol_percent": lv_tol_percent,
        "tk_s": tk_s,
        "topology": topology,
        "r_fault_ohm": r_fault_ohm,
        "x_fault_ohm": x_fault_ohm,
        "kappa": kappa,
        "ip": ip,
        "ith": ith,
        "branch_results": branch_results,
        "kappa_method": kappa_method,
        "return_all_currents": return_all_currents,
        "inverse_y": inverse_y,
        "use_pre_fault_voltage": use_pre_fault_voltage
    }
    _add_options(net, options)


def _add_options(net: pandapowerNet, options: dict[str, Any]) -> None:
    # double_parameters = set(net.__internal_options.keys()) & set(options.keys())
    double_parameters = set(net._options.keys()) & set(options.keys())
    if len(double_parameters) > 0:
        raise UserWarning(
            "Parameters always have to be unique! The following parameters where specified " +
            "twice: %s" % double_parameters)
    # net.__internal_options.update(options)
    net._options.update(options)


def get_vsc_stacked_names(elements: NDArray):
    # naming scheme is stacked_0+, stacked_0-, stacked_1+, stacked_1-, ...
    return np.char.add(np.char.add('stacked_', np.repeat(elements, 2).astype(str)), np.tile(['+', '-'], len(elements)))


def _clean_up(net: pandapowerNet, res: bool = True) -> None:
    # mode = net.__internal_options["mode"]

    # set internal selected _is_elements to None. This way it is not stored (saves disk space)
    # net._is_elements = None

    #    mode = net._options["mode"]
    #    if res:
    #        res_bus = net["res_bus_sc"] if mode == "sc" else \
    #            net["res_bus_3ph"] if mode == "pf_3ph" else \
    #                net["res_bus"]
    #    if len(net["trafo3w"]) > 0:
    #        buses_3w = net.trafo3w["ad_bus"].values
    #        net["bus"].drop(buses_3w, inplace=True)
    #        net["trafo3w"].drop(["ad_bus"], axis=1, inplace=True)
    #        if res:
    #            res_bus.drop(buses_3w, inplace=True)
    #
    #    if len(net["xward"]) > 0:
    #        xward_buses = net["xward"]["ad_bus"].values
    #        net["bus"].drop(xward_buses, inplace=True)
    #        net["xward"].drop(["ad_bus"], axis=1, inplace=True)
    #        if res:
    #            res_bus.drop(xward_buses, inplace=True)
    if len(net["dcline"]) > 0:
        dc_gens = net.gen.index[(len(net.gen) - len(net.dcline) * 2):]
        net.gen = net.gen.drop(dc_gens)
        if res:
            net.res_gen = net.res_gen.drop(dc_gens)

    if len(net["vsc_stacked"]) > 0:
        # remove vsc's which were only created for the vsc_stacked's
        vsc_idx = net.vsc[net.vsc['name'].isin(get_vsc_stacked_names(net.vsc_stacked.index.to_numpy()))]
        # drop the vsc's
        net.vsc.drop(vsc_idx.index, axis=0, inplace=True)

    _remove_vsc_bipolar_aux(net)


def _remove_vsc_bipolar_aux(net: pandapowerNet) -> None:
    """
    Removes the auxiliary net.vsc entries of the bipolar VSC (see _add_vsc_bipolar). Can be called several times.
    """
    aux = net.pop("_vsc_bipolar_aux", None)
    if aux is None:
        return
    net.vsc.drop(aux["vsc_index"], axis=0, inplace=True)
    if "res_vsc" in net:
        net.res_vsc.drop(net.res_vsc.index.intersection(aux["vsc_index"]), axis=0, inplace=True)
    if aux["drop_column"] and "bus_dc_minus" in net.vsc.columns:
        net.vsc.drop(columns="bus_dc_minus", inplace=True)


def _set_isolated_buses_out_of_service(net: pandapowerNet, ppc: PyPowerNetwork) -> None:
    # set disconnected buses out of service
    # first check if buses are connected to branches
    # I don't know why this dance with [X, :][:, [Y, Z]] (instead of [X, [Y, Z]]) is necessary:
    disco = np.setxor1d(
        ppc["bus"][:, BUS_I].astype(np.int64),
        ppc["branch"][ppc["branch"][:, BR_STATUS] == 1, :][:, [F_BUS, T_BUS]].real.astype(np.int64).flatten()
    )

    # but also check if they may be the only connection to an ext_grid
    net._isolated_buses = np.setdiff1d(disco, ppc['bus'][ppc['bus'][:, BUS_TYPE] == REF, BUS_I].real.astype(np.int64))
    ppc["bus"][net._isolated_buses, BUS_TYPE] = NONE

    # check DC buses - not connected to DC lines and not connected to VSC DC side
    # (VSC_BUS_DC_MINUS is -1 for VSC connected to ground)
    vsc_dc_buses = ppc["vsc"][ppc["vsc"][:, VSC_STATUS] == 1][:, [VSC_BUS_DC, VSC_BUS_DC_MINUS]].real.astype(np.int64)
    disco_dc = np.setxor1d(ppc["bus_dc"][:, DC_BUS_I].astype(np.int64),
                           np.union1d(ppc["branch_dc"][ppc["branch_dc"][:, DC_BR_STATUS] == 1, :][:,
                                      [DC_F_BUS, DC_T_BUS]].real.astype(np.int64).flatten(),
                                      vsc_dc_buses[vsc_dc_buses >= 0]))

    # but also check if they may be the only connection to an ext_grid
    net._isolated_buses_dc = np.setdiff1d(disco_dc, ppc['bus_dc'][ppc['bus_dc'][:, DC_BUS_TYPE] == REF, DC_BUS_I].real.astype(np.int64))
    ppc["bus_dc"][net._isolated_buses_dc, DC_BUS_TYPE] = DC_NONE


def _write_lookup_to_net(net: pandapowerNet, element: str, element_lookup: NDArray[np.int64]) -> None:
    """
    Updates selected lookups in net
    """
    net["_pd2ppc_lookups"][element] = element_lookup


def _check_if_numba_is_installed(level: Literal["error", "warning", "info", "debug", "UserWarning"] = "warning") -> bool:
    if not NUMBA_INSTALLED:
        msg = (
            'numba cannot be imported and numba functions are disabled.\n'
            'Probably the execution is slow.\n'
            'Please install numba to gain a massive speedup.\n'
            '(or if you prefer slow execution, set the flag numba=False to avoid this warning!)')
        log_to_level(msg, logger, level)
        return False
    return NUMBA_INSTALLED


def _check_lightsim2grid_compatibility(
    net: pandapowerNet,
    lightsim2grid: Literal["auto"] | bool,
    voltage_depend_loads: bool,
    algorithm: Literal["nr", "iwamoto_nr", "bfsw", "gs", "fdxb", "fdbx"],
    distributed_slack: bool,
    tdpf: bool
) -> bool:
    r"""
    Implement some checks to decide whether the package lightsim2grid can be used. These checks are
    documentated in :code:`doc\powerflow\ac.rst` The package implements a backend for power flow
    calculation in C++ and provides a speed-up. If lightsim2grid
    is "auto" (default), we don't bombard the user with messages. Otherwise, if lightsim2grid is
    True bus cannot be used, we inform the user abot it.
    """
    if not lightsim2grid:
        return False  # early return :)

    if not lightsim2grid_available:
        if lightsim2grid != "auto":
            logger.info("option 'lightsim2grid' is True but the module lightsim2grid could not be imported. "
                        "Falling back to pandapower implementation.")
        return False
    if algorithm != 'nr':  # todo implement lightsim2grid dc power flow and gauss-seidel power flow
        if lightsim2grid == "auto":
            return False
        raise NotImplementedError(f"option 'lightsim2grid' is True but the algorithm {algorithm} not implemented.")
    if voltage_depend_loads:
        if lightsim2grid == "auto":
            return False
        raise NotImplementedError("option 'lightsim2grid' is True and voltage-dependent loads detected.")
    if (len(net.ext_grid.query("in_service")) + len(net.gen.query("slack & in_service"))) > 1 and not distributed_slack:
        # lightsim2grid implements distributed_slack similarly to pandapower, but does not accept multiple slacks
        # otherwise
        if lightsim2grid == "auto":
            return False
        raise NotImplementedError("option 'lightsim2grid' is True and multiple ext_grids are found, "
                                  "but distributed_slack=False.")
    if tdpf:
        # tdpf not yet implemented in lightsim2grid
        if lightsim2grid == "auto":
            return False
        raise NotImplementedError("option 'lightsim2grid' is True and tdpf is True, TDPF not implemented yet.")

    if len(net.shunt) and "controllable" in net.shunt and np.any(net.shunt.controllable):
        if lightsim2grid == "auto":
            return False
        raise NotImplementedError("option 'lightsim2grid' is True and SVC controllable shunts are present, "
                                  "SVC controllable shunts not implemented yet.")

    if len(net.tcsc):
        if lightsim2grid == "auto":
            return False
        raise NotImplementedError("option 'lightsim2grid' is True and TCSC controllable impedances are present, "
                                  "TCSC controllable impedances not implemented.")

    if len(net.svc):
        if lightsim2grid == "auto":
            return False
        raise NotImplementedError("option 'lightsim2grid' is True and SVC controllable shunt elements are present, "
                                  "SVC controllable shunt elements not implemented.")
    if len(net.ssc):
        if lightsim2grid == "auto":
            return False
        raise NotImplementedError("option 'lightsim2grid' is True and SSC controllable shunt elements are present, "
                                  "SVC controllable shunt elements not implemented.")
    if len(net.vsc):
        if lightsim2grid == "auto":
            return False
        raise NotImplementedError("option 'lightsim2grid' is True and VSC controllable shunt elements are present, "
                                  "VSC controllable shunt elements not implemented.")
    if len(net.bus_dc):
        if lightsim2grid == "auto":
            return False
        raise NotImplementedError("option 'lightsim2grid' is True and DC buses are present, DC buses not implemented.")

    if len(net.line_dc):
        if lightsim2grid == "auto":
            return False
        raise NotImplementedError("option 'lightsim2grid' is True and DC lines are present, DC lines not implemented.")

    return True


def _check_tdpf_parameters(
    net: pandapowerNet,
    tdpf_update_r_theta: bool,
    tdpf_delay_s: float | None
) -> None:
    required_columns = ["tdpf"]  # required, cannot be filled with assumptions
    if "tdpf" not in net.line.columns:
        tdpf_lines = np.array([])
        # we raise the exception later
    else:
        tdpf_lines = net.line.loc[net.line.tdpf.fillna(False).astype(bool) & net.line.in_service].index.values

    if len(tdpf_lines) == 0:
        logger.info("TDPF: no relevant lines found")

    # required for simplified approach if r_theta_kelvin_per_mw is provided, can be filled with simplified values:
    default_values = {"temperature_degree_celsius": 20,  # starting temperature of lines
                      "reference_temperature_degree_celsius": 20,  # reference temperature for line.r_ohm_per_km
                      "air_temperature_degree_celsius": 35,  # temperature of air surrounding the conductors
                      "alpha": 4.03e-3}  # thermal coefficient of resistance

    if tdpf_update_r_theta:
        # required for the detailed calculation of the weather effects, can be filled with default values:
        default_values.update({"wind_speed_m_per_s": 0.6,  # wind speed
                               "wind_angle_degree": 45,  # wind angle of attack
                               "solar_radiation_w_per_sq_m": 900,  # solar radiation
                               "solar_absorptivity": 0.5,  # coefficient of solar absorptivity
                               "emissivity": 0.5})  # coefficient of solar emissivity
        required_columns.append("conductor_outer_diameter_m")  # outer diameter of the conductor
    else:
        # make sure r_theta_kelvin_per_mw is provided
        # (use the function pandapower.pf.create_jacobian_tdpf.calc_r_theta_from_t_rise)
        # is relevant if a simplified method for calculating the line temperature is used
        required_columns.append("r_theta_kelvin_per_mw")

    if tdpf_delay_s:
        # for thermal inertia, mass * thermal capacity of the conductor per unit length:
        required_columns.append("mc_joule_per_m_k")

    # if np.any(np.setdiff1d(net.line.columns, required_columns)):
    #     raise UserWarning(f"TDPF: required columns missing in net.line: {required_columns}")

    missing_columns = []
    for col in required_columns:
        if col not in net.line.columns or np.any(net.line.loc[tdpf_lines, col].isnull()):
            missing_columns.append(col)

    if len(missing_columns) > 0:
        raise UserWarning(f"TDPF: required columns {missing_columns} are missing or have missing values")

    # check if unsupported elements are included
    if len(net.line.loc[net.line.index.isin(tdpf_lines) & (net.line.type == "cs")]) > 0 or \
            "tdpf" in net.trafo or "tdpf" in net.trafo3w:
        logger.warning("TDPF: temperature dependent power flow is only implemented for overhead lines")

    # now fill in the default values
    for col, val in default_values.items():
        if col not in net.line.columns:
            net.line[col] = np.nan
        if np.any(np.isnan(net.line.loc[tdpf_lines, col])):
            logger.info(f"TDPF: filling nan values in {col} with a default assumption of {val}")
            net.line.loc[tdpf_lines, col] = net.line.loc[tdpf_lines, col].fillna(val)

    if len(net.line.loc[net.line.index.isin(tdpf_lines) & (net.line.r_ohm_per_km == 0)]) > 0:
        raise UserWarning("TDPF: temperature dependent power flow cannot be applied to lines that have r_ohm_per_km=0")


# =============================================================================
# Functions for 3 Phase Unbalanced Load Flow
# =============================================================================

# =============================================================================
# Convert to three decoupled sequence networks
# =============================================================================

def X012_to_X0(X012: NDArray[NumpyDType]) -> NDArray[NumpyDType]:
    return np.transpose(X012[0, :])


def X012_to_X1(X012: NDArray[NumpyDType]) -> NDArray[NumpyDType]:
    return np.transpose(X012[1, :])


def X012_to_X2(X012: NDArray[NumpyDType]) -> NDArray[NumpyDType]:
    return np.transpose(X012[2, :])


# =============================================================================
# Three decoupled sequence network to 012 matrix conversion
# =============================================================================



def combine_X012(X0: NDArray[NumpyDType], X1: NDArray[NumpyDType], X2: NDArray[NumpyDType]) -> NDArray[NumpyDType]:
    comb = np.vstack((X0, X1, X2))
    return comb


# =============================================================================
# Symmetrical transformation matrix
# Tabc : 012 > abc
# T012 : abc >012
# =============================================================================

def phase_shift_unit_operator(angle_deg: float) -> float:
    return 1 * np.exp(1j * np.deg2rad(angle_deg))


a = phase_shift_unit_operator(120)
asq = phase_shift_unit_operator(-120)
Tabc = np.array(
    [
        [1, 1, 1],
        [1, asq, a],
        [1, a, asq]
    ])

T012 = np.divide(np.array(
    [
        [1, 1, 1],
        [1, a, asq],
        [1, asq, a]
    ]), 3)


def sequence_to_phase(X012: NDArray[NumpyDType]) -> NDArray[NumpyDType]:
    return np.asarray(np.matmul(Tabc, X012))


def phase_to_sequence(Xabc: NDArray[NumpyDType]) -> NDArray[NumpyDType]:
    return np.asarray(np.matmul(T012, Xabc))


# def Y_phase_to_sequence(Xabc):
#   return np.asarray(np.matmul(T012,Xabc,Tabc))
# =============================================================================
# Calculating Sequence Current from sequence Voltages
# =============================================================================

def I0_from_V012(V012: NDArray[NumpyDType], Y: NDArray[NumpyDType]) -> NDArray[NumpyDType]:
    V0 = X012_to_X0(V012)
    if type(Y) in [sp.sparse.csr_matrix, sp.sparse.csc_matrix]:
        return np.asarray(np.matmul(Y.todense(), V0))
    else:
        return np.asarray(np.matmul(Y, V0))


def I1_from_V012(V012: NDArray[NumpyDType], Y: NDArray[NumpyDType]) -> NDArray[NumpyDType]:
    V1 = X012_to_X1(V012)[:, np.newaxis]
    if type(Y) in [sp.sparse.csr_matrix, sp.sparse.csc_matrix]:
        i1 = np.asarray(np.matmul(Y.todense(), V1))
        return np.transpose(i1)
    else:
        i1 = np.asarray(np.matmul(Y, V1))
        return np.transpose(i1)


def I2_from_V012(V012: NDArray[NumpyDType], Y: NDArray[NumpyDType]) -> NDArray[NumpyDType]:
    V2 = X012_to_X2(V012)
    if type(Y) in [sp.sparse.csr_matrix, sp.sparse.csc_matrix]:
        return np.asarray(np.matmul(Y.todense(), V2))
    else:
        return np.asarray(np.matmul(Y, V2))


def V1_from_ppc(ppc: PyPowerNetwork) -> NDArray[NumpyDType]:
    return np.transpose(
        np.array(
            ppc["bus"][:, VM] * np.exp(1j * np.deg2rad(ppc["bus"][:, VA]))
        )
    )


def V_from_I(Y: NDArray[NumpyDType], I: NDArray[NumpyDType]) -> NDArray[NumpyDType]:
    return np.transpose(np.array(sp.sparse.linalg.spsolve(Y, I)))


def I_from_V(Y: Any, V: NDArray[NumpyDType]) -> NDArray[NumpyDType]:
    if type(Y) in [sp.sparse.csr.csr_matrix, sp.sparse.csc.csc_matrix]:
        return np.asarray(np.matmul(Y.todense(), V))
    else:
        return np.asarray(np.matmul(Y, V))


# =============================================================================
# Calculating Power
# =============================================================================

def S_from_VI_elementwise(V: NDArray[NumpyDType], I: NDArray[NumpyDType]) -> NDArray[NumpyDType]:
    return np.multiply(V, I.conjugate())


def I_from_SV_elementwise(S: NDArray[NumpyDType], V: NDArray[NumpyDType]) -> NDArray[NumpyDType]:
    return np.conjugate(np.divide(S, V, out=np.zeros_like(S), where=V != 0))  # Return zero if div by zero


def SVabc_from_SV012(
    S012: NDArray[NumpyDType],
    V012: NDArray[NumpyDType],
    n_res: int | None = None,
    idx: NDArray[bool] | None = None,
) -> tuple[NDArray[NumpyDType], NDArray[NumpyDType]]:
    if n_res is None:
        n_res = S012.shape[1]
    if idx is None:
        idx = np.ones(n_res, dtype="bool")
    I012 = np.array(np.zeros((3, n_res)), dtype=np.complex128)
    I012[:, idx] = I_from_SV_elementwise(S012[:, idx], V012[:, idx])
    Vabc = sequence_to_phase(V012)
    Iabc = sequence_to_phase(I012)
    Sabc = S_from_VI_elementwise(Vabc, Iabc)
    return Sabc, Vabc


def _add_dcline_gens(net: pandapowerNet) -> None:
    n_dcline: int = len(net.dcline)

    dcline = net.dcline
    p_mw: NDArray[np.float64] = np.abs(dcline.p_mw.values)
    p_loss: NDArray[np.float64] = p_mw * (1.0 - dcline.loss_percent.values / 100.0) - dcline.loss_mw.values
    max_p_mw: NDArray[np.float64] = dcline.max_p_mw.values
    mask_positive: NDArray[np.bool_] = dcline.p_mw.values > 0

    # p limits and the nominal voltage are identical for the from- and the to-bus generator
    min_p_mw: NDArray[np.float64] = np.where(mask_positive, 0.0, -max_p_mw)
    max_p_mw_gen: NDArray[np.float64] = np.where(mask_positive, max_p_mw, 0.0)
    vn_kv: NDArray[np.float64] = net.bus.loc[dcline.from_bus.values, "vn_kv"].values
    in_service: NDArray[np.bool_] = dcline.in_service.values.astype(bool)

    n_gen: int = 2 * n_dcline
    new_columns: dict[str, NDArray[Any]] = {
        "bus": np.concatenate((dcline.to_bus.values, dcline.from_bus.values)).astype(np.int64),
        "p_mw": np.concatenate((np.where(mask_positive, p_loss, -p_mw),
                                np.where(mask_positive, -p_mw, p_loss))).astype(np.float64),
        "vm_pu": np.concatenate((dcline.vm_to_pu.values, dcline.vm_from_pu.values)).astype(np.float64),
        "min_p_mw": np.concatenate((min_p_mw, min_p_mw)).astype(np.float64),
        "max_p_mw": np.concatenate((max_p_mw_gen, max_p_mw_gen)).astype(np.float64),
        "max_q_mvar": np.concatenate((dcline.max_q_to_mvar.values,
                                      dcline.max_q_from_mvar.values)).astype(np.float64),
        "min_q_mvar": np.concatenate((dcline.min_q_to_mvar.values,
                                      dcline.min_q_from_mvar.values)).astype(np.float64),
        "in_service": np.concatenate((in_service, in_service)),
        "scaling": np.ones(n_gen, dtype=np.float64),
        "slack": np.zeros(n_gen, dtype=bool),
        "controllable": np.zeros(n_gen, dtype=bool),
        "reactive_capability_curve": np.zeros(n_gen, dtype=bool),
        "vn_kv": np.concatenate((vn_kv, vn_kv)).astype(np.float64),
    }

    # only add columns that also exist in net.gen and keep the column order of net.gen
    columns = [col for col in net.gen.columns if col in new_columns]
    new_gens = pd.DataFrame({col: new_columns[col] for col in columns}, index=range(n_gen))
    new_gens.index += net.gen.index.max() + 1
    net.gen = pd.concat([net.gen, new_gens])


def _add_dcline_gens_old(net: pandapowerNet) -> None:
    """
    For each HVDC Link create consumption and supply generator

    Parameters:
        net: network to add the generators to

    Returns:
        None
    """
    from pandapower.create import create_gen

    for dctab in net.dcline.itertuples():
        p_mw: float = np.abs(dctab.p_mw)  # type: ignore[operator]
        p_loss: float = p_mw * (1 - dctab.loss_percent / 100) - dctab.loss_mw  # type: ignore[assignment,operator]

        max_p_mw: float = dctab.max_p_mw  # type: ignore[assignment]
        p_min: float
        p_max: float

        p_to: float
        p_from: float
        if np.sign(dctab.p_mw) > 0:
            p_to = p_loss
            p_from = -p_mw
            p_max = max_p_mw
            p_min = 0
        else:
            p_to = -p_mw
            p_from = p_loss
            p_max = 0
            p_min = -max_p_mw

        create_gen(
            net,
            bus=dctab.to_bus,  # type: ignore[arg-type]
            p_mw=p_to,
            vm_pu=dctab.vm_to_pu,  # type: ignore[arg-type]
            min_p_mw=p_min,
            max_p_mw=p_max,
            max_q_mvar=dctab.max_q_to_mvar,  # type: ignore[arg-type]
            min_q_mvar=dctab.min_q_to_mvar,  # type: ignore[arg-type]
            in_service=dctab.in_service,  # type: ignore[arg-type]
        )

        create_gen(
            net,
            bus=dctab.from_bus,  # type: ignore[arg-type]
            p_mw=p_from,
            vm_pu=dctab.vm_from_pu,  # type: ignore[arg-type]
            min_p_mw=-p_max,
            max_p_mw=-p_min,
            max_q_mvar=dctab.max_q_from_mvar,  # type: ignore[arg-type]
            min_q_mvar=dctab.min_q_from_mvar,  # type: ignore[arg-type]
            in_service=dctab.in_service,  # type: ignore[arg-type]
        )


def _add_vsc_stacked(net: pandapowerNet):
    from pandapower.create import create_vsc
    for i, vsc_stacked in net.vsc_stacked.iterrows():
        ac_bus = vsc_stacked.bus
        bus_dc_plus = vsc_stacked.bus_dc_plus
        bus_dc_minus = vsc_stacked.bus_dc_minus
        control_mode_ac = vsc_stacked.control_mode_ac
        control_mode_dc = vsc_stacked.control_mode_dc
        control_value_ac = vsc_stacked.control_value_ac
        control_value_dc = vsc_stacked.control_value_dc
        r_ohm = vsc_stacked.r_ohm
        x_ohm = vsc_stacked.x_ohm
        r_dc_ohm = vsc_stacked.r_dc_ohm
        pl_dc_mw = vsc_stacked.pl_dc_mw
        # idx = int(i)
        name = "stacked_" + str(vsc_stacked.name)

        # TODO: currently not working. If in voltage control mode, the voltage is split equally between the VSCs
        ref_bus = None
        if control_mode_dc == 'vm_pu_diff':
            ref_bus = bus_dc_minus
            control_mode_dc = 'vm_pu_diff_p'

        create_vsc(
            net,
            ac_bus,
            bus_dc_plus,
            r_ohm / 2.0,
            x_ohm / 2.0,
            r_dc_ohm / 2.0,
            pl_dc_mw=pl_dc_mw,
            control_mode_ac=control_mode_ac,
            control_value_ac=control_value_ac,
            name=str(name) + "+",
            control_mode_dc=control_mode_dc,  # type: ignore[arg-type]
            control_value_dc=control_value_dc,
            ref_bus=ref_bus,
        )

        ref_bus = None
        if control_mode_dc == 'vm_pu_diff_p':
            ref_bus = bus_dc_plus
            control_mode_dc = 'vm_pu_diff_m'
            control_value_dc = -control_value_dc

        create_vsc(
            net,
            ac_bus,
            bus_dc_minus,
            r_ohm / 2.0,
            x_ohm / 2.0,
            r_dc_ohm / 2.0,
            pl_dc_mw=pl_dc_mw,
            control_mode_ac=control_mode_ac,
            control_value_ac=control_value_ac,
            name=str(name) + "-",
            control_mode_dc=control_mode_dc,  # type: ignore[arg-type]
            control_value_dc=control_value_dc,
            ref_bus=ref_bus,
        )


def _add_vsc_bipolar(net: pandapowerNet):
    """
    Adds one auxiliary net.vsc entry for every net.vsc_bipolar entry. The auxiliary VSC is connected between
    bus_dc (= bus_dc_plus) and bus_dc_minus instead of between bus_dc and ground. The indices of the auxiliary
    entries are stored in net["_vsc_bipolar_aux"] and the entries are removed in _clean_up.
    """
    from pandapower.create import create_vsc
    _remove_vsc_bipolar_aux(net)
    drop_column = "bus_dc_minus" not in net.vsc.columns
    vsc_index = []
    for _, vb in net.vsc_bipolar.iterrows():
        vsc_index.append(create_vsc(
            net, vb.bus, vb.bus_dc_plus, vb.r_ohm, vb.x_ohm, vb.r_dc_ohm, pl_dc_mw=vb.pl_dc_mw,
            control_mode_ac=vb.control_mode_ac, control_value_ac=vb.control_value_ac,
            control_mode_dc=vb.control_mode_dc, control_value_dc=vb.control_value_dc, name=vb["name"],
            controllable=vb.controllable, in_service=vb.in_service, bus_dc_minus=vb.bus_dc_minus))
    net["_vsc_bipolar_aux"] = {"vsc_index": np.array(vsc_index, dtype=np.int64), "drop_column": drop_column}


def _add_auxiliary_elements(net: pandapowerNet):
    """
    Add auxiliary elements to net, convert the HVDC links to a gen pair and
    convert the back2back VSC to two monopol VSCs
    Args:
        net:

    Returns:

    """
    if len(net.dcline) > 0:
        _add_dcline_gens(net)

    if len(net.vsc_stacked) > 0:
        _add_vsc_stacked(net)

    if len(net.vsc_bipolar) > 0:
        _add_vsc_bipolar(net)


def _replace_nans_with_default_limits(net: pandapowerNet, ppc: PyPowerNetwork) -> None:
    qlim = net._options["q_lim_default"]
    plim = net._options["p_lim_default"]

    for matrix, column, default in [("gen", QMAX, qlim), ("gen", QMIN, -qlim), ("gen", PMIN, -plim),
                                    ("gen", PMAX, plim), ("bus", VMAX, 2.0), ("bus", VMIN, 0.0),
                                    ("bus_dc", DC_VMAX, 2.0), ("bus_dc", DC_VMIN, 0.0)]:
        limits = ppc[matrix][:, [column]]
        np.copyto(limits, default, where=np.isnan(limits))
        ppc[matrix][:, [column]] = limits


def _init_runpp_options(
    net: pandapowerNet,
    algorithm: Literal["nr", "iwamoto_nr", "bfsw", "gs", "fdxb", "fdbx", "helm"],
    calculate_voltage_angles: Literal["auto"] | bool,
    init: Literal["auto", "dc", "flat", "results"] | float,
    max_iteration: Literal["auto"] | int,
    tolerance_mva: float,
    trafo_model: Literal["t", "pi"],
    trafo_loading: Literal["current", "power"],
    enforce_p_lims: bool,
    enforce_q_lims: bool,
    check_connectivity: bool,
    voltage_depend_loads: bool,
    passed_parameters: dict[str, Any] | None = None,
    consider_line_temperature: bool = False,
    distributed_slack: bool = False,
    tdpf: bool = False,
    tdpf_update_r_theta: bool = True,
    tdpf_delay_s: float | None = None,
    **kwargs: Any
) -> None:
    """
    Inits _options in net for runpp.
    """
    overrule_options = {}
    if passed_parameters is not None:
        overrule_options = {key: val for key, val in net.user_pf_options.items()
                            if key not in passed_parameters.keys()}

    kwargs.update(overrule_options)

    trafo3w_losses = kwargs.get("trafo3w_losses", "hv")
    v_debug = kwargs.get("v_debug", False)
    delta_q = kwargs.get("delta_q", 0)
    switch_rx_ratio = kwargs.get("switch_rx_ratio", 2)
    numba = kwargs.get("numba", True)
    init_vm_pu: Literal["flat", "results"] | float | None = kwargs.get("init_vm_pu", None)
    init_va_degree: Literal["dc", "flat", "results"] | float | None = kwargs.get("init_va_degree", None)
    neglect_open_switch_branches = kwargs.get("neglect_open_switch_branches", False)
    # recycle options
    recycle = kwargs.get("recycle", None)
    only_v_results = kwargs.get("only_v_results", False)
    # scipy spsolve options in NR power flow
    use_umfpack = kwargs.get("use_umfpack", True)
    permc_spec = kwargs.get("permc_spec", None)
    lightsim2grid = kwargs.get("lightsim2grid", "auto")

    # for all the parameters from 'overrule_options' we need to collect them
    # if they are used for any of the chjecks below:
    algorithm = overrule_options.get("algorithm", algorithm)
    calculate_voltage_angles = overrule_options.get("calculate_voltage_angles", calculate_voltage_angles)
    init = overrule_options.get("init", init)
    max_iteration = overrule_options.get("max_iteration", max_iteration)
    voltage_depend_loads = overrule_options.get("voltage_depend_loads", voltage_depend_loads)
    distributed_slack = overrule_options.get("distributed_slack", distributed_slack)
    tdpf = overrule_options.get("tdpf", tdpf)
    tdpf_update_r_theta = overrule_options.get("tdpf_update_r_theta", tdpf_update_r_theta)
    tdpf_delay_s = overrule_options.get("tdpf_delay_s", tdpf_delay_s)
    # the other parameters do not need to be collected manually:
    # tolerance_mva, trafo_model, trafo_loading, enforce_p_lims, enforce_q_lims, check_connectivity, consider_line_temperature

    # check if numba is available and the corresponding flag
    if numba:
        numba = _check_if_numba_is_installed()

    if voltage_depend_loads:
        if not (np.any(net["load"]["const_z_p_percent"].values)
                or np.any(net["load"]["const_i_p_percent"].values)
                or np.any(net["load"]["const_z_q_percent"].values)
                or np.any(net["load"]["const_i_q_percent"].values)):
            voltage_depend_loads = False

    lightsim2grid = _check_lightsim2grid_compatibility(net, lightsim2grid, voltage_depend_loads, algorithm,
                                                       distributed_slack, tdpf)

    ac = True
    mode: Final = "pf"
    if calculate_voltage_angles == "auto":
        calculate_voltage_angles = False
        is_hv_bus: NDArray = np.nonzero(net.bus.vn_kv.to_numpy() > 70)[0]
        if any(is_hv_bus) > 0:
            line_buses = set(net.line.from_bus.values) & set(net.line.to_bus.values)
            hv_buses = net.bus.index[is_hv_bus]
            if any(a in line_buses for a in hv_buses):
                calculate_voltage_angles = True

    default_max_iteration = {"nr": 10, "iwamoto_nr": 10, "bfsw": 100, "gs": 10000, "fdxb": 30,
                             "fdbx": 30, "helm": 40}
    with_facts = net.svc.in_service.any() or net.tcsc.in_service.any() or \
                 net.ssc.in_service.any() or net.vsc.in_service.any() or \
                 net.vsc_stacked.in_service.any() or net.vsc_bipolar.in_service.any()

    if with_facts and algorithm != "nr":
        raise NotImplementedError('FACTS devices only implemented for Newton Raphson algorithm.')

    if max_iteration == "auto":
        # tdpf is an option rather than algorithm; svc need more iterations to converge
        max_iteration = 30 if tdpf or with_facts else default_max_iteration[algorithm]

    if init != "auto" and (init_va_degree is not None or init_vm_pu is not None):
        raise ValueError("Either define initialization through 'init' or through 'init_vm_pu' and 'init_va_degree'.")

    init_from_results = (
        init == "results" or
        (isinstance(init_vm_pu, str) and init_vm_pu == "results") or
        (isinstance(init_va_degree, str) and init_va_degree == "results")
    )
    if init_from_results and len(net.res_bus) == 0:
        init = "auto"
        init_vm_pu = None
        init_va_degree = None

    # FACTS devices can lead to the grid having isolated buses from the point of view of DC power flow, so choose 'flat'
    if init == "auto":
        if init_va_degree is None or (isinstance(init_va_degree, str) and init_va_degree == "auto"):
            init_va_degree = "dc" if calculate_voltage_angles and not with_facts else "flat"
        if init_vm_pu is None or (isinstance(init_vm_pu, str) and init_vm_pu == "auto"):
            init_vm_pu = (
                net.ext_grid.query("in_service").vm_pu.to_numpy().sum() +
                net.gen.query("in_service").vm_pu.to_numpy().sum() +
                net.vsc.query("in_service & (control_mode_ac == 'slack')").control_value_ac.to_numpy().sum()
            ) / (
                len(net.ext_grid.query("in_service")) +
                len(net.gen.query("in_service")) +
                len(net.vsc.query("in_service & (control_mode_ac == 'slack')"))
            )
    elif init == "dc":
        init_vm_pu = "flat"
        init_va_degree = "dc"
    else:
        init_vm_pu = init
        init_va_degree = init

    if distributed_slack:
        false_slack_weight_elms = [elm for elm in {
            'asymmetric_load', 'asymmetric_sgen', 'load', 'sgen', 'shunt', 'storage',
            'ward'} if "slack_weight" in net[elm].columns and net[elm].slack_weight.sum() > 0]
        if len(false_slack_weight_elms):
            logger.warning("Currently distributed_slack is implemented for 'ext_grid', 'gen' "
                           "and 'xward' only, not for '" + "', '".join(
                false_slack_weight_elms) + "'.")
        if algorithm != 'nr' and algorithm != 'helm':
            raise NotImplementedError(
                'Distributed slack is only implemented for Newton Raphson algorithm and HELM.')

    if tdpf:
        if algorithm != 'nr':
            raise NotImplementedError('TDPF is only implemented for Newton Raphson algorithm.')
        _check_tdpf_parameters(net, tdpf_update_r_theta, tdpf_delay_s)

    # init options
    net._options = {}
    _va_deg: Final = init_va_degree
    _vm_pu: Final = init_vm_pu
    _add_ppc_options(net, calculate_voltage_angles=calculate_voltage_angles,
                     trafo_model=trafo_model, check_connectivity=check_connectivity,
                     mode=mode, switch_rx_ratio=switch_rx_ratio, init_vm_pu=_vm_pu,
                     init_va_degree=_va_deg, enforce_p_lims=enforce_p_lims, enforce_q_lims=enforce_q_lims,
                     recycle=recycle, voltage_depend_loads=voltage_depend_loads, delta=delta_q,
                     trafo3w_losses=trafo3w_losses,
                     neglect_open_switch_branches=neglect_open_switch_branches,
                     consider_line_temperature=consider_line_temperature,
                     distributed_slack=distributed_slack,
                     tdpf=tdpf, tdpf_update_r_theta=tdpf_update_r_theta, tdpf_delay_s=tdpf_delay_s)
    _add_pf_options(net, tolerance_mva=tolerance_mva, trafo_loading=trafo_loading,
                    numba=numba, ac=ac, algorithm=algorithm, max_iteration=max_iteration,
                    v_debug=v_debug, only_v_results=only_v_results, use_umfpack=use_umfpack,
                    permc_spec=permc_spec, lightsim2grid=lightsim2grid)
    net._options.update(overrule_options)


def _init_nx_options(net: pandapowerNet) -> None:
    net._options = {}
    _add_ppc_options(net, calculate_voltage_angles=False,
                     trafo_model="t", check_connectivity=False,
                     mode="nx", switch_rx_ratio=2, init_vm_pu='flat', init_va_degree="flat",
                     enforce_p_lims=False, enforce_q_lims=False, recycle=None,
                     voltage_depend_loads=False, delta=0, trafo3w_losses="hv")


def _init_rundcpp_options(
    net: pandapowerNet,
    trafo_model: Literal["t", "pi"],
    trafo_loading: Literal["current", "power"],
    recycle: dict[str, Any] | None,
    check_connectivity: bool,
    switch_rx_ratio: int,
    trafo3w_losses: Literal["hv", "lv", "star"],
    **kwargs: Any
) -> None:
    ac: bool = False
    mode: Final = "dc"
    init: Final = "flat"
    numba: bool = _check_if_numba_is_installed()

    # the following parameters have no effect if ac = False
    calculate_voltage_angles: bool = True
    enforce_p_lims: bool = False
    enforce_q_lims: bool = False
    algorithm = None
    max_iteration = None
    tolerance_mva = None
    only_v_results = kwargs.get("only_v_results", False)
    net._options = {}
    _add_ppc_options(net, calculate_voltage_angles=calculate_voltage_angles,
                     trafo_model=trafo_model, check_connectivity=check_connectivity,
                     mode=mode, switch_rx_ratio=switch_rx_ratio, init_vm_pu=init,
                     init_va_degree=init, enforce_p_lims=enforce_p_lims, enforce_q_lims=enforce_q_lims, recycle=recycle,
                     voltage_depend_loads=False, delta=0, trafo3w_losses=trafo3w_losses)
    _add_pf_options(net, tolerance_mva=tolerance_mva, trafo_loading=trafo_loading,
                    numba=numba, ac=ac, algorithm=algorithm, max_iteration=max_iteration,
                    only_v_results=only_v_results)


def _init_runopp_options(
    net: pandapowerNet,
    calculate_voltage_angles: bool,
    check_connectivity: bool,
    switch_rx_ratio: int,
    delta: float,
    init: Literal["flat"] | float,
    numba: bool,
    trafo3w_losses: Literal["hv", "lv", "star"],
    consider_line_temperature: bool = False,
    **kwargs: Any
):
    if numba:
        numba = _check_if_numba_is_installed()
    mode: Final = "opf"
    ac: bool = True
    trafo_model: Final = "t"
    trafo_loading: Final = 'current'
    enforce_p_lims: bool = True
    enforce_q_lims: bool = True
    recycle = None
    only_v_results: bool = False
    # scipy spsolve options in NR power flow
    use_umfpack = kwargs.get("use_umfpack", True)
    permc_spec = kwargs.get("permc_spec", None)
    lightsim2grid = kwargs.get("lightsim2grid", False)

    net._options = {}
    _add_ppc_options(net, calculate_voltage_angles=calculate_voltage_angles,
                     trafo_model=trafo_model, check_connectivity=check_connectivity,
                     mode=mode, switch_rx_ratio=switch_rx_ratio, init_vm_pu=init,
                     init_va_degree=init, enforce_p_lims=enforce_p_lims, enforce_q_lims=enforce_q_lims, recycle=recycle,
                     voltage_depend_loads=kwargs.get("voltage_depend_loads", False),
                     delta=delta, trafo3w_losses=trafo3w_losses,
                     consider_line_temperature=consider_line_temperature)
    _add_opf_options(net, trafo_loading=trafo_loading, ac=ac, init=init, numba=numba,
                     lightsim2grid=lightsim2grid,
                     only_v_results=only_v_results, use_umfpack=use_umfpack, permc_spec=permc_spec)


def _init_rundcopp_options(
    net: pandapowerNet,
    check_connectivity: bool,
    switch_rx_ratio: int,
    delta: float,
    trafo3w_losses: Literal["hv", "lv", "star"],
    **kwargs: Any,
) -> None:
    mode: Final = "opf"
    ac: bool = False
    init: Final = "flat"
    trafo_model: Final = "t"
    trafo_loading: Final = 'current'
    calculate_voltage_angles: bool = True
    enforce_p_lims: bool = True
    enforce_q_lims: bool = True
    recycle = None
    only_v_results: bool = False
    # scipy spsolve options in NR power flow
    use_umfpack = kwargs.get("use_umfpack", True)
    permc_spec = kwargs.get("permc_spec", None)
    # net.__internal_options = {}
    net._options = {}
    _add_ppc_options(net, calculate_voltage_angles=calculate_voltage_angles,
                     trafo_model=trafo_model, check_connectivity=check_connectivity,
                     mode=mode, switch_rx_ratio=switch_rx_ratio, init_vm_pu=init,
                     init_va_degree=init, enforce_p_lims=enforce_p_lims, enforce_q_lims=enforce_q_lims, recycle=recycle,
                     voltage_depend_loads=False, delta=delta, trafo3w_losses=trafo3w_losses)
    _add_opf_options(net, trafo_loading=trafo_loading, init=init, ac=ac,
                     only_v_results=only_v_results,
                     use_umfpack=use_umfpack, permc_spec=permc_spec)


def _init_runse_options(
    net: pandapowerNet,
    v_start: float | Literal["flat", "results"],
    delta_start: float | Literal["dc", "flat", "results"],
    calculate_voltage_angles: bool,
    check_connectivity: bool = True,
    trafo_model: Literal["t", "pi"] = "t",
    trafo3w_losses: Literal["hv", "lv", "star"] = "hv",
    switch_rx_ratio: int = 2,
    **kwargs: Any,
) -> None:

    net._options = {}
    _add_ppc_options(net, calculate_voltage_angles=calculate_voltage_angles,
                     trafo_model=trafo_model, check_connectivity=check_connectivity,
                     mode="se", switch_rx_ratio=switch_rx_ratio, init_vm_pu=v_start,
                     init_va_degree=delta_start, enforce_q_lims=False, enforce_p_lims=False, recycle=None,
                     voltage_depend_loads=False, trafo3w_losses=trafo3w_losses)
    _add_pf_options(net, tolerance_mva=1e-8, trafo_loading="power",
                    numba=True, ac=True, algorithm="nr", max_iteration="auto",
                    only_v_results=False)


def _internal_stored(net: pandapowerNet, ac: bool = True) -> bool:
    """

    The function newtonpf() needs these variables as inputs:
    Ybus, Sbus, V0, pv, pq, ppci, options

    Parameters
    ----------
    net - the pandapower net

    Returns
    -------
    True if all variables are stored False otherwise

    """
    # checks if all internal variables are stored in net, which are needed for a power flow

    if net["_ppc"] is None:
        return False

    if ac:
        mandatory_pf_variables = ["J", "bus", "gen", "branch", "baseMVA", "V", "pv", "pq", "ref",
                                  "Ybus", "Yf", "Yt", "Sbus", "ref_gens"]
    else:
        mandatory_pf_variables = ["bus", "gen", "branch", "baseMVA", "V", "pv", "pq", "ref", "ref_gens",
                                  "Bbus", "Bf", "Pbusinj", "Pfinj", "Cft", "shift"]
    for var in mandatory_pf_variables:
        if "internal" not in net["_ppc"] or var not in net["_ppc"]["internal"]:
            logger.warning("recycle is set to True, but internal variables are missing")
            return False
    return True
