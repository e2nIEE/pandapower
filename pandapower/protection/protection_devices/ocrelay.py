# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

import copy
from typing import Literal

import numpy as np
import pandas as pd

from pandapower.network import pandapowerNet
from pandapower.pp_types import Int
from pandapower.protection.basic_protection_device import ProtectionDevice
from pandapower.protection.utility_functions import (
    bus_path_multiple_ext_bus,
    create_sc_bus,
    get_line_path,
    parallel_lines,
)
from pandapower.shortcircuit.calc_sc import calc_sc

try:
    import matplotlib.pyplot as plt

    MATPLOTLIB_INSTALLED = True
except ImportError:
    MATPLOTLIB_INSTALLED = False


def _float_equal(a, b, atol=1e-12):
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return np.isclose(a, b, atol=atol, rtol=0, equal_nan=True)


def _hash_float(v, ndigits=12):
    if v is None:
        return None
    return round(float(v), ndigits)


def _make_hashable(obj):
    if isinstance(obj, dict):
        return tuple(sorted((k, _make_hashable(v)) for k, v in obj.items()))
    if isinstance(obj, (list, tuple)):
        return tuple(_make_hashable(v) for v in obj)
    if isinstance(obj, np.ndarray):
        return ("ndarray", obj.dtype.str, obj.shape, tuple(obj.tolist()))
    if isinstance(obj, pd.DataFrame):
        return ("DataFrame", tuple(obj.columns), tuple(tuple(row) for row in obj.itertuples(index=False, name=None)))
    if isinstance(obj, pd.Series):
        return ("Series", obj.name, tuple(obj.items()))
    if isinstance(obj, float):
        return _hash_float(obj)
    return obj


def _switch_row(table: pd.DataFrame, switch_index) -> pd.Series:
    # select the settings of a switch by its 'switch_id' (a column, or the index if the index is named 'switch_id'),
    # not by the row position
    if "switch_id" in table.columns:
        ids = table["switch_id"]
    elif table.index.name == "switch_id":
        ids = table.index.to_series(index=table.index)
    else:
        raise ValueError(
            "the relay settings need a 'switch_id' column (or an index named 'switch_id') with the switch indices, "
            f"found the columns {list(table.columns)}"
        )
    numeric_ids = pd.to_numeric(ids, errors="coerce")
    if numeric_ids.isna().any():
        raise ValueError(f"the 'switch_id' values of the relay settings must be switch indices, found {list(ids)}")
    rows = table.loc[(numeric_ids == switch_index).to_numpy()]
    if len(rows) != 1:
        raise ValueError(
            f"expected exactly one row with switch_id {switch_index} in the relay settings, found {len(rows)}"
        )
    return rows.iloc[0]


class OCRelay(ProtectionDevice):
    """
    OC Relay used in circuit protection

    Parameters:
        net: pandapower net
        switch_index: index of the switch that the relay acts upon
        oc_relay_type: type of over-current protection.
        time_settings: If given as a list, the time grading will be calculated based on topological
            grid search, and manual tripping time can be provided as a dataframe by respecting the column names.
            For DTOC: time_settings =[t>>, t>, t_diff] or Dataframe columns as 'switch_id', 't_gg', 't_g'
            - t>> (t_gg): instantaneous tripping time in seconds
            - t> (t_g):  primary backup tripping time in seconds,
            - t_diff: time grading delay difference in seconds
            For IDMT: time_settings =[tms, t_grade] or Dataframe columns as 'switch_id', 'tms', 't_grade'
            - tms: time multiplier settings in seconds
            - t_grade:  time grading delay difference in seconds
            For IDTOC: time_settings =[t>>, t>, t_diff, tms,t_grade] or Dataframe columns as 'switch_id', 't_gg',
            't_g','tms', 't_grade'
            - t>> (t_gg): instantaneous tripping time in seconds
            - t> (t_g):  primary backup tripping time in seconds,
            - t_diff: time grading delay difference in seconds
            - tms: time multiplier settings in seconds
            - t_grade:  time grading delay difference in seconds
        overload_factor: Allowable overloading on the line used to calculate the pick-up current
        ct_current_factor: Current multiplication factor to calculate the pick-up current
        safety_factor: Safety limit for the instantaneous pick-up current
        inverse_overload_factor: Allowable inverse overloading to define the pick-up current in IDMT relay
        pickup_current_manual: User-defined relay trip currents can be given as a dataframe.
                DTOC: Dataframe with columns as 'switch_id', 'I_gg', 'I_g' IDMT: Dataframe with columns as 'switch_id',
                'I_s' IDTOC: Dataframe with columns as 'switch_id', 'I_gg', 'I_g', 'I_s'
        in_service: specify whether relay is in service
        overwrite: specify whether this oc relay should overwrite existing protection devices acting on the
            switch
        sc_fraction: Maximum possible extent to which the short circuit can be created on the line
        curve_type: specify the type of curve used in IDMT and IDTOC.

    Keyword Args:

    """

    def __init__(
        self,
        net: pandapowerNet,
        switch_index: Int,
        oc_relay_type: Literal["DTOC", "IDMT", "IDTOC"],
        time_settings: list[pd.DataFrame],
        overload_factor: float = 1.2,
        ct_current_factor: float = 1.25,
        safety_factor: float = 1,
        inverse_overload_factor: float = 1.2,
        pickup_current_manual: pd.DataFrame | None = None,
        in_service: bool = True,
        overwrite: bool = True,
        sc_fraction: float = 0.95,
        curve_type: Literal[
            "standard_inverse", "very_inverse", "extremely_inverse", "long_inverse"
        ] = "standard_inverse",
        **kwargs,
    ):
        super().__init__(net, in_service=in_service, overwrite=overwrite, **kwargs)
        self.switch_index = switch_index
        self.oc_relay_type = oc_relay_type
        self.time_settings = time_settings
        self.overload_factor = overload_factor
        self.ct_current_factor = ct_current_factor
        self.safety_factor = safety_factor
        self.inverse_overload_factor = inverse_overload_factor
        self.pickup_current_manual = pickup_current_manual
        self.sc_fraction = sc_fraction
        self.curve_type = curve_type
        self.kwargs = kwargs

        self.activation_parameter = "i_ka"
        self.tripped = False
        self.I_g = None
        self.I_gg = None
        self.I_s = None
        self.time_grading = None
        self.t_g = None
        self.t_gg = None
        self.t_grade = None
        self.tms = None
        self.create_protection_function(net=net)

    def create_protection_function(self, net):
        # this function is called when the OCRelay is instantiated to determine the parameters for the
        # protection function
        net_sc = copy.deepcopy(net)

        if (net.switch.closed.at[self.switch_index]) and (net.switch.et.at[self.switch_index] == "l"):
            line_idx = int(net.switch.element.at[self.switch_index])
            net_sc = create_sc_bus(net_sc, line_idx, self.sc_fraction)
            bus_idx = max(net_sc.bus.index)

        elif (net.switch.closed.at[self.switch_index]) and (net.switch.et.at[self.switch_index] == "t" or "b"):
            bus_idx = net.switch.bus.at[self.switch_index]
            line_idx = None
        else:
            raise ValueError("OC Relay must be connected to line or transformer element")

        calc_sc(net_sc, bus=bus_idx, branch_results=True)

        if self.oc_relay_type == "DTOC":
            if self.pickup_current_manual is None:
                self.I_g = float(net_sc.line.max_i_ka.at[line_idx]) * self.overload_factor * self.ct_current_factor
                self.I_gg = float(net_sc.res_line_sc.ikss_ka.at[line_idx]) * self.safety_factor
            else:
                self.I_g = float(_switch_row(self.pickup_current_manual, self.switch_index).I_g)
                self.I_gg = float(_switch_row(self.pickup_current_manual, self.switch_index).I_g)
            self.time_grading = time_grading(net, self.time_settings)
            self.t_g = float(_switch_row(self.time_grading, self.switch_index).t_g)
            self.t_gg = float(_switch_row(self.time_grading, self.switch_index).t_gg)

        if self.oc_relay_type == "IDMT":
            if self.pickup_current_manual is None:
                self.I_s = float(net_sc.line.max_i_ka.at[line_idx]) * self.inverse_overload_factor
            else:
                self.I_s = float(_switch_row(self.pickup_current_manual, self.switch_index).I_s)
            self._select_k_alpha()
            self.time_grading = time_grading(net, self.time_settings)
            self.t_grade = float(_switch_row(self.time_grading, self.switch_index).t_g)
            self.tms = float(_switch_row(self.time_grading, self.switch_index).t_gg)

        if self.oc_relay_type == "IDTOC":
            if self.pickup_current_manual is None:
                self.I_g = float(net_sc.line.max_i_ka.at[line_idx]) * self.overload_factor * self.ct_current_factor
                self.I_gg = float(net_sc.res_line_sc.ikss_ka.at[line_idx]) * self.safety_factor
                self.I_s = float(net_sc.line.max_i_ka.at[line_idx]) * self.inverse_overload_factor
            else:
                self.I_g = float(_switch_row(self.pickup_current_manual, self.switch_index).I_g)
                self.I_gg = float(_switch_row(self.pickup_current_manual, self.switch_index).I_g)
                self.I_s = float(_switch_row(self.pickup_current_manual, self.switch_index).I_s)
            self._select_k_alpha()
            # calculate time grading first for DTOC part to obtain t_g and t_gg
            self.time_grading = time_grading(net, [self.time_settings[0], self.time_settings[1], self.time_settings[2]])
            self.t_g = float(_switch_row(self.time_grading, self.switch_index).t_g)
            self.t_gg = float(_switch_row(self.time_grading, self.switch_index).t_gg)
            # calculate time grading again for IDMT part to obtain t_grade and tms
            self.time_grading = time_grading(net, [self.time_settings[3], self.time_settings[4]])
            self.tms = float(_switch_row(self.time_grading, self.switch_index).t_gg)
            self.t_grade = float(_switch_row(self.time_grading, self.switch_index).t_g)

    def _select_k_alpha(self):
        if self.curve_type == "standard_inverse":
            self.k = 0.140
            self.alpha = 0.02
        elif self.curve_type == "very_inverse":
            self.k = 13.5
            self.alpha = 1
        elif self.curve_type == "extremely_inverse":
            self.k = 80
            self.alpha = 2
        elif self.curve_type == "long_inverse":
            self.k = 120
            self.alpha = 1

    def reset_device(self):
        self.tripped = False

    def has_tripped(self):
        return self.tripped

    def status_to_net(self, net):
        # update self.tripped status to net
        net.switch.at[self.switch_index, "closed"] = not self.tripped

    def protection_function(self, net, scenario):
        # compute protection time in net under short-circuit or operating conditions
        if scenario == "sc":
            i_ka = net.res_switch_sc.ikss_ka.at[self.switch_index]
        elif scenario == "pp":
            i_ka = net.res_switch.i_ka.at[self.switch_index]
        else:
            raise ValueError("scenario must be either sc or pp")

        if self.oc_relay_type == "DTOC":
            if i_ka > self.I_gg:
                self.tripped = True
                act_time_s = self.t_gg
            elif i_ka > self.I_g:
                self.tripped = True
                act_time_s = self.t_g
            else:
                self.tripped = False
                act_time_s = np.inf

        if self.oc_relay_type == "IDMT":
            if i_ka > self.I_s:
                self.tripped = True
                act_time_s = (self.tms * self.k) / (((i_ka / self.I_s) ** self.alpha) - 1) + self.t_grade
            else:
                self.tripped = False
                act_time_s = np.inf

        if self.oc_relay_type == "IDTOC":
            if i_ka > self.I_gg:
                self.tripped = True
                act_time_s = self.t_gg
            elif i_ka > self.I_g:
                self.tripped = True
                act_time_s = self.t_g
            elif i_ka > self.I_s:
                self.tripped = True
                act_time_s = (self.tms * self.k) / (((i_ka / self.I_s) ** self.alpha) - 1) + self.t_grade
            else:
                self.tripped = False
                act_time_s = np.inf

        protection_result = {
            "switch_id": self.switch_index,
            "protection_type": self.__class__.__name__,
            "trip_melt": self.has_tripped(),
            "activation_parameter": self.activation_parameter,
            "activation_parameter_value": i_ka,
            "trip_melt_time_s": act_time_s,
        }
        return protection_result

    def plot_protection_characteristic(
        self,
        net,
        num=60,
        xlabel="I [A]",
        ylabel="time [s]",
        xmin=10,
        xmax=10000,
        ymin=0.01,
        ymax=10000,
        title="Time-Current Characteristic of OC Relay ",
    ):
        if self.oc_relay_type == "DTOC":
            plt.loglog(0, 0)
            plt.step(np.array([self.I_g * 1000, self.I_gg * 1000, xmax]), np.array([ymax, self.t_g, self.t_gg]))

        elif self.oc_relay_type == "IDMT":
            x = np.logspace(np.log10((1000 * self.I_s) + 0.001), np.log10(xmax), 60)
            plt.loglog(x, (self.tms * self.k) / (((x / (1000 * self.I_s)) ** self.alpha) - 1) + self.t_grade)

        elif self.oc_relay_type == "IDTOC":
            x = np.logspace(np.log10((1000 * self.I_s) + 0.001), np.log10(1000 * self.I_g), num=num)
            plt.loglog(x, (self.tms * self.k) / (((x / (1000 * self.I_s)) ** self.alpha) - 1) + self.t_grade)
            plt.step(
                np.array([self.I_g * 1000, self.I_gg * 1000, xmax]),
                np.array(
                    [
                        (self.tms * self.k) / (((self.I_g / self.I_s) ** self.alpha) - 1) + self.t_grade,
                        self.t_g,
                        self.t_gg,
                    ]
                ),
            )
        else:
            raise ValueError("oc_relay_type must be DTOC, IDMT, or IDTOC")
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.xlim(xmin, xmax)
        plt.ylim(ymin, ymax)
        plt.title(title + str(self.switch_index))
        plt.grid(True, which="both", ls="-")

    def __str__(self):
        return f"Protection Device: {self.__class__.__name__} \nType: {self.oc_relay_type} \nIndex: {self.switch_index}"

    def __hash__(self):
        return hash(
            (
                self.__class__,
                self.switch_index,
                self.oc_relay_type,
                _make_hashable(self.time_settings),
                _hash_float(self.overload_factor),
                _hash_float(self.ct_current_factor),
                _hash_float(self.safety_factor),
                _hash_float(self.inverse_overload_factor),
                _make_hashable(self.pickup_current_manual),
                self.in_service,
                _hash_float(self.sc_fraction),
                self.curve_type,
                self.activation_parameter,
                _hash_float(self.I_g),
                _hash_float(self.I_gg),
                _hash_float(self.I_s),
                _hash_float(getattr(self, "k", None)),
                _hash_float(getattr(self, "alpha", None)),
                _hash_float(self.t_g),
                _hash_float(self.t_gg),
                _hash_float(self.t_grade),
                _hash_float(self.tms),
            )
        )

    def __eq__(self, other):
        if self.__class__ is not other.__class__:
            return False

        return (
            self.switch_index == other.switch_index
            and self.oc_relay_type == other.oc_relay_type
            and _make_hashable(self.time_settings) == _make_hashable(other.time_settings)
            and _float_equal(self.overload_factor, other.overload_factor)
            and _float_equal(self.ct_current_factor, other.ct_current_factor)
            and _float_equal(self.safety_factor, other.safety_factor)
            and _float_equal(self.inverse_overload_factor, other.inverse_overload_factor)
            and _make_hashable(self.pickup_current_manual) == _make_hashable(other.pickup_current_manual)
            and self.in_service == other.in_service
            and _float_equal(self.sc_fraction, other.sc_fraction)
            and self.curve_type == other.curve_type
            and self.activation_parameter == other.activation_parameter
            and _float_equal(self.I_g, other.I_g)
            and _float_equal(self.I_gg, other.I_gg)
            and _float_equal(self.I_s, other.I_s)
            and _float_equal(getattr(self, "k", None), getattr(other, "k", None))
            and _float_equal(getattr(self, "alpha", None), getattr(other, "alpha", None))
            and _float_equal(self.t_g, other.t_g)
            and _float_equal(self.t_gg, other.t_gg)
            and _float_equal(self.t_grade, other.t_grade)
            and _float_equal(self.tms, other.tms)
        )


def time_grading(net: pandapowerNet, time_settings):
    # Automated time grading calculation
    if isinstance(time_settings, list):
        if len(time_settings) == 2:
            time_settings.append(time_settings[1])

        # Get the bus path to each lines from all the ext buses
        bus_paths = bus_path_multiple_ext_bus(net)

        # Get all the line paths
        line_paths = []
        # get sorted line path (last is the longest line path)
        for bus_path in bus_paths:
            line = get_line_path(net, bus_path)
            line_paths.append(line)
            sorted_line_path = sorted(line_paths, key=len)

        # assign tg based on longest line path
        line_length_time = {}
        for line_length in range(len(sorted_line_path[-1])):
            distance_counter = len(sorted_line_path[-1]) - line_length
            t_g = time_settings[1] + (line_length) * time_settings[2]
            line_length_time[distance_counter] = t_g

        # line_time gets line id and time
        line_time = {}
        for line in sorted_line_path:
            line_length = len(line)
            for length, time in line_length_time.items():
                if line_length == length:
                    line_time[line[-1]] = time
        parallel_line = parallel_lines(net)

        # find the missing lines in line time (due to parallel lines)
        missing_line = []
        for line in net.line.index:
            linecheck = []
            for key in line_time:
                if line == key:
                    linecheck.append(True)
                else:
                    linecheck.append(False)

            if any(linecheck):
                pass
            else:
                missing_line.append(line)

        # assign time to parallel line from the original time of line

        for parallel in parallel_line:
            for line in missing_line:
                if parallel[0] == line:
                    if parallel[1] not in line_time:
                        pass

                    else:
                        line_time[line] = line_time[parallel[1]]

                if parallel[1] == line:
                    if parallel[0] not in line_time:
                        pass

                    else:
                        line_time[line] = line_time[parallel[0]]

        # Assign time setting to switches
        time_switches = {}
        tg_sw_setting = []
        for switch in net.switch[net.switch.closed].index:
            line_id = net.switch[net.switch.closed].element.at[switch]

            tg = line_time[line_id]
            time_switches[switch] = tg
            tgg = time_settings[0]
            tg_sw_setting.append([switch, tg, tgg])

            # if there is multiple time setting for each switch take only the highest time
        protection_time_settings = pd.DataFrame(tg_sw_setting)
        protection_time_settings.columns = ["switch_id", "t_g", "t_gg"]
        protection_time_settings = protection_time_settings.sort_values(by=["switch_id"])
        protection_time_settings = protection_time_settings.reset_index(drop=True)

    # Manual time grading settings
    if isinstance(time_settings, pd.DataFrame):
        protection_time_settings = pd.DataFrame(columns=["switch_id", "t_gg", "t_g"])

        if time_settings.columns.values.tolist() == ["switch_id", "t_gg", "t_g"]:
            protection_time_settings["switch_id"] = time_settings["switch_id"]
            protection_time_settings["t_g"] = time_settings["t_g"]
            protection_time_settings["t_gg"] = time_settings["t_gg"]

        if time_settings.columns.values.tolist() == ["switch_id", "tms", "t_grade"]:
            protection_time_settings["switch_id"] = time_settings["switch_id"]
            protection_time_settings["t_g"] = time_settings["t_grade"]
            protection_time_settings["t_gg"] = time_settings["tms"]

        if time_settings.columns.values.tolist() == ["switch_id", "t_gg", "t_gg", "tms", "t_grade"]:
            protection_time_settings["switch_id"] = time_settings["switch_id"]
            protection_time_settings["t_g"] = time_settings["t_g"]
            protection_time_settings["t_gg"] = time_settings["t_gg"]
            protection_time_settings["t_grade"] = time_settings["t_grade"]
            protection_time_settings["tms"] = time_settings["tms"]

    return protection_time_settings
