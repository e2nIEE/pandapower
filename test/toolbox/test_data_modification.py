# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

import copy

import numpy as np
import pandas as pd
import pytest

from pandapower.create import (
    create_buses,
    create_buses_dc,
    create_loads,
    create_measurement,
    create_sgens,
    create_shunts,
    create_ssc,
    create_svc,
    create_tcsc,
    create_vsc,
    create_vsc_bipolar,
    create_vsc_stacked,
    create_wards,
)
from pandapower.estimation.util import add_virtual_meas_from_loadflow
from pandapower.network import pandapowerNet
from pandapower.networks.cigre_networks import create_cigre_network_mv
from pandapower.networks.create_examples import example_multivoltage, example_simple
from pandapower.run import runpp
from pandapower.toolbox.comparison import compare_arrays
from pandapower.toolbox.data_modification import (
    add_column_from_element_to_elements,
    add_column_from_node_to_elements,
    create_continuous_bus_index,
    create_continuous_elements_index,
    reindex_buses,
    reindex_elements,
    set_scaling_by_type,
)
from pandapower.toolbox.element_selection import pp_elements
from pandapower.toolbox.grid_modification import drop_buses
from test.helper_functions import assert_net_equal


def test_add_column_from_node_to_elements():
    net = create_cigre_network_mv("pv_wind")
    net.bus["subnet"] = [f"subnet_{i}" for i in range(net.bus.shape[0])]
    net.sgen["subnet"] = "already_given"
    net.switch["subnet"] = None
    net_orig = copy.deepcopy(net)

    branch_bus = ["from_bus", "lv_bus"]
    add_column_from_node_to_elements(net, "subnet", False, branch_bus=branch_bus)

    def check_subnet_correctness(ntw, elements, branch_bus_el):
        for elm in elements:
            if "bus" in ntw[elm].columns:
                assert all(
                    compare_arrays(
                        ntw[elm]["subnet"].values, np.array([f"subnet_{bus}" for bus in ntw[elm].bus]).astype(object)
                    )
                )
            elif branch_bus_el[0] in ntw[elm].columns:
                assert all(
                    compare_arrays(
                        ntw[elm]["subnet"].values,
                        np.array([f"subnet_{bus}" for bus in ntw[elm][branch_bus_el[0]]]).astype(object),
                    )
                )
            elif branch_bus_el[1] in ntw[elm].columns:
                assert all(
                    compare_arrays(
                        ntw[elm]["subnet"].values,
                        np.array([f"subnet_{bus}" for bus in ntw[elm][branch_bus_el[1]]]).astype(object),
                    )
                )

    check_subnet_correctness(net, pp_elements(bus=False) - {"sgen"}, branch_bus)

    add_column_from_node_to_elements(net_orig, "subnet", True, branch_bus=branch_bus)
    check_subnet_correctness(net_orig, pp_elements(bus=False), branch_bus)


def test_add_column_from_element_to_elements():
    net = create_cigre_network_mv()
    create_measurement(net, "i", "trafo", 5, 3, 0, side="hv")
    create_measurement(net, "i", "line", 5, 3, 0, side="to")
    create_measurement(net, "p", "bus", 5, 3, 2)
    assert net.measurement.name.isnull().all()
    assert ~net.switch.name.isnull().all()
    orig_switch_names = copy.deepcopy(net.switch.name.values)
    expected_measurement_names = np.array([net.trafo.name.loc[0], net.line.name.loc[0], net.bus.name.loc[2]])
    expected_switch_names = np.append(
        net.line.name.loc[net.switch.element.loc[net.switch.et == "l"]].values,
        net.trafo.name.loc[net.switch.element.loc[net.switch.et == "t"]].values,
    )

    add_column_from_element_to_elements(net, "name", False)
    assert all(compare_arrays(net.measurement.name.values, expected_measurement_names))
    assert all(compare_arrays(net.switch.name.values, orig_switch_names))

    del net.measurement["name"]
    add_column_from_element_to_elements(net, "name", True)
    assert all(compare_arrays(net.measurement.name.values, expected_measurement_names))
    assert all(compare_arrays(net.switch.name.values, expected_switch_names))


def test_reindex_buses():
    net_orig = example_simple()
    net = example_simple()

    to_add = 5
    new_bus_idxs = np.array(list(net.bus.index)) + to_add
    bus_lookup = dict(zip(net["bus"].index.values, new_bus_idxs))
    # a more complexe bus_lookup of course should also work, but this one is easy to check
    reindex_buses(net, bus_lookup)

    for elm in net:
        if isinstance(net[elm], pd.DataFrame) and net[elm].shape[0]:
            cols = pd.Series(net[elm].columns)
            bus_cols = cols.loc[cols.str.contains("bus")]
            if len(bus_cols):
                for bus_col in bus_cols:
                    assert all(net[elm][bus_col] == net_orig[elm][bus_col] + to_add)
            if elm == "bus":
                assert all(np.array(list(net[elm].index)) == np.array(list(net_orig[elm].index)) + to_add)


def test_reindex_buses__create_duplicate_index():
    net = example_simple()
    bus_lookup = dict(zip(range(2, 7), range(5)))

    with pytest.raises(
        ValueError,
        match="These bus indices are already used and not being updated."
        + " Thus they cannot be used as new index: {0, 1}",
    ):
        reindex_buses(net, bus_lookup)

    bus_lookup = dict(zip(range(7), [0, 1, 2, 3, 0, 1, 2]))
    with pytest.raises(ValueError, match=r"Duplicate values for new indices not allowed: \[0, 1, 2\]"):
        reindex_buses(net, bus_lookup)


def test_continuos_bus_numbering():
    net = pandapowerNet(name="test_continuos_bus_numbering")

    bus0, bus1, bus2, bus3, bus4 = create_buses(net, 5, 0.4, index=[12, 42, 543, 5675, 9821])
    create_loads(net, [bus0] * 4, p_mw=0.0)
    create_sgens(net, [bus1] * 3, p_mw=0.0)
    create_shunts(net, [bus2] * 3, 2, 1)
    create_wards(net, [bus3] * 3, 2, 1, 1, 2)
    create_ssc(net, bus4, r_ohm=1.0, x_ohm=1.0)

    create_continuous_bus_index(net)

    buses = net.bus.index
    assert all(buses[i] <= buses[i + 1] for i in range(len(buses) - 1))  # is ordered
    assert all(buses[i] + 1 == buses[i + 1] for i in range(len(buses) - 1))  # is consecutive
    assert buses[0] == 0  # starts at zero

    used_buses = []
    for element in net:
        try:
            used_buses.extend(net[element].bus.values)
        except AttributeError:
            try:
                used_buses.extend(net[element].from_bus.values)
                used_buses.extend(net[element].to_bus.values)
            except AttributeError:
                try:
                    used_buses.extend(net[element].hv_bus.values)
                    used_buses.extend(net[element].lv_bus.values)
                except AttributeError:
                    continue

    # assert that no buses were used except the ones in net.bus
    assert set(used_buses) - set(net.bus.index.values) == set()


def test_continuous_bus_index_facts_and_converters():
    net = pandapowerNet(name="test_continuous_bus_index_facts_and_converters")
    b0, b1, b2 = create_buses(net, 3, vn_kv=20.0)
    d0, d1 = create_buses_dc(net, 2, vn_kv=20.0)

    load = create_loads(net, [b1], p_mw=1.0)[0]
    svc = create_svc(net, b1, x_l_ohm=1, x_cvar_ohm=-10, set_vm_pu=1.0, thyristor_firing_angle_degree=90)
    vsc = create_vsc(net, b1, d0, r_ohm=1, x_ohm=1, r_dc_ohm=1)
    with pytest.warns(DeprecationWarning):
        vsc_stacked = create_vsc_stacked(net, b1, d0, d1, r_ohm=1, x_ohm=1, r_dc_ohm=1)
    vsc_bipolar = create_vsc_bipolar(net, b1, d0, d1, r_ohm=1, x_ohm=1, r_dc_ohm=1)
    tcsc = create_tcsc(net, b1, b2, x_l_ohm=1, x_cvar_ohm=-10, set_p_to_mw=10, thyristor_firing_angle_degree=90)

    drop_buses(net, [b0])
    create_continuous_bus_index(net)

    assert list(net.bus.index) == [0, 1]
    assert net.load.loc[load, "bus"] == 0
    assert net.svc.loc[svc, "bus"] == 0
    assert net.vsc.loc[vsc, "bus"] == 0
    assert net.vsc_stacked.loc[vsc_stacked, "bus"] == 0
    assert net.vsc_bipolar.loc[vsc_bipolar, "bus"] == 0
    assert net.tcsc.loc[tcsc, "from_bus"] == 0
    assert net.tcsc.loc[tcsc, "to_bus"] == 1
    assert net.vsc.loc[vsc, "bus_dc"] == d0
    assert net.vsc_stacked.loc[vsc_stacked, "bus_dc_plus"] == d0
    assert net.vsc_stacked.loc[vsc_stacked, "bus_dc_minus"] == d1
    assert net.vsc_bipolar.loc[vsc_bipolar, "bus_dc_plus"] == d0
    assert net.vsc_bipolar.loc[vsc_bipolar, "bus_dc_minus"] == d1


def test_reindex_elements():
    net = example_simple()

    new_sw_idx = [569, 763, 502, 258, 169, 259, 348, 522]
    reindex_elements(net, "switch", new_sw_idx)
    assert np.allclose(net.switch.index.values, new_sw_idx)

    net2 = copy.deepcopy(net)

    previous_idx = new_sw_idx[:3]
    new_sw_idx = [2, 3, 4]
    reindex_elements(net, "switch", new_sw_idx, previous_idx)
    assert np.allclose(net.switch.index.values[:3], new_sw_idx)

    # using lookup
    reindex_elements(net2, "switch", lookup=dict(zip(previous_idx, new_sw_idx)))
    assert_net_equal(net, net2)

    reindex_elements(net, "line", [77, 22], [2, 0])
    assert np.allclose(net.line.index.values, [22, 1, 77, 3])
    assert np.allclose(net.switch.element.iloc[[4, 5]], [77, 77])

    old_idx = copy.deepcopy(net.bus.index.values)
    reindex_elements(net, "bus", old_idx + 2)
    assert np.allclose(net.bus.index.values, old_idx + 2)

    reindex_elements(net, "bus", [400, 600], [4, 6])
    assert 400 in net.bus.index
    assert 600 in net.bus.index


def test_continuous_element_numbering():
    net = example_multivoltage()

    # Add noises to index with some large number
    net.line = net.line.rename(index={4: 280})
    net.trafo = net.trafo.rename(index={0: 300})
    net.trafo = net.trafo.rename(index={1: 400})
    net.trafo3w = net.trafo3w.rename(index={0: 540})

    net.switch.loc[(net.switch.et == "l") & (net.switch.element == 4), "element"] = 280
    net.switch.loc[(net.switch.et == "t") & (net.switch.element == 0), "element"] = 300
    net.switch.loc[(net.switch.et == "t") & (net.switch.element == 1), "element"] = 400
    runpp(net)
    add_virtual_meas_from_loadflow(net)
    assert net.measurement["element"].max() == 540

    create_continuous_elements_index(net)
    assert net.line.index.max() == net.line.shape[0] - 1
    assert net.trafo.index.max() == net.trafo.shape[0] - 1
    assert net.trafo3w.index.max() == net.trafo3w.shape[0] - 1
    assert net.measurement["element"].max() == net.bus.shape[0] - 1


def test_scaling_by_type():
    net = pandapowerNet(name="test_scaling_by_type")

    (bus0,) = create_buses(net, 1, 0.4)
    create_loads(net, [bus0], p_mw=0.0, type="Household")
    create_sgens(net, [bus0], p_mw=0.0, type="PV")

    set_scaling_by_type(net, {"Household": 42.0, "PV": 12})

    assert net.load.at[0, "scaling"] == 42
    assert net.sgen.at[0, "scaling"] == 12

    set_scaling_by_type(net, {"Household": 0, "PV": 0})

    assert net.load.at[0, "scaling"] == 0
    assert net.sgen.at[0, "scaling"] == 0


if __name__ == "__main__":
    pytest.main([__file__, "-xs"])
