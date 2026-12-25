import numpy as np
import pandas as pd
import pytest

from pandapower.create import create_buses, create_ext_grid, create_lines, create_loads, create_switches
from pandapower.network import pandapowerNet
from pandapower.protection.protection_devices.ocrelay import OCRelay
from pandapower.protection.run_protection import calculate_protection_times
from pandapower.protection.utility_functions import create_sc_bus, plot_tripped_grid_protection_device
from pandapower.shortcircuit.calc_sc import calc_sc

try:
    import matplotlib.pyplot as plt

    MATPLOTLIB_INSTALLED = True
except ImportError:
    MATPLOTLIB_INSTALLED = False


def test_oc_relay_dtoc():
    net = oc_relay_net()

    for k in range(6):
        OCRelay(net, switch_index=k, oc_relay_type="DTOC", time_settings=[0.07, 0.5, 0.3])

    net_sc = create_sc_bus(net, sc_line_id=4, sc_fraction=0.5)
    calc_sc(net_sc, bus=max(net_sc.bus.index), branch_results=True)
    protection_results = calculate_protection_times(net_sc, scenario="sc")
    assert protection_results.trip_melt_time_s.at[0] == 1.4
    assert protection_results.trip_melt_time_s.at[2] == 1.1
    assert protection_results.trip_melt_time_s.at[4] == 0.07


def test_oc_relay_idmt():
    net = oc_relay_net()
    net.switch.type = "CB_IDMT"

    for k in range(6):
        OCRelay(net, switch_index=k, oc_relay_type="IDMT", time_settings=[1, 0.5])

    net_sc = create_sc_bus(net, sc_line_id=4, sc_fraction=0.5)
    calc_sc(net_sc, bus=max(net_sc.bus.index), branch_results=True)
    protection_results = calculate_protection_times(net_sc, scenario="sc")
    assert np.isclose(protection_results.trip_melt_time_s.at[0], 4.8211)
    assert np.isclose(protection_results.trip_melt_time_s.at[2], 4.3211)
    assert np.isclose(protection_results.trip_melt_time_s.at[4], 3.8211)


def test_oc_relay_idtoc():
    net = oc_relay_net()
    net.switch.type = "CB_IDTOC"
    for k in range(6):
        OCRelay(net, switch_index=k, oc_relay_type="IDTOC", time_settings=[0.07, 0.5, 0.3, 1, 0.5])
    net_sc = create_sc_bus(net, sc_line_id=4, sc_fraction=0.5)
    calc_sc(net_sc, bus=max(net_sc.bus.index), branch_results=True)
    protection_results = calculate_protection_times(net_sc, scenario="sc")
    assert protection_results.trip_melt_time_s.at[0] == 1.4
    assert protection_results.trip_melt_time_s.at[2] == 1.1
    assert protection_results.trip_melt_time_s.at[4] == 0.07


def test_oc_relay_settings_by_switch_id():
    # the rows of the manual settings are given in reverse order of the switches
    net = oc_relay_net()
    pickup = pd.DataFrame({"switch_id": range(5, -1, -1), "I_gg": [5.0] * 6, "I_g": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]})
    time_settings = pd.DataFrame(
        {"switch_id": range(5, -1, -1), "t_gg": [0.07] * 6, "t_g": [0.15, 0.25, 0.35, 0.45, 0.55, 0.65]}
    )
    for k in range(6):
        relay = OCRelay(
            net, switch_index=k, oc_relay_type="DTOC", time_settings=time_settings, pickup_current_manual=pickup
        )
        assert relay.I_g == pickup.I_g[pickup.switch_id == k].item()
        assert relay.t_g == time_settings.t_g[time_settings.switch_id == k].item()

    net.switch.type = "CB_IDMT"
    pickup_idmt = pd.DataFrame({"switch_id": range(5, -1, -1), "I_s": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]})
    for k in range(6):
        relay = OCRelay(
            net, switch_index=k, oc_relay_type="IDMT", time_settings=[1, 0.5], pickup_current_manual=pickup_idmt
        )
        assert relay.I_s == pickup_idmt.I_s[pickup_idmt.switch_id == k].item()

    with pytest.raises(ValueError, match="one row with switch_id 0"):
        OCRelay(
            net,
            switch_index=0,
            oc_relay_type="IDMT",
            time_settings=[1, 0.5],
            pickup_current_manual=pd.DataFrame({"switch_id": [6], "I_s": [0.1]}),
        )

    # switch_id as index, and switch indices given as strings
    for table in [pickup_idmt.set_index("switch_id"), pickup_idmt.astype({"switch_id": str})]:
        relay = OCRelay(net, switch_index=2, oc_relay_type="IDMT", time_settings=[1, 0.5], pickup_current_manual=table)
        assert relay.I_s == pickup_idmt.I_s[pickup_idmt.switch_id == 2].item()
    with pytest.raises(ValueError, match="need a 'switch_id' column"):
        OCRelay(
            net,
            switch_index=0,
            oc_relay_type="IDMT",
            time_settings=[1, 0.5],
            pickup_current_manual=pickup_idmt.drop(columns="switch_id"),
        )
    with pytest.raises(ValueError, match="must be switch indices"):
        OCRelay(
            net,
            switch_index=0,
            oc_relay_type="IDMT",
            time_settings=[1, 0.5],
            pickup_current_manual=pickup_idmt.assign(switch_id=[f"sw{k}" for k in range(6)]),
        )


@pytest.mark.parametrize("oc_relay_type, time_settings", [("DTOC", [0.07, 0.5, 0.3]), ("IDMT", [1, 0.5])])
def test_oc_relay_non_consecutive_indices(oc_relay_type, time_settings):
    # switch and line indices that are not 0, 1, 2, ... give the same results as the consecutive indices
    results = []
    for offset in [0, 10]:
        net = oc_relay_net()
        net.switch.type = "CB_" + oc_relay_type
        net.line.index = net.line.index + offset
        net.switch.index = net.switch.index + offset
        net.switch.element = net.switch.element + offset
        for k in net.switch.index:
            OCRelay(net, switch_index=k, oc_relay_type=oc_relay_type, time_settings=list(time_settings))
        net_sc = create_sc_bus(net, sc_line_id=4 + offset, sc_fraction=0.5)
        calc_sc(net_sc, bus=max(net_sc.bus.index), branch_results=True)
        protection_results = calculate_protection_times(net_sc, scenario="sc")
        results.append(protection_results.trip_melt_time_s.to_numpy())
    assert np.allclose(results[0], results[1])


@pytest.mark.skipif(not MATPLOTLIB_INSTALLED, reason="requires matplotlib")
def test_oc_relay_plots():
    net = oc_relay_net()
    net.switch.at[2, "type"] = "CB_IDMT"
    net.switch.at[3, "type"] = "CB_IDMT"
    net.switch.at[4, "type"] = "CB_IDTOC"
    net.switch.at[5, "type"] = "CB_IDTOC"

    oc_relay_type_list = ["DTOC", "DTOC", "IDMT", "IDMT", "IDTOC", "IDTOC"]
    time_settings_list = [
        [0.07, 0.5, 0.3],
        [0.07, 0.5, 0.3],
        [1, 0.4],
        [1, 0.4],
        [0.07, 0.5, 0.3, 1, 0.4],
        [0.07, 0.5, 0.3, 1, 0.4],
    ]

    for k in range(6):
        OCRelay(net, switch_index=k, oc_relay_type=oc_relay_type_list[k], time_settings=time_settings_list[k])

    net_sc = create_sc_bus(net, sc_line_id=4, sc_fraction=0.5)
    calc_sc(net_sc, bus=max(net_sc.bus.index), branch_results=True)
    protection_results = calculate_protection_times(net_sc, scenario="sc")
    print("\n#################################################\n\n")
    print(protection_results)
    for k in range(6):
        plt.figure(k)
        net.protection.object.at[k].plot_protection_characteristic(net=net)


def test_select_k_alpha():
    net = oc_relay_net()
    net.switch.type = "CB_IDMT"

    inverse_type_list = [
        "standard_inverse",
        "very_inverse",
        "extremely_inverse",
        "long_inverse",
        "standard_inverse",
        "standard_inverse",
    ]
    for q in range(6):
        OCRelay(net, switch_index=q, oc_relay_type="IDMT", time_settings=[1, 0.5], curve_type=inverse_type_list[q])

    k_list = [0.14, 13.5, 80, 120, 0.14, 0.14]
    alpha_list = [0.02, 1, 2, 1, 0.02, 0.02]
    for q in range(6):
        assert net.protection.object.at[q].k == k_list[q]
        assert net.protection.object.at[q].alpha == alpha_list[q]


@pytest.mark.skipif(not MATPLOTLIB_INSTALLED, reason="requires matplotlib")
def test_plot_tripped_grid_protection_device():
    net = oc_relay_net()

    for k in range(6):
        OCRelay(net, switch_index=k, oc_relay_type="DTOC", time_settings=[0.07, 0.5, 0.3])

    net_sc = create_sc_bus(net, sc_line_id=2, sc_fraction=0.5)
    calc_sc(net_sc, bus=max(net_sc.bus.index), branch_results=True)
    protection_results = calculate_protection_times(net_sc, scenario="sc")
    plot_tripped_grid_protection_device(net_sc, protection_results, sc_bus=max(net_sc.bus.index), sc_location=0.5)


def oc_relay_net():
    # create an empty network
    net = pandapowerNet(name="oc_relay_net")

    # create buses
    create_buses(
        net,
        nr_buses=7,
        vn_kv=20,
        index=[0, 1, 2, 3, 4, 5, 6],
        name=None,
        type="n",
        geodata=[(0, 0), (0, -1), (-2, -2), (-2, -4), (2, -2), (2, -3), (2, -4)],
    )

    # create external grids
    create_ext_grid(net, 0, vm_pu=1.0, va_degree=0, s_sc_max_mva=100, s_sc_min_mva=50, rx_max=0.1, rx_min=0.1)

    create_lines(
        net,
        from_buses=[0, 1, 2, 1, 4, 5],
        to_buses=[1, 2, 3, 4, 5, 6],
        length_km=[2, 5, 4, 4, 0.5, 0.5],
        std_type="NAYY 4x50 SE",
        name=None,
        index=[0, 1, 2, 3, 4, 5],
        df=1.0,
        parallel=1,
    )

    net.line["endtemp_degree"] = 250

    # Define switches
    create_switches(net, buses=[0, 1, 1, 2, 4, 5], elements=[0, 1, 3, 2, 4, 5], et="l", type="CB_DTOC")
    # define load
    create_loads(
        net,
        buses=[3, 6],
        p_mw=[5, 2],
        q_mvar=[1, 1],
        const_z_p_percent=0,
        const_z_q_percent=0,
        const_i_p_percent=0,
        const_i_q_percent=0,
        name=None,
        scaling=1.0,
        index=[0, 1],
    )

    return net
