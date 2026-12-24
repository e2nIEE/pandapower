import pytest

from pandapower.create import create_bus, create_dcline, create_ext_grid, create_line_from_parameters
from pandapower.network import pandapowerNet
from pandapower.shortcircuit.calc_sc import calc_sc


def _net_with_line():
    net = pandapowerNet(name="test_sc_dcline")
    b0, b1 = create_bus(net, 110), create_bus(net, 110)
    create_ext_grid(
        net,
        b0,
        s_sc_max_mva=1000,
        s_sc_min_mva=800,
        rx_max=0.1,
        rx_min=0.1,
        x0x_max=1.0,
        x0x_min=1.0,
        r0x0_max=0.1,
        r0x0_min=0.1,
    )
    create_line_from_parameters(
        net,
        b0,
        b1,
        length_km=10,
        r_ohm_per_km=0.1,
        x_ohm_per_km=0.4,
        c_nf_per_km=10,
        max_i_ka=1,
        r0_ohm_per_km=0.3,
        x0_ohm_per_km=1.2,
        c0_nf_per_km=5,
        endtemp_degree=80,
    )
    return net


@pytest.mark.parametrize("fault", ["3ph", "2ph", "1ph"])
def test_out_of_service_dcline_is_ignored(fault):
    expected = _net_with_line()
    calc_sc(expected, fault=fault)

    net = _net_with_line()
    create_dcline(net, 0, 1, p_mw=10, loss_percent=1, loss_mw=0.1, vm_from_pu=1, vm_to_pu=1, in_service=False)
    calc_sc(net, fault=fault)

    assert net.res_bus_sc.ikss_ka.values == pytest.approx(expected.res_bus_sc.ikss_ka.values)
    assert net.gen.empty
