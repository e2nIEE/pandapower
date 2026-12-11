# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

import logging

import pytest
from numpy import allclose, array, isclose, isnan, nan

from pandapower.auxiliary import _add_dcline_gens
from pandapower.create import (
    create_buses,
    create_dcline,
    create_ext_grid,
    create_lines,
    create_load,
    create_poly_cost,
    create_pwl_cost,
)
from pandapower.network import pandapowerNet
from pandapower.run import runopp, runpp
from test.consistency_checks import consistency_checks

logger = logging.getLogger(__name__)


@pytest.fixture
def dcline_net():
    net = pandapowerNet(name="dcline_net")

    b5, b3, b2, b4, b1 = create_buses(net, 5, 380)

    create_ext_grid(net, b1, 1.02, min_p_mw=0.0, max_p_mw=1e9)
    create_lines(net, [b1, b3, b4], [b2, b4, b5], [30, 20, 20], "490-AL1/64-ST1A 380.0")
    create_dcline(
        net,
        name="dc line",
        from_bus=b2,
        to_bus=b3,
        p_mw=200,
        loss_percent=1.0,
        loss_mw=0.5,
        vm_from_pu=1.01,
        vm_to_pu=1.012,
        max_p_mw=1000,
        in_service=True,
        index=4,
    )

    create_load(net, bus=b4, p_mw=800, controllable=False)
    create_ext_grid(net, b5, 1.02, min_p_mw=0.0, max_p_mw=1e9)

    return net


def test_dcline_reverse(dcline_net):
    """
    Checks normal function of dcline. And will also reverse the powerflow and check if the flow reverses.
    """
    net = dcline_net

    runpp(net)
    assert allclose(net.res_ext_grid.p_mw, [200.732, 605.773], atol=1e-3)

    net.dcline.p_mw = -200.0
    runpp(net)
    assert allclose(net.res_ext_grid.p_mw, [-196.358, 1008.311], atol=1e-3)


@pytest.mark.xfail(
    reason="numerical issue with OPF convergence. The failure seems to depend on the"
    " python version. Should be reworked."
)
def test_dispatch1(dcline_net):
    net = dcline_net
    create_pwl_cost(net, 0, "ext_grid", [[-1e12, 1e9, 100]])
    create_pwl_cost(net, 1, "ext_grid", [[-1e12, 1e9, 80]])
    net.bus["max_vm_pu"] = 2
    net.bus["min_vm_pu"] = 0  # needs to be constrained more than default
    net.line["max_loading_percent"] = 1000  # does not converge if unconstrained
    runopp(net, delta=1e-8)
    consistency_checks(net)
    rel_loss_expect = (
        (net.res_dcline.pl_mw - net.dcline.loss_mw) / (net.res_dcline.p_from_mw - net.res_dcline.pl_mw) * 100
    )
    assert allclose(rel_loss_expect.values, net.dcline.loss_percent.values, rtol=1e-2)

    assert allclose(net.res_ext_grid.p_mw.values, [0.5, 805], atol=0.1)
    assert allclose(net.res_ext_grid.q_mvar.values, [-7.78755773243, 0.62830727889], atol=1e-3)

    assert allclose(net.res_dcline.p_from_mw.values, [0.500754071], atol=1e-3)
    assert allclose(net.res_dcline.q_from_mvar.values, [7.78745600524])

    assert allclose(net.res_dcline.p_to_mw.values, array([-5.48553789e-05]))
    assert allclose(net.res_dcline.q_to_mvar.values, array([-0.62712636707]))


@pytest.mark.xfail(
    reason="numerical issue with OPF convergence. If vm_pu delta is != 0. at "
    "ext_grid -> fail. See build_gen() in line 111 + 112"
)
def test_dcline_dispatch2(dcline_net):
    net = dcline_net
    create_poly_cost(net, 0, "ext_grid", cp1_eur_per_mw=80)
    create_poly_cost(net, 1, "ext_grid", cp1_eur_per_mw=100)
    #    create_poly_cost(net, 0, "ext_grid", array([.08, 0]))
    #    create_poly_cost(net, 1, "ext_grid", array([.1, 0]))

    net.bus["max_vm_pu"] = 2
    net.bus["min_vm_pu"] = 0  # needs to be constrained more than default
    net.line["max_loading_percent"] = 1000  # does not converge if unconstrained

    # runopp(net, delta=get_delta_try_except(net))
    runopp(net)
    consistency_checks(net, rtol=1e-3)
    rel_loss_expect = (
        (net.res_dcline.pl_mw - net.dcline.loss_mw) / (net.res_dcline.p_from_mw - net.res_dcline.pl_mw) * 100
    )
    assert allclose(rel_loss_expect.values, net.dcline.loss_percent.values)

    p_eg_expect = array([8.21525358e02, 5.43498903e-05])
    q_eg_expect = array([-7787.55852923e-3, -21048.59213887e-3])
    assert allclose(net.res_ext_grid.p_mw.values, p_eg_expect)
    assert allclose(net.res_ext_grid.q_mvar.values, q_eg_expect)

    p_from_expect = array([813573.88366999e-3])
    q_from_expect = array([-26446.0473644e-3])

    assert allclose(net.res_dcline.p_from_mw.values, p_from_expect)
    assert allclose(net.res_dcline.q_from_mvar.values, q_from_expect)

    p_to_expect = array([-805023.64719801e-3])
    q_to_expect = array([-21736.31196315e-3])

    assert allclose(net.res_dcline.p_to_mw.values, p_to_expect)
    assert allclose(net.res_dcline.q_to_mvar.values, q_to_expect)


@pytest.mark.xfail(
    reason="numerical issue with OPF convergence. If vm_pu delta is != 0. at "
    "ext_grid -> fail. See build_gen() in line 111 + 112"
)
def test_dcline_dispatch3(dcline_net):
    net = dcline_net
    create_poly_cost(net, 4, "dcline", cp1_eur_per_mw=1.5)
    net.bus["max_vm_pu"] = 1.03  # needs to be constrained more than default
    net.line["max_loading_percent"] = 1000  # does not converge if unconstrained
    # runopp(net, delta=get_delta_try_except(net))
    runopp(net)
    consistency_checks(net, rtol=1e-1)

    # dc line is not dispatched because of the assigned costs
    assert isclose(net.res_dcline.at[4, "p_to_mw"], 0, atol=1e-2)
    assert all(net.res_ext_grid.p_mw.values > 0)

    # costs for ext_grid at the end of the DC line get double the costs of DC line transfer
    create_poly_cost(net, 1, "ext_grid", cp1_eur_per_mw=2000)
    runopp(net)
    # runopp(net, delta=get_delta_try_except(net))

    # now the total power is supplied through the DC line
    assert (net.res_dcline.at[4, "p_to_mw"]) < 1e3
    assert net.res_ext_grid.p_mw.at[1] < 1
    assert isclose(net.res_cost, net.res_dcline.at[4, "p_from_mw"] * 1.5)


def _gen_value(net, idx, column):
    """Return net.gen.at[idx, column], or NaN if the column does not exist (optional columns are dropped)."""
    return net.gen.at[idx, column] if column in net.gen.columns else nan


def _assert_value(actual, expected):
    if isnan(expected):
        assert isnan(actual), f"expected NaN, got {actual}"
    else:
        assert isclose(actual, expected), f"expected {expected}, got {actual}"


@pytest.mark.parametrize("p_mw", [200.0, -200.0], ids=["forward", "reverse"])
@pytest.mark.parametrize("max_p_mw", [1000.0, nan], ids=["max_p", "no_max_p"])
@pytest.mark.parametrize("with_q_limits", [True, False], ids=["q_limits", "no_q_limits"])
@pytest.mark.parametrize("in_service", [True, False], ids=["in_service", "out_of_service"])
def test_add_dcline_gens(p_mw, max_p_mw, with_q_limits, in_service):
    """
    _add_dcline_gens replaces each dcline by two generators. Check that every parameter that is copied
    from the dcline table ends up in the right column of the right generator (see issue #3018).
    """
    net = pandapowerNet(name="add_dcline_gens")
    b_from, b_to = create_buses(net, 2, 380)
    loss_percent, loss_mw = 1.0, 0.5
    q_limits = (
        {"min_q_from_mvar": -10.0, "max_q_from_mvar": 11.0, "min_q_to_mvar": -20.0, "max_q_to_mvar": 22.0}
        if with_q_limits
        else {}
    )
    create_dcline(
        net,
        from_bus=b_from,
        to_bus=b_to,
        p_mw=p_mw,
        loss_percent=loss_percent,
        loss_mw=loss_mw,
        vm_from_pu=1.01,
        vm_to_pu=1.02,
        max_p_mw=max_p_mw,
        in_service=in_service,
        **q_limits,
    )

    _add_dcline_gens(net)

    assert len(net.gen) == 2
    gen_to, gen_from = net.gen.index  # the generator at to_bus is created first

    # the receiving end injects the transmitted power minus losses, the sending end consumes it
    p_abs = abs(p_mw)
    p_received = p_abs * (1 - loss_percent / 100) - loss_mw
    if p_mw > 0:
        expected_p = {gen_to: p_received, gen_from: -p_abs}
    else:
        expected_p = {gen_to: -p_abs, gen_from: p_received}

    for gen, bus, vm_pu, side in [(gen_to, b_to, 1.02, "to"), (gen_from, b_from, 1.01, "from")]:
        assert net.gen.at[gen, "bus"] == bus
        assert isclose(net.gen.at[gen, "p_mw"], expected_p[gen])
        assert isclose(net.gen.at[gen, "vm_pu"], vm_pu)
        assert net.gen.at[gen, "in_service"] == in_service
        _assert_value(_gen_value(net, gen, "min_q_mvar"), q_limits.get(f"min_q_{side}_mvar", nan))
        _assert_value(_gen_value(net, gen, "max_q_mvar"), q_limits.get(f"max_q_{side}_mvar", nan))

    # active power limits: the receiving generator may produce up to max_p_mw, the sending one mirrors it.
    # Without max_p_mw on the dcline, neither generator may get a finite bound derived from it.
    if p_mw > 0:
        _assert_value(_gen_value(net, gen_to, "max_p_mw"), max_p_mw)
        _assert_value(_gen_value(net, gen_from, "min_p_mw"), -max_p_mw)
    else:
        _assert_value(_gen_value(net, gen_to, "min_p_mw"), -max_p_mw)
        _assert_value(_gen_value(net, gen_from, "max_p_mw"), max_p_mw)
    if not isnan(max_p_mw):
        if p_mw > 0:
            _assert_value(_gen_value(net, gen_to, "min_p_mw"), 0.0)
            _assert_value(_gen_value(net, gen_from, "max_p_mw"), 0.0)
        else:
            _assert_value(_gen_value(net, gen_to, "max_p_mw"), 0.0)
            _assert_value(_gen_value(net, gen_from, "min_p_mw"), 0.0)


if __name__ == "__main__":
    pytest.main([__file__, "-xs"])
