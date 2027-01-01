# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

from types import SimpleNamespace

import pandas as pd
import pytest

from pandapower.converter.pypowsybl.from_pypowsybl import from_pypowsybl
from pandapower.converter.pypowsybl.pypowsybl_converter import PyPowSyBlConverter


def test_ieee14_shunt_from_xiidm(tmp_path):
    network = pytest.importorskip("pypowsybl.network").create_ieee14()
    path = tmp_path / "ieee14.xiidm"
    network.save(str(path), format="XIIDM")

    net = from_pypowsybl(str(path))

    assert len(net.shunt) == 1
    shunt = net.shunt.iloc[0]
    assert net.bus.at[shunt.bus, "name"] == "B9"
    assert shunt["name"] == network.get_shunt_compensators(attributes=["b"]).index[0]
    assert shunt.in_service
    assert shunt.p_mw == pytest.approx(0)
    assert shunt.q_mvar * shunt.step == pytest.approx(-19)


def test_shunt_admittance_and_connection():
    # The calculated bus represents two bus-breaker buses. The physical
    # terminal identifies the second one even when the shunt is disconnected.
    shunts = pd.DataFrame(
        {
            "bus_breaker_bus_id": ["B", "B", ""],
            "bus_id": ["AB", "", "AB"],
            "connected": [True, False, True],
            "section_count": [2, 1, 0],
            "g": [0.0001, 0, 0],
            "b": [0.002, -0.001, 0],
        },
        index=["cap", "reactor", "off"],
    )
    converter = PyPowSyBlConverter()
    converter.pyp_net = SimpleNamespace(get_shunt_compensators=lambda **kwargs: shunts)
    converter._init_pandapower_network()
    elements = {"A": {}, "B": {}}
    converter._create_buses({"vl": ["A", "B"]}, {"vl": 100.0}, elements)
    converter._create_shunts(elements, {"AB": ["A", "B"]})

    result = converter.pandap_net.shunt.set_index("name")
    assert result.at["cap", "bus"] == elements["B"]["pandap_bus_idx"]
    assert result.at["cap", "p_mw"] == pytest.approx(1)
    assert result.at["cap", "q_mvar"] * result.at["cap", "step"] == pytest.approx(-20)
    assert not result.at["reactor", "in_service"]
    assert result.at["reactor", "bus"] == elements["B"]["pandap_bus_idx"]
    assert result.at["reactor", "q_mvar"] == pytest.approx(10)
    assert result.at["off", "q_mvar"] == 0
