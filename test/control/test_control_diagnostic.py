# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

import logging

import pytest

from pandapower.control import ContinuousTapControl, control_diagnostic
from pandapower.create import create_bus, create_transformer
from pandapower.create.network_create import create_empty_network

SAME_TYPE = "Same type and same matching parameters controllers"
SAME_TRAFO = "Trafo Controllers"


@pytest.fixture
def net():
    net = create_empty_network()
    hv_bus = create_bus(net, vn_kv=110.0)
    lv_bus = create_bus(net, vn_kv=20.0)
    for _ in range(3):
        create_transformer(net, hv_bus, lv_bus, std_type="25 MVA 110/20 kV")
    return net


def _reported(caplog, start):
    return [r.getMessage().split("[")[1].split("]")[0] for r in caplog.records if r.getMessage().startswith(start)]


def test_control_diagnostic_reports_all_conflicts(net, caplog):
    # two conflicting controllers at each of the three transformers
    for tid in net.trafo.index:
        for _ in range(2):
            ContinuousTapControl(net, element_index=tid, vm_set_pu=1.0)

    with caplog.at_level(logging.INFO, logger="pandapower.control.util.diagnostic"):
        control_diagnostic(net)

    expected = ["'0', '1'", "'2', '3'", "'4', '5'"]
    assert _reported(caplog, SAME_TYPE) == expected
    assert _reported(caplog, SAME_TRAFO) == expected


def test_control_diagnostic_out_of_service(net, caplog):
    for in_service in (True, False):
        ContinuousTapControl(net, element_index=0, vm_set_pu=1.0, in_service=in_service)

    with caplog.at_level(logging.INFO, logger="pandapower.control.util.diagnostic"):
        control_diagnostic(net)
        assert not _reported(caplog, SAME_TYPE)
        assert not _reported(caplog, SAME_TRAFO)

        control_diagnostic(net, respect_in_service=False)
        assert _reported(caplog, SAME_TYPE) == ["'0', '1'"]
        assert _reported(caplog, SAME_TRAFO) == ["'0', '1'"]


if __name__ == "__main__":
    pytest.main([__file__, "-xq"])
