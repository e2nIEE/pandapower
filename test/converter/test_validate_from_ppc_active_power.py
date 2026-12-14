# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

"""Conversion validation must inspect actual public generator results."""

from copy import deepcopy
from pathlib import Path

import pytest

from pandapower.converter.pypower import from_ppc, validate_from_ppc
from pandapower.file_io import from_json
from pandapower.pypower.idx_bus import BUS_I, BUS_TYPE
from pandapower.run import runpp
from test import test_path

MAX_DIFF_VALUES = {
    "bus_vm_pu": 1e-6,
    "bus_va_degree": 1e-5,
    "branch_p_mw": 1e-3,
    "branch_q_mvar": 1e-3,
    "gen_p_mw": 1e-3,
    "gen_q_mvar": 1e-3,
}


@pytest.fixture(scope="module")
def converted_case4gs_results():
    with pytest.warns(DeprecationWarning, match="^This net is saved in older format,"):
        reference = from_json(str(Path(test_path) / "converter" / "pypower_cases" / "case4gs.json"), convert=False)
    net = from_ppc(deepcopy(reference), f_hz=60)
    runpp(
        net,
        algorithm="nr",
        numba=False,
        lightsim2grid=False,
        voltage_depend_loads=False,
        trafo_model="pi",
        calculate_voltage_angles=True,
        init="flat",
        tolerance=1e-10,
        max_iteration=100,
        recycle=None,
    )
    assert net.converged
    return reference, net


@pytest.mark.parametrize(
    "element_type,column,increment,ignore_active_power,expected",
    [
        pytest.param(None, None, 0.0, False, True, id="clean"),
        pytest.param("ext_grid", "p_mw", 1.0, False, False, id="ext_grid_p_plus_1mw"),
        pytest.param("ext_grid", "p_mw", -1.0, False, False, id="ext_grid_p_minus_1mw"),
        pytest.param("gen", "p_mw", 1.0, False, False, id="gen_p_plus_1mw"),
        pytest.param("gen", "p_mw", -1.0, False, False, id="gen_p_minus_1mw"),
        pytest.param("ext_grid", "q_mvar", 1.0, False, False, id="ext_grid_q_plus_1mvar"),
        pytest.param("pq_bus", "vm_pu", 0.01, False, False, id="pq_vm_plus_0_01pu"),
        pytest.param("ext_grid", "p_mw", 5e-4, False, True, id="active_power_within_tolerance"),
        pytest.param("ext_grid", "p_mw", 1.0, True, True, id="active_power_explicitly_disabled"),
    ],
)
def test_validate_from_ppc_observes_public_results(
    converted_case4gs_results, element_type, column, increment, ignore_active_power, expected
):
    reference, clean = converted_case4gs_results
    net = deepcopy(clean)
    tolerances = MAX_DIFF_VALUES.copy()
    if element_type == "pq_bus":
        pq_bus = int(reference["bus"][reference["bus"][:, BUS_TYPE] == 1][0, BUS_I])
        net.res_bus.at[pq_bus, column] += increment
    elif element_type is not None:
        results = net[f"res_{element_type}"]
        results.at[results.index[0], column] += increment
    if ignore_active_power:
        tolerances["gen_p_mw"] = None

    # Existing results are deliberately changed without resolving the network.
    # The public validator must reject values outside the selected tolerances.
    assert bool(validate_from_ppc(deepcopy(reference), net, max_diff_values=tolerances)) is expected
