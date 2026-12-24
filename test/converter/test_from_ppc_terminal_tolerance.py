# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

"""Check receiving-end units through the public conversion validator."""

from pathlib import Path

import pytest

from pandapower.converter.pypower import from_ppc, validate_from_ppc
from pandapower.file_io import from_json
from pandapower.run import runpp


def solved_case():
    path = Path(__file__).parent / "ppc_testgrids" / "case14.json"
    with pytest.warns(DeprecationWarning, match="^This net is saved in older format,"):
        ppc = from_json(str(path), convert=False)
    net = from_ppc(ppc, f_hz=60)
    runpp(net, trafo_model="pi", numba=False, tolerance_mva=1e-10)
    limits = {
        "bus_vm_pu": 1e-6,
        "bus_va_degree": 1e-5,
        "branch_p_mw": 1e-3,
        "branch_q_mvar": 1e-3,
        "gen_p_mw": 1e-3,
        "gen_q_mvar": 1e-3,
    }
    assert validate_from_ppc(ppc, net, limits)
    return ppc, net, limits


@pytest.mark.parametrize("quantity,field", [("branch_p_mw", "p_to_mw"), ("branch_q_mvar", "q_to_mvar")])
def test_receiving_terminal_public_validation(quantity, field):
    ppc, net, limits = solved_case()
    row = net.line.index[0]
    original = net.res_line.at[row, field]
    limits[quantity] = 1.0
    # A near-limit error in this field must survive tighter tolerances for other units.
    net.res_line.at[row, field] = original + 0.5
    assert validate_from_ppc(ppc, net, limits)
    net.res_line.at[row, field] = original + 2.0
    assert not validate_from_ppc(ppc, net, limits)
    limits[quantity] = None
    assert validate_from_ppc(ppc, net, limits)
