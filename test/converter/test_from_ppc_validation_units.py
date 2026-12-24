# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

"""A tolerance applies to the physical quantity named by its public key."""

import numpy as np
import pytest

from pandapower.converter.pypower.from_ppc import _validate_diff_res

QUANTITIES = [
    ("bus_vm_pu", "bus", 0),
    ("bus_va_degree", "bus", 1),
    ("branch_p_mw", "branch", 0),
    ("branch_q_mvar", "branch", 1),
    ("branch_p_mw", "branch", 2),
    ("branch_q_mvar", "branch", 3),
    ("gen_p_mw", "gen_p", 0),
    ("gen_q_mvar", "gen_q_sum_per_bus", 0),
]


@pytest.mark.parametrize("quantity, table, column", QUANTITIES)
def test_enabled_quantity_uses_only_its_columns(quantity, table, column):
    actual = {
        "bus": np.zeros((2, 2)),
        "branch": np.zeros((2, 4)),
        "gen_p": np.zeros((2, 1)),
        "gen_q_sum_per_bus": np.zeros((2, 1)),
    }
    limits = {name: 1e-6 for name, _, _ in QUANTITIES}
    limits[quantity] = 1e-3
    actual[table][0, column] = -5e-4
    assert _validate_diff_res(actual, limits)
    actual[table][0, column] = 2e-3
    assert not _validate_diff_res(actual, limits)
    limits[quantity] = None
    assert _validate_diff_res(actual, limits)
