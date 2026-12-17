# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

import numpy as np
import pandas as pd
import pytest

from pandapower.toolbox.element_selection import pp_elements
from pandapower.toolbox.power_factor import (
    cosphi_from_pos,
    cosphi_from_pq,
    cosphi_pos_neg_from_pq,
    cosphi_to_pos,
    pq_from_cosphi,
    signing_system_value,
)


def test_signing_system_value():
    assert signing_system_value("sgen") == -1
    assert signing_system_value("load") == 1
    for bus_elm in pp_elements(bus=False, branch_elements=False, other_elements=False):
        assert signing_system_value(bus_elm) in [1, -1]
    with pytest.raises(ValueError):
        signing_system_value("sdfjio")


def test_pq_from_cosphi():
    p, q = pq_from_cosphi(1 / 0.95, 0.95, "underexcited", "load")
    assert np.isclose(p, 1)
    assert np.isclose(q, 0.3286841051788632)

    s = np.array([1, 1, 1])
    cosphi = np.array([1, 0.5, 0])
    pmode = np.array(["load", "load", "load"])
    qmode = np.array(["underexcited", "underexcited", "underexcited"])
    p, q = pq_from_cosphi(s, cosphi, qmode, pmode)
    excpected_values = (np.array([1, 0.5, 0]), np.array([0, 0.8660254037844386, 1]))
    assert np.allclose(p, excpected_values[0])
    assert np.allclose(q, excpected_values[1])

    pmode = "gen"
    p, q = pq_from_cosphi(s, cosphi, qmode, pmode)
    assert np.allclose(p, excpected_values[0])
    assert np.allclose(q, -excpected_values[1])

    qmode = "overexcited"
    p, q = pq_from_cosphi(s, cosphi, qmode, pmode)
    assert np.allclose(p, excpected_values[0])
    assert np.allclose(q, excpected_values[1])

    with pytest.raises(ValueError):
        pq_from_cosphi(1, 0.95, "ohm", "gen")

    p, q = pq_from_cosphi(0, 0.8, "overexcited", "gen")
    assert np.isclose(p, 0)
    assert np.isclose(q, 0)


@pytest.mark.parametrize("pmode", ["load", "gen"])
@pytest.mark.parametrize(
    "old, new",
    [
        ("ind", "underexcited"),
        ("cap", "overexcited"),
        (["ind", "cap"], ["underexcited", "overexcited"]),
        (["ind", "overexcited"], ["underexcited", "overexcited"]),
        (np.array(["ind", "cap"]), ["underexcited", "overexcited"]),
    ],
)
def test_pq_from_cosphi_deprecated_qmodes_array(old, new, pmode):
    s = np.array([1.0, 2.0])
    p_old, q_old = pq_from_cosphi(s, 0.9, old, pmode)
    p_new, q_new = pq_from_cosphi(s, 0.9, new, pmode)
    assert np.allclose(p_old, p_new)
    assert np.allclose(q_old, q_new)


def test_cosphi_from_pq():
    cosphi, s, qmode, pmode = cosphi_from_pq(1, 0.4)
    assert np.isclose(cosphi, 0.9284766908852593)
    assert np.isclose(s, 1.077032961426901)
    assert qmode == "underexcited"
    assert pmode == "load"

    p = np.array([1, 1, 1, 1, 1, 0, 0, 0, -1, -1, -1])
    q = np.array([1, -1, 0, 0.5, -0.5, 1, -1, 0, 1, -1, 0])
    cosphi, s, qmode, pmode = cosphi_from_pq(p, q)
    assert np.allclose(cosphi[[0, 1, 8, 9]], 2**0.5 / 2)
    assert np.allclose(cosphi[[3, 4]], 0.89442719)
    assert np.allclose(cosphi[[2, 10]], 1)
    assert pd.Series(cosphi[[5, 6, 7]]).isnull().all()
    assert np.allclose(s, (p**2 + q**2) ** 0.5)
    assert all(pmode == np.array(["load"] * 5 + ["undef"] * 3 + ["gen"] * 3))
    ind_cap_ind = ["underexcited", "overexcited", "underexcited"]
    assert all(qmode == np.array(ind_cap_ind + ["underexcited", "overexcited"] + ind_cap_ind * 2))


def test_cosphi_to_pos():
    assert np.isclose(cosphi_to_pos(0.96), 0.96)
    assert np.isclose(cosphi_to_pos(-0.94), 1.06)
    assert np.isclose(cosphi_to_pos(-0.96), 1.04)
    assert np.allclose(cosphi_to_pos([0.96, -0.94, -0.96]), np.array([0.96, 1.06, 1.04]))


def test_cosphi_from_pos():
    assert np.isclose(cosphi_from_pos(0.96), 0.96)
    assert np.isclose(cosphi_from_pos(1.06), -0.94)
    assert np.isclose(cosphi_from_pos(1.04), -0.96)
    assert np.allclose(cosphi_from_pos([0.96, 1.06, 1.04]), np.array([0.96, -0.94, -0.96]))


def test_cosphi_pos_neg():
    assert np.isclose(np.round(cosphi_pos_neg_from_pq(2, 0.0), 5), 1)
    assert np.isclose(np.round(cosphi_pos_neg_from_pq(0.76, 0.25), 5), 0.94993)
    assert np.isclose(np.round(cosphi_pos_neg_from_pq(-0.76, 0.25), 5), 0.94993)
    assert np.isclose(np.round(cosphi_pos_neg_from_pq(0.76, -0.25), 5), -0.94993)
    assert np.allclose(
        np.round(cosphi_pos_neg_from_pq([0.76, 0.76, 0.76, 0.76], [0.25, -0.25, 0, 0.1]), 5),
        np.array([0.94993, -0.94993, 1.0, 0.99145]),
    )
    assert np.allclose(
        np.round(cosphi_pos_neg_from_pq([0.76, 0.76, -0.76, 0.76, 0, 0.1], [0.25, -0.25, 0.25, 0.1, 0.1, 0]), 5),
        np.array([0.94993, -0.94993, 0.94993, 0.99145, np.nan, 1]),
        equal_nan=True,
    )


if __name__ == "__main__":
    pytest.main([__file__, "-xs"])
