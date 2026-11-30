import logging
import re

import numpy as np
import pytest

from pandapower.contingency import (
    check_elements_within_limits,
    get_element_limits,
    report_contingency_results,
    run_contingency,
)
from pandapower.create import (
    create_buses,
    create_ext_grid,
    create_lines,
    create_load,
    create_transformer,
)
from pandapower.network import pandapowerNet


@pytest.mark.parametrize("nminus1", [False, True])
@pytest.mark.parametrize(
    "count, partial, low_capacity, expected",
    [
        (2, True, True, True),
        (3, True, False, True),
        (2, False, False, True),
        (2, False, True, False),
    ],
)
def test_partial_loading_limits_ac(count, partial, low_capacity, expected, nminus1):
    net = pandapowerNet(name="partial_contingency_limits")
    a = create_buses(net, nr_buses=1, vn_kv=110, min_vm_pu=0.9, max_vm_pu=1.1, index=[10])[0]
    b = create_buses(net, nr_buses=1, vn_kv=110, min_vm_pu=0.9, max_vm_pu=1.1, index=[30])[0]
    create_ext_grid(net, a)
    for k in range(count):
        create_lines(
            net,
            from_buses=[a],
            to_buses=[b],
            length_km=1,
            line_params={
                "r_ohm_per_km": 0.1,
                "x_ohm_per_km": 0.2,
                "c_nf_per_km": 0,
                "max_i_ka": 0.1 if k == 0 and low_capacity else 0.6,
            },
            max_loading_percent=np.nan if k == 0 and partial else 100.0,
            index=[5 + 10 * k],
        )
    create_load(net, b, p_mw=100, q_mvar=20)
    results = run_contingency(net, {"line": {"index": net.line.index.values}}, numba=False, raise_errors=True)
    limits = get_element_limits(net)
    assert limits["line"]["index"].tolist() == net.line.index[1 if partial else 0 :].tolist()
    assert check_elements_within_limits(limits, results, nminus1=nminus1) == expected


@pytest.mark.parametrize("element", ["line", "trafo", "trafo3w"])
@pytest.mark.parametrize("nminus1", [False, True])
@pytest.mark.parametrize("overloaded", [False, True])
def test_reordered_loading_limits(element, nminus1, overloaded):
    # Result order is deliberately opposite to constraint order. A positional
    # comparison misses the overload (or rejects the valid control).
    limits = {
        element: {
            "index": np.array([5, 15]),
            "max_limit": np.array([40.0, 100.0]),
            "max_limit_nminus1": np.array([40.0, 100.0]),
        }
    }
    load = np.array([80.0, 60.0 if overloaded else 30.0])
    results = {element: {"index": np.array([15, 5]), "loading_percent": load, "max_loading_percent": load}}
    assert check_elements_within_limits(limits, results, nminus1=nminus1) == (not overloaded)


@pytest.mark.parametrize(
    "field, value, nminus1",
    [
        ("vm_pu", 0.95, False),
        ("vm_pu", 1.2, False),
        ("vm_pu", 0.8, False),
        ("max_vm_pu", 1.2, True),
        ("min_vm_pu", 0.8, True),
    ],
)
def test_partial_bus_limits(field, value, nminus1):
    limits = {
        "bus": {
            "index": np.array([30]),
            "max_limit": np.array([1.1]),
            "min_limit": np.array([0.9]),
            "max_limit_nminus1": np.array([1.1]),
            "min_limit_nminus1": np.array([0.9]),
        }
    }
    values = {
        "index": np.array([10, 30]),
        "vm_pu": np.array([1.5, 1.0]),
        "max_vm_pu": np.array([1.5, 1.0]),
        "min_vm_pu": np.array([0.5, 1.0]),
    }
    values[field][1] = value
    assert check_elements_within_limits(limits, {"bus": values}, nminus1=nminus1) == (value == 0.95)


@pytest.mark.parametrize("nminus1", [False, True])
@pytest.mark.parametrize("overheated", [False, True])
def test_partial_temperature_limits(nminus1, overheated):
    limits = {"line": {"index": np.array([15]), "max_temperature_degree_celsius": np.array([80.0])}}
    temperature = 90.0 if overheated else 70.0
    values = {
        "index": np.array([5, 15]),
        "temperature_degree_celsius": np.array([100.0, 70.0]),
        "max_temperature_degree_celsius": np.array([100.0, temperature]),
    }
    if not nminus1:
        values["temperature_degree_celsius"][1] = temperature
    assert check_elements_within_limits(limits, {"line": values}, nminus1=nminus1) == (not overheated)


@pytest.mark.parametrize("results", [{}, {"line": {"index": np.array([5])}}])
def test_missing_constrained_results(results):
    limits = {"line": {"index": np.array([15]), "max_limit": np.array([100.0])}}
    with pytest.raises(ValueError, match="constrained line"):
        check_elements_within_limits(limits, results)


def test_results_without_extracted_constraints():
    assert check_elements_within_limits({}, {"line": {"index": np.array([5]), "loading_percent": np.array([200.0])}})


def _reported_violations(caplog, limits, results):
    """Return "<element>: <variable>" of the violations logged by report_contingency_results."""
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="pandapower.contingency.contingency"):
        report_contingency_results(limits, results)
    messages = [record.getMessage() for record in caplog.records]
    return [message.split(" violation at index")[0] for message in messages if " violation at index" in message]


def test_report_results_without_extracted_constraints(caplog):
    net = pandapowerNet(name="report_without_trafo_limits")
    hv, mv, load_bus = create_buses(net, nr_buses=3, vn_kv=[110.0, 20.0, 20.0], min_vm_pu=0.9, max_vm_pu=1.1)
    create_ext_grid(net, hv)
    create_transformer(net, hv, mv, std_type="25 MVA 110/20 kV")
    net.trafo["max_loading_percent"] = np.nan  # no transformer limits are extracted
    create_lines(
        net,
        from_buses=[mv, mv],
        to_buses=[load_bus, load_bus],
        length_km=1,
        line_params={"r_ohm_per_km": 0.1, "x_ohm_per_km": 0.2, "c_nf_per_km": 0, "max_i_ka": 2.0},
        max_loading_percent=100.0,
    )
    create_load(net, load_bus, p_mw=30, q_mvar=6)
    results = run_contingency(net, {"line": {"index": net.line.index.values}}, numba=False, raise_errors=True)
    limits = get_element_limits(net)
    assert "trafo" not in limits
    assert results["trafo"]["loading_percent"][0] > 100  # overloaded, but not constrained
    assert check_elements_within_limits(limits, results, nminus1=True)
    assert _reported_violations(caplog, limits, results) == []


@pytest.mark.parametrize("function", [check_elements_within_limits, report_contingency_results])
@pytest.mark.parametrize(
    "result_index, missing",
    [
        pytest.param(None, None, id="no_line_results"),
        # before, the report showed the values of line 5 for line 15
        pytest.param([5, 25], [15], id="index_within_result_index"),
        pytest.param([5], [15, 25], id="index_beyond_result_index"),
    ],
)
def test_missing_constrained_results_are_named(function, result_index, missing):
    limits = {"line": {"index": np.array([5, 15, 25]), "max_limit": np.full(3, 100.0), "min_limit": np.full(3, -100.0)}}
    results = {}
    if result_index is not None:
        results["line"] = {"index": np.array(result_index), "loading_percent": np.full(len(result_index), 150.0)}
    message = "Missing contingency results for constrained line elements"
    if missing is not None:
        message += f" with index {missing}"
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        function(limits, results)


def _branch_limits(loading=None, temperature=None):
    """Limits of the branch with index 5 in the form returned by get_element_limits."""
    limits = {"index": np.array([5])}
    if loading is not None:
        for suffix in ("", "_nminus1"):
            limits[f"max_limit{suffix}"] = np.array([loading])
            limits[f"min_limit{suffix}"] = np.array([-loading])
    if temperature is not None:
        limits["max_temperature_degree_celsius"] = np.array([temperature])
        limits["min_temperature_degree_celsius"] = np.array([-temperature])
    return limits


@pytest.mark.parametrize(
    "element, limits, expected",
    [
        pytest.param(
            "line",
            _branch_limits(loading=100.0, temperature=60.0),
            ["line: temperature_degree_celsius", "line: max_temperature_degree_celsius (N-1)"],
            id="temperature_violation_below_loading_limit",
        ),
        pytest.param(
            "line",
            _branch_limits(loading=50.0, temperature=100.0),
            [],
            id="no_temperature_violation_above_loading_limit",
        ),
        # get_element_limits extracts no temperature limits for transformers
        pytest.param("trafo", _branch_limits(loading=50.0), [], id="trafo_without_temperature_limit"),
        pytest.param(
            "line",
            _branch_limits(temperature=60.0),
            ["line: temperature_degree_celsius", "line: max_temperature_degree_celsius (N-1)"],
            id="only_temperature_limit",
        ),
    ],
)
def test_report_temperature_limits(caplog, element, limits, expected):
    results = {
        "index": np.array([5]),
        "loading_percent": np.array([40.0]),
        "max_loading_percent": np.array([45.0]),
        "min_loading_percent": np.array([35.0]),
        "temperature_degree_celsius": np.array([70.0]),
        "max_temperature_degree_celsius": np.array([75.0]),
        "min_temperature_degree_celsius": np.array([65.0]),
        "causes_overloading": np.array([False]),
        "cause_element": np.array(["line"], dtype=object),
        "cause_index": np.array([15]),
    }
    assert _reported_violations(caplog, {element: limits}, {element: results}) == expected
    # the report shows the violations for which the check fails
    assert check_elements_within_limits({element: limits}, {element: results}, nminus1=True) == (not expected)


def test_report_no_lower_temperature_limit(caplog):
    # get_element_limits sets min_temperature_degree_celsius to the negated maximum, but the check only bounds
    # temperatures from above, so -25 °C with a 20 °C maximum is not a violation
    limits = {"line": _branch_limits(temperature=20.0)}
    results = {
        "line": {
            "index": np.array([5]),
            "temperature_degree_celsius": np.array([-25.0]),
            "max_temperature_degree_celsius": np.array([-20.0]),
            "min_temperature_degree_celsius": np.array([-30.0]),
        }
    }
    assert check_elements_within_limits(limits, results, nminus1=True)
    assert _reported_violations(caplog, limits, results) == []
