import pandas as pd
import pytest

from pandapower.converter.cim import cim_tools
from pandapower.converter.cim.cim2pp.convert_measurements import CreateMeasurements
from pandapower.create import create_buses, create_lines
from pandapower.network import pandapowerNet


def _net_with_one_line():
    net = pandapowerNet(name="cim measurements")
    b0, b1 = create_buses(net, 2, 110.0)
    create_lines(
        net,
        b0,
        b1,
        length_km=1.0,
        line_params={"r_ohm_per_km": 0.1, "x_ohm_per_km": 0.1, "c_nf_per_km": 0, "max_i_ka": 1.0},
    )
    sc = cim_tools.get_pp_net_special_columns_dict()
    terminal_columns = {
        "line": ["from_bus", "to_bus"],
        "trafo": ["hv_bus", "lv_bus"],
        "trafo3w": ["hv_bus", "mv_bus", "lv_bus"],
        "load": ["bus"],
        "sgen": ["bus"],
        "gen": ["bus"],
        "shunt": ["bus"],
        "ext_grid": ["bus"],
        "ward": ["bus"],
        "xward": ["bus"],
    }
    for element_type, sides in terminal_columns.items():
        net[element_type][sc["o_id"]] = pd.Series(dtype=object)
        for side in sides:
            net[element_type][sc[side]] = pd.Series(dtype=object)
    net.line[sc["o_id"]] = ["line_0"]
    net.line[sc["from_bus"]] = ["terminal_0"]
    net.line[sc["to_bus"]] = ["terminal_1"]
    return net


def test_create_measurements_from_analog_flips_sign_if_positive_flow_out():
    net = _net_with_one_line()
    analog = pd.DataFrame(
        {
            "rdfId": ["analog_0", "analog_1"],
            "name": ["p from", "p to"],
            "description": ["", ""],
            "measurementType": ["ThreePhaseActivePower", "ThreePhaseActivePower"],
            "unitSymbol": ["W", "W"],
            "unitMultiplier": ["M", "M"],
            "Terminal": ["terminal_0", "terminal_1"],
            "PowerSystemResource": ["line_0", "line_0"],
            "positiveFlowIn": [True, False],
        }
    )
    analog_value = pd.DataFrame(
        {
            "rdfId": ["value_0", "value_1"],
            "sensorAccuracy": [1.0, 1.0],
            "MeasurementValueSource": ["source_0", "source_0"],
            "Analog": ["analog_0", "analog_1"],
            "value": [10.0, 10.0],
        }
    )
    source = pd.DataFrame({"rdfId": ["source_0"], "name": ["SCADA"]})
    cim = {"eq": {"Analog": analog, "AnalogValue": analog_value, "MeasurementValueSource": source}}

    CreateMeasurements(net, cim).create_measurements_from_analog()

    values = net.measurement.set_index("side")["value"]
    assert values["from"] == pytest.approx(10.0)
    assert values["to"] == pytest.approx(-10.0)


def test_create_measurements_from_analog_keeps_voltage_sign_if_positive_flow_out():
    net = _net_with_one_line()
    analog = pd.DataFrame(
        {
            "rdfId": ["analog_0"],
            "name": ["v from"],
            "description": [""],
            "measurementType": ["LineToLineVoltage"],
            "unitSymbol": ["V"],
            "unitMultiplier": ["k"],
            "Terminal": ["terminal_0"],
            "PowerSystemResource": ["line_0"],
            "positiveFlowIn": [False],
        }
    )
    analog_value = pd.DataFrame(
        {
            "rdfId": ["value_0"],
            "sensorAccuracy": [1.0],
            "MeasurementValueSource": ["source_0"],
            "Analog": ["analog_0"],
            "value": [110.0],
        }
    )
    source = pd.DataFrame({"rdfId": ["source_0"], "name": ["SCADA"]})
    cim = {"eq": {"Analog": analog, "AnalogValue": analog_value, "MeasurementValueSource": source}}

    CreateMeasurements(net, cim).create_measurements_from_analog()

    assert net.measurement["measurement_type"].tolist() == ["v"]
    assert net.measurement["value"].iloc[0] > 0
