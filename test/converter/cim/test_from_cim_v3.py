import math
import os

import numpy as np
import pandas as pd
import pytest

from pandapower.control.util.auxiliary import create_shunt_characteristic_object, create_trafo_characteristic_object
from pandapower.converter.cim.cim2pp.from_cim import from_cim
from test import test_path


@pytest.fixture(scope="module")
def fullgrid_v3():
    folder_path = os.path.join(test_path, "test_files", "example_cim")

    cgmes_files = [os.path.join(folder_path, "CGMES_v3.0_FullGrid-Merged_v3.0.2.zip")]

    return from_cim(file_list=cgmes_files, cgmes_version="3.0")


@pytest.fixture(scope="module")
def fullgrid_v3_spline():
    folder_path = os.path.join(test_path, "test_files", "example_cim")

    cgmes_files = [os.path.join(folder_path, "CGMES_v3.0_FullGrid-Merged_v3.0.2.zip")]

    net = from_cim(file_list=cgmes_files, cgmes_version="3.0")
    create_trafo_characteristic_object(net)
    create_shunt_characteristic_object(net)

    return net


# "sgen" is not part of this list because the CGMES 3.0 net contains one sgen
# (the EnergySource is converted to an sgen instead of an ext_grid).
empty_tables = [
    "xward",
    "tcsc",
    "svc",
    "storage",
    "pwl_cost",
    "poly_cost",
    "measurement",
    "asymmetric_sgen",
    "asymmetric_load",
]


@pytest.mark.parametrize("table", empty_tables)
def test_fullgrid_xward(fullgrid_v3, table):
    assert len(fullgrid_v3[table].index) == 0


def test_fullgrid_ward(fullgrid_v3):
    assert len(fullgrid_v3.ward.index) == 5
    element_0 = fullgrid_v3.ward[fullgrid_v3.ward["origin_id"] == "_61503fe7-c9e4-410f-a16e-f354a5bace22"]
    assert element_0["name"].item() == "BE-Inj-XCA_AL11"
    assert fullgrid_v3.bus.iloc[element_0["bus"].item()]["origin_id"] == "_56c26ce6-779a-47c9-a2d0-ddc7c2551ae5"
    assert element_0["ps_mw"].item() == pytest.approx(-43.816625, abs=0.000001)
    assert element_0["qs_mvar"].item() == pytest.approx(79.193778, abs=0.000001)
    assert element_0["qz_mvar"].item() == pytest.approx(0.0, abs=0.000001)
    assert element_0["pz_mw"].item() == pytest.approx(0.0, abs=0.000001)
    assert element_0["in_service"].item()
    assert element_0["origin_class"].item() == "EquivalentInjection"
    assert element_0["terminal"].item() == "_8add0faf-5960-4882-a293-a5f79aef82c3"
    assert element_0["description"].item() == "Eq_Injection"

    # most negative ps_mw/qs_mvar of the net
    element_1 = fullgrid_v3.ward[fullgrid_v3.ward["origin_id"] == "_1ebb3954-be11-4825-9dd6-4357f9715a08"]
    assert element_1["name"].item() == "BE-Inj-XWI_GY11"
    assert fullgrid_v3.bus.iloc[element_1["bus"].item()]["origin_id"] == "_876b0e1a-3cfa-4931-88b4-3e1439d04af9"
    assert element_1["ps_mw"].item() == pytest.approx(-83.037005, abs=0.000001)
    assert element_1["qs_mvar"].item() == pytest.approx(-48.603743, abs=0.000001)
    assert element_1["qz_mvar"].item() == pytest.approx(0.0, abs=0.000001)
    assert element_1["pz_mw"].item() == pytest.approx(0.0, abs=0.000001)
    assert element_1["in_service"].item()
    assert element_1["origin_class"].item() == "EquivalentInjection"
    assert element_1["terminal"].item() == "_c32d3466-e3f9-496e-83ee-f1ba90914509"
    assert element_1["description"].item() == "Eq_Injection"


def test_fullgrid_trafo3w(fullgrid_v3):
    assert len(fullgrid_v3.trafo3w.index) == 1  # TODO: test with more elements
    element_0 = fullgrid_v3.trafo3w[fullgrid_v3.trafo3w["origin_id"] == "_11265a88-de02-470f-bc4b-da2196ce9302"]
    assert element_0["name"].item() == "BE-TR3_1"
    assert None is element_0["std_type"].item()
    assert fullgrid_v3.bus.iloc[element_0["hv_bus"].item()]["origin_id"] == "_7fe13068-5ecc-4d5a-b423-9eed457c2d83"
    assert fullgrid_v3.bus.iloc[element_0["mv_bus"].item()]["origin_id"] == "_5cb80971-4471-4593-9462-84d6ec8fe185"
    assert fullgrid_v3.bus.iloc[element_0["lv_bus"].item()]["origin_id"] == "_8c1565e9-3ef8-4549-bf2b-1ebb100a2e84"
    assert element_0["sn_hv_mva"].item() == pytest.approx(650.0, abs=0.000001)
    assert element_0["sn_mv_mva"].item() == pytest.approx(650.0, abs=0.000001)
    assert element_0["sn_lv_mva"].item() == pytest.approx(650.0, abs=0.000001)
    assert element_0["vn_hv_kv"].item() == pytest.approx(380.0, abs=0.000001)
    assert element_0["vn_mv_kv"].item() == pytest.approx(220.0, abs=0.000001)
    assert element_0["vn_lv_kv"].item() == pytest.approx(21.0, abs=0.000001)
    assert element_0["vk_hv_percent"].item() == pytest.approx(15.7560924405895, abs=0.000001)
    assert element_0["vk_mv_percent"].item() == pytest.approx(17.000038713248305, abs=0.000001)
    assert element_0["vk_lv_percent"].item() == pytest.approx(16.752945398532603, abs=0.000001)
    assert element_0["vkr_hv_percent"].item() == pytest.approx(0.8394327539433621, abs=0.000001)
    assert element_0["vkr_mv_percent"].item() == pytest.approx(2.400034426828583, abs=0.000001)
    assert element_0["vkr_lv_percent"].item() == pytest.approx(2.369466354325664, abs=0.000001)
    assert element_0["pfe_kw"].item() == pytest.approx(0.0, abs=0.000001)
    assert element_0["i0_percent"].item() == pytest.approx(0.05415, abs=0.000001)
    assert element_0["shift_mv_degree"].item() == pytest.approx(0.0, abs=0.000001)
    assert element_0["shift_lv_degree"].item() == pytest.approx(0.0, abs=0.000001)
    assert element_0["tap_side"].item() == "mv"
    assert element_0["tap_neutral"].item() == 17
    assert element_0["tap_min"].item() == pytest.approx(1.0, abs=0.000001)
    assert element_0["tap_max"].item() == pytest.approx(33.0, abs=0.000001)
    assert element_0["tap_step_percent"].item() == pytest.approx(0.6250, abs=0.000001)
    assert math.isnan(element_0["tap_step_degree"].item())
    assert element_0["tap_pos"].item() == pytest.approx(17.0, abs=0.000001)
    assert not element_0["tap_at_star_point"].item()
    assert element_0["in_service"].item()
    assert element_0["origin_class"].item() == "PowerTransformer"
    assert element_0["terminal_hv"].item() == "_0dc9f108-e9be-46ce-a3e6-480b092ef022"
    assert element_0["terminal_mv"].item() == "_8f236cf1-aee0-4528-bf73-68d92cc13ef2"
    assert element_0["terminal_lv"].item() == "_d04a76b2-d483-41f4-bfcb-481b879d4c8b"
    assert element_0["PowerTransformerEnd_id_hv"].item() == "_a7f2e4ea-df87-4e6d-a300-0233fb49c6db"
    assert element_0["PowerTransformerEnd_id_mv"].item() == "_f36c63a2-23ce-4f37-a6d9-d32019c4598c"
    assert element_0["PowerTransformerEnd_id_lv"].item() == "_988c74e6-e9dd-433f-9ebd-cef3e5f5af75"
    assert element_0["tapchanger_class"].item() == "RatioTapChanger"
    assert element_0["tapchanger_id"].item() == "_094cd7e3-fc76-4fbc-a1d3-7ed5e23ce70a"
    assert element_0["vector_group"].item() == "Yyy"
    assert isinstance(element_0["id_characteristic_table"].item(), np.int64)
    assert isinstance(element_0["id_characteristic_table"].dtype, pd.Int64Dtype)
    # the zero sequence values are populated in CGMES 3.0 (they were NaN in 2.4.15)
    assert element_0["vk0_hv_percent"].item() == pytest.approx(15.756232479796706, abs=0.000001)
    assert element_0["vk0_mv_percent"].item() == pytest.approx(17.0000679239051, abs=0.000001)
    assert element_0["vk0_lv_percent"].item() == pytest.approx(16.756300610313378, abs=0.000001)
    assert element_0["vkr0_hv_percent"].item() == pytest.approx(0.0, abs=0.000001)
    assert element_0["vkr0_mv_percent"].item() == pytest.approx(0.0, abs=0.000001)
    assert element_0["vkr0_lv_percent"].item() == pytest.approx(0.0, abs=0.000001)
    assert not element_0["power_station_unit"].item()
    assert element_0["tap_dependency_table"].item()
    assert element_0["CurrentLimit.value_hv"].item() == pytest.approx(844.38, abs=0.000001)
    assert element_0["CurrentLimit.value_mv"].item() == pytest.approx(1535.22, abs=0.000001)
    assert element_0["CurrentLimit.value_lv"].item() == pytest.approx(16083.36, abs=0.000001)
    assert element_0["OperationalLimitType.limitType_hv"].item() == "patl"
    assert element_0["OperationalLimitType.limitType_mv"].item() == "patl"
    assert element_0["OperationalLimitType.limitType_lv"].item() == "patl"
    # acceptableDuration is not provided in the CGMES 3.0 net (was 10.0 in 2.4.15)
    assert math.isnan(element_0["OperationalLimitType.acceptableDuration_hv"].item())
    assert math.isnan(element_0["OperationalLimitType.acceptableDuration_mv"].item())
    assert math.isnan(element_0["OperationalLimitType.acceptableDuration_lv"].item())
    assert element_0["description"].item() == "new in 2015"


def test_fullgrid_trafo3w_spline(fullgrid_v3_spline):
    assert "trafo_characteristic_spline" in fullgrid_v3_spline
    element_0 = fullgrid_v3_spline.trafo3w[
        fullgrid_v3_spline.trafo3w["origin_id"] == "_11265a88-de02-470f-bc4b-da2196ce9302"
    ]
    cols = [
        "voltage_ratio_characteristic",
        "angle_deg_characteristic",
        "vk_hv_percent_characteristic",
        "vkr_hv_percent_characteristic",
        "vk_mv_percent_characteristic",
        "vkr_mv_percent_characteristic",
        "vk_lv_percent_characteristic",
        "vkr_lv_percent_characteristic",
    ]
    spline_row = fullgrid_v3_spline["trafo_characteristic_spline"][
        fullgrid_v3_spline["trafo_characteristic_spline"]["id_characteristic"]
        == element_0["id_characteristic_spline"].item()
    ]
    assert element_0["id_characteristic_spline"].item() == 7
    assert not spline_row.empty
    assert spline_row[cols].notna().all(axis=1).item()


def test_fullgrid_trafo(fullgrid_v3):
    assert len(fullgrid_v3.trafo.index) == 10
    element_0 = fullgrid_v3.trafo[fullgrid_v3.trafo["origin_id"] == "_592f3d0c-bd64-4bb5-b779-d873d8895d6d"] # idx=5
    assert element_0["name"].item() == "HVDC1_TR2_HVDC2"
    assert None is element_0["std_type"].item()
    assert fullgrid_v3.bus.iloc[element_0["hv_bus"].item()]["origin_id"] == "_baeaf7ca-dde1-418e-9b16-46d6d5f52b25"
    assert fullgrid_v3.bus.iloc[element_0["lv_bus"].item()]["origin_id"] == "_c2795549-c17e-4131-8575-581918c58e8c"
    assert element_0["sn_mva"].item() == pytest.approx(157.70, abs=0.000001)
    assert element_0["vn_hv_kv"].item() == pytest.approx(225.0, abs=0.000001)
    assert element_0["vn_lv_kv"].item() == pytest.approx(123.90, abs=0.000001)
    assert element_0["vk_percent"].item() == pytest.approx(12.62022123269505, abs=0.000001)
    assert element_0["vkr_percent"].item() == pytest.approx(0.0965669135802469, abs=0.000001)
    assert element_0["pfe_kw"].item() == pytest.approx(0.0, abs=0.000001)
    assert element_0["i0_percent"].item() == pytest.approx(0.0, abs=0.000001)
    assert element_0["shift_degree"].item() == pytest.approx(0.0, abs=0.000001)
    assert element_0["tap_side"].item() == "hv"
    assert element_0["tap_neutral"].item() == pytest.approx(0.0, abs=0.000001)
    assert element_0["tap_min"].item() == pytest.approx(-15.0, abs=0.000001)
    assert element_0["tap_max"].item() == pytest.approx(15.0, abs=0.000001)
    assert element_0["tap_step_percent"].item() == pytest.approx(1.250, abs=0.000001)
    assert math.isnan(element_0["tap_step_degree"].item())
    assert element_0["tap_pos"].item() == pytest.approx(-2.0, abs=0.000001)
    assert element_0["tap_changer_type"].item() == "Ratio"
    assert element_0["parallel"].item() == pytest.approx(1.0, abs=0.000001)
    assert element_0["df"].item() == pytest.approx(1.0, abs=0.000001)
    assert element_0["in_service"].item()
    assert element_0["origin_class"].item() == "PowerTransformer"
    assert element_0["terminal_hv"].item() == "_19efee65-a452-4166-a77e-c1faf80fcc01"
    assert element_0["terminal_lv"].item() == "_06c74a2d-4f1c-40de-935f-e1b7b7fe4cba"
    assert element_0["PowerTransformerEnd_id_hv"].item() == "_57a95e99-ff34-4c32-99fc-b67c237211b3"
    assert element_0["PowerTransformerEnd_id_lv"].item() == "_aad85408-765f-439d-9024-31c6c848c3a7"
    assert element_0["tapchanger_class"].item() == "RatioTapChanger"
    assert element_0["tapchanger_id"].item() == "_e908154a-63fa-4a41-a86b-440b2c26cd93"
    assert element_0["vector_group"].item() == "YNyn"
    assert isinstance(element_0["id_characteristic_table"].item(), np.int64)
    assert isinstance(element_0["id_characteristic_table"].dtype, pd.Int64Dtype)
    # the zero sequence values are populated in CGMES 3.0 (they were NaN in 2.4.15)
    assert element_0["vk0_percent"].item() == pytest.approx(17.447126762438387, abs=0.000001)
    assert element_0["vkr0_percent"].item() == pytest.approx(0.31150617283950616, abs=0.000001)
    assert math.isnan(element_0["xn_ohm"].item())
    assert not element_0["power_station_unit"].item()
    # there is no second tap changer on this transformer
    assert None is element_0["tap2_side"].item()
    assert pd.isna(element_0["tap2_neutral"].item())
    assert pd.isna(element_0["tap2_min"].item())
    assert pd.isna(element_0["tap2_max"].item())
    assert math.isnan(element_0["tap2_step_percent"].item())
    assert math.isnan(element_0["tap2_step_degree"].item())
    assert math.isnan(element_0["tap2_pos"].item())
    assert math.isnan(element_0["tap2_changer_type"].item())
    assert pd.isna(element_0["tapchanger2_class"].item())
    assert pd.isna(element_0["tapchanger2_id"].item())
    # this transformer is an on-load tap changer in CGMES 3.0 (it was not in 2.4.15)
    assert element_0["oltc"].item()
    assert element_0["tap_dependency_table"].item()
    assert element_0["CurrentLimit.value_hv"].item() == pytest.approx(413.9, abs=0.000001)
    assert element_0["CurrentLimit.value_lv"].item() == pytest.approx(734.9, abs=0.000001)
    assert element_0["OperationalLimitType.limitType_hv"].item() == "patl"
    assert element_0["OperationalLimitType.limitType_lv"].item() == "patl"
    assert math.isnan(element_0["OperationalLimitType.acceptableDuration_hv"].item())
    assert math.isnan(element_0["OperationalLimitType.acceptableDuration_lv"].item())

    element_1 = fullgrid_v3.trafo[fullgrid_v3.trafo["origin_id"] == "_ba8cca63-a7fb-4067-93f1-f475d960c559"] # idx=8
    assert element_1["name"].item() == "BE-TR2_6"
    assert None is element_1["std_type"].item()
    assert fullgrid_v3.bus.iloc[element_1["hv_bus"].item()]["origin_id"] == "_f2afe0fa-05f2-4341-9ec7-c7b903686551"
    assert fullgrid_v3.bus.iloc[element_1["lv_bus"].item()]["origin_id"] == "_2980a786-db33-46bd-9ee8-38dabcf63533"
    assert element_1["sn_mva"].item() == pytest.approx(650.0, abs=0.000001)
    assert element_1["vn_hv_kv"].item() == pytest.approx(380.0, abs=0.000001)
    assert element_1["vn_lv_kv"].item() == pytest.approx(110.0, abs=0.000001)
    assert element_1["vk_percent"].item() == pytest.approx(6.648199321225537, abs=0.000001)
    assert element_1["vkr_percent"].item() == pytest.approx(1.2188364265927978, abs=0.000001)
    assert element_1["pfe_kw"].item() == pytest.approx(0.0, abs=0.000001)
    assert element_1["i0_percent"].item() == pytest.approx(0.0, abs=0.000001)
    assert element_1["shift_degree"].item() == pytest.approx(0.0, abs=0.000001)
    assert None is element_1["tap_side"].item()
    assert pd.isna(element_1["tap_neutral"].item())
    assert pd.isna(element_1["tap_min"].item())
    assert pd.isna(element_1["tap_max"].item())
    assert math.isnan(element_1["tap_step_percent"].item())
    assert math.isnan(element_1["tap_step_degree"].item())
    assert math.isnan(element_1["tap_pos"].item())
    assert pd.isna(element_1["tap_changer_type"].item())
    assert element_1["parallel"].item() == pytest.approx(1.0, abs=0.000001)
    assert element_1["df"].item() == pytest.approx(1.0, abs=0.000001)
    assert element_1["in_service"].item()
    assert element_1["origin_class"].item() == "PowerTransformer"
    assert element_1["terminal_hv"].item() == "_58539a9c-b33c-42d9-b4ce-20111fc7eec1"
    assert element_1["terminal_lv"].item() == "_a8dd8cef-cd85-4f55-8015-ea212e461656"
    assert element_1["PowerTransformerEnd_id_hv"].item() == "_967588fe-7aac-483d-9e84-4a44c904ead0"
    assert element_1["PowerTransformerEnd_id_lv"].item() == "_19daeaf5-1b23-462e-8869-e205c314ecec"
    assert pd.isna(element_1["tapchanger_class"].item())
    assert pd.isna(element_1["tapchanger_id"].item())
    assert element_1["vector_group"].item() == "Yy"
    assert isinstance(element_1["id_characteristic_table"].item(), np.int64)
    # the zero sequence values are populated in CGMES 3.0 (they were NaN in 2.4.15)
    assert element_1["vk0_percent"].item() == pytest.approx(6.648199662043177, abs=0.000001)
    assert element_1["vkr0_percent"].item() == pytest.approx(1.2243767313019394, abs=0.000001)
    assert pd.isna(element_1["xn_ohm"].item())
    assert not element_1["power_station_unit"].item()
    assert not element_1["oltc"].item()
    assert element_1["tap_dependency_table"].item()
    assert element_1["CurrentLimit.value_hv"].item() == pytest.approx(844.38, abs=0.000001)
    assert element_1["CurrentLimit.value_lv"].item() == pytest.approx(3070.44, abs=0.000001)
    assert element_1["OperationalLimitType.limitType_hv"].item() == "patl"
    assert element_1["OperationalLimitType.limitType_lv"].item() == "patl"
    assert math.isnan(element_1["OperationalLimitType.acceptableDuration_hv"].item())
    assert math.isnan(element_1["OperationalLimitType.acceptableDuration_lv"].item())

    element_2 = fullgrid_v3.trafo[fullgrid_v3.trafo["origin_id"] == "_5614f030-c1c8-435c-8d5b-580721dce0a0"] # idx=4
    assert element_2["tap_step_degree"].item() == pytest.approx(1.990, abs=0.000001)
    assert element_2["tapchanger_class"].item() == "PhaseTapChangerLinear"
    assert element_2["tap_changer_type"].item() == "Ideal"
    assert pd.isna(element_2["id_characteristic_table"].item())
    assert not element_2["tap_dependency_table"].item()
    assert element_2["CurrentLimit.value_hv"].item() == pytest.approx(938.2, abs=0.000001)
    assert element_2["CurrentLimit.value_lv"].item() == pytest.approx(3070.44, abs=0.000001)
    assert element_2["OperationalLimitType.limitType_hv"].item() == "patl"
    assert element_2["OperationalLimitType.limitType_lv"].item() == "patl"
    assert math.isnan(element_2["OperationalLimitType.acceptableDuration_hv"].item())
    assert math.isnan(element_2["OperationalLimitType.acceptableDuration_lv"].item())

    # only transformer with a low voltage side tap changer and a 10.5 kV winding
    element_3 = fullgrid_v3.trafo[fullgrid_v3.trafo["origin_id"] == "_02b779e0-0262-47ca-aeee-434bc91f79d9"] # idx=0
    assert element_3["name"].item() == "BE-TR2_3"
    assert None is element_3["std_type"].item()
    assert fullgrid_v3.bus.iloc[element_3["hv_bus"].item()]["origin_id"] == "_d1f919a1-11e3-4e2d-b07f-4238275a71f3"
    assert fullgrid_v3.bus.iloc[element_3["lv_bus"].item()]["origin_id"] == "_c9d59e6b-7f84-431e-a521-2af97ba77125"
    assert element_3["sn_mva"].item() == pytest.approx(250.0, abs=0.000001)
    assert element_3["vn_hv_kv"].item() == pytest.approx(110.34375, abs=0.000001)
    assert element_3["vn_lv_kv"].item() == pytest.approx(10.5, abs=0.000001)
    assert element_3["vk_percent"].item() == pytest.approx(12.000000798749786, abs=0.000001)
    assert element_3["vkr_percent"].item() == pytest.approx(0.2149991967411512, abs=0.000001)
    assert element_3["pfe_kw"].item() == pytest.approx(210.9995411616211, abs=0.000001)
    assert element_3["i0_percent"].item() == pytest.approx(0.4131131902379213, abs=0.000001)
    assert element_3["vk0_percent"].item() == pytest.approx(12.000000798749786, abs=0.000001)
    assert element_3["vkr0_percent"].item() == pytest.approx(0.2149991967411512, abs=0.000001)
    assert element_3["vector_group"].item() == "Yy"
    assert element_3["shift_degree"].item() == pytest.approx(0.0, abs=0.000001)
    assert element_3["tap_side"].item() == "lv"
    assert element_3["tap_neutral"].item() == 17
    assert element_3["tap_min"].item() == pytest.approx(1.0, abs=0.000001)
    assert element_3["tap_max"].item() == pytest.approx(33.0, abs=0.000001)
    assert element_3["tap_step_percent"].item() == pytest.approx(0.8, abs=0.000001)
    assert math.isnan(element_3["tap_step_degree"].item())
    assert element_3["tap_pos"].item() == pytest.approx(21.0, abs=0.000001)
    assert element_3["tap_changer_type"].item() == "Ratio"
    assert element_3["tap_dependency_table"].item()
    assert element_3["id_characteristic_table"].item() == 6
    assert element_3["parallel"].item() == pytest.approx(1.0, abs=0.000001)
    assert element_3["df"].item() == pytest.approx(1.0, abs=0.000001)
    assert element_3["in_service"].item()
    assert not element_3["oltc"].item()
    assert not element_3["power_station_unit"].item()
    assert math.isnan(element_3["xn_ohm"].item())
    assert element_3["terminal_hv"].item() == "_b3659b6d-c8c4-48c2-a722-b317c3d1c36b"
    assert element_3["terminal_lv"].item() == "_45632379-b134-4567-89d8-d078f7024572"
    assert element_3["PowerTransformerEnd_id_hv"].item() == "_c0e4f4ed-7b61-46e5-af11-31049e6da84d"
    assert element_3["PowerTransformerEnd_id_lv"].item() == "_6f5a0eed-c57c-487b-ab33-920440d6a8fd"
    assert element_3["tapchanger_class"].item() == "RatioTapChanger"
    assert element_3["tapchanger_id"].item() == "_696bd5b2-a911-4172-9b04-65ed440d4d94"
    assert element_3["description"].item() == "This is free description"
    assert element_3["CurrentLimit.value_hv"].item() == pytest.approx(1177.29, abs=0.000001)
    assert element_3["CurrentLimit.value_lv"].item() == pytest.approx(12371.76, abs=0.000001)

    # 220 kV winding and the largest vk_percent of the net
    element_4 = fullgrid_v3.trafo[fullgrid_v3.trafo["origin_id"] == "_e40166e1-f954-4c0c-b343-bd8049d0f799"] #idx=9
    assert element_4["name"].item() == "BE-TR2_2"
    assert fullgrid_v3.bus.iloc[element_4["hv_bus"].item()]["origin_id"] == "_133a4f91-0480-444a-b15a-a5e1a1180e8d"
    assert fullgrid_v3.bus.iloc[element_4["lv_bus"].item()]["origin_id"] == "_b99f6c0d-ad5c-4676-859f-b8ce00d084d6"
    assert element_4["sn_mva"].item() == pytest.approx(650.0, abs=0.000001)
    assert element_4["vn_hv_kv"].item() == pytest.approx(220.0, abs=0.000001)
    assert element_4["vn_lv_kv"].item() == pytest.approx(110.0, abs=0.000001)
    assert element_4["vk_percent"].item() == pytest.approx(14.999999900884587, abs=0.000001)
    assert element_4["vkr_percent"].item() == pytest.approx(1.1049999999999998, abs=0.000001)
    assert element_4["vk0_percent"].item() == pytest.approx(14.999999900884587, abs=0.000001)
    assert element_4["vkr0_percent"].item() == pytest.approx(1.1049999999999998, abs=0.000001)
    assert element_4["vector_group"].item() == "Yy"
    assert element_4["tap_side"].item() == "hv"
    assert element_4["tap_neutral"].item() == 13
    assert element_4["tap_min"].item() == pytest.approx(1.0, abs=0.000001)
    assert element_4["tap_max"].item() == pytest.approx(25.0, abs=0.000001)
    assert element_4["tap_step_percent"].item() == pytest.approx(1.25, abs=0.000001)
    assert element_4["tap_pos"].item() == pytest.approx(10.0, abs=0.000001)
    assert element_4["id_characteristic_table"].item() == 1
    assert not element_4["oltc"].item()
    assert element_4["terminal_hv"].item() == "_7f45eb82-d863-4941-b88e-273f9b31e3ac"
    assert element_4["terminal_lv"].item() == "_b41eee9a-af69-4a72-9aa8-c2c2982b9e6f"
    assert element_4["tapchanger_id"].item() == "_ba0e78a4-f7d5-464c-9517-9f33f4e68c64"
    assert element_4["description"].item() == "This is T2 in the center"
    assert element_4["CurrentLimit.value_hv"].item() == pytest.approx(1535.22, abs=0.000001)
    assert element_4["CurrentLimit.value_lv"].item() == pytest.approx(3070.44, abs=0.000001)

    # largest vk0_percent and characteristic table id 0
    element_5 = fullgrid_v3.trafo[fullgrid_v3.trafo["origin_id"] == "_3d2f09f5-f2d2-4810-92ed-1b26e066a1d6"] # idx=2
    assert element_5["name"].item() == "BE HVDC TR2"
    assert fullgrid_v3.bus.iloc[element_5["hv_bus"].item()]["origin_id"] == "_8d77cc45-66ee-4786-bae7-80d17c20cb95"
    assert fullgrid_v3.bus.iloc[element_5["lv_bus"].item()]["origin_id"] == "_a906ab69-b9c1-41b3-9a12-f4b3a85f72e8"
    assert element_5["sn_mva"].item() == pytest.approx(158.0, abs=0.000001)
    assert element_5["vn_hv_kv"].item() == pytest.approx(225.0, abs=0.000001)
    assert element_5["vn_lv_kv"].item() == pytest.approx(125.0, abs=0.000001)
    assert element_5["vk_percent"].item() == pytest.approx(13.200053193451451, abs=0.000001)
    assert element_5["vkr_percent"].item() == pytest.approx(0.037451851851851854, abs=0.000001)
    assert element_5["vk0_percent"].item() == pytest.approx(20.28882037078053, abs=0.000001)
    assert element_5["vkr0_percent"].item() == pytest.approx(0.31209876543209875, abs=0.000001)
    assert element_5["vector_group"].item() == "YNyn"
    assert element_5["tap_side"].item() == "hv"
    assert element_5["tap_neutral"].item() == 11
    assert element_5["tap_min"].item() == pytest.approx(1.0, abs=0.000001)
    assert element_5["tap_max"].item() == pytest.approx(21.0, abs=0.000001)
    assert element_5["tap_step_percent"].item() == pytest.approx(1.0, abs=0.000001)
    assert element_5["tap_pos"].item() == pytest.approx(7.0, abs=0.000001)
    assert element_5["id_characteristic_table"].item() == 0
    assert element_5["oltc"].item()
    assert element_5["terminal_hv"].item() == "_025515c7-3a78-4107-ac53-501375104606"
    assert element_5["terminal_lv"].item() == "_659ac0ba-1b4b-4c08-a2f5-b3946091f293"
    assert element_5["tapchanger_id"].item() == "_1f9a05f8-46a9-49eb-9011-4fee70c7d81f"
    assert element_5["description"].item() == "BE HVDC TR2"
    assert element_5["CurrentLimit.value_hv"].item() == pytest.approx(405.4, abs=0.000001)
    assert element_5["CurrentLimit.value_lv"].item() == pytest.approx(729.8, abs=0.000001)


def test_fullgrid_trafo_symmetrical_pst(fullgrid_v3):
    element = fullgrid_v3.trafo[fullgrid_v3.trafo["origin_id"] == "_43f1888c-c495-4efc-acee-2123ba99fbb8"]
    assert len(element.index) == 1
    assert element["tapchanger_class"].item() == "PhaseTapChangerSymmetrical"
    assert element["tapchanger_id"].item() == "_ec968eed-b009-4206-a3a7-d7735a07b355"
    assert element["tap_changer_type"].item() == "Symmetrical"
    assert element["tap_side"].item() == "hv"
    assert element["tap_neutral"].item() == pytest.approx(5.0, abs=0.000001)
    assert element["tap_min"].item() == pytest.approx(1.0, abs=0.000001)
    assert element["tap_max"].item() == pytest.approx(9.0, abs=0.000001)
    assert element["tap_pos"].item() == pytest.approx(6.0, abs=0.000001)
    assert element["tap_step_percent"].item() == pytest.approx(1.25, abs=0.000001)
    assert element["tap_step_degree"].item() == pytest.approx(90.0, abs=0.000001)


def test_fullgrid_trafo_asymmetrical_pst(fullgrid_v3):
    element = fullgrid_v3.trafo[fullgrid_v3.trafo["origin_id"] == "_79419546-a3bd-4964-a49a-6d39b1c9cdc5"]
    assert len(element.index) == 1
    assert element["tapchanger_class"].item() == "PhaseTapChangerAsymmetrical"
    assert element["tapchanger_id"].item() == "_fc8ea9bc-f256-48d8-93e4-6b4dfec52dc7"
    assert element["tap_changer_type"].item() == "Ratio"
    assert element["tap_side"].item() == "hv"
    assert element["tap_neutral"].item() == pytest.approx(13.0, abs=0.000001)
    assert element["tap_min"].item() == pytest.approx(1.0, abs=0.000001)
    assert element["tap_max"].item() == pytest.approx(25.0, abs=0.000001)
    assert element["tap_pos"].item() == pytest.approx(14.0, abs=0.000001)
    assert element["tap_step_percent"].item() == pytest.approx(1.25, abs=0.000001)
    assert element["tap_step_degree"].item() == pytest.approx(90.0, abs=0.000001)


def test_fullgrid_trafo_spline(fullgrid_v3_spline):
    assert "trafo_characteristic_spline" in fullgrid_v3_spline
    element_0 = fullgrid_v3_spline.trafo[
        fullgrid_v3_spline.trafo["origin_id"] == "_ba8cca63-a7fb-4067-93f1-f475d960c559"
    ]
    cols = [
        "voltage_ratio_characteristic",
        "angle_deg_characteristic",
        "vk_percent_characteristic",
        "vkr_percent_characteristic",
    ]
    spline_row = fullgrid_v3_spline["trafo_characteristic_spline"][
        fullgrid_v3_spline["trafo_characteristic_spline"]["id_characteristic"]
        == element_0["id_characteristic_spline"].item()
    ]
    assert element_0["id_characteristic_spline"].item() == 4
    assert not spline_row.empty
    assert spline_row[cols].notna().all(axis=1).item()

    element_1 = fullgrid_v3_spline.trafo[
        fullgrid_v3_spline.trafo["origin_id"] == "_5614f030-c1c8-435c-8d5b-580721dce0a0"
    ]
    assert pd.isna(element_1["id_characteristic_spline"].item())


def test_fullgrid_switch(fullgrid_v3):
    # CGMES 3.0 uses the node-breaker model here (24 switches instead of 4)
    assert len(fullgrid_v3.switch.index) == 24
    element_0 = fullgrid_v3.switch[fullgrid_v3.switch["origin_id"] == "_e718f6c3-1859-4858-951d-ceff95c2fb1d"]
    assert fullgrid_v3.bus.iloc[element_0["bus"].item()]["origin_id"] == "_57409aea-48bd-4459-aa86-3a066b9137b1"
    assert fullgrid_v3.bus.iloc[element_0["element"].item()]["origin_id"] == "_d1f919a1-11e3-4e2d-b07f-4238275a71f3"
    assert element_0["et"].item() == "b"
    assert element_0["type"].item() == "DS"
    assert element_0["closed"].item()
    assert element_0["name"].item() == "BE_DSC_5"
    assert element_0["z_ohm"].item() == pytest.approx(0.0, abs=0.000001)
    assert element_0["in_ka"].item() == pytest.approx(0.09999, abs=0.000001)
    assert "Disconnector" == element_0["origin_class"].item()
    assert element_0["terminal_bus"].item() == "_8ffdf52f-e0f8-46c1-afc2-3343393c4888"
    assert element_0["terminal_element"].item() == "_e84ba2ff-8bac-4d71-9765-61c7633df57a"
    assert element_0["description"].item() == "BE_DSC_5"

    element_1 = fullgrid_v3.switch[fullgrid_v3.switch["origin_id"] == "_0544c491-290e-4887-a677-c6cf51c7c62e"]
    assert fullgrid_v3.bus.iloc[element_1["bus"].item()]["origin_id"] == "_5ece2949-f82e-419c-83a4-cddcf0be3216"
    assert fullgrid_v3.bus.iloc[element_1["element"].item()]["origin_id"] == "_0fb2b82a-b699-45eb-8a93-46d4e0b9d7c8"
    assert element_1["et"].item() == "b"
    assert element_1["type"].item() == "LBS"
    assert element_1["closed"].item()
    assert element_1["name"].item() == "BE_LB_1"
    assert element_1["z_ohm"].item() == pytest.approx(0.0, abs=0.000001)
    assert element_1["in_ka"].item() == pytest.approx(0.09999, abs=0.000001)
    assert "LoadBreakSwitch" == element_1["origin_class"].item()
    assert element_1["terminal_bus"].item() == "_27531589-b71f-4972-90e7-86167a4b9602"
    assert element_1["terminal_element"].item() == "_99c5d0ee-e030-4023-aa67-c27c4b5ff3fc"
    assert element_1["description"].item() == "BE_LB_1"

    element_2 = fullgrid_v3.switch[fullgrid_v3.switch["origin_id"] == "_0b0fc078-f889-46d2-bb63-35ee6c65bc0f"]
    assert fullgrid_v3.bus.iloc[element_2["bus"].item()]["origin_id"] == "_d2489a52-7225-49de-9fe0-22f1af25476d"
    assert fullgrid_v3.bus.iloc[element_2["element"].item()]["origin_id"] == "_ae7c4142-8e9a-46c5-a68d-ae5d969e5c1a"
    assert element_2["et"].item() == "b"
    assert element_2["type"].item() == "CB"
    assert element_2["closed"].item()
    assert element_2["name"].item() == "CIRCB-1230991736"
    assert element_2["z_ohm"].item() == pytest.approx(0.0, abs=0.000001)
    assert element_2["in_ka"].item() == pytest.approx(0.99999, abs=0.000001)
    assert "Breaker" == element_2["origin_class"].item()
    assert element_2["terminal_bus"].item() == "_1a06e5c6-fc61-4cdf-b023-fa8d9016eabf"
    assert element_2["terminal_element"].item() == "_f9b2f0f5-7766-415b-a37d-2d8487106d22"
    assert element_2["description"].item() == "CIRCB-1230991736"

    element_3 = fullgrid_v3.switch[fullgrid_v3.switch["origin_id"] == "_7fbf6b98-27b4-4330-8d2d-00ff2575286e"]
    assert fullgrid_v3.bus.iloc[element_3["bus"].item()]["origin_id"] == "_5ece2949-f82e-419c-83a4-cddcf0be3216"
    assert fullgrid_v3.bus.iloc[element_3["element"].item()]["origin_id"] == "_5ae0dbff-af2b-4772-a820-ab3a1900bc6f"
    assert element_3["et"].item() == "b"
    assert element_3["type"].item() == "LS"
    assert element_3["closed"].item()
    assert element_3["name"].item() == "BE_SW_1"
    assert element_3["z_ohm"].item() == pytest.approx(0.0, abs=0.000001)
    assert element_3["in_ka"].item() == pytest.approx(0.99999, abs=0.000001)
    assert "Switch" == element_3["origin_class"].item()
    assert element_3["terminal_bus"].item() == "_c9d619f4-d71d-4c2a-9eb1-497fa5f98132"
    assert element_3["terminal_element"].item() == "_37a16d83-6e29-4d0d-b8e9-bb90b89c49da"
    assert element_3["description"].item() == "BE_SW_1"


def test_fullgrid_shunt(fullgrid_v3):
    assert len(fullgrid_v3.shunt.index) == 6
    element_0 = fullgrid_v3.shunt[fullgrid_v3.shunt["origin_id"] == "_0062fda9-1883-48b8-975b-47828a371ccd"]
    assert element_0["name"].item() == "BE_S1"
    assert fullgrid_v3.bus.iloc[element_0["bus"].item()]["origin_id"] == "_79041560-a1d6-4700-a235-7161f661a00a"
    assert element_0["q_mvar"].item() == pytest.approx(-299.99530, abs=0.000001)
    assert element_0["p_mw"].item() == pytest.approx(0.0, abs=0.000001)
    assert element_0["vn_kv"].item() == pytest.approx(110.0, abs=0.000001)
    assert element_0["step"].item() == 1
    assert element_0["max_step"].item() == 1
    assert element_0["in_service"].item()
    assert element_0["origin_class"].item() == "LinearShuntCompensator"
    assert element_0["terminal"].item() == "_23854dcf-2b82-459e-8eb4-0d114fc828c0"
    assert not element_0["step_dependency_table"].item()
    assert pd.isna(element_0["id_characteristic_table"].item())
    assert element_0["description"].item() == "shunt with 4 sections"
    assert math.isnan(element_0["sVCControlMode"].item())

    # nonlinear shunt with a characteristic table and extreme p/q values
    element_1 = fullgrid_v3.shunt[fullgrid_v3.shunt["origin_id"] == "_867d778a-e83f-4a98-ab9b-60d00d411d73"]
    assert element_1["name"].item() == "BE_SHUNT_1"
    assert fullgrid_v3.bus.iloc[element_1["bus"].item()]["origin_id"] == "_849d1e5e-e6be-44db-8c04-98bccae89af2"
    assert element_1["p_mw"].item() == pytest.approx(50118.75, abs=0.000001)
    assert element_1["q_mvar"].item() == pytest.approx(-50118.75, abs=0.000001)
    assert element_1["vn_kv"].item() == pytest.approx(225.0, abs=0.000001)
    assert element_1["step"].item() == 1
    assert element_1["max_step"].item() == 1
    assert element_1["in_service"].item()
    assert element_1["origin_class"].item() == "NonlinearShuntCompensator"
    assert element_1["terminal"].item() == "_fa2d9b9b-2b79-4cf6-a7cc-a2dbb8730383"
    assert element_1["step_dependency_table"].item()
    assert element_1["id_characteristic_table"].item() == 0
    assert element_1["description"].item() == "BE_SHUNT_1"
    assert math.isnan(element_1["sVCControlMode"].item())

    # static var compensator, the only shunt with a NaN vn_kv
    element_2 = fullgrid_v3.shunt[fullgrid_v3.shunt["origin_id"] == "_e2bdd541-97c0-4781-b40d-713a7bbe2777"]
    assert element_2["name"].item() == "SVC_1"
    assert fullgrid_v3.bus.iloc[element_2["bus"].item()]["origin_id"] == "_849d1e5e-e6be-44db-8c04-98bccae89af2"
    assert element_2["p_mw"].item() == pytest.approx(0.0, abs=0.000001)
    assert element_2["q_mvar"].item() == pytest.approx(9.99, abs=0.000001)
    # TODO: converter gap for 3.0. SVC vn_kv and sVCControlMode are NaN. Check if correct
    assert math.isnan(element_2["vn_kv"].item())
    assert element_2["step"].item() == 1
    assert element_2["max_step"].item() == 1
    assert element_2["in_service"].item()
    assert element_2["origin_class"].item() == "StaticVarCompensator"
    assert element_2["terminal"].item() == "_125e8e92-2c08-46c4-a157-817f265a2082"
    assert not element_2["step_dependency_table"].item()
    assert pd.isna(element_2["id_characteristic_table"].item())
    assert element_2["description"].item() == "SVC_1"
    assert math.isnan(element_2["sVCControlMode"].item())


def test_fullgrid_shunt_characteristic_table(fullgrid_v3_spline):
    assert len(fullgrid_v3_spline["shunt_characteristic_table"].index) == 1
    element_0 = fullgrid_v3_spline["shunt_characteristic_table"].iloc[0]
    assert element_0["id_characteristic"] == 0
    assert element_0["step"] == 1
    assert element_0["q_mvar"] == pytest.approx(-50118.75, abs=0.000001)
    assert element_0["p_mw"] == pytest.approx(50118.75, abs=0.000001)

    shunt_row = fullgrid_v3_spline.shunt[
        fullgrid_v3_spline.shunt["origin_id"] == "_867d778a-e83f-4a98-ab9b-60d00d411d73"
    ]
    assert shunt_row["id_characteristic_spline"].item() == 0


def test_fullgrid_motor(fullgrid_v3):
    assert len(fullgrid_v3.motor.index) == 1
    element_0 = fullgrid_v3.motor[fullgrid_v3.motor["origin_id"] == "_12e5b86c-e552-4607-bb42-402a0eb4fffd"]
    assert element_0["name"].item() == "ASM_1"
    assert fullgrid_v3.bus.iloc[element_0["bus"].item()]["origin_id"] == "_849d1e5e-e6be-44db-8c04-98bccae89af2"
    assert element_0["pn_mech_mw"].item() == pytest.approx(0.99, abs=0.000001)
    assert element_0["loading_percent"].item() == pytest.approx(-5555.555555555556, abs=0.000001)
    assert element_0["cos_phi"].item() == pytest.approx(0.9, abs=0.000001)
    assert element_0["cos_phi_n"].item() == pytest.approx(0.9, abs=0.000001)
    assert element_0["efficiency_percent"].item() == pytest.approx(100.0, abs=0.000001)
    assert element_0["efficiency_n_percent"].item() == pytest.approx(99.99, abs=0.000001)
    assert element_0["lrc_pu"].item() == pytest.approx(0.99, abs=0.000001)
    assert element_0["vn_kv"].item() == pytest.approx(225.0, abs=0.000001)
    assert element_0["scaling"].item() == pytest.approx(1.0, abs=0.000001)
    assert element_0["in_service"].item()
    assert element_0["rx"].item() == pytest.approx(9.99, abs=0.000001)
    assert element_0["origin_class"].item() == "AsynchronousMachine"
    assert element_0["terminal"].item() == "_8ac543ac-abfb-4f9b-9381-72709bd8188e"
    assert element_0["description"].item() == "ASM_1"


def test_fullgrid_load(fullgrid_v3):  # TODO: test each load type6
    assert len(fullgrid_v3.load.index) == 6
    element_0 = fullgrid_v3.load[fullgrid_v3.load["origin_id"] == "_1ffdd306-f4cb-4779-bd95-562a23d140d5"]
    assert element_0["name"].item() == "BE_CL_1"
    assert fullgrid_v3.bus.iloc[element_0["bus"].item()]["origin_id"] == "_994f164c-430a-4188-86c1-0a05cec9a038"
    assert element_0["p_mw"].item() == pytest.approx(0.010, abs=0.000001)
    assert element_0["q_mvar"].item() == pytest.approx(0.010, abs=0.000001)
    assert math.isnan(element_0["sn_mva"].item())
    assert element_0["scaling"].item() == pytest.approx(1.0, abs=0.000001)
    assert element_0["in_service"].item()
    assert element_0["origin_class"].item() == "ConformLoad"
    assert element_0["terminal"].item() == "_d3101b41-2d49-43ee-95b7-d60c445a55cc"
    assert element_0["description"].item() == "BE_CL_1"
    assert element_0["const_z_p_percent"].item() == pytest.approx(0.0, abs=0.000001)
    assert element_0["const_i_p_percent"].item() == pytest.approx(0.0, abs=0.000001)
    assert element_0["const_z_q_percent"].item() == pytest.approx(0.0, abs=0.000001)
    assert element_0["const_i_q_percent"].item() == pytest.approx(0.0, abs=0.000001)

    # EnergyConsumer with the largest pq values
    element_1 = fullgrid_v3.load[fullgrid_v3.load["origin_id"] == "_af1d683b-e581-4b1a-8e80-2b854283f636"]
    assert element_1["name"].item() == "BE-Load_1"
    assert fullgrid_v3.bus.iloc[element_1["bus"].item()]["origin_id"] == "_994f164c-430a-4188-86c1-0a05cec9a038"
    assert element_1["p_mw"].item() == pytest.approx(200.0, abs=0.000001)
    assert element_1["q_mvar"].item() == pytest.approx(90.0, abs=0.000001)
    assert math.isnan(element_1["sn_mva"].item())
    assert element_1["scaling"].item() == pytest.approx(1.0, abs=0.000001)
    assert element_1["in_service"].item()
    assert element_1["origin_class"].item() == "EnergyConsumer"
    assert element_1["terminal"].item() == "_ce8698bf-251b-4488-9712-ef00202026a8"
    assert element_1["description"].item() == "Electrabel"

    element_2 = fullgrid_v3.load[fullgrid_v3.load["origin_id"] == "_d39f53ad-fd81-4496-b688-7fbf3ca8379f"]
    assert element_2["name"].item() == "BE_NC_1"
    assert fullgrid_v3.bus.iloc[element_2["bus"].item()]["origin_id"] == "_994f164c-430a-4188-86c1-0a05cec9a038"
    assert element_2["p_mw"].item() == pytest.approx(9.99, abs=0.000001)
    assert element_2["q_mvar"].item() == pytest.approx(0.99, abs=0.000001)
    assert element_2["in_service"].item()
    assert element_2["origin_class"].item() == "NonConformLoad"
    assert element_2["terminal"].item() == "_49aa21f8-8463-4b00-b93d-960ae7dd2811"
    assert element_2["description"].item() == "BE_NC_1"

    element_3 = fullgrid_v3.load[fullgrid_v3.load["origin_id"] == "_9ec9e1bb-295b-4347-8ddc-d384119681f8"]
    assert element_3["name"].item() == "ST_SUPPLY_1"
    assert fullgrid_v3.bus.iloc[element_3["bus"].item()]["origin_id"] == "_849d1e5e-e6be-44db-8c04-98bccae89af2"
    assert element_3["p_mw"].item() == pytest.approx(0.0, abs=0.000001)
    assert element_3["q_mvar"].item() == pytest.approx(0.0, abs=0.000001)
    assert element_3["in_service"].item()
    assert element_3["origin_class"].item() == "StationSupply"
    assert element_3["terminal"].item() == "_85f20ec0-c6d5-4006-8b49-031de3899693"
    assert element_3["description"].item() == "ST_SUPPLY_1"


def test_fullgrid_line_geodata(fullgrid_v3):
    assert "geo" in fullgrid_v3.line.columns
    assert len(fullgrid_v3.line.loc[fullgrid_v3.line.geo.notna()].index) == 0
    assert "diagram" not in fullgrid_v3.line.columns


def test_fullgrid_line(fullgrid_v3):
    assert len(fullgrid_v3.line.index) == 11
    element_0 = fullgrid_v3.line[fullgrid_v3.line["origin_id"] == "_abb15d78-cccb-4d2a-8e8d-a4b45a5a35a8"]
    assert element_0["name"].item() == "BE-Line_7"
    assert fullgrid_v3.bus.iloc[element_0["from_bus"].item()]["origin_id"] == "_97226393-e1b3-46e0-a7c3-9e97f3b6cc5b"
    assert fullgrid_v3.bus.iloc[element_0["to_bus"].item()]["origin_id"] == "_efc034b8-2e9e-45e8-a693-ae080c0171b6"
    assert element_0["length_km"].item() == pytest.approx(23.0, abs=0.000001)
    assert element_0["r_ohm_per_km"].item() == pytest.approx(0.19999999999999998, abs=0.000001)
    assert element_0["x_ohm_per_km"].item() == pytest.approx(3.0, abs=0.000001)
    assert element_0["c_nf_per_km"].item() == pytest.approx(3.0000014794808827, abs=0.000001)
    assert element_0["g_us_per_km"].item() == pytest.approx(2.5, abs=0.000001)
    assert element_0["max_i_ka"].item() == pytest.approx(1.0620, abs=0.000001)
    assert element_0["df"].item() == pytest.approx(1.0, abs=0.000001)
    assert element_0["parallel"].item() == pytest.approx(1.0, abs=0.000001)
    assert element_0["in_service"].item()
    assert element_0["origin_class"].item() == "ACLineSegment"
    assert element_0["terminal_from"].item() == "_d1bd4ca1-5868-4513-909e-c9157477036c"
    assert element_0["terminal_to"].item() == "_82597a1a-4990-4232-9b1a-f5cec51fddb2"
    # the zero sequence values are populated in CGMES 3.0 (they were NaN in 2.4.15)
    assert element_0["r0_ohm_per_km"].item() == pytest.approx(0.6, abs=0.000001)
    assert element_0["x0_ohm_per_km"].item() == pytest.approx(9.0, abs=0.000001)
    assert element_0["c0_nf_per_km"].item() == pytest.approx(4.000006585827934, abs=0.000001)
    assert element_0["g0_us_per_km"].item() == pytest.approx(2.5, abs=0.000001)
    assert element_0["endtemp_degree"].item() == pytest.approx(160.0, abs=0.000001)
    assert element_0["description"].item() == "10T-AT-DE-000061"
    assert element_0["EquipmentContainer_id"].item() == "_644d62b8-56f9-4e31-a09d-e2fef25f4a92"

    element_1 = fullgrid_v3.line[fullgrid_v3.line["origin_id"] == "_09ad7fd9-f141-4939-8faa-c6c71e920200"]
    assert element_1["max_i_ka"].item() == pytest.approx(0.18, abs=0.000001)

    # largest max_i_ka and zero capacitance
    element_2 = fullgrid_v3.line[fullgrid_v3.line["origin_id"] == "_2939d1e5-abf0-4494-bc07-6d6b88de49a4"]
    assert element_2["name"].item() == "L1230542419"
    assert fullgrid_v3.bus.iloc[element_2["from_bus"].item()]["origin_id"] == "_849d1e5e-e6be-44db-8c04-98bccae89af2"
    assert fullgrid_v3.bus.iloc[element_2["to_bus"].item()]["origin_id"] == "_42e15ef0-928f-455b-accd-06e7cb0d0391"
    assert element_2["length_km"].item() == pytest.approx(1.0, abs=0.000001)
    assert element_2["r_ohm_per_km"].item() == pytest.approx(0.1, abs=0.000001)
    assert element_2["x_ohm_per_km"].item() == pytest.approx(0.3, abs=0.000001)
    assert element_2["c_nf_per_km"].item() == pytest.approx(0.0, abs=0.000001)
    assert element_2["g_us_per_km"].item() == pytest.approx(0.0, abs=0.000001)
    assert element_2["r0_ohm_per_km"].item() == pytest.approx(0.3, abs=0.000001)
    assert element_2["x0_ohm_per_km"].item() == pytest.approx(0.9, abs=0.000001)
    assert element_2["c0_nf_per_km"].item() == pytest.approx(0.0, abs=0.000001)
    assert element_2["g0_us_per_km"].item() == pytest.approx(0.0, abs=0.000001)
    assert element_2["max_i_ka"].item() == pytest.approx(180.0, abs=0.000001)
    assert element_2["in_service"].item()
    assert element_2["origin_class"].item() == "ACLineSegment"
    assert element_2["description"].item() == "L1230542419"
    assert element_2["terminal_from"].item() == "_df276256-6f23-4ec4-8f8a-774bc1b4d407"
    assert element_2["terminal_to"].item() == "_6b8d843e-5770-404a-a606-e1f2f5a1b610"
    assert element_2["EquipmentContainer_id"].item() == "_80dd229f-7a63-4deb-945c-5b9a4764adf7"

    # largest c_nf_per_km and smallest r_ohm_per_km
    element_3 = fullgrid_v3.line[fullgrid_v3.line["origin_id"] == "_4520f8f3-0b52-4a34-b916-d199dc1dae95"]
    assert element_3["name"].item() == "BE-Line_3"
    assert fullgrid_v3.bus.iloc[element_3["from_bus"].item()]["origin_id"] == "_ae7c4142-8e9a-46c5-a68d-ae5d969e5c1a"
    assert fullgrid_v3.bus.iloc[element_3["to_bus"].item()]["origin_id"] == "_56c26ce6-779a-47c9-a2d0-ddc7c2551ae5"
    assert element_3["length_km"].item() == pytest.approx(30.0, abs=0.000001)
    assert element_3["r_ohm_per_km"].item() == pytest.approx(0.035, abs=0.000001)
    assert element_3["x_ohm_per_km"].item() == pytest.approx(0.4, abs=0.000001)
    assert element_3["c_nf_per_km"].item() == pytest.approx(15.900003228061921, abs=0.000001)
    assert element_3["g_us_per_km"].item() == pytest.approx(2.0, abs=0.000001)
    assert element_3["r0_ohm_per_km"].item() == pytest.approx(0.105, abs=0.000001)
    assert element_3["x0_ohm_per_km"].item() == pytest.approx(1.2, abs=0.000001)
    assert element_3["c0_nf_per_km"].item() == pytest.approx(3.0999987608848585, abs=0.000001)
    assert element_3["g0_us_per_km"].item() == pytest.approx(2.0, abs=0.000001)
    assert element_3["max_i_ka"].item() == pytest.approx(1.2339000000000002, abs=0.000001)
    assert element_3["in_service"].item()
    assert element_3["description"].item() == "10T-AT-DE-00008Y"
    assert element_3["terminal_from"].item() == "_12c81581-5bb7-4e28-9318-74f36bcdc9fb"
    assert element_3["terminal_to"].item() == "_1f281a59-6fd9-43b5-a726-524fdb702854"
    assert element_3["EquipmentContainer_id"].item() == "_39581b86-8427-46bc-95de-f67009da09be"


def test_fullgrid_impedance(fullgrid_v3):
    assert len(fullgrid_v3.impedance.index) == 2  # EquivalentBranch and a SeriesCompensator
    element_0 = fullgrid_v3.impedance[fullgrid_v3.impedance["origin_id"] == "_968715b5-f03c-4202-8d66-0304be724ddf"]
    assert element_0["name"].item() == "BE_SC_1"
    assert fullgrid_v3.bus.iloc[element_0["from_bus"].item()]["origin_id"] == "_0fb2b82a-b699-45eb-8a93-46d4e0b9d7c8"
    assert fullgrid_v3.bus.iloc[element_0["to_bus"].item()]["origin_id"] == "_994f164c-430a-4188-86c1-0a05cec9a038"
    assert element_0["rft_pu"].item() == pytest.approx(8.181818181818182e-05, abs=0.000001)
    assert element_0["xft_pu"].item() == pytest.approx(8.181818181818182e-05, abs=0.000001)
    assert element_0["rtf_pu"].item() == pytest.approx(8.181818181818182e-05, abs=0.000001)
    assert element_0["xtf_pu"].item() == pytest.approx(8.181818181818182e-05, abs=0.000001)
    assert element_0["sn_mva"].item() == pytest.approx(1.0, abs=0.000001)
    assert element_0["in_service"].item()
    assert element_0["origin_class"].item() == "SeriesCompensator"
    assert element_0["terminal_from"].item() == "_80b3660a-6dd4-40d0-80be-7df2dc3b7db8"
    assert element_0["terminal_to"].item() == "_09c73520-69d4-45ef-a4db-0624af71fe02"
    # the zero sequence values are populated in CGMES 3.0 (they were NaN in 2.4.15)
    assert element_0["rft0_pu"].item() == pytest.approx(0.00016446280991735536, abs=0.000001)
    assert element_0["xft0_pu"].item() == pytest.approx(0.00016446280991735536, abs=0.000001)
    assert element_0["rtf0_pu"].item() == pytest.approx(0.00016446280991735536, abs=0.000001)
    assert element_0["xtf0_pu"].item() == pytest.approx(0.00016446280991735536, abs=0.000001)
    assert element_0["gf_pu"].item() == pytest.approx(0.0, abs=0.000001)
    assert element_0["bf_pu"].item() == pytest.approx(0.0, abs=0.000001)
    assert element_0["gt_pu"].item() == pytest.approx(0.0, abs=0.000001)
    assert element_0["bt_pu"].item() == pytest.approx(0.0, abs=0.000001)
    assert element_0["description"].item() == "BE_SC_1"

    # EquivalentBranch with much smaller impedances than the SeriesCompensator
    element_1 = fullgrid_v3.impedance[fullgrid_v3.impedance["origin_id"] == "_bc4a546e-839a-45e1-9008-509fdedec38a"]
    assert element_1["name"].item() == "EQ_BR_1"
    assert fullgrid_v3.bus.iloc[element_1["from_bus"].item()]["origin_id"] == "_849d1e5e-e6be-44db-8c04-98bccae89af2"
    assert fullgrid_v3.bus.iloc[element_1["to_bus"].item()]["origin_id"] == "_bea678e0-7b4d-4185-993d-5e34b2a113e9"
    assert element_1["rft_pu"].item() == pytest.approx(1.9555555555555554e-05, abs=0.000001)
    assert element_1["xft_pu"].item() == pytest.approx(1.9555555555555554e-05, abs=0.000001)
    assert element_1["rtf_pu"].item() == pytest.approx(1.9555555555555554e-05, abs=0.000001)
    assert element_1["xtf_pu"].item() == pytest.approx(1.9555555555555554e-05, abs=0.000001)
    assert element_1["rft0_pu"].item() == pytest.approx(1.9555555555555554e-05, abs=0.000001)
    assert element_1["xft0_pu"].item() == pytest.approx(1.9555555555555554e-05, abs=0.000001)
    assert element_1["rtf0_pu"].item() == pytest.approx(1.9555555555555554e-05, abs=0.000001)
    assert element_1["xtf0_pu"].item() == pytest.approx(1.9555555555555554e-05, abs=0.000001)
    assert element_1["gf_pu"].item() == pytest.approx(0.0, abs=0.000001)
    assert element_1["bf_pu"].item() == pytest.approx(0.0, abs=0.000001)
    assert element_1["gt_pu"].item() == pytest.approx(0.0, abs=0.000001)
    assert element_1["bt_pu"].item() == pytest.approx(0.0, abs=0.000001)
    assert element_1["sn_mva"].item() == pytest.approx(1.0, abs=0.000001)
    assert element_1["in_service"].item()
    assert element_1["origin_class"].item() == "EquivalentBranch"
    assert element_1["description"].item() == "EQ_BR_1"
    assert element_1["terminal_from"].item() == "_2c8ee2b2-260e-4c33-b9e1-e10787860a20"
    assert element_1["terminal_to"].item() == "_7182b03c-2864-4f5b-8287-6f5bee6721a3"


def test_fullgrid_gen(fullgrid_v3):
    assert len(fullgrid_v3.gen.index) == 8
    element_0 = fullgrid_v3.gen[fullgrid_v3.gen["origin_id"] == "_05b42ccb-5843-40d7-9b68-5cd6b0a8be2e"]
    assert element_0["name"].item() == "BE-G5"
    assert fullgrid_v3.bus.iloc[element_0["bus"].item()]["origin_id"] == "_38912491-185e-4869-8e8d-61dc9cc0a7f6"
    assert element_0["p_mw"].item() == pytest.approx(118.0, abs=0.000001)
    assert element_0["vm_pu"].item() == pytest.approx(1.04700, abs=0.000001)
    assert element_0["sn_mva"].item() == pytest.approx(300.0, abs=0.000001)
    assert element_0["min_q_mvar"].item() == pytest.approx(-200.0, abs=0.000001)
    assert element_0["max_q_mvar"].item() == pytest.approx(200.0, abs=0.000001)
    assert element_0["scaling"].item() == pytest.approx(1.0, abs=0.000001)
    assert not element_0["slack"].item()
    assert element_0["in_service"].item()
    assert math.isnan(element_0["slack_weight"].item())
    assert element_0["type"].item() == "Nuclear"
    assert element_0["origin_class"].item() == "SynchronousMachine"
    assert element_0["terminal"].item() == "_ff3d16a7-77d9-4f86-945a-b1b8fee995fb"
    assert element_0["min_p_mw"].item() == pytest.approx(50.0, abs=0.000001)
    assert element_0["max_p_mw"].item() == 200
    assert element_0["vn_kv"].item() == pytest.approx(21.0, abs=0.000001)

    assert element_0["rdss_ohm"].item() == pytest.approx(0.0, abs=0.000001)
    assert element_0["xdss_pu"].item() == pytest.approx(0.17, abs=0.000001)
    assert element_0["cos_phi"].item() == pytest.approx(0.850, abs=0.000001)
    assert element_0["pg_percent"].item() == pytest.approx(0.0, abs=0.000001)
    assert element_0["reactive_capability_curve"].item()
    assert element_0["id_q_capability_characteristic"].item() == 0
    assert element_0["curve_style"].item() == "straightLineYValues"

    # the only slack generator
    element_1 = fullgrid_v3.gen[fullgrid_v3.gen["origin_id"] == "_62a4d7b2-acca-4726-8d47-a85afbcf0642"]
    assert element_1["name"].item() == "BE-G1"
    assert fullgrid_v3.bus.iloc[element_1["bus"].item()]["origin_id"] == "_c9d59e6b-7f84-431e-a521-2af97ba77125"
    assert element_1["p_mw"].item() == pytest.approx(90.0, abs=0.000001)
    assert element_1["vm_pu"].item() == pytest.approx(1.050, abs=0.000001)
    assert element_1["sn_mva"].item() == pytest.approx(300.0, abs=0.000001)
    assert element_1["max_q_mvar"].item() == pytest.approx(200.0, abs=0.000001)
    assert element_1["min_q_mvar"].item() == pytest.approx(-200.0, abs=0.000001)
    assert element_1["scaling"].item() == pytest.approx(1.0, abs=0.000001)
    assert element_1["slack"].item()
    assert element_1["slack_weight"].item() == pytest.approx(1.0, abs=0.000001)
    assert element_1["in_service"].item()
    assert element_1["type"].item() == "GeneratingUnit"
    assert element_1["origin_class"].item() == "SynchronousMachine"
    assert element_1["terminal"].item() == "_5331ff9a-14e7-4c10-9b85-0f5cc1dddab4"
    assert element_1["description"].item() == "Machine"
    assert element_1["min_p_mw"].item() == pytest.approx(50.0, abs=0.000001)
    assert element_1["max_p_mw"].item() == pytest.approx(200.0, abs=0.000001)
    assert element_1["vn_kv"].item() == pytest.approx(10.5, abs=0.000001)
    assert element_1["xdss_pu"].item() == pytest.approx(0.171, abs=0.000001)
    assert element_1["rdss_ohm"].item() == pytest.approx(0.0, abs=0.000001)
    assert element_1["cos_phi"].item() == pytest.approx(0.85, abs=0.000001)
    assert element_1["pg_percent"].item() == pytest.approx(0.0, abs=0.000001)
    assert element_1["reactive_capability_curve"].item()
    assert element_1["id_q_capability_characteristic"].item() == 0
    assert element_1["curve_style"].item() == "straightLineYValues"

    # ExternalNetworkInjection with a partially filled set of generator columns
    element_2 = fullgrid_v3.gen[fullgrid_v3.gen["origin_id"] == "_ed9f5001-2b84-49a5-9b00-2c9b0591eb06"]
    assert element_2["name"].item() == "EX_NET_INJ_1"
    assert element_2["type"].item() is None
    assert fullgrid_v3.bus.iloc[element_2["bus"].item()]["origin_id"] == "_849d1e5e-e6be-44db-8c04-98bccae89af2"
    assert element_2["p_mw"].item() == pytest.approx(19.99, abs=0.000001)
    assert element_2["vm_pu"].item() == pytest.approx(1.002222, abs=0.000001)
    assert math.isnan(element_2["sn_mva"].item())
    assert element_2["max_q_mvar"].item() == pytest.approx(99.99, abs=0.000001)
    assert element_2["min_q_mvar"].item() == pytest.approx(9.99, abs=0.000001)
    assert element_2["scaling"].item() == pytest.approx(1.0, abs=0.000001)
    assert not element_2["slack"].item()
    assert math.isnan(element_2["slack_weight"].item())
    assert element_2["in_service"].item()
    assert element_2["origin_class"].item() == "ExternalNetworkInjection"
    assert element_2["terminal"].item() == "_37e90dfb-9d6c-4233-a4fd-6f4c2c909ecd"
    assert element_2["description"].item() == "EX_NET_INJ_1"
    assert element_2["min_p_mw"].item() == pytest.approx(9.99, abs=0.000001)
    assert element_2["max_p_mw"].item() == pytest.approx(99.99, abs=0.000001)
    assert element_2["vn_kv"].item() == pytest.approx(225.0, abs=0.000001)
    assert math.isnan(element_2["xdss_pu"].item())
    assert math.isnan(element_2["rdss_ohm"].item())
    assert math.isnan(element_2["cos_phi"].item())
    assert math.isnan(element_2["pg_percent"].item())
    assert not element_2["reactive_capability_curve"].item()
    assert pd.isna(element_2["id_q_capability_characteristic"].item())
    assert math.isnan(element_2["curve_style"].item())


def test_full_grid_q_capability_table(fullgrid_v3):
    capa_df = pd.DataFrame(
        {
            "id_q_capability_curve": {0: 0, 1: 0, 2: 0},
            "p_mw": {0: 50.0, 1: 200.0, 2: 100.0},
            "q_min_mvar": {0: -200.0, 1: -200.0, 2: -200.0},
            "q_max_mvar": {0: 200.0, 1: 200.0, 2: 200.0},
        }
    )
    pd.testing.assert_frame_equal(fullgrid_v3["q_capability_curve_table"], capa_df, atol=1e-5)


def test_fullgrid_q_capability_characteristic(fullgrid_v3):
    assert len(fullgrid_v3["q_capability_characteristic"].index) == 1
    element_0 = fullgrid_v3["q_capability_characteristic"].iloc[0]
    assert element_0["id_q_capability_curve"] == 0

    q_max = element_0["q_max_characteristic"]
    np.testing.assert_array_equal(q_max.x_vals, np.array([50.0, 200.0, 100.0]))
    np.testing.assert_array_equal(q_max.y_vals, np.array([200.0, 200.0, 200.0]))
    assert q_max.index == 1

    q_min = element_0["q_min_characteristic"]
    np.testing.assert_array_equal(q_min.x_vals, np.array([50.0, 200.0, 100.0]))
    np.testing.assert_array_equal(q_min.y_vals, np.array([-200.0, -200.0, -200.0]))
    assert q_min.index == 0


def test_fullgrid_ext_grid(fullgrid_v3):
    # CGMES 3.0 FullGrid has no ext_grid: the EnergySource is converted to an sgen
    # and the ExternalNetworkInjection to a gen (EX_NET_INJ_1).
    assert len(fullgrid_v3.ext_grid.index) == 0


def test_fullgrid_sgen(fullgrid_v3):
    assert len(fullgrid_v3.sgen.index) == 1
    element_0 = fullgrid_v3.sgen[fullgrid_v3.sgen["origin_id"] == "_fb139144-102f-486d-9d47-c78f7ad784fa"]
    assert element_0["name"].item() == "ES_1"
    assert fullgrid_v3.bus.iloc[element_0["bus"].item()]["origin_id"] == "_849d1e5e-e6be-44db-8c04-98bccae89af2"
    assert element_0["p_mw"].item() == pytest.approx(9.99, abs=0.000001)
    assert element_0["q_mvar"].item() == pytest.approx(0.99, abs=0.000001)
    assert math.isnan(element_0["sn_mva"].item())
    assert element_0["scaling"].item() == pytest.approx(1.0, abs=0.000001)
    assert math.isnan(element_0["max_p_mw"].item())
    assert math.isnan(element_0["min_q_mvar"].item())
    assert math.isnan(element_0["k"].item())
    assert math.isnan(element_0["rx"].item())
    assert element_0["in_service"].item()
    assert pd.isna(element_0["type"].item())
    assert element_0["current_source"].item()
    assert element_0["generator_type"].item() == "current_source"
    assert math.isnan(element_0["lrc_pu"].item())
    assert element_0["origin_id"].item() == "_fb139144-102f-486d-9d47-c78f7ad784fa"
    assert element_0["origin_class"].item() == "EnergySource"
    assert element_0["terminal"].item() == "_d259a2ef-04ff-4790-ac13-b4c48f8e92c2"
    assert element_0["description"].item() == "ES_1"
    assert pd.isna(element_0["RegulatingControl.mode"].item())
    assert math.isnan(element_0["RegulatingControl.targetValue"].item())
    assert math.isnan(element_0["referencePriority"].item())
    assert pd.isna(element_0["vn_kv"].item())
    assert math.isnan(element_0["rdss_ohm"].item())
    assert math.isnan(element_0["xdss_pu"].item())
    assert pd.isna(element_0["RegulatingControl.enabled"].item())


def test_fullgrid_dcline(fullgrid_v3):
    assert len(fullgrid_v3.dcline.index) == 2
    element_0 = fullgrid_v3.dcline[fullgrid_v3.dcline["origin_id"] == "_2710bbc2-79d7-44eb-821c-7f5390d1f0df"]
    assert element_0["name"].item() == "LDC-1230531185"
    assert element_0["description"].item() == "LDC-1230531185"
    assert fullgrid_v3.bus.iloc[element_0["from_bus"].item()]["origin_id"] == "_ee9fd077-8248-4bf4-a8d5-0844a5539a14"
    assert fullgrid_v3.bus.iloc[element_0["to_bus"].item()]["origin_id"] == "_c2795549-c17e-4131-8575-581918c58e8c"
    assert element_0["p_mw"].item() == pytest.approx(100.0, abs=0.000001)
    assert element_0["loss_percent"].item() == pytest.approx(0.0, abs=0.000001)
    assert element_0["loss_mw"].item() == pytest.approx(50.0, abs=0.000001)
    assert element_0["vm_from_pu"].item() == pytest.approx(0.9709443099273607, abs=0.000001)
    assert element_0["vm_to_pu"].item() == pytest.approx(1.0653753026634383, abs=0.000001)
    assert math.isnan(element_0["max_p_mw"].item())
    assert math.isnan(element_0["min_q_from_mvar"].item())
    assert math.isnan(element_0["min_q_to_mvar"].item())
    assert math.isnan(element_0["max_q_from_mvar"].item())
    assert math.isnan(element_0["max_q_to_mvar"].item())
    assert element_0["in_service"].item()
    assert element_0["origin_class"].item() == "DCLineSegment"
    assert element_0["terminal_from"].item() == "_4dd077d5-c166-4699-baeb-2220f706002b"
    assert element_0["terminal_to"].item() == "_11f04fbd-68fa-40f4-90c8-895443fc13b8"

    element_1 = fullgrid_v3.dcline[fullgrid_v3.dcline["origin_id"] == "_9d5adc7a-b895-45b4-a6a6-738bfbda0422"]
    assert element_1["name"].item() == "LDC-1230816355"
    assert element_1["description"].item() == "LDC-1230816355"
    assert fullgrid_v3.bus.iloc[element_1["from_bus"].item()]["origin_id"] == "_a0101413-5457-41e0-9630-6d98ea6a8bf3"
    assert fullgrid_v3.bus.iloc[element_1["to_bus"].item()]["origin_id"] == "_a906ab69-b9c1-41b3-9a12-f4b3a85f72e8"
    assert element_1["p_mw"].item() == pytest.approx(120.0, abs=0.000001)
    assert element_1["loss_percent"].item() == pytest.approx(0.0, abs=0.000001)
    assert element_1["loss_mw"].item() == pytest.approx(0.0, abs=0.000001)
    assert element_1["vm_from_pu"].item() == pytest.approx(1.0, abs=0.000001)
    assert element_1["vm_to_pu"].item() == pytest.approx(1.0, abs=0.000001)
    assert element_1["in_service"].item()
    assert element_1["origin_class"].item() == "DCLineSegment"
    assert element_1["terminal_from"].item() == "_92843ea6-287e-4704-9a1e-b7d78e89a05b"
    assert element_1["terminal_to"].item() == "_1eb0ff0f-da46-48de-afac-443fb5dde198"


def test_fullgrid_controller(fullgrid_v3):
    assert len(fullgrid_v3.controller.index) == 4
    # CGMES 3.0 creates DiscreteTapControl objects (matched by element_index);
    # the TrafoController-specific fields of the 2.4.15 test do not exist here.
    for _, obj in fullgrid_v3.controller.iterrows():
        if (
            obj.object.matching_params.get("element_index")
            == fullgrid_v3.trafo[fullgrid_v3.trafo["origin_id"] == "_43f1888c-c495-4efc-acee-2123ba99fbb8"].index[0]
        ):
            assert obj["in_service"]
            assert obj["order"] == pytest.approx(0.0, abs=0.000001)
            assert obj["level"] == 0
            assert obj["initial_run"]
            assert not obj["recycle"].get("bus_pq")
            assert not obj["recycle"].get("gen")
            assert obj["recycle"].get("trafo")
            assert obj.object.element == "trafo"
            assert obj.object.element_index == 3
            assert obj.object.side == "lv"
            assert obj.object.tap_max == pytest.approx(9.0, abs=0.000001)
            assert obj.object.tap_min == pytest.approx(1.0, abs=0.000001)
            assert obj.object.tap_neutral == pytest.approx(5.0, abs=0.000001)
            assert obj.object.tap_pos == pytest.approx(6.0, abs=0.000001)
            assert obj.object.tap_side_coeff == 1
            assert obj.object.tap_sign == 1
            assert obj.object.tap_step_degree == pytest.approx(90.0, abs=0.000001)
            assert obj.object.tap_step_percent == pytest.approx(1.25, abs=0.000001)
            assert obj.object.tol == pytest.approx(0.3181818181818182, abs=0.000001)
            assert obj.object.vm_delta_pu == pytest.approx(0.32443181818181815, abs=0.000001)
            assert math.isnan(obj.object.vm_lower_pu)
            assert math.isnan(obj.object.vm_upper_pu)
            assert None is obj.object.vm_set_pu
        if (
            obj.object.matching_params.get("element_index")
            == fullgrid_v3.trafo[fullgrid_v3.trafo["origin_id"] == "_5614f030-c1c8-435c-8d5b-580721dce0a0"].index[0]
        ):
            assert obj["in_service"]
            assert obj["order"] == pytest.approx(0.0, abs=0.000001)
            assert obj["level"] == 0
            assert obj["initial_run"]
            assert not obj["recycle"].get("bus_pq")
            assert not obj["recycle"].get("gen")
            assert obj["recycle"].get("trafo")
            assert obj.object.element == "trafo"
            assert obj.object.element_index == 4
            assert obj.object.side == "lv"
            assert obj.object.tap_max == pytest.approx(9.0, abs=0.000001)
            assert obj.object.tap_min == pytest.approx(1.0, abs=0.000001)
            assert obj.object.tap_neutral == pytest.approx(5.0, abs=0.000001)
            assert obj.object.tap_pos == pytest.approx(6.0, abs=0.000001)
            assert obj.object.tap_side_coeff == 1
            assert obj.object.tap_sign == 1
            assert obj.object.tap_step_degree == pytest.approx(1.99, abs=0.000001)
            assert math.isnan(obj.object.tap_step_percent)
            assert obj.object.tol == pytest.approx(0.3181818181818182, abs=0.000001)
            assert math.isnan(obj.object.vm_delta_pu)
            assert math.isnan(obj.object.vm_lower_pu)
            assert math.isnan(obj.object.vm_upper_pu)
            assert None is obj.object.vm_set_pu
        if (
            obj.object.matching_params.get("element_index")
            == fullgrid_v3.trafo[fullgrid_v3.trafo["origin_id"] == "_79419546-a3bd-4964-a49a-6d39b1c9cdc5"].index[0]
        ):
            assert obj["in_service"]
            assert obj["order"] == pytest.approx(0.0, abs=0.000001)
            assert obj["level"] == 0
            assert obj["initial_run"]
            assert not obj["recycle"].get("bus_pq")
            assert not obj["recycle"].get("gen")
            assert obj["recycle"].get("trafo")
            assert obj.object.element == "trafo"
            assert obj.object.element_index == 6
            assert obj.object.side == "lv"
            assert obj.object.tap_max == pytest.approx(25.0, abs=0.000001)
            assert obj.object.tap_min == pytest.approx(1.0, abs=0.000001)
            assert obj.object.tap_neutral == pytest.approx(13.0, abs=0.000001)
            assert obj.object.tap_pos == pytest.approx(14.0, abs=0.000001)
            assert obj.object.tap_side_coeff == 1
            assert obj.object.tap_sign == 1
            assert obj.object.tap_step_degree == pytest.approx(90.0, abs=0.000001)
            assert obj.object.tap_step_percent == pytest.approx(1.25, abs=0.000001)
            assert obj.object.tol == pytest.approx(0.3181818181818182, abs=0.000001)
            assert obj.object.vm_delta_pu == pytest.approx(0.32443181818181815, abs=0.000001)
            assert math.isnan(obj.object.vm_lower_pu)
            assert math.isnan(obj.object.vm_upper_pu)
            assert None is obj.object.vm_set_pu
        if (
            obj.object.matching_params.get("element_index")
            == fullgrid_v3.trafo[fullgrid_v3.trafo["origin_id"] == "_e40166e1-f954-4c0c-b343-bd8049d0f799"].index[0]
        ):
            assert not obj["in_service"]
            assert obj["order"] == pytest.approx(0.0, abs=0.000001)
            assert obj["level"] == 0
            assert obj["initial_run"]
            assert not obj["recycle"].get("bus_pq")
            assert not obj["recycle"].get("gen")
            assert obj["recycle"].get("trafo")
            assert obj.object.element == "trafo"
            assert obj.object.element_index == 9
            assert obj.object.side == "lv"
            assert obj.object.tap_max == pytest.approx(25.0, abs=0.000001)
            assert obj.object.tap_min == pytest.approx(1.0, abs=0.000001)
            assert obj.object.tap_neutral == pytest.approx(13.0, abs=0.000001)
            assert obj.object.tap_pos == pytest.approx(10.0, abs=0.000001)
            assert obj.object.tap_side_coeff == 1
            assert obj.object.tap_sign == 1
            assert math.isnan(obj.object.tap_step_degree)
            assert obj.object.tap_step_percent == pytest.approx(1.25, abs=0.000001)
            assert obj.object.tol == pytest.approx(0.004545454545454545, abs=0.000001)
            assert obj.object.vm_delta_pu == pytest.approx(0.010795454545454546, abs=0.000001)
            assert math.isnan(obj.object.vm_lower_pu)
            assert math.isnan(obj.object.vm_upper_pu)
            assert None is obj.object.vm_set_pu


def test_fullgrid_trafo_characteristic_table(fullgrid_v3):
    assert len(fullgrid_v3.trafo_characteristic_table.index) == 8

    element_4 = fullgrid_v3.trafo_characteristic_table[fullgrid_v3.trafo_characteristic_table["id_characteristic"] == 4]
    assert element_4["step"].item() == 1
    assert element_4["voltage_ratio"].item() == pytest.approx(9.99, abs=0.000001)
    assert element_4["angle_deg"].item() == pytest.approx(0.99, abs=0.000001)
    assert element_4["vk_percent"].item() == pytest.approx(7.312354, abs=0.000001)
    assert element_4["vkr_percent"].item() == pytest.approx(1.340598, abs=0.000001)
    assert math.isnan(element_4["vkr_hv_percent"].item())
    assert math.isnan(element_4["vk_hv_percent"].item())

    # three-winding table row with hv/mv/lv values instead of vk_percent/vkr_percent
    element_7 = fullgrid_v3.trafo_characteristic_table[fullgrid_v3.trafo_characteristic_table["id_characteristic"] == 7]
    assert element_7["step"].item() == 5
    assert element_7["voltage_ratio"].item() == pytest.approx(0.99, abs=0.000001)
    assert element_7["angle_deg"].item() == pytest.approx(0.0, abs=0.000001)
    assert math.isnan(element_7["vk_percent"].item())
    assert math.isnan(element_7["vkr_percent"].item())
    assert element_7["vkr_hv_percent"].item() == pytest.approx(0.882889, abs=0.000001)
    assert element_7["vkr_mv_percent"].item() == pytest.approx(2.443491, abs=0.000001)
    assert element_7["vkr_lv_percent"].item() == pytest.approx(2.369466, abs=0.000001)
    assert element_7["vk_hv_percent"].item() == pytest.approx(16.555423, abs=0.000001)
    assert element_7["vk_mv_percent"].item() == pytest.approx(17.796465, abs=0.000001)
    assert element_7["vk_lv_percent"].item() == pytest.approx(16.752945, abs=0.000001)


def test_fullgrid_bus_geodata(fullgrid_v3):
    assert "geo" in fullgrid_v3.bus.columns
    assert len(fullgrid_v3.bus.loc[fullgrid_v3.bus.geo.notna()].index) == 0
    assert "diagram" not in fullgrid_v3.bus.columns


def test_fullgrid_bus(fullgrid_v3):
    # CGMES 3.0 uses the node-breaker model (48 buses) with ConnectivityNode
    # origin_class and "eq"/"eq_bd" origin_profile instead of TopologicalNode/"tp".
    assert len(fullgrid_v3.bus.index) == 48
    element_0 = fullgrid_v3.bus[fullgrid_v3.bus["origin_id"] == "_849d1e5e-e6be-44db-8c04-98bccae89af2"]
    assert element_0["name"].item() == "BE-Busbar_2"
    assert element_0["vn_kv"].item() == pytest.approx(225.00000, abs=0.000001)
    assert element_0["type"].item() == "b"
    assert element_0["zone"].item() == "Anvers"
    assert element_0["in_service"].item()
    assert element_0["origin_class"].item() == "ConnectivityNode"
    assert element_0["origin_profile"].item() == "eq"
    assert element_0["cim_topnode"].item() == "_6710b466-00d6-4556-b436-985eb08f7dd0"
    assert element_0["ConnectivityNodeContainer_id"].item() == "_088cc5b3-3e56-4f27-a947-3d47fca8411b"
    assert element_0["Substation_id"].item() == "_df88f91c-abfe-4889-a2ac-153c9cb5fc79"
    assert element_0["GeographicalRegion_id"].item() == "_3d562a25-011b-4d19-8922-ea098646e4e5"
    assert element_0["GeographicalRegion_name"].item() == "BE"
    assert element_0["SubGeographicalRegion_id"].item() == "_307db028-99ce-4e87-8f7c-90c676c357fa"
    assert element_0["SubGeographicalRegion_name"].item() == "ELIA-Anvers"
    assert element_0["Busbar_id"].item() == "_7251f462-c9a8-4f25-9a5d-f1941000e482"
    assert element_0["Busbar_name"].item() == "BE-Busbar_2"
    assert element_0["description"].item() == "BBRUS_21; this is UCTE code"

    element_1 = fullgrid_v3.bus[fullgrid_v3.bus["origin_id"] == "_97226393-e1b3-46e0-a7c3-9e97f3b6cc5b"]
    assert element_1["origin_profile"].item() == "eq_bd"
    # TODO: converter gap for 3.0. boundary (eq_bd) bus vn_kv is NaN. Check if correct
    assert math.isnan(element_1["vn_kv"].item())
    assert math.isnan(element_1["zone"].item())
    assert math.isnan(element_1["Substation_id"].item())
    assert math.isnan(element_1["description"].item())
    assert element_1["cim_topnode"].item() == "_d282a4f2-fc06-4e2b-94d8-d5472ba7db8b"

    element_2 = fullgrid_v3.bus[fullgrid_v3.bus["origin_id"] == "_5cb80971-4471-4593-9462-84d6ec8fe185"]
    assert element_2["zone"].item() == "PP_Brussels"
    assert pd.isna(element_2["geo"].item())
    assert element_2["cim_topnode"].item() == "_eaa3e478-b1a8-4ff7-b385-83bfe5a934f6"
    assert element_2["ConnectivityNodeContainer_id"].item() == "_fc17ffb1-a69f-4d00-b956-3c1b89cfe195"
    assert element_2["Substation_id"].item() == "_340df1ba-3619-4aa1-9373-da9e7385e660"
    assert element_2["description"].item() == "BGENT_21; UCTE code"
    assert element_2["Busbar_id"].item() == "_36c16739-2e6d-4634-a3ce-23862d705a6d"
    assert element_2["Busbar_name"].item() == "BE-Busbar_3"
    assert element_2["GeographicalRegion_id"].item() == "_3d562a25-011b-4d19-8922-ea098646e4e5"
    assert element_2["GeographicalRegion_name"].item() == "BE"
    assert element_2["SubGeographicalRegion_id"].item() == "_6df55e8a-9028-4292-bf5e-33cfb9eb3430"
    assert element_2["SubGeographicalRegion_name"].item() == "ELIA-Brussels"

    element_3 = fullgrid_v3.bus[fullgrid_v3.bus["origin_id"] == "_d2489a52-7225-49de-9fe0-22f1af25476d"]
    assert element_3["name"].item() == "BE-Busbar_1"
    assert element_3["vn_kv"].item() == pytest.approx(380.0, abs=0.000001)
    assert element_3["type"].item() == "b"
    assert element_3["zone"].item() == "PP_Brussels"
    assert element_3["in_service"].item()
    assert element_3["origin_class"].item() == "ConnectivityNode"
    assert element_3["origin_profile"].item() == "eq"
    assert element_3["cim_topnode"].item() == "_4bee3ced-e8f9-42ac-acbc-d762adb5308b"
    assert element_3["ConnectivityNodeContainer_id"].item() == "_c11624ec-1172-4d8a-9e26-6b924f573115"
    assert element_3["Substation_id"].item() == "_340df1ba-3619-4aa1-9373-da9e7385e660"
    assert element_3["description"].item() == "BGENT_11; old UCTE code"
    assert element_3["Busbar_id"].item() == "_9b225755-08c3-472e-b1fa-9a9be48fec3d"
    assert element_3["Busbar_name"].item() == "BE-Busbar_1"
    assert element_3["GeographicalRegion_name"].item() == "BE"
    assert element_3["SubGeographicalRegion_name"].item() == "ELIA-Brussels"

    element_4 = fullgrid_v3.bus[fullgrid_v3.bus["origin_id"] == "_c9d59e6b-7f84-431e-a521-2af97ba77125"]
    assert element_4["name"].item() == "BE-Busbar_4"
    assert element_4["vn_kv"].item() == pytest.approx(10.5, abs=0.000001)
    assert element_4["type"].item() == "b"
    assert element_4["zone"].item() == "PP_Brussels"
    assert element_4["in_service"].item()
    assert element_4["origin_class"].item() == "ConnectivityNode"
    assert element_4["origin_profile"].item() == "eq"
    assert element_4["cim_topnode"].item() == "_34777fdd-896d-4653-bcac-e065743e3741"
    assert element_4["ConnectivityNodeContainer_id"].item() == "_0204058a-8b7e-4a89-82e9-0960280b47ef"
    assert element_4["Substation_id"].item() == "_340df1ba-3619-4aa1-9373-da9e7385e660"
    assert element_4["description"].item() == "BGENT_71; This is the old UCTE code from UCTE DEF"
    assert element_4["Busbar_id"].item() == "_d044b1fa-5ec4-43b6-96f9-99afba975573"
    assert element_4["Busbar_name"].item() == "BE-Busbar_4"
    assert element_4["GeographicalRegion_name"].item() == "BE"
    assert element_4["SubGeographicalRegion_name"].item() == "ELIA-Brussels"


def test_fullgrid_cgmes3_lines(fullgrid_v3):
    # issue #3322: ACLineSegments get Equipment.inService as cim:Equipment in the SSH profile
    assert len(fullgrid_v3.line.index) == 11
    assert fullgrid_v3.line["in_service"].notna().all()
    assert fullgrid_v3.line["in_service"].all()


def test_fullgrid_cgmes3_dclines(fullgrid_v3):
    # issue #3322: DCLineSegments get Equipment.inService as cim:Equipment in the SSH profile
    assert len(fullgrid_v3.dcline.index) == 2
    assert fullgrid_v3.dcline["in_service"].notna().all()
    assert fullgrid_v3.dcline["in_service"].all()

    element_0 = fullgrid_v3.dcline[fullgrid_v3.dcline["origin_id"] == "_2710bbc2-79d7-44eb-821c-7f5390d1f0df"]
    assert element_0["name"].item() == "LDC-1230531185"
    assert element_0["description"].item() == "LDC-1230531185"
    assert fullgrid_v3.bus.iloc[element_0["from_bus"].item()]["origin_id"] == "_ee9fd077-8248-4bf4-a8d5-0844a5539a14"
    assert fullgrid_v3.bus.iloc[element_0["to_bus"].item()]["origin_id"] == "_c2795549-c17e-4131-8575-581918c58e8c"
    assert element_0["p_mw"].item() == pytest.approx(100.0, abs=0.000001)
    assert element_0["loss_percent"].item() == pytest.approx(0.0, abs=0.000001)
    assert element_0["loss_mw"].item() == pytest.approx(50.0, abs=0.000001)
    assert element_0["vm_from_pu"].item() == pytest.approx(0.9709443099273607, abs=0.000001)
    assert element_0["vm_to_pu"].item() == pytest.approx(1.0653753026634383, abs=0.000001)
    assert element_0["in_service"].item()
    assert element_0["origin_class"].item() == "DCLineSegment"
    assert element_0["terminal_from"].item() == "_4dd077d5-c166-4699-baeb-2220f706002b"
    assert element_0["terminal_to"].item() == "_11f04fbd-68fa-40f4-90c8-895443fc13b8"

    element_1 = fullgrid_v3.dcline[fullgrid_v3.dcline["origin_id"] == "_9d5adc7a-b895-45b4-a6a6-738bfbda0422"]
    assert element_1["name"].item() == "LDC-1230816355"
    assert fullgrid_v3.bus.iloc[element_1["from_bus"].item()]["origin_id"] == "_a0101413-5457-41e0-9630-6d98ea6a8bf3"
    assert fullgrid_v3.bus.iloc[element_1["to_bus"].item()]["origin_id"] == "_a906ab69-b9c1-41b3-9a12-f4b3a85f72e8"
    assert element_1["p_mw"].item() == pytest.approx(120.0, abs=0.000001)
    assert element_1["loss_mw"].item() == pytest.approx(0.0, abs=0.000001)
    assert element_1["vm_from_pu"].item() == pytest.approx(1.0, abs=0.000001)
    assert element_1["vm_to_pu"].item() == pytest.approx(1.0, abs=0.000001)
    assert element_1["in_service"].item()


if __name__ == "__main__":
    pytest.main([__file__, "-xs"])
