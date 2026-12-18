import numpy as np
from pandapower.test.shortcircuit.sce_tests.cyme.get_cyme_results import (get_cyme_sc_iec_df, get_cyme_sc_df,
                                                                          validate_sc_calculation)
import pandapower as pp
from pandapower.shortcircuit import calc_sc
import pandas as pd
import os
import warnings

warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    message="Downcasting object dtype arrays.*"
)
warnings.filterwarnings(
    "ignore",
    message="Casting complex values to real discards the imaginary part"
)

faults = ["LLL", "LL", "LLG", "LG"]
vector_groups_pp = {
    # "YNyn0": {"vector_group": "YNyn", "shift_degree": 0},
    # "Yyn0": {"vector_group": "Yyn", "shift_degree": 0},
    "Dyn1": {"vector_group": "Dyn", "shift_degree": 30},
    "Dd0": {"vector_group": "Dd", "shift_degree": 0},
    "Yd1": {"vector_group": "Yd", "shift_degree": 30}
}

def create_df_for_iec_sc_comparison(pp_path, cyme_path):
    # specify parameters and cases to compare
    cyme_col = {"LLL": "IEC_LLL_Ik", "LL": "IEC_LL_Ik", "LLG": "IEC_LLG_Ik", "LG": "IEC_LG_Ik"}
    imp = {"rk0_ohm": "R0ohm", "xk0_ohm": "X0ohm", "rk1_ohm": "R1ohm",
           "xk1_ohm": "X1ohm", "rk2_ohm": "R2ohm", "xk2_ohm": "X2ohm"}
    scenarios = [("max", 10, "max_10perc_tol"), ("max", 6, "max_6perc_tol"), ("min", 10, "min")]

    norm = lambda s: s.astype(str).str.upper().str.strip().str.replace(" ", "_", regex=False)

    # pandapower short circuit calculation for all cases
    net = pp.from_json(pp_path)
    net.line.endtemp_degree = 20  # has to be same as line operating temperature in CYME


    # fixes mismatches for ynyn vector group:
    # ToDo: validate this!
    # def complex_z(z, xr):
    #     r = z / np.sqrt(1 + xr ** 2)
    #     return r + 1j * r * xr
    #
    # z_ps = complex_z(3, 9999)
    # z_pm = complex_z(5.7, 9999)
    # z_sm = complex_z(3.3, 9999)
    #
    # z_m = (z_pm + z_sm - z_ps) / 2
    #
    # net.trafo.vk0_percent = abs(z_ps)
    # net.trafo.vkr0_percent = z_ps.real
    # net.trafo.mag0_percent = abs(z_m) / abs(z_ps)
    # net.trafo.mag0_rx = z_m.real / z_m.imag
    # z_p = (z_ps + z_pm - z_sm) / 2
    # net.trafo.si0_hv_partial = (z_p / z_ps).real

    pp_rows = []

    vg_cases = vector_groups_pp if not net.trafo.empty else {"no_trafo": {}}

    for vg_name, vg_parameters in vg_cases.items():

        for parameter, value in vg_parameters.items():
            net.trafo[parameter] = value

        for case, tol, cyme_case in scenarios:
            for fault in faults:

                calc_sc(
                    net, fault=fault, branch_results=True,
                    case=case, lv_tol_percent=tol,
                    iec_c_factors=True
                )

                r = net.res_bus_sc
                icols = [
                            c for c in ("ikss_a_ka", "ikss_b_ka", "ikss_c_ka")
                            if c in r.columns
                        ] or ["ikss_ka"]

                pp_rows.append(pd.DataFrame({
                    "bus_name": net.bus.name,
                    "case": cyme_case,
                    "vector_group": vg_name,
                    "fault": fault,
                    "quantity": "ikss_ka",
                    "pp": r[icols].max(axis=1).values,
                }))

                if fault == "LLL":
                    z = r[list(imp)].reset_index(drop=True)
                    z["bus_name"] = net.bus.name.to_numpy()
                    z["case"] = cyme_case
                    z["fault"] = fault
                    z["vector_group"] = vg_name

                    pp_rows.append(z.melt(
                        id_vars=["bus_name", "case", "fault", "vector_group"],
                        var_name="quantity",
                        value_name="pp"
                    ))
    pp_all = pd.concat(pp_rows, ignore_index=True)
    pp_all.bus_name = pp_all.bus_name.str.upper()
    if not pp_all.bus_name.str.contains('BUS').any():
        pp_all["bus_name"] = "BUS_" + pp_all["bus_name"].astype(str).str.removeprefix("BUS_")

    # CYME results
    df_cyme = get_cyme_sc_iec_df(cyme_path)
    df_cyme["bus_name"] = norm(df_cyme["bus"])

    cyme_currents = (df_cyme[["bus_name", "case", "vector_group", *cyme_col.values()]]
                     .melt(id_vars=["bus_name", "case", "vector_group"], var_name="c", value_name="cyme")
                     .assign(fault=lambda d: d["c"].map({v: k for k, v in cyme_col.items()}),
                             quantity="ikss_ka")
                     .drop(columns="c"))
    cyme_impedance = (df_cyme.rename(columns={v: k for k, v in imp.items()})[["bus_name", "case", "vector_group", *imp]]
                      .melt(id_vars=["bus_name", "case", "vector_group"], var_name="quantity", value_name="cyme")
                      .assign(fault="LLL"))
    cyme_all = pd.concat([cyme_currents, cyme_impedance], ignore_index=True)

    return pp_all, cyme_all


def compare_pp_cyme_iec_sc(pp_path, cyme_path):
    pp_all, cyme_all = create_df_for_iec_sc_comparison(pp_path, cyme_path)
    # comparison
    result = pp_all.merge(cyme_all, on=["bus_name", "case", "vector_group", "fault", "quantity"], validate="one_to_one")
    assert len(result) > 0, "0 results – check bus/case names"
    result["delta_abs"] = result["pp"] - result["cyme"]
    result["delta_pct"] = np.abs(np.round(100 * result["delta_abs"] / result["cyme"], 5))

    TOL_PCT = {"i": 1e-2, "r": 1e-2, "x": 1e-2}
    TOL_ABS = {"i": 5e-5, "r": 5e-5, "x": 5e-5}

    key = result["quantity"].str[0]
    result["matching"] = ((result["delta_pct"] <= key.map(TOL_PCT)) | (result["delta_abs"].abs() <= key.map(TOL_ABS)))

    if result["matching"].all():
        print("All results are OK")
    else:
        print(f"{(~result['matching']).sum()} results have a deviation higher than the allowed tolerance")

    return result


def create_df_for_sc_comparison(pp_path, cyme_path):
    # specify parameters and cases to compare
    BRANCH_CURRENTS = ["ikss_a_from_ka", "ikss_a_to_ka", "ikss_b_from_ka", "ikss_b_to_ka",
             "ikss_c_from_ka", "ikss_c_to_ka", "ikss_a_from_degree", "ikss_a_to_degree",
             "ikss_b_from_degree", "ikss_b_to_degree", "ikss_c_from_degree", "ikss_c_to_degree"]
    BUS_VOLTAGES = ["vm_a_pu", "vm_b_pu", "vm_c_pu", "va_a_degree", "va_b_degree", "va_c_degree"]
    CYME_LINE_COL = {"IA": "ikss_a_from_ka", "IB": "ikss_b_from_ka", "IC": "ikss_c_from_ka",
                     "IAout": "ikss_a_to_ka", "IBout": "ikss_b_to_ka", "ICout": "ikss_c_to_ka",
                     "IAngleA": "ikss_a_from_degree", "IAngleB": "ikss_b_from_degree", "IAngleC": "ikss_c_from_degree",
                     "IAngleAout": "ikss_a_to_degree", "IAngleBout": "ikss_b_to_degree",
                     "IAngleCout": "ikss_c_to_degree"}
    CYME_BUS_COL = {"VpuA": "vm_a_pu", "VpuB": "vm_b_pu", "VpuC": "vm_c_pu",
                    "PH-AngleAinput": "va_a_degree", "PH-AngleBinput": "va_b_degree", "PH-AngleCinput": "va_c_degree"}
    SCENARIOS = [
        ("max", 10, "max", 0.0, 0.0),
        ("max", 10, "max_Z5", 5.0, 5.0),
        ("min", 10, "min", 0.0, 0.0),
        ("min", 10, "min_Z5", 5.0, 5.0)
    ]

    norm = lambda s: s.astype(str).str.upper().str.strip().str.replace(" ", "_", regex=False)

    # check faulty bus in CYME
    sc, _, _ = validate_sc_calculation(cyme_path, iec=False)
    fault_bus_cyme = sc.GetValue("ShuntFault.FaultLocation.DeviceNumber")

    # pandapower short circuit calculation for all cases
    fault_bus = int(fault_bus_cyme.split("_")[1])
    net = pp.from_json(pp_path)
    print(f"pandapower fault location: {net.bus.loc[fault_bus, 'name']}")
    net.line.endtemp_degree = 20  # has to be same as line operating temperature in CYME
    net.line.c0_nf_per_km = 1e-6  # important for non-standard SC calculation
    # net.trafo["shift_degree"] = - net.trafo["shift_degree"]  # different conversion in CYME

    # fixes mismatches for ynyn vector group:
    # ToDo: validate this!
    # def complex_z(z, xr):
    #     r = z / np.sqrt(1 + xr ** 2)
    #     return r + 1j * r * xr
    #
    # z_ps = complex_z(3, 9999)
    # z_pm = complex_z(5.7, 9999)
    # z_sm = complex_z(3.3, 9999)
    #
    # z_m = (z_pm + z_sm - z_ps) / 2
    #
    # net.trafo.vk0_percent = abs(z_ps)
    # net.trafo.vkr0_percent = z_ps.real
    # net.trafo.mag0_percent = abs(z_m) / abs(z_ps)
    # net.trafo.mag0_rx = z_m.real / z_m.imag
    # z_p = (z_ps + z_pm - z_sm) / 2
    # net.trafo.si0_hv_partial = (z_p / z_ps).real

    pp_rows = []
    pp_rows_bus = []

    vg_cases = vector_groups_pp if not net.trafo.empty else {"no_trafo": {}}

    for vg_name, vg_parameters in vg_cases.items():

        for parameter, value in vg_parameters.items():
            net.trafo[parameter] = value

        for case, tol, cyme_case, r_fault, x_fault in SCENARIOS:
            for fault in faults:
                calc_sc(net, fault_bus=fault_bus, fault=fault, branch_results=True, case=case, lv_tol_percent=tol,
                        r_fault_ohm=r_fault, x_fault_ohm=x_fault, iec_c_factors=False)

                # Branch currents
                part = net.res_line_sc[BRANCH_CURRENTS].copy()
                part.index = net.line.name.to_numpy()
                part = (part.rename_axis("line_name").reset_index().melt(id_vars="line_name", var_name="quantity",
                                                                         value_name="pp"))

                part["case"] = cyme_case
                part["vector_group"] = vg_name
                part["fault"] = fault
                part["r_fault_ohm"] = r_fault
                part["x_fault_ohm"] = x_fault

                pp_rows.append(part)

                # Bus voltages
                part_bus = net.res_bus_sc[BUS_VOLTAGES].copy()
                part_bus.index = net.bus.loc[part_bus.index, "name"].to_numpy()
                part_bus = (part_bus.rename_axis("bus_name").reset_index().melt(id_vars="bus_name", var_name="quantity",
                                                                                value_name="pp"))

                part_bus["case"] = cyme_case
                part_bus["vector_group"] = vg_name
                part_bus["fault"] = fault
                part_bus["r_fault_ohm"] = r_fault
                part_bus["x_fault_ohm"] = x_fault

                pp_rows_bus.append(part_bus)

    # Branch Currents DataFrame
    pp_all = pd.concat(pp_rows, ignore_index=True)
    pp_all["line_name"] = norm(pp_all["line_name"])

    if not pp_all.line_name.str.contains("LINE").any():
        pp_all["line_name"] = "LINE_" + pp_all["line_name"]

    # Bus Voltages DataFrame
    pp_all_bus = pd.concat(pp_rows_bus, ignore_index=True)
    pp_all_bus["bus_name"] = norm(pp_all_bus["bus_name"])

    if not pp_all_bus.bus_name.str.contains("BUS").any():
        pp_all_bus["bus_name"] = "BUS_" + pp_all_bus["bus_name"]

    # CYME results
    df_cyme, df_cyme_bus = get_cyme_sc_df(cyme_path)
    df_cyme = df_cyme.copy()
    df_cyme_bus = df_cyme_bus.copy()

    # Normalize pandapower bus names
    bus_names = norm(net.bus["name"])

    if not bus_names.str.contains("BUS").any():
        bus_names = "BUS_" + bus_names

    # Map nominal line-to-line voltages
    vn_kv_map = pd.Series(
        net.bus["vn_kv"].to_numpy(),
        index=bus_names.to_numpy()
    )

    # Normalize CYME bus names
    df_cyme_bus["bus_name"] = norm(df_cyme_bus["bus"])

    df_cyme_bus["vn_kv"] = df_cyme_bus["bus_name"].map(vn_kv_map)

    # Check for missing nominal voltages
    if df_cyme_bus["vn_kv"].isna().any():
        missing = df_cyme_bus.loc[
            df_cyme_bus["vn_kv"].isna(), "bus_name"
        ].unique()

        raise ValueError(f"Missing nominal voltages: {missing}")

    # Convert CYME line-to-neutral voltages to per unit
    v_base_ln_kv = df_cyme_bus["vn_kv"] / np.sqrt(3)

    for phase in ("A", "B", "C"):
        df_cyme_bus[f"Vpu{phase}"] = (
                df_cyme_bus[f"VLN{phase}"] / v_base_ln_kv
        )

    I_ZERO_TOL = 1e-2  # A
    V_ZERO_TOL = 1e-5  # p.u.

    # Branch currents
    for phase in ["A", "B", "C"]:
        for side in ["", "out"]:
            mag = f"I{phase}{side}"
            angle = f"IAngle{phase}{side}"

            mask = df_cyme[mag].abs() < I_ZERO_TOL
            df_cyme.loc[mask, angle] = 0.0

    # Bus voltages
    for phase in ["A", "B", "C"]:
        mag = f"Vpu{phase}"
        angle = f"PH-Angle{phase}input"

        mask = df_cyme_bus[mag].abs() <= V_ZERO_TOL
        df_cyme_bus.loc[mask, angle] = 0.0

    # Branch currents
    df_cyme["line_name"] = norm(df_cyme["section"])
    cyme_all = (df_cyme.rename(columns={"fault_type": "fault", **CYME_LINE_COL})
                [["line_name", "case", "vector_group", "fault", *CYME_LINE_COL.values()]].melt(id_vars=["line_name", "case", "vector_group", "fault"],
                                                                               var_name="quantity", value_name="cyme"))

    # Convert A to kA
    mask = cyme_all["quantity"].str.endswith("_ka")
    cyme_all.loc[mask, "cyme"] /= 1000

    # Bus voltages
    df_cyme_bus["bus_name"] = norm(df_cyme_bus["bus"])
    cyme_all_bus = (df_cyme_bus.rename(columns={"fault_type": "fault", **CYME_BUS_COL})
                    [["bus_name", "case", "vector_group","fault", *CYME_BUS_COL.values()]].melt(id_vars=["bus_name", "case","vector_group", "fault"],
                                                                                 var_name="quantity",
                                                                                 value_name="cyme"))

    return pp_all, cyme_all, pp_all_bus, cyme_all_bus


def compare_pp_cyme_sc(pp_path, cyme_path):
    pp_all, cyme_all, pp_all_bus, cyme_all_bus = create_df_for_sc_comparison(pp_path, cyme_path)

    def compare_results(pp_df, cyme_df, element_col):
        merge_cols = [element_col, "case", "vector_group", "fault", "quantity"]
        result = pp_df.merge(cyme_df, on=merge_cols, validate="one_to_one")
        assert len(result) > 0, "0 results – check element/case names"

        TOL_PCT = {"i": 1e-2, "v": 1e-2}
        TOL_ABS = {"i": 5e-5, "v": 5e-5, "angle": 1e-2}

        is_angle = result["quantity"].str.endswith("_degree")
        result["delta_abs"] = result["pp"] - result["cyme"]

        # Normalize angle differences to [-180, 180)
        result.loc[is_angle, "delta_abs"] = ((result.loc[is_angle, "delta_abs"] + 180) % 360) - 180

        result["delta_pct"] = np.nan
        mask = ~is_angle & result["cyme"].ne(0)
        result.loc[mask, "delta_pct"] = np.abs(100 * result.loc[mask, "delta_abs"] / result.loc[mask, "cyme"])
        key = result["quantity"].str[0].copy()
        key.loc[is_angle] = "angle"
        result["matching"] = ((result["delta_pct"] <= key.map(TOL_PCT)) | (result["delta_abs"].abs() <= key.map(TOL_ABS)))

        return result

    # comparison
    result = compare_results(pp_all, cyme_all, "line_name")
    result_bus = compare_results(pp_all_bus, cyme_all_bus, "bus_name")

    for name, df in [("Branch currents", result), ("Bus voltages", result_bus)]:
        if df["matching"].all():
            print(f"{name}: All results are OK")
        else:
            print(
                f"{name}: {(~df['matching']).sum()} of {len(df)} results have a deviation higher than the allowed tolerance")

    return result, result_bus


##
if __name__ == "__main__":
    ## test series 1
    bus = 20  # 4 or 20
    GRID_DIR = os.path.join(os.path.dirname(pp.__file__), "test", "shortcircuit", "sce_tests", "test_grids", "sce2027")
    NET_PATH = os.path.join(GRID_DIR, f"{bus}_bus_grid.json")
    CYME_PATH = os.path.join(GRID_DIR, f"sce_{bus}_bus.zsxst")

    # IEC
    result_iec = compare_pp_cyme_iec_sc(NET_PATH, CYME_PATH)

    # non-standard
    result, result_bus = compare_pp_cyme_sc(NET_PATH, CYME_PATH)
    result_failed = result.loc[~result["matching"]]
    result_bus_failed = result_bus.loc[~result_bus["matching"]]

    ## test series 2
    top = 'meshed'  # 'radial' or 'meshed'
    GRID_DIR = os.path.join(os.path.dirname(pp.__file__), "test", "shortcircuit", "sce_tests", "test_grids", "sce2027")
    NET_PATH = os.path.join(GRID_DIR, f"5_bus_grid_{top}.json")
    CYME_PATH = os.path.join(GRID_DIR, f"sce_5_bus_{top}.zsxst")

    # IEC
    result_iec = compare_pp_cyme_iec_sc(NET_PATH, CYME_PATH)
    result_iec_failed = result_iec.loc[~result_iec["matching"]]

    # non-standard
    result, result_bus = compare_pp_cyme_sc(NET_PATH, CYME_PATH)
    result_failed = result.loc[~result["matching"]]
    result_bus_failed = result_bus.loc[~result_bus["matching"]]

    ## 20 bus
    GRID_DIR = os.path.join(os.path.dirname(pp.__file__), "test", "shortcircuit", "sce_tests", "test_grids", "sce2027")
    NET_PATH = os.path.join(GRID_DIR, f"20_bus_grid_trafo.json")
    CYME_PATH = os.path.join(GRID_DIR, f"sce_20_bus_trafo.zsxst")

    # IEC
    result_iec = compare_pp_cyme_iec_sc(NET_PATH, CYME_PATH)
    result_iec_failed = result_iec.loc[~result_iec["matching"]]

    # non-standard
    result, result_bus = compare_pp_cyme_sc(NET_PATH, CYME_PATH)
    result_failed = result.loc[~result["matching"]]
    result_bus_failed = result_bus.loc[~result_bus["matching"]]

##

