import numpy as np
from pandapower.test.shortcircuit.sce_tests.cyme.get_cyme_results import get_cyme_sc_iec_df, get_cyme_sc_df, validate_sc_calculation
import pandapower as pp
from pandapower.shortcircuit import calc_sc
import pandas as pd
import os
from openpyxl.utils import get_column_letter
from openpyxl.styles import Font, Border, Side
from pandapower.test.shortcircuit.sce_tests.cyme.readme_excel import get_readme_iec, get_readme_ff


GRID_DIR = os.path.join(os.path.dirname(pp.__file__),"test", "shortcircuit", "sce_tests", "test_grids", "sce2027",)


def get_result_tables_iec(cyme_path, pp_path, save=False, save_name=None):
    # specify parameters and cases to compare
    FAULTS = ["LLL", "LL", "LLG", "LG"]
    CYME_COL = {"LLL": "IEC_LLL_Ik", "LL": "IEC_LL_Ik", "LLG": "IEC_LLG_Ik", "LG": "IEC_LG_Ik"}
    IMP = {"rk0_ohm": "R0ohm", "xk0_ohm": "X0ohm", "rk1_ohm": "R1ohm",
           "xk1_ohm": "X1ohm", "rk2_ohm": "R2ohm", "xk2_ohm": "X2ohm"}
    SCENARIOS = [("max", 10, "max_10perc_tol"), ("max", 6, "max_6perc_tol"), ("min", 10, "min")]

    norm = lambda s: s.astype(str).str.upper().str.strip().str.replace(" ", "_", regex=False)

    # pandapower short circuit calculation for all cases
    net = pp.from_json(pp_path)
    net.line.endtemp_degree = 20  # has to be same as line operating temperature in CYME

    pp_rows = []
    for case, tol, cyme_case in SCENARIOS:
        for fault in FAULTS:
            calc_sc(net, fault=fault, branch_results=True, case=case, lv_tol_percent=tol)
            r = net.res_bus_sc
            icols = [c for c in ("ikss_a_ka", "ikss_b_ka", "ikss_c_ka") if c in r.columns] or ["ikss_ka"]

            pp_rows.append(pd.DataFrame({
                "bus_name": net.bus.name,
                "case": cyme_case, "fault": fault, "quantity": "ikss_ka",
                "pp": r[icols].max(axis=1).values,
            }))
            if fault == "LLL":  # impedance is the same for all fault types
                z = r[list(IMP)].reset_index(drop=True)
                z["bus_name"] = net.bus.name
                z["case"] = cyme_case
                z["fault"] = fault
                pp_rows.append(z.melt(id_vars=["bus_name", "case", "fault"],
                                      var_name="quantity", value_name="pp"))
    pp_all = pd.concat(pp_rows, ignore_index=True)
    pp_all.bus_name = pp_all.bus_name.str.upper()
    if not pp_all.bus_name.str.contains('BUS').any():
        pp_all["bus_name"] = "BUS_" + pp_all["bus_name"].astype(str).str.removeprefix("BUS_")

    # CYME results
    df_cyme = get_cyme_sc_iec_df(cyme_path)
    df_cyme["bus_name"] = norm(df_cyme["bus"])

    cyme_currents = (df_cyme[["bus_name", "case", *CYME_COL.values()]]
              .melt(id_vars=["bus_name", "case"], var_name="c", value_name="cyme")
              .assign(fault=lambda d: d["c"].map({v: k for k, v in CYME_COL.items()}),
                      quantity="ikss_ka")
              .drop(columns="c"))
    cyme_impedance = (df_cyme.rename(columns={v: k for k, v in IMP.items()})[["bus_name", "case", *IMP]]
                      .melt(id_vars=["bus_name", "case"], var_name="quantity", value_name="cyme")
                      .assign(fault="LLL"))
    cyme_all = pd.concat([cyme_currents, cyme_impedance], ignore_index=True)

    # comparison
    result = pp_all.merge(cyme_all, on=["bus_name", "case", "fault", "quantity"])
    assert len(result) > 0, "0 results – check bus/case names"
    result["delta_abs"] = result["pp"] - result["cyme"]
    result["delta_pct"] = np.abs(np.round(100 * result["delta_abs"] / result["cyme"], 5))

    # save to excel
    if save:
        save_name = save_name or "sc_iec_comparison.xlsx"
        result["delta_pct"] = result["delta_pct"].replace([np.inf, -np.inf], np.nan)

        sheets = {f: ["ikss_ka"] for f in FAULTS}
        sheets["impedances"] = ["rk1_ohm", "xk1_ohm", "rk2_ohm", "xk2_ohm", "rk0_ohm", "xk0_ohm"]
        case_order = {c: i for i, c in enumerate(s[2] for s in SCENARIOS)}

        with pd.ExcelWriter(save_name, engine="openpyxl") as writer:
            readme = get_readme_iec()
            readme.to_excel(writer, sheet_name="README", index=False)
            adjust_excel_table(writer, "README", readme)

            for name, qs in sheets.items():
                s = result if name == "impedances" else result[result["fault"] == name]
                df = (s[["bus_name", "case"]].drop_duplicates()
                      .assign(_c=lambda d: d["case"].map(case_order),
                              _b=lambda d: d["bus_name"].str.extract(r"(\d+)").astype(float))
                      .sort_values(["_c", "_b"])
                      .drop(columns=["_c", "_b"]).reset_index(drop=True))
                for q in qs:
                    sub = (s[s["quantity"] == q][["bus_name", "case", "cyme", "pp", "delta_pct"]]
                           .rename(columns={"cyme": f"{q}_cyme",
                                            "pp": f"{q}_pandapower",
                                            "delta_pct": f"{q}_delta [%]"}))
                    df = df.merge(sub, on=["bus_name", "case"], how="left")
                df.to_excel(writer, sheet_name=name, index=False)
                adjust_excel_table(writer, name, df)
        print(f"table saved in {save_name}")

    return result


def get_result_tables_ff(cyme_path, pp_path, save=False, save_name=None):
    # specify parameters and cases to compare
    FAULTS = ["LLL", "LL", "LLG", "LG"]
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
    net.line.c0_nf_per_km = 0  # important for non-standard SC calculation

    pp_rows = []
    pp_rows_bus = []
    for case, tol, cyme_case, r_fault, x_fault in SCENARIOS:
        for fault in FAULTS:
            calc_sc(net, fault_bus=fault_bus, fault=fault, branch_results=True, case=case, lv_tol_percent=tol,
                    r_fault_ohm=r_fault, x_fault_ohm=x_fault)

            # Branch currents
            part = net.res_line_sc[BRANCH_CURRENTS].copy()
            part.index = net.line.name.to_numpy()
            part = (part.rename_axis("line_name").reset_index().melt(id_vars="line_name", var_name="quantity",
                                                                     value_name="pp"))

            part["case"] = cyme_case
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

    I_ZERO_TOL = 1e-3  # A
    V_ZERO_TOL = 1e-9  # p.u.

    # Branch currents
    for phase in ["A", "B", "C"]:
        for side in ["", "out"]:
            mag = f"I{phase}{side}"
            angle = f"IAngle{phase}{side}"

            mask = df_cyme[mag].abs() < I_ZERO_TOL
            df_cyme.loc[mask, [mag, angle]] = 0.0

    # Bus voltages
    for phase in ["A", "B", "C"]:
        mag = f"Vpu{phase}"
        angle = f"PH-Angle{phase}input"

        mask = df_cyme_bus[mag].abs() <= V_ZERO_TOL
        df_cyme_bus.loc[mask, [mag, angle]] = 0.0

    # Branch currents
    df_cyme["line_name"] = norm(df_cyme["section"])
    cyme_all = (df_cyme.rename(columns={"fault_type": "fault", **CYME_LINE_COL})
                [["line_name", "case", "fault", *CYME_LINE_COL.values()]].melt(id_vars=["line_name", "case", "fault"],
                                                                               var_name="quantity", value_name="cyme"))

    # Convert A to kA
    mask = cyme_all["quantity"].str.endswith("_ka")
    cyme_all.loc[mask, "cyme"] /= 1000

    # Bus voltages
    df_cyme_bus["bus_name"] = norm(df_cyme_bus["bus"])
    cyme_all_bus = (df_cyme_bus.rename(columns={"fault_type": "fault", **CYME_BUS_COL})
                    [["bus_name", "case", "fault", *CYME_BUS_COL.values()]].melt(id_vars=["bus_name", "case", "fault"],
                                                                                 var_name="quantity",
                                                                                 value_name="cyme"))

    # comparison
    result = compare_results(pp_all, cyme_all, "line_name")
    result_bus = compare_results(pp_all_bus, cyme_all_bus, "bus_name")

    # save to excel
    if save:
        save_name = save_name or "sc_ff_comparison.xlsx"
        case_order = {s[2]: i for i, s in enumerate(SCENARIOS)}

        with pd.ExcelWriter(save_name, engine="openpyxl") as writer:
            readme = get_readme_ff()
            readme.to_excel(writer, sheet_name="README", index=False)
            adjust_excel_table(writer, "README", readme)

            for fault in FAULTS:

                for res, element_col, qs, suffix in [
                    (result, "line_name", BRANCH_CURRENTS, "line"),
                    (result_bus, "bus_name", BUS_VOLTAGES, "bus")
                ]:
                    s = res[res["fault"] == fault]
                    keys = [element_col, "case"]

                    df = (s[keys].drop_duplicates()
                          .assign(_c=lambda d: d["case"].map(case_order),
                                  _e=lambda d: d[element_col].str.extract(r"(\d+)", expand=False).astype(float))
                          .sort_values(["_c", "_e"])
                          .drop(columns=["_c", "_e"])
                          .reset_index(drop=True))

                    for q in qs:
                        sub = s[s["quantity"] == q][keys + ["cyme", "pp", "delta_abs"]].copy()

                        sub["delta_pct"] = np.abs(np.round(100 * sub["delta_abs"] / sub["cyme"], 5))
                        sub["delta_pct"] = sub["delta_pct"].replace([np.inf, -np.inf], np.nan)

                        sub = (sub.drop(columns="delta_abs")
                               .rename(columns={"cyme": f"{q}_cyme",
                                                "pp": f"{q}_pandapower",
                                                "delta_pct": f"{q}_delta [%]"}))

                        df = df.merge(sub, on=keys, how="left")

                    sheet_name = f"{fault}_{suffix}"
                    df.to_excel(writer, sheet_name=sheet_name, index=False)
                    adjust_excel_table(writer, sheet_name, df)

        print(f"table saved in {save_name}")

    return result, result_bus


def compare_results(pp_df, cyme_df, element_col):
    TOL_PCT = {"i": 1e-2, "v": 1e-2}
    TOL_ABS = {"i": 5e-5, "v": 5e-5, "angle": 1e-2}

    merge_cols = [element_col, "case", "fault", "quantity"]
    result = pp_df.merge(cyme_df, on=merge_cols, validate="one_to_one")
    assert len(result) > 0, "0 results – check element/case names"

    # Identify phase angles
    is_angle = result["quantity"].str.endswith("_degree")

    # Absolute deviation
    result["delta_abs"] = result["pp"] - result["cyme"]

    # Normalize angle differences to [-180, 180)
    result.loc[is_angle, "delta_abs"] = ((result.loc[is_angle, "delta_abs"] + 180) % 360) - 180

    # Relative deviation
    result["delta_pct"] = np.nan

    mask = ~is_angle & result["cyme"].ne(0)
    result.loc[mask, "delta_pct"] = np.abs(100 * result.loc[mask, "delta_abs"] / result.loc[mask, "cyme"])

    # Assign tolerance categories
    key = result["quantity"].str[0].copy()
    key.loc[is_angle] = "angle"

    # Check tolerances
    result["matching"] = (
                (result["delta_pct"] <= key.map(TOL_PCT)) | (result["delta_abs"].abs() <= key.map(TOL_ABS)))

    return result


def adjust_excel_table(writer, sheet_name, df):
    ws = writer.sheets[sheet_name]
    for i, col in enumerate(df.columns, start=1):
        ws.column_dimensions[get_column_letter(i)].width = \
            max(len(col), df[col].astype(str).str.len().max()) + 2

    thin = Side(style="thin", color="000000")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    for row in ws.iter_rows(min_row=1, max_row=len(df) + 1,
                            min_col=1, max_col=len(df.columns)):
        for cell in row:
            cell.border = border
    for cell in ws[1]:
        cell.font = Font(bold=True)


##
if __name__ == "__main__":
    for bus in [4, 20]:
        cyme_path = os.path.join(GRID_DIR, f"sce_{bus}_bus.zsxst")
        pp_path = os.path.join(GRID_DIR, f"{bus}_bus_grid.json")
        save_path = fr"C:\Users\lriedl\Documents\1_Projekte\SCE\result_tables\sc_iec_results_{bus}bus.xlsx"
        save_path_ff = fr"C:\Users\lriedl\Documents\1_Projekte\SCE\result_tables\sc_ff_results_{bus}bus.xlsx"

        # result_iec = get_result_tables_iec(cyme_path, pp_path, save=True, save_name=save_path)
        result_ff, result_ff_bus =get_result_tables_ff(cyme_path, pp_path, save=True, save_name=save_path_ff)


##

