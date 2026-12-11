import numpy as np
from pandapower.test.shortcircuit.sce_tests.cyme.get_cyme_results import get_cyme_sc_df
import pandapower as pp
from pandapower.shortcircuit import calc_sc
import pandas as pd
import os
from openpyxl.utils import get_column_letter
from openpyxl.styles import Font, Border, Side

GRID_DIR = os.path.join(os.path.dirname(pp.__file__),"test", "shortcircuit", "sce_tests", "test_grids", "sce2027",)


def get_result_tables_iec(cyme_path, pp_path, save=False, save_name=None):
    # set paths and specify parameters
    FAULTS = ["LLL", "LL", "LLG", "LG"]
    CYME_COL = {"LLL": "IEC_LLL_Ik", "LL": "IEC_LL_Ik", "LLG": "IEC_LLG_Ik", "LG": "IEC_LG_Ik"}
    SCENARIOS = [("max", 10, "max_10perc_tol"), ("max", 6, "max_6perc_tol"), ("min", 10, "min")]
    IMP = {"rk0_ohm": "R0ohm", "xk0_ohm": "X0ohm", "rk1_ohm": "R1ohm",
           "xk1_ohm": "X1ohm", "rk2_ohm": "R2ohm", "xk2_ohm": "X2ohm"}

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
    df_cyme = get_cyme_sc_df(cyme_path)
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
                                            "pp": f"{q}_pp",
                                            "delta_pct": f"{q}_delta [%]"}))
                    df = df.merge(sub, on=["bus_name", "case"], how="left")
                df.to_excel(writer, sheet_name=name, index=False)
                adjust_excel_table(writer, name, df)
        print(f"table saved in {save_name}")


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
        get_result_tables_iec(cyme_path, pp_path, save=True, save_name=save_path)
##

