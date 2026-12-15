from pandapower.test.shortcircuit.sce_tests.cyme.auto_comparison import compare_pp_cyme_iec_sc, compare_pp_cyme_sc
from pandapower.test.shortcircuit.sce_tests.cyme.readme_excel import get_readme_iec, get_readme_ff
import pandapower as pp
import pandas as pd
import os
from openpyxl.utils import get_column_letter
from openpyxl.styles import Font, Border, Side


GRID_DIR = os.path.join(os.path.dirname(pp.__file__),"test", "shortcircuit", "sce_tests", "test_grids", "sce2027",)


def get_result_tables_iec(pp_path, cyme_path, save=False, save_name=None):

    result = compare_pp_cyme_iec_sc(pp_path, cyme_path)
    faults = ["LLL", "LL", "LLG", "LG"]
    scenarios = [("max", 10, "max_10perc_tol"), ("max", 6, "max_6perc_tol"), ("min", 10, "min")]

    # save to excel
    if save:
        save_name = save_name or "sc_iec_comparison.xlsx"
        result["delta_abs"] = result["delta_abs"].abs().round(5)

        sheets = {f: ["ikss_ka"] for f in faults}
        sheets["impedances"] = ["rk1_ohm", "xk1_ohm", "rk2_ohm", "xk2_ohm", "rk0_ohm", "xk0_ohm"]
        case_order = {c: i for i, c in enumerate(s[2] for s in scenarios)}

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
                    sub = (s[s["quantity"] == q][["bus_name", "case", "cyme", "pp", "delta_abs"]]
                           .rename(columns={"cyme": f"{q}_cyme",
                                            "pp": f"{q}_pandapower",
                                            "delta_abs": f"{q}_delta_abs"}))
                    df = df.merge(sub, on=["bus_name", "case"], how="left")
                df.to_excel(writer, sheet_name=name, index=False)
                adjust_excel_table(writer, name, df)
        print(f"table saved in {save_name}")

    return result


def get_result_tables_ff(pp_path, cyme_path, save=False, save_name=None):

    result, result_bus = compare_pp_cyme_sc(pp_path, cyme_path)
    faults = ["LLL", "LL", "LLG", "LG"]
    branch_currents = ["ikss_a_from_ka", "ikss_a_to_ka", "ikss_b_from_ka", "ikss_b_to_ka",
             "ikss_c_from_ka", "ikss_c_to_ka", "ikss_a_from_degree", "ikss_a_to_degree",
             "ikss_b_from_degree", "ikss_b_to_degree", "ikss_c_from_degree", "ikss_c_to_degree"]
    bus_voltages = ["vm_a_pu", "vm_b_pu", "vm_c_pu", "va_a_degree", "va_b_degree", "va_c_degree"]
    scenarios = [
        ("max", 10, "max", 0.0, 0.0),
        ("max", 10, "max_Z5", 5.0, 5.0),
        ("min", 10, "min", 0.0, 0.0),
        ("min", 10, "min_Z5", 5.0, 5.0)
    ]

    # save to excel
    if save:
        save_name = save_name or "sc_ff_comparison.xlsx"
        case_order = {s[2]: i for i, s in enumerate(scenarios)}

        with pd.ExcelWriter(save_name, engine="openpyxl") as writer:
            readme = get_readme_ff()
            readme.to_excel(writer, sheet_name="README", index=False)
            adjust_excel_table(writer, "README", readme)

            for fault in faults:

                for res, element_col, qs, suffix in [
                    (result, "line_name", branch_currents, "line"),
                    (result_bus, "bus_name", bus_voltages, "bus")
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

                        sub["delta_abs"] = sub["delta_abs"].abs().round(9)

                        sub = sub.rename(columns={"cyme": f"{q}_cyme",
                                                  "pp": f"{q}_pandapower",
                                                  "delta_abs": f"{q}_delta_abs"})

                        df = df.merge(sub, on=keys, how="left")

                    sheet_name = f"{fault}_{suffix}"
                    df.to_excel(writer, sheet_name=sheet_name, index=False)
                    adjust_excel_table(writer, sheet_name, df)

        print(f"table saved in {save_name}")

    return result, result_bus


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
    ## test series 1
    for bus in [4, 20]:
        cyme_path = os.path.join(GRID_DIR, f"sce_{bus}_bus.zsxst")
        pp_path = os.path.join(GRID_DIR, f"{bus}_bus_grid.json")
        save_path = fr"C:\Users\lriedl\Documents\1_Projekte\SCE\result_tables\sc_iec_results_{bus}bus.xlsx"
        save_path_ff = fr"C:\Users\lriedl\Documents\1_Projekte\SCE\result_tables\sc_ff_results_{bus}bus.xlsx"

        result_iec = get_result_tables_iec(pp_path, cyme_path, save=False, save_name=save_path)
        result_ff, result_ff_bus =get_result_tables_ff(pp_path, cyme_path, save=False, save_name=save_path_ff)

    ## test series 2
    cyme_path = os.path.join(GRID_DIR, f"sce_5_bus_radial.zsxst")
    pp_path = os.path.join(GRID_DIR, f"5_bus_grid_radial.json")
    save_path = fr"C:\Users\lriedl\Documents\1_Projekte\SCE\result_tables\sc_iec_results_5bus_radial.xlsx"
    save_path_ff = fr"C:\Users\lriedl\Documents\1_Projekte\SCE\result_tables\sc_ff_results_5bus_radial.xlsx"

    result_iec = get_result_tables_iec(pp_path, cyme_path, save=True, save_name=save_path)
    result_ff, result_ff_bus = get_result_tables_ff(pp_path, cyme_path, save=True, save_name=save_path_ff)


##

