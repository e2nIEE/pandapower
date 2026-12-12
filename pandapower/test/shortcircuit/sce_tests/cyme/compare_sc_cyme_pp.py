import getpass
import os

import numpy as np
import pandas as pd

import pandapower as pp
from pandapower.shortcircuit import calc_sc
from pandapower.test.shortcircuit.sce_tests.cyme.get_cyme_results import get_cyme_sc_df

## set paths and specify parameters
GRID_DIR = os.path.join(os.path.dirname(pp.__file__),"test", "shortcircuit", "sce_tests", "test_grids", "sce2027",)
NET_PATH = os.path.join(GRID_DIR, "20_bus_grid.json")
user = getpass.getuser()
CYME_PATH = fr"C:\Users\{user}\Documents\CYME 9.6\Default 9.6\Studies\sce_20_bus.zsxst"

FAULTS = ["LLL", "LL", "LLG", "LG"]
CYME_COL = {"LLL": "IEC_LLL_Ik", "LL": "IEC_LL_Ik", "LLG": "IEC_LLG_Ik", "LG": "IEC_LG_Ik"}
SCENARIOS = [
    ("max", 10, "max", 0.0, 0.0),
    ("max", 10, "max_Z5", 5.0, 5.0),
    ("min", 10, "min", 0.0, 0.0),
    ("min", 10, "min_Z5", 5.0, 5.0)
]
IMP = {"rk0_ohm": "R0ohm", "xk0_ohm": "X0ohm", "rk1_ohm": "R1ohm",
       "xk1_ohm": "X1ohm", "rk2_ohm": "R2ohm", "xk2_ohm": "X2ohm"}

norm = lambda s: s.astype(str).str.upper().str.strip().str.replace(" ", "_", regex=False)

## pandapower short circuit calculation for all cases
fault_bus = 13
net = pp.from_json(NET_PATH)
net.line.endtemp_degree = 20  # has to be same as line operating temperature in CYME
net.line.c0_nf_per_km = 0

icols = ["ikss_a_from_ka", "ikss_a_to_ka", "ikss_b_from_ka", "ikss_b_to_ka",
         "ikss_c_from_ka", "ikss_c_to_ka", "ikss_a_from_degree", "ikss_a_to_degree",
         "ikss_b_from_degree", "ikss_b_to_degree", "ikss_c_from_degree", "ikss_c_to_degree"]

# Bus voltage columns
vcols = ["vm_a_pu", "vm_b_pu", "vm_c_pu", "va_a_degree", "va_b_degree", "va_c_degree"]

pp_rows = []
pp_rows_bus = []

for case, tol, cyme_case, r_fault, x_fault in SCENARIOS:
    for fault in FAULTS:

        calc_sc(net, fault_bus=fault_bus, fault=fault, branch_results=True, case=case, lv_tol_percent=tol,
                r_fault_ohm=r_fault, x_fault_ohm=x_fault)

        # Branch currents
        part = net.res_line_sc[icols].copy()
        part.index = net.line.name.to_numpy()

        part = (part.rename_axis("line_name").reset_index().melt(id_vars="line_name", var_name="quantity",
                                                                 value_name="pp"))

        part["case"] = cyme_case
        part["fault"] = fault
        part["r_fault_ohm"] = r_fault
        part["x_fault_ohm"] = x_fault

        pp_rows.append(part)

        # Bus voltages
        part_bus = net.res_bus_sc[vcols].copy()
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

## CYME results
df_cyme, df_cyme_bus = get_cyme_sc_df(CYME_PATH)
df_cyme = df_cyme.copy()
df_cyme_bus = df_cyme_bus.copy()

I_ZERO_TOL = 1e-3   # A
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

# Mapping CYME -> pandapower: branch currents
CYME_LINE_COL = {"IA": "ikss_a_from_ka", "IB": "ikss_b_from_ka", "IC": "ikss_c_from_ka",
                 "IAout": "ikss_a_to_ka", "IBout": "ikss_b_to_ka", "ICout": "ikss_c_to_ka",
                 "IAngleA": "ikss_a_from_degree", "IAngleB": "ikss_b_from_degree", "IAngleC": "ikss_c_from_degree",
                 "IAngleAout": "ikss_a_to_degree", "IAngleBout": "ikss_b_to_degree", "IAngleCout": "ikss_c_to_degree"}


# Mapping CYME -> pandapower: bus voltages
CYME_BUS_COL = {"VpuA": "vm_a_pu", "VpuB": "vm_b_pu", "VpuC": "vm_c_pu",
                "PH-AngleAinput": "va_a_degree", "PH-AngleBinput": "va_b_degree", "PH-AngleCinput": "va_c_degree"}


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
                                                                 var_name="quantity", value_name="cyme"))

## comparison
TOL_PCT = {"i": 1e-2, "v": 1e-2}
TOL_ABS = {"i": 5e-5, "v": 5e-5, "angle": 1e-2}


def compare_results(pp_df, cyme_df, element_col):

    merge_cols = [element_col, "case", "fault", "quantity"]
    result = pp_df.merge(cyme_df, on=merge_cols, validate="one_to_one")
    assert len(result) > 0, "0 results – check element/case names"

    # Identify phase angles
    is_angle = result["quantity"].str.endswith("_degree")

    # Absolute deviation
    result["delta_abs"] = result["pp"] - result["cyme"]

    # Normalize angle differences to [-180, 180)
    result.loc[is_angle, "delta_abs"] = ((result.loc[is_angle, "delta_abs"] + 180) % 360 ) - 180

    # Relative deviation
    result["delta_pct"] = np.nan

    mask = ~is_angle & result["cyme"].ne(0)
    result.loc[mask, "delta_pct"] = np.abs(100 * result.loc[mask, "delta_abs"] / result.loc[mask, "cyme"])

    # Assign tolerance categories
    key = result["quantity"].str[0].copy()
    key.loc[is_angle] = "angle"

    # Check tolerances
    result["matching"] = ((result["delta_pct"] <= key.map(TOL_PCT)) | (result["delta_abs"].abs() <= key.map(TOL_ABS)))

    return result


# Compare branch currents
result = compare_results(pp_all, cyme_all, "line_name")

# Compare bus voltages
result_bus = compare_results(pp_all_bus, cyme_all_bus, "bus_name")


# Print results
for name, df in [("Branch currents", result), ("Bus voltages", result_bus)]:
    if df["matching"].all():
        print(f"{name}: All results are OK")
    else:
        print(
            f"{name}: {(~df['matching']).sum()} of {len(df)} results have a deviation higher than the allowed tolerance")

##
result_failed = result.loc[~result["matching"]]
result_bus_failed = result_bus.loc[~result_bus["matching"]]
##

