import getpass
import os

import numpy as np
import pandas as pd

import pandapower as pp
from pandapower.shortcircuit import calc_sc
from pandapower.test.shortcircuit.sce_tests.cyme.get_cyme_results import get_cyme_sc_iec_df

## set paths and specify parameters
GRID_DIR = os.path.join(os.path.dirname(pp.__file__),"test", "shortcircuit", "sce_tests", "test_grids", "sce2027",)
NET_PATH = os.path.join(GRID_DIR, "20_bus_grid.json")
user = getpass.getuser()
CYME_PATH = fr"C:\Users\{user}\Documents\CYME 9.6\Default 9.6\Studies\sce_20_bus.zsxst"

FAULTS = ["LLL", "LL", "LLG", "LG"]
CYME_COL = {"LLL": "IEC_LLL_Ik", "LL": "IEC_LL_Ik", "LLG": "IEC_LLG_Ik", "LG": "IEC_LG_Ik"}
SCENARIOS = [("max", 10, "max_10perc_tol"), ("max", 6, "max_6perc_tol"), ("min", 10, "min")]
IMP = {"rk0_ohm": "R0ohm", "xk0_ohm": "X0ohm", "rk1_ohm": "R1ohm",
       "xk1_ohm": "X1ohm", "rk2_ohm": "R2ohm", "xk2_ohm": "X2ohm"}

norm = lambda s: s.astype(str).str.upper().str.strip().str.replace(" ", "_", regex=False)

## pandapower short circuit calculation for all cases
net = pp.from_json(NET_PATH)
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

## CYME results
df_cyme = get_cyme_sc_iec_df(CYME_PATH)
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

## comparison
result = pp_all.merge(cyme_all, on=["bus_name", "case", "fault", "quantity"])
assert len(result) > 0, "0 results – check bus/case names"
result["delta_abs"] = result["pp"] - result["cyme"]
result["delta_pct"] = np.abs(np.round(100 * result["delta_abs"] / result["cyme"], 3))

TOL_PCT = {"i": 1e-2, "r": 1e-2, "x": 1e-2}
TOL_ABS = {"i": 5e-5, "r": 5e-5, "x": 5e-5}

key = result["quantity"].str[0]
result["matching"] = (
    (result["delta_pct"]         <= key.map(TOL_PCT))
    | (result["delta_abs"].abs() <= key.map(TOL_ABS))
)

if result["matching"].all():
    print("All results are OK")
else:
    print(f"{(~result['matching']).sum()} results have a deviation higher than the allowed tolerance")

##
