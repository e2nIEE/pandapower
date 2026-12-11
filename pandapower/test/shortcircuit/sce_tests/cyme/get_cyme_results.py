import sys
sys.path.append(r"C:\Program Files\CYME\CYME")
import cympy
import pandas as pd
import os

## define result parameters
KEYWORDS_IEC = [
    # LLL
    "IEC_LLL_Ik",  # "IEC_LLL_Initial",
    # LL
    "IEC_LL_Ik",  # "IEC_LL_Initial",
    # LG
    "IEC_LG_Ik",  # "IEC_LG_Initial",
    # LLG
    "IEC_LLG_Ik",  # "IEC_LLG_Initial",
    # R, X
    "R0ohm", "X0ohm", "R1ohm", "X1ohm", "R2ohm", "X2ohm",
]

## specify cases to be calculated
cases = {
    'max_10perc_tol': {
        'CurrentType': 'Maximum',
        'SourceImpedanceSelection': 'SecondLevel',
        'IsUserDefinedVoltageFactors': False,
        'DefaultLowVoltageFactorCTolerance': True,
        'LowVoltageMaximumCFactor': 1.1,
    },
    'max_6perc_tol': {
        'CurrentType': 'Maximum',
        'SourceImpedanceSelection': 'SecondLevel',
        'IsUserDefinedVoltageFactors': False,
        'DefaultLowVoltageFactorCTolerance': False,
        'LowVoltageMaximumCFactor': 1.05,
    },
    'min': {
    'CurrentType': 'Minimum',
    'SourceImpedanceSelection': 'FirstLevel',
    'IsUserDefinedVoltageFactors': True,
    'LowVoltageMinimumCFactor': 0.9,
    'LowVoltageMaximumCFactor': 1.1,
},
}


## helper function: String -> float
def parse_num(s):
    if isinstance(s, (int, float)):
        return float(s)
    return float(
        str(s).replace("\u00a0", "").replace(" ", "").replace(",", ".").strip()
    )


## get CYME IEC short circuit results
def get_cyme_sc_df(study_name: str, save_df: bool = False, save_name: str | None = None):
    """
    Run an IEC 60909 short-circuit simulation in CYME and return the results as a DataFrame.

        Opens the given CYME study, runs the ShortCircuitIEC simulation for three
        parameter cases (max_1.1, min_1.1, min_1.05), and collects node-level
        results for all nodes in the network.

        Args:
            study_name (str): Full path to the CYME study file (.sxst or .zsxst).
            save_df (bool): If True, write the result DataFrame to CSV. Default is False.
            save_name (str | None): Target CSV path. If None, saved in the current working directory.

        Returns:
            pandas.DataFrame: CYME results as a DataFrame.
    """

    # open study
    cympy.study.Open(study_name)

    # calculate short circuit (IEC 60909)
    try:
        sc = cympy.sim.ShortCircuitIEC()
        sc.Run()
    except cympy.err.CymError as e:
        print("CYME error:", e.GetMessage())
        raise

    # get ID of active config
    active_id = sc.GetValue('ActiveConfigurationID')
    config_count = int(sc.GetValue('ParametersConfigurations'))
    config_index = None

    for i in range(config_count):
        config_id = sc.GetValue(f'ParametersConfigurations[{i}].ConfigID')

        if config_id == active_id:
            config_index = i
            break

    # check valid sc results
    networks = cympy.study.ListNetworks()
    # print("grid:", [nw for nw in networks])

    for nw in networks:
        ok = cympy.sim.IsValidResults(nw, cympy.enums.SimulationType.ShortCircuitIEC)
        print(f"  {nw}: IsValidResults={ok}")
        if not ok:
            raise RuntimeError(f"short circuit results invalid: {nw}")

    # create dataframe
    rows = []
    for case_name, parameters in cases.items():
        for parameter, value in parameters.items():
            property_id = (f'ParametersConfigurations[{config_index}].{parameter}')
            sc.SetValue(value, property_id)

        sc.Run()

        for nw in networks:
            for node in cympy.study.ListNodes(cympy.enums.NodeType.All, nw):

                row = {
                    "grid": nw,
                    "bus": node.ID,
                    "case": case_name,
                    **parameters
                }

                for kw in KEYWORDS_IEC:
                    try:
                        row[kw] = parse_num(cympy.study.QueryInfoNode(kw, node.ID, 9))
                    except (cympy.err.CymError, TypeError, ValueError):
                        row[kw] = None

                rows.append(row)

    df = pd.DataFrame(rows)
    df = df.sort_values(by=['case', 'bus'], ignore_index=True)

    # save results
    if save_df:
        if save_name is None:
            save_name = f"{os.path.splitext(os.path.basename(study_name))[0]}.csv"
        df.to_csv(f"{save_name}.csv", index=False)
        print(f"result df saved: {save_name}")

    return df
