import sys
sys.path.append(r"C:\Program Files\CYME\CYME")
import cympy
import pandas as pd
import os
import numpy as np


## IEC parameters
keywords_iec = [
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

cases_iec = {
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

## non-standard short-circuit parameters
keywords_lines = [
    "IA", "IB", "IC",  # "Ineutral",
    "IAout", "IBout", "ICout",  # "IneutralOut",
    "IAngleA", "IAngleB", "IAngleC",  # "IAngleN",
    "IAngleAout", "IAngleBout", "IAngleCout"  # "IAngleNout"
]

keywords_bus = [
    # "VpuA", "VpuB", "VpuC",
    "VLNA", "VLNB", "VLNC",
    "PH-AngleAinput", "PH-AngleBinput", "PH-AngleCinput"
]

cases = {
    "max": {
        "SourceImpedanceSelection": "SecondLevel",
        "LLLFaultResistanceOHMS": 0.0,
        "LLLFaultReactanceOHMS": 0.0,
        "LGFaultResistanceOHMS": 0.0,
        "LGFaultReactanceOHMS": 0.0
    },
    "max_Z5": {
        "SourceImpedanceSelection": "SecondLevel",
        "LLLFaultResistanceOHMS": 5.0,
        "LLLFaultReactanceOHMS": 5.0,
        "LGFaultResistanceOHMS": 5.0,
        "LGFaultReactanceOHMS": 5.0
    },
    "min": {
        "SourceImpedanceSelection": "FirstLevel",
        "LLLFaultResistanceOHMS": 0.0,
        "LLLFaultReactanceOHMS": 0.0,
        "LGFaultResistanceOHMS": 0.0,
        "LGFaultReactanceOHMS": 0.0
    },
    "min_Z5": {
        "SourceImpedanceSelection": "FirstLevel",
        "LLLFaultResistanceOHMS": 5.0,
        "LLLFaultReactanceOHMS": 5.0,
        "LGFaultResistanceOHMS": 5.0,
        "LGFaultReactanceOHMS": 5.0
    }
}

## vector groups
vector_groups = {
    "YNyn0": {
        "TransformerConnection": "Yg_Yg",
        "PhaseShift": "0deg"
    },
    "Yyn0": {
        "TransformerConnection": "Y_Yg",
        "PhaseShift": "0deg"
    },
    "Dyn1": {
        "TransformerConnection": "D_Yg",
        "PhaseShift": "330deg"
    },
    "Dd0": {
        "TransformerConnection": "D_D",
        "PhaseShift": "0deg"
    },
    "Yd1": {
        "TransformerConnection": "Y_D",
        "PhaseShift": "330deg"
    }
}

## helper function: String -> float
def parse_num(s):
    if isinstance(s, (int, float)):
        return float(s)
    return float(
        str(s).replace("\u00a0", "").replace(" ", "").replace(",", ".").strip()
    )


def validate_sc_calculation(study_name, iec=True):
    # open study
    cympy.study.Open(study_name)

    # calculate short circuit (IEC 60909)
    try:
        if iec:
            sc = cympy.sim.ShortCircuitIEC()
        else:
            sc = cympy.sim.ShortCircuit()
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
    
    return sc, config_index, networks


## get CYME IEC short circuit results
def get_cyme_sc_iec_df(study_name: str, save_df: bool = False, save_name: str | None = None):
    """
    Run an IEC 60909 short-circuit simulation in CYME and return the results as a DataFrame.

        Opens the given CYME study, runs the ShortCircuitIEC simulation for three
        parameter cases (defined above), and collects node-level
        results for all nodes in the network.

        Args:
            study_name (str): Full path to the CYME study file (.sxst or .zsxst).
            save_df (bool): If True, write the result DataFrame to CSV. Default is False.
            save_name (str | None): Target CSV path. If None, saved in the current working directory.

        Returns:
            pandas.DataFrame: CYME results as a DataFrame.
    """

    sc, config_index, networks = validate_sc_calculation(study_name, iec=True)

    for nw in networks:
        ok = cympy.sim.IsValidResults(nw, cympy.enums.SimulationType.ShortCircuitIEC)
        print(f"  {nw}: IsValidResults={ok}")
        if not ok:
            raise RuntimeError(f"short circuit results invalid: {nw}")

    # create dataframe
    rows = []

    transformers = get_cyme_transformers()

    vg_cases = vector_groups if transformers else {"no_trafo": {}}

    for vg_name, vg_parameters in vg_cases.items():

        # Set transformer parameters
        for trafo in transformers:
            for parameter, value in vg_parameters.items():
                trafo.SetValue(value, parameter)

        for case_name, parameters in cases_iec.items():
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
                        "vector_group": vg_name,
                        **parameters
                    }

                    for kw in keywords_iec:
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


## get CYME short circuit results (not IEC standard)
def get_cyme_sc_df(study_name: str, save_df: bool = False, save_name: str | None = None):
    """
    Run a short-circuit fault flow simulation (not IEC standard) in CYME and return the results
    as two DataFrames.

    Opens the given CYME study, runs the ShortCircuit simulation in Fault
    Flow (FF) mode for the parameter cases defined above and four fault
    types (LLL, LL, LLG, LG) at the predefined fault location.

    Collects branch currents and current phase angles at both ends of
    each section, as well as bus voltages and voltage phase angles for
    all nodes in the network.

    Args:
        study_name (str): Full path to the CYME study file (.sxst or .zsxst).

    Returns:
        tuple[pandas.DataFrame, pandas.DataFrame]:
            df: Section-level results containing branch currents (A)
                and current phase angles (deg).
            df_bus: Node-level results containing bus voltages (p.u.)
                and voltage phase angles (deg).
    """
    
    sc, config_index, networks = validate_sc_calculation(study_name, iec=False)
    
    
    sc.SetValue("FF", f"ParametersConfigurations[{config_index}].Domain")
    # sc.SetValue(0.01, f"ParametersConfigurations[{config_index}].Tolerance")
    # sc.SetValue(100, f"ParametersConfigurations[{config_index}].MaximumIterations")

    fault_cases = {
        "LLL": "ABC",
        "LL": "BC",
        "LLG": "BC",
        "LG": "A"
    }

    fault_types = ["LLL", "LL", "LLG", "LG"]

    # read fault location
    faulted_bus = sc.GetValue("ShuntFault.FaultLocation.DeviceNumber")
    print(f"CYME fault location: {faulted_bus}")

    # create dataframe
    rows = []
    rows_bus = []

    transformers = get_cyme_transformers()

    vg_cases = vector_groups if transformers else {"no_trafo": {}}

    for vg_name, vg_parameters in vg_cases.items():

        # Set transformer parameters
        for trafo in transformers:
            for parameter, value in vg_parameters.items():
                trafo.SetValue(value, parameter)

        for case_name, parameters in cases.items():

            for parameter, value in parameters.items():
                property_id = f"ParametersConfigurations[{config_index}].{parameter}"
                sc.SetValue(value, property_id)

            for fault_type, fault_phase in fault_cases.items():

                # activate/deactivate fault type
                for ft in fault_types:
                    sc.SetValue(
                        ft == fault_type,
                        f"ShuntFault.FaultType{ft}"
                    )

                sc.SetValue(fault_phase, "ShuntFault.FaultPhase")
                if fault_type == "LLG":
                    sc.SetValue(0.0, f"ParametersConfigurations[{config_index}].LGFaultResistanceOHMS")
                    sc.SetValue(0.0, f"ParametersConfigurations[{config_index}].LGFaultReactanceOHMS")
                else:
                    sc.SetValue(parameters["LGFaultResistanceOHMS"],
                                f"ParametersConfigurations[{config_index}].LGFaultResistanceOHMS")
                    sc.SetValue(parameters["LGFaultReactanceOHMS"],
                                f"ParametersConfigurations[{config_index}].LGFaultReactanceOHMS")
                sc.Run()

                # branch currents
                for section in cympy.study.ListSections():

                    row = {
                        "section": section.ID,
                        "faulted_bus": faulted_bus,
                        "case": case_name,
                        "vector_group": vg_name,
                        "fault_type": fault_type,
                        "fault_phase": fault_phase,
                        **parameters
                    }

                    for kw in keywords_lines:
                        try:
                            row[kw] = parse_num(
                                cympy.study.QueryInfoSection(
                                    kw, section.ID, 10
                                )
                            )
                        except (cympy.err.CymError, TypeError, ValueError):
                            row[kw] = None

                    rows.append(row)

                # bus voltages
                for nw in networks:
                    for node in cympy.study.ListNodes(
                            cympy.enums.NodeType.All, nw
                    ):

                        row_bus = {
                            "network": nw,
                            "bus": node.ID,
                            "faulted_bus": faulted_bus,
                            "case": case_name,
                            "vector_group": vg_name,
                            "fault_type": fault_type,
                            "fault_phase": fault_phase,
                            **parameters
                        }

                        for kw in keywords_bus:
                            try:
                                row_bus[kw] = parse_num(cympy.study.QueryInfoNode(kw, node.ID, 10))
                            except (cympy.err.CymError, TypeError, ValueError):
                                row_bus[kw] = None

                        rows_bus.append(row_bus)

    # Branch Currents DataFrame
    df = pd.DataFrame(rows)
    df = df.sort_values(by=["vector_group", "case", "fault_type", "section"], ignore_index=True)

    # Bus Voltages DataFrame
    df_bus = pd.DataFrame(rows_bus)
    df_bus = df_bus.sort_values(by=["vector_group", "case", "fault_type", "bus"], ignore_index=True)

    # save results
    if save_df:
        if save_name is None:
            save_name = f"{os.path.splitext(os.path.basename(study_name))[0]}_ff.csv"
        df.to_csv(f"{save_name}.csv", index=False)
        df_bus.to_csv(f"{save_name}_bus.csv", index=False)
        print(f"result df saved: {save_name}")
        print(f"result df saved: {save_name}_bus")
    
    return df, df_bus


##
def get_cyme_transformers():
    """
    Return all transformer devices in the currently opened CYME study.
    """
    return [
        device
        for device in cympy.study.ListDevices()
        if "transformer" in device.GetObjType().lower()
    ]
##