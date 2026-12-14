import pandas as pd


def get_readme_ff():
    return pd.DataFrame([
        ("Cases", ""),
        ("max", "Maximum short-circuit case, Rf = Xf = 0 Ohm"),
        ("max_Z5", "Maximum short-circuit case, Rf = Xf = 5 Ohm"),
        ("min", "Minimum short-circuit case, Rf = Xf = 0 Ohm"),
        ("min_Z5", "Minimum short-circuit case, Rf = Xf = 5 Ohm"),
        ("", ""),
        ("Fault types", ""),
        ("LLL", "Three-phase fault (ABC)"),
        ("LL", "Line-to-line fault (BC)"),
        ("LLG", "Double line-to-ground fault (BC)"),
        ("LG", "Single line-to-ground fault (A)"),
        ("", ""),
        ("Units", ""),
        ("Branch currents", "kA"),
        ("Bus voltages", "p.u."),
        ("Phase angles", "degree"),
        ("", ""),
        ("Comparison", ""),
        ("Delta [%]", "Absolute relative deviation with CYME as reference, rounded to 5 decimal places."),
        ("Phase angles", "Angle differences are normalized to [-180, 180) degrees."),
        ("Empty delta fields", "Relative deviation is undefined if the CYME reference value is zero."),
        ("", ""),
        ("Numerical zero handling", ""),
        ("Branch currents", "Current magnitudes below 1e-3 A and their corresponding phase angles are set to zero."),
        ("Bus voltages",
         "Voltage magnitudes at or below 1e-9 p.u. and their corresponding phase angles are set to zero."),
        ("Reason", "Phase angles of numerical residual currents and voltages are not physically meaningful."),
        ("Note", "The tables contain numerically normalized results. Comparison tolerances remain unchanged.")
    ], columns=["Parameter", "Description"])


def get_readme_iec():
    return pd.DataFrame([
        ("Cases", ""),
        ("max_10perc_tol", "Maximum IEC 60909 short-circuit case with 10% LV voltage tolerance"),
        ("max_6perc_tol", "Maximum IEC 60909 short-circuit case with 6% LV voltage tolerance"),
        ("min", "Minimum IEC 60909 short-circuit case"),
        ("", ""),
        ("Fault types", ""),
        ("LLL", "Three-phase fault"),
        ("LL", "Line-to-line fault"),
        ("LLG", "Double line-to-ground fault"),
        ("LG", "Single line-to-ground fault"),
        ("", ""),
        ("Units", ""),
        ("Short-circuit currents", "kA"),
        #  ("Sequence impedances", "Ohm"),
        ("", ""),
        ("Comparison", ""),
        ("Delta [%]", "Absolute relative deviation with CYME as reference, rounded to 5 decimal places."),
        ("Empty delta fields", "Relative deviation is undefined if the CYME reference value is zero.")
    ], columns=["Parameter", "Description"])
