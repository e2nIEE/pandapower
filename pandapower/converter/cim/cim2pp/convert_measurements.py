# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.
import logging
import time

import numpy as np
import pandas as pd

from pandapower.network import pandapowerNet

from .. import cim_tools


class CreateMeasurements:
    def __init__(self, net: pandapowerNet, cim: dict):
        self.logger = logging.getLogger(self.__class__.__name__)
        self.net = net
        self.cim = cim

    def _set_measurement_element_datatype(self):
        self.net.measurement.element = self.net.measurement.element.astype(np.sctypeDict.get("UInt32"))

    def _copy_to_measurement(self, input_df: pd.DataFrame):
        pp_type = "measurement"
        self.logger.debug(f"Copy {input_df.index.size} datasets to pandapower network with type {pp_type}")
        if pp_type not in self.net:
            self.logger.warning(f"Missing pandapower type {pp_type} in the pandapower network!")
            return
        if input_df.empty:
            return
        self.net[pp_type] = pd.concat(
            [self.net[pp_type], input_df[list(set(self.net[pp_type].columns).intersection(input_df.columns))]],
            ignore_index=True,
            sort=False,
        )

    def create_measurements_from_analog(self):
        self.logger.info("------------------------- Creating measurements from Analog -------------------------")
        time_start = time.time()
        sc = cim_tools.get_pp_net_special_columns_dict()
        # join the Analogs with the AnalogValues and MeasurementValueSources
        analogs_prf = "op" if "op" in self.cim else "eq"
        analogs = pd.merge(
            self.cim[analogs_prf]["Analog"][
                [
                    "rdfId",
                    "name",
                    "description",
                    "measurementType",
                    "unitSymbol",
                    "unitMultiplier",
                    "Terminal",
                    "PowerSystemResource",
                    "positiveFlowIn",
                ]
            ],
            self.cim[analogs_prf]["AnalogValue"][
                ["rdfId", "sensorAccuracy", "MeasurementValueSource", "Analog", "value"]
            ],
            how="inner",
            left_on="rdfId",
            right_on="Analog",
            suffixes=("_Analog", "_AnalogValue"),
        )
        analogs = analogs.drop(columns=["Analog"])
        analogs = analogs.rename(columns={"name": "name_analog"})
        analogs = pd.merge(
            analogs,
            self.cim[analogs_prf]["MeasurementValueSource"],
            how="left",
            left_on="MeasurementValueSource",
            right_on="rdfId",
        )
        analogs = analogs.drop(columns=["rdfId", "MeasurementValueSource"])
        analogs = analogs.rename(columns={"name": sc["src"]})
        # collect all the assets (line, trafo, trafo3w) and its connections
        assets = pd.DataFrame(None, columns=["element_type", "side"])
        append_dict = {
            "line": {"from_bus": "from", "to_bus": "to"},
            "trafo": {"hv_bus": "hv", "lv_bus": "lv"},
            "trafo3w": {"hv_bus": "hv", "mv_bus": "mv", "lv_bus": "lv"},
            "load": {"bus": None},
            "sgen": {"bus": None},
            "gen": {"bus": None},
            "shunt": {"bus": None},
            "ext_grid": {"bus": None},
            "ward": {"bus": None},
            "xward": {"bus": None},
        }
        for element_type, sides in append_dict.items():
            for side_name, side in sides.items():
                temp = (
                    self.net[element_type][[sc["o_id"], side_name, sc[side_name]]]
                    .reset_index()
                    .rename(columns={side_name: "bus", sc[side_name]: "terminal_asset"})
                )
                temp["element_type"] = element_type
                temp["side"] = side
                assets = pd.concat([assets, temp], sort=False)
        assets = assets.rename(columns={"index": "element"})
        # now join the analogs with the assets
        psr = pd.merge(analogs, assets, how="inner", left_on="PowerSystemResource", right_on=sc["o_id"])
        # keep only entries which are associated to the terminal from the asset
        psr = psr.loc[psr.Terminal == psr.terminal_asset]
        # remove the PhaseVoltage measurements
        psr = psr.loc[psr.measurementType != "PhaseVoltage"]
        psr["measurement_type"] = psr.unitSymbol.map({"W": "p", "VAr": "q", "A": "i", "V": "v"})
        # change the sign of flow measurements if needed, positiveFlowIn does not apply to voltages
        psr.loc[~psr["positiveFlowIn"] & psr["measurement_type"].isin(["p", "q", "i"]), "value"] *= -1
        # move the voltage measurements to the buses
        psr = pd.merge(psr, self.net.bus[["vn_kv"]], how="inner", left_on="bus", right_index=True)
        psr_v = psr.loc[psr["measurement_type"] == "v"]
        psr_v["value"] = psr_v["value"] / psr_v["vn_kv"]
        psr_v["std_dev"] = psr_v["sensorAccuracy"] / psr_v["vn_kv"]
        psr_v["element_type"] = "bus"
        psr_v["element"] = psr_v["bus"]
        psr_v["side"] = None
        psr.loc[psr["measurement_type"] == "v", psr_v.columns] = psr_v

        # convert amps to ka and assign std_dev values for 'i' measurements
        psr_i = psr.loc[psr["measurement_type"] == "i"]
        psr_i["value"] = psr_i["value"] / 1e3
        psr_i["std_dev"] = psr_i["sensorAccuracy"] / 1e3
        psr.loc[psr["measurement_type"] == "i", psr_i.columns] = psr_i

        # assign std_dev values for 'p' measurements
        psr_p = psr.loc[psr["measurement_type"] == "p"]
        psr_p["std_dev"] = psr_p["sensorAccuracy"]
        psr.loc[psr["measurement_type"] == "p", psr_p.columns] = psr_p

        # assign std_dev values for 'q' measurements
        psr_q = psr.loc[psr["measurement_type"] == "q"]
        psr_q["std_dev"] = psr_q["sensorAccuracy"]
        psr.loc[psr["measurement_type"] == "q", psr_q.columns] = psr_q

        psr = psr.drop(columns=[sc["o_id"]])
        psr = psr.rename(
            columns={
                "rdfId_AnalogValue": sc["o_id"],
                "name_analog": sc["name"],
                "rdfId_Analog": sc["a_id"],
                "Terminal": "terminal_id",
            }
        )
        psr[sc["o_cl"]] = "AnalogValue"
        psr = psr.reset_index(drop=True)

        self._copy_to_measurement(psr)

        # set the element from float to default uint32
        self._set_measurement_element_datatype()

        self.logger.info("Needed time for creating the measurements: %ss" % (time.time() - time_start))

    def create_measurements_from_sv(self):
        self.logger.info("--------------------------- Creating measurements from SV ---------------------------")
        time_start = time.time()
        sc = cim_tools.get_pp_net_special_columns_dict()
        # get the measurements from the sv profile and set the Terminal as index
        sv_powerflow = self.cim["sv"]["SvPowerFlow"][["rdfId", "Terminal", "p", "q"]]
        sv_powerflow = sv_powerflow.set_index("Terminal")
        sv_powerflow[sc["o_cl"]] = "SvPowerFlow"
        sv_powerflow[sc["src"]] = "SV"
        sv_powerflow[sc["desc"]] = None
        sv_powerflow[sc["a_id"]] = None
        sv_powerflow = sv_powerflow.rename(columns={"rdfId": sc["o_id"]})

        # ---------------------------------------measure: bus v---------------------------------------------------
        busses_temp = self.net.bus[["name", "vn_kv", sc["ct"]]].copy()
        busses_temp = busses_temp.reset_index(level=0)
        busses_temp = busses_temp.rename(columns={"index": "element", sc["ct"]: "TopologicalNode"})
        sv_sv_voltages = pd.merge(
            self.cim["sv"]["SvVoltage"][["rdfId", "TopologicalNode", "v", "angle"]],
            busses_temp,
            how="left",
            on="TopologicalNode",
        )
        # drop all the rows mit vn_kv == np.nan (no measurements available for that bus)
        sv_sv_voltages = sv_sv_voltages.dropna(subset=["vn_kv"])
        sv_sv_voltages = sv_sv_voltages.reset_index()
        if "index" in sv_sv_voltages.columns:
            sv_sv_voltages = sv_sv_voltages.drop(["index"], axis=1)
        # value -> voltage ()
        sv_sv_voltages["value"] = sv_sv_voltages.v / sv_sv_voltages.vn_kv
        sv_sv_voltages["value"] = sv_sv_voltages["value"].replace(0, np.nan)
        # drop all the rows mit value == np.nan
        sv_sv_voltages = sv_sv_voltages.dropna(subset=["value"])
        sv_sv_voltages = sv_sv_voltages.reset_index()
        sv_sv_voltages["value_stddev"] = sv_sv_voltages.value * 0.001
        sv_sv_voltages["vn_kv_stddev"] = 0.1 / sv_sv_voltages.vn_kv
        sv_sv_voltages["std_dev"] = sv_sv_voltages[["value_stddev", "vn_kv_stddev"]].max(axis=1)
        sv_sv_voltages["measurement_type"] = "v"
        sv_sv_voltages["element_type"] = "bus"
        sv_sv_voltages["side"] = None
        sv_sv_voltages[sc["src"]] = "SV"
        sv_sv_voltages[sc["o_cl"]] = "SvVoltage"
        sv_sv_voltages[sc["desc"]] = None
        sv_sv_voltages[sc["a_id"]] = None
        sv_sv_voltages = sv_sv_voltages.rename(columns={"rdfId": sc["o_id"]})
        self._copy_to_measurement(sv_sv_voltages)

        # the angle
        sv_sv_voltages_angle = sv_sv_voltages.copy()
        sv_sv_voltages_angle["value"] = sv_sv_voltages_angle["angle"]
        sv_sv_voltages_angle["measurement_type"] = "angle"
        sv_sv_voltages_angle["std_dev"] = 0.001
        self._copy_to_measurement(sv_sv_voltages_angle)

        # ---------------------------------------measure: line---------------------------------------------------
        sigma_line = 0.03
        line_temp = self.net.line[["name", "from_bus", "to_bus", sc["t_from"], sc["t_to"]]].copy()
        line_temp["p_from"] = pd.merge(
            line_temp[sc["t_from"]], sv_powerflow["p"], left_on=sc["t_from"], right_index=True
        )["p"]
        line_temp["p_to"] = pd.merge(line_temp[sc["t_to"]], sv_powerflow["p"], left_on=sc["t_to"], right_index=True)[
            "p"
        ]
        line_temp["q_from"] = pd.merge(
            line_temp[sc["t_from"]], sv_powerflow["q"], left_on=sc["t_from"], right_index=True
        )["q"]
        line_temp["q_to"] = pd.merge(line_temp[sc["t_to"]], sv_powerflow["q"], left_on=sc["t_to"], right_index=True)[
            "q"
        ]

        line_temp = line_temp.dropna(subset=["p_from", "p_to", "q_from", "q_to"], thresh=4)

        line_temp["stddev_line_from_p"] = abs(line_temp.p_from) * sigma_line + 1.0
        line_temp["stddev_line_to_p"] = abs(line_temp.p_to) * sigma_line + 1.0
        line_temp["stddev_line_from_q"] = abs(line_temp.q_from) * sigma_line + 1.0
        line_temp["stddev_line_to_q"] = abs(line_temp.q_to) * sigma_line + 1.0
        line_temp["element_type"] = "line"
        line_temp["element"] = line_temp.index[:]
        # copy the data into the measurement dataframe
        # ---------------------------------------measure: line p from---------------------------------------------------
        line_temp["measurement_type"] = "p"
        line_temp["value"] = line_temp.p_from
        line_temp["std_dev"] = line_temp.stddev_line_from_p
        line_temp["side"] = line_temp.from_bus
        line_temp = pd.merge(line_temp, sv_powerflow, left_on=sc["t_from"], right_index=True)
        self._copy_to_measurement(line_temp)
        line_temp = line_temp.drop(columns=sv_powerflow.columns)
        # ---------------------------------------measure: line p to---------------------------------------------------
        line_temp["value"] = line_temp.p_to
        line_temp["std_dev"] = line_temp.stddev_line_to_p
        line_temp["side"] = line_temp.to_bus
        line_temp = pd.merge(line_temp, sv_powerflow, left_on=sc["t_to"], right_index=True)
        self._copy_to_measurement(line_temp)
        line_temp = line_temp.drop(columns=sv_powerflow.columns)
        # ---------------------------------------measure: line q from---------------------------------------------------
        line_temp["measurement_type"] = "q"
        line_temp["value"] = line_temp.q_from
        line_temp["std_dev"] = line_temp.stddev_line_from_q
        line_temp["side"] = line_temp.from_bus
        line_temp = pd.merge(line_temp, sv_powerflow, left_on=sc["t_from"], right_index=True)
        self._copy_to_measurement(line_temp)
        line_temp = line_temp.drop(columns=sv_powerflow.columns)
        # ---------------------------------------measure: line q to---------------------------------------------------
        line_temp["value"] = line_temp.q_to
        line_temp["std_dev"] = line_temp.stddev_line_to_q
        line_temp["side"] = line_temp.to_bus
        line_temp = pd.merge(line_temp, sv_powerflow, left_on=sc["t_to"], right_index=True)
        self._copy_to_measurement(line_temp)

        # ---------------------------------------measure: trafo---------------------------------------------------
        sigma_trafo = 0.03
        trafo_temp = self.net.trafo[["name", "hv_bus", "lv_bus", sc["t_hv"], sc["t_lv"]]].copy()
        # if trafo_temp.index.size > 0:
        trafo_temp["p_hv"] = pd.merge(trafo_temp[sc["t_hv"]], sv_powerflow["p"], left_on=sc["t_hv"], right_index=True)[
            "p"
        ]
        trafo_temp["p_lv"] = pd.merge(trafo_temp[sc["t_lv"]], sv_powerflow["p"], left_on=sc["t_lv"], right_index=True)[
            "p"
        ]
        trafo_temp["q_hv"] = pd.merge(trafo_temp[sc["t_hv"]], sv_powerflow["q"], left_on=sc["t_hv"], right_index=True)[
            "q"
        ]
        trafo_temp["q_lv"] = pd.merge(trafo_temp[sc["t_lv"]], sv_powerflow["q"], left_on=sc["t_lv"], right_index=True)[
            "q"
        ]

        trafo_temp = trafo_temp.dropna(subset=["p_hv", "p_lv", "q_hv", "q_lv"], thresh=4)

        trafo_temp["stddev_trafo_hv_p"] = abs(trafo_temp.p_hv) * sigma_trafo + 1.0
        trafo_temp["stddev_trafo_lv_p"] = abs(trafo_temp.p_lv) * sigma_trafo + 1.0
        trafo_temp["stddev_trafo_hv_q"] = abs(trafo_temp.q_hv) * sigma_trafo + 1.0
        trafo_temp["stddev_trafo_lv_q"] = abs(trafo_temp.q_lv) * sigma_trafo + 1.0
        trafo_temp["element_type"] = "trafo"
        trafo_temp["element"] = trafo_temp.index[:]
        # copy the data into the measurement dataframe
        # ---------------------------------------measure: trafo p hv---------------------------------------------------
        trafo_temp["measurement_type"] = "p"
        trafo_temp["value"] = trafo_temp.p_hv
        trafo_temp["std_dev"] = trafo_temp.stddev_trafo_hv_p
        trafo_temp["side"] = trafo_temp.hv_bus
        trafo_temp = pd.merge(trafo_temp, sv_powerflow, left_on=sc["t_hv"], right_index=True)
        self._copy_to_measurement(trafo_temp)
        trafo_temp = trafo_temp.drop(columns=sv_powerflow.columns)
        # ---------------------------------------measure: trafo p lv---------------------------------------------------
        trafo_temp["value"] = trafo_temp.p_lv
        trafo_temp["std_dev"] = trafo_temp.stddev_trafo_lv_p
        trafo_temp["side"] = trafo_temp.lv_bus
        trafo_temp = pd.merge(trafo_temp, sv_powerflow, left_on=sc["t_lv"], right_index=True)
        self._copy_to_measurement(trafo_temp)
        trafo_temp = trafo_temp.drop(columns=sv_powerflow.columns)
        # ---------------------------------------measure: trafo q hv---------------------------------------------------
        trafo_temp["measurement_type"] = "q"
        trafo_temp["value"] = trafo_temp.q_hv
        trafo_temp["std_dev"] = trafo_temp.stddev_trafo_hv_q
        trafo_temp["side"] = trafo_temp.hv_bus
        trafo_temp = pd.merge(trafo_temp, sv_powerflow, left_on=sc["t_hv"], right_index=True)
        self._copy_to_measurement(trafo_temp)
        trafo_temp = trafo_temp.drop(columns=sv_powerflow.columns)
        # ---------------------------------------measure: trafo q lv---------------------------------------------------
        trafo_temp["value"] = trafo_temp.q_lv
        trafo_temp["std_dev"] = trafo_temp.stddev_trafo_lv_q
        trafo_temp["side"] = trafo_temp.lv_bus
        trafo_temp = pd.merge(trafo_temp, sv_powerflow, left_on=sc["t_lv"], right_index=True)
        self._copy_to_measurement(trafo_temp)

        # ---------------------------------------measure: trafo3w---------------------------------------------------
        sigma_trafo3w = 0.03
        trafo3w_temp = self.net.trafo3w[
            ["name", "hv_bus", "mv_bus", "lv_bus", sc["t_hv"], sc["t_mv"], sc["t_lv"]]
        ].copy()
        trafo3w_temp["p_hv"] = pd.merge(
            trafo3w_temp[sc["t_hv"]], sv_powerflow["p"], left_on=sc["t_hv"], right_index=True
        )["p"]
        trafo3w_temp["p_mv"] = pd.merge(
            trafo3w_temp[sc["t_mv"]], sv_powerflow["p"], left_on=sc["t_mv"], right_index=True
        )["p"]
        trafo3w_temp["p_lv"] = pd.merge(
            trafo3w_temp[sc["t_lv"]], sv_powerflow["p"], left_on=sc["t_lv"], right_index=True
        )["p"]
        trafo3w_temp["q_hv"] = pd.merge(
            trafo3w_temp[sc["t_hv"]], sv_powerflow["q"], left_on=sc["t_hv"], right_index=True
        )["q"]
        trafo3w_temp["q_mv"] = pd.merge(
            trafo3w_temp[sc["t_mv"]], sv_powerflow["q"], left_on=sc["t_mv"], right_index=True
        )["q"]
        trafo3w_temp["q_lv"] = pd.merge(
            trafo3w_temp[sc["t_lv"]], sv_powerflow["q"], left_on=sc["t_lv"], right_index=True
        )["q"]

        trafo3w_temp = trafo3w_temp.dropna(subset=["p_hv", "p_mv", "p_lv", "q_hv", "q_mv", "q_lv"], thresh=6)

        trafo3w_temp["stddev_trafo_hv_p"] = abs(trafo3w_temp.p_hv) * sigma_trafo3w + 1.0
        trafo3w_temp["stddev_trafo_mv_p"] = abs(trafo3w_temp.p_mv) * sigma_trafo3w + 1.0
        trafo3w_temp["stddev_trafo_lv_p"] = abs(trafo3w_temp.p_lv) * sigma_trafo3w + 1.0
        trafo3w_temp["stddev_trafo_hv_q"] = abs(trafo3w_temp.q_hv) * sigma_trafo3w + 1.0
        trafo3w_temp["stddev_trafo_mv_q"] = abs(trafo3w_temp.q_mv) * sigma_trafo3w + 1.0
        trafo3w_temp["stddev_trafo_lv_q"] = abs(trafo3w_temp.q_lv) * sigma_trafo3w + 1.0
        trafo3w_temp["element_type"] = "trafo3w"
        trafo3w_temp["element"] = trafo3w_temp.index[:]
        # copy the data into the measurement dataframe
        # ---------------------------------------measure: trafo3w p hv---------------------------------------------
        trafo3w_temp["measurement_type"] = "p"
        trafo3w_temp["value"] = trafo3w_temp.p_hv
        trafo3w_temp["std_dev"] = trafo3w_temp.stddev_trafo_hv_p
        trafo3w_temp["side"] = trafo3w_temp.hv_bus
        trafo3w_temp = pd.merge(trafo3w_temp, sv_powerflow, left_on=sc["t_hv"], right_index=True)
        self._copy_to_measurement(trafo3w_temp)
        trafo3w_temp = trafo3w_temp.drop(columns=sv_powerflow.columns)
        # ---------------------------------------measure: trafo3w p mv---------------------------------------------
        trafo3w_temp["value"] = trafo3w_temp.p_mv
        trafo3w_temp["std_dev"] = trafo3w_temp.stddev_trafo_mv_p
        trafo3w_temp["side"] = trafo3w_temp.mv_bus
        trafo3w_temp = pd.merge(trafo3w_temp, sv_powerflow, left_on=sc["t_mv"], right_index=True)
        self._copy_to_measurement(trafo3w_temp)
        trafo3w_temp = trafo3w_temp.drop(columns=sv_powerflow.columns)
        # ---------------------------------------measure: trafo3w p lv---------------------------------------------
        trafo3w_temp["value"] = trafo3w_temp.p_lv
        trafo3w_temp["std_dev"] = trafo3w_temp.stddev_trafo_lv_p
        trafo3w_temp["side"] = trafo3w_temp.lv_bus
        trafo3w_temp = pd.merge(trafo3w_temp, sv_powerflow, left_on=sc["t_lv"], right_index=True)
        self._copy_to_measurement(trafo3w_temp)
        trafo3w_temp = trafo3w_temp.drop(columns=sv_powerflow.columns)
        # ---------------------------------------measure: trafo3w q hv---------------------------------------------
        trafo3w_temp["measurement_type"] = "q"
        trafo3w_temp["value"] = trafo3w_temp.q_hv
        trafo3w_temp["std_dev"] = trafo3w_temp.stddev_trafo_hv_q
        trafo3w_temp["side"] = trafo3w_temp.hv_bus
        trafo3w_temp = pd.merge(trafo3w_temp, sv_powerflow, left_on=sc["t_hv"], right_index=True)
        self._copy_to_measurement(trafo3w_temp)
        trafo3w_temp = trafo3w_temp.drop(columns=sv_powerflow.columns)
        # ---------------------------------------measure: trafo3w q mv---------------------------------------------
        trafo3w_temp["value"] = trafo3w_temp.q_mv
        trafo3w_temp["std_dev"] = trafo3w_temp.stddev_trafo_mv_q
        trafo3w_temp["side"] = trafo3w_temp.mv_bus
        trafo3w_temp = pd.merge(trafo3w_temp, sv_powerflow, left_on=sc["t_mv"], right_index=True)
        self._copy_to_measurement(trafo3w_temp)
        trafo3w_temp = trafo3w_temp.drop(columns=sv_powerflow.columns)
        # ---------------------------------------measure: trafo3w q lv---------------------------------------------
        trafo3w_temp["value"] = trafo3w_temp.q_lv
        trafo3w_temp["std_dev"] = trafo3w_temp.stddev_trafo_lv_q
        trafo3w_temp["side"] = trafo3w_temp.lv_bus
        trafo3w_temp = pd.merge(trafo3w_temp, sv_powerflow, left_on=sc["t_lv"], right_index=True)
        self._copy_to_measurement(trafo3w_temp)

        # remove NaN values
        self.net.measurement = self.net.measurement.dropna(subset=["value"])
        # set the element from float to default uint32
        self._set_measurement_element_datatype()

        self.logger.info("Needed time for creating the measurements: %ss" % (time.time() - time_start))

    def map_sv_data_from_assets(self):
        self.logger.info("--------------------------- Updating assets from SV ---------------------------")
        time_start = time.time()
        sc = cim_tools.get_pp_net_special_columns_dict()
        # get the measurements from the sv profile and set the Terminal as index
        sv_powerflow_g = self.cim["sv"]["SvPowerFlow"][["Terminal", "p", "q"]]
        sv_powerflow_g["p"] *= -1
        sv_powerflow_g["q"] *= -1
        sv_powerflow_g = sv_powerflow_g.set_index("Terminal").to_dict()
        sv_powerflow_l = self.cim["sv"]["SvPowerFlow"][["Terminal", "p", "q"]].set_index("Terminal").to_dict()

        # update sgen
        self.net.sgen.p_mw = self.net.sgen[sc["t"]].map(sv_powerflow_g["p"]).fillna(self.net.sgen.p_mw)
        self.net.sgen.q_mvar = self.net.sgen[sc["t"]].map(sv_powerflow_g["q"]).fillna(self.net.sgen.q_mvar)
        # update gen
        self.net.gen.p_mw = self.net.gen[sc["t"]].map(sv_powerflow_g["p"]).fillna(self.net.gen.p_mw)

        # update load
        self.net.load.p_mw = self.net.load[sc["t"]].map(sv_powerflow_l["p"]).fillna(self.net.load.p_mw)
        self.net.load.q_mvar = self.net.load[sc["t"]].map(sv_powerflow_l["q"]).fillna(self.net.load.q_mvar)

        # update ward
        self.net.ward.ps_mw = self.net.ward[sc["t"]].map(sv_powerflow_l["p"]).fillna(self.net.ward.ps_mw)
        self.net.ward.qs_mvar = self.net.ward[sc["t"]].map(sv_powerflow_l["q"]).fillna(self.net.ward.qs_mvar)
        # update xward
        self.net.xward.ps_mw = self.net.xward[sc["t"]].map(sv_powerflow_l["p"]).fillna(self.net.xward.ps_mw)
        self.net.xward.qs_mvar = self.net.xward[sc["t"]].map(sv_powerflow_l["q"]).fillna(self.net.xward.qs_mvar)

        # update shunts
        sv_scs = self.cim["sv"]["SvShuntCompensatorSections"][["ShuntCompensator", "sections"]]
        sv_scs = sv_scs.set_index("ShuntCompensator")
        self.net.shunt.step = self.net.shunt[sc["o_id"]].map(sv_scs["sections"]).fillna(self.net.shunt.step)

        # update trafo tap changer position
        sv_ts = self.cim["sv"]["SvTapStep"][["TapChanger", "position"]].set_index("TapChanger")
        self.net.trafo.tap_pos = self.net.trafo[sc["tc_id"]].map(sv_ts["position"]).fillna(self.net.trafo.tap_pos)
        self.net.trafo.tap2_pos = self.net.trafo[sc["tc2_id"]].map(sv_ts["position"]).fillna(self.net.trafo.tap2_pos)
        self.net.trafo3w.tap_pos = self.net.trafo3w[sc["tc_id"]].map(sv_ts["position"]).fillna(self.net.trafo3w.tap_pos)

        self.logger.info(f"Needed time for updating the assets: {time.time() - time_start}s")
