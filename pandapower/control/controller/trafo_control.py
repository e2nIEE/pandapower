# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

import logging
from typing import Literal

import numpy as np
import pandas as pd

from pandapower.auxiliary import _detect_read_write_flag, read_from_net
from pandapower.control.basic_controller import Controller
from pandapower.network import pandapowerNet
from pandapower.pp_types import Int

logger = logging.getLogger(__name__)


class TrafoController(Controller):
    """
    Trafo Controller with local tap changer voltage control.

    Parameters:
        net: the pandapower net
        element_index: ID of the trafo that is controlled
        side: Side of the transformer where the voltage is controlled ("hv", "mv" or "lv")
        tol: Voltage tolerance band at bus in Percent
        in_service: Indicates if the element is currently active
        element: Type of the controlled trafo ("trafo" or "trafo3w")
        level:
        order:
        recycle: Re-use of internal-data in a time series loop.
    """

    def __init__(
        self,
        net: pandapowerNet,
        element_index: Int,
        side: str,
        tol: float,
        in_service: bool,
        element: Literal["trafo", "trafo3w"],
        level=0,
        order=0,
        recycle: bool = True,
        **kwargs,
    ):
        super().__init__(net, in_service=in_service, level=level, order=order, recycle=recycle)

        self.element = element
        self.element_index = element_index

        self._set_side(side)
        self._set_read_write_flag(net)
        # self._set_valid_controlled_index_and_bus(net)
        self._set_tap_parameters(net)
        self._set_tap_side_coeff(net)
        self._warn_if_no_tap_changer(net)
        self.tol = tol
        self.set_recycle(net)
        self.trafobus = None

        # write kwargs in self
        for key, value in kwargs.items():
            if key == "vm_set_pu":
                continue
            else:
                setattr(self, key, value)

    def _set_read_write_flag(self, net):
        # if someone changes indices of the controller from single index to array and vice versa
        self._read_write_flag, _ = _detect_read_write_flag(net, self.element, self.element_index, "tap_pos")
        if self._read_write_flag == "loc":
            self.element_index = np.array(self.element_index)

    def initialize_control(self, net):
        # in case changes applied to net in the meantime:
        # the update occurs in case the in_service parameter of transformers is changed in the meantime
        # update valid trafo and bus
        # update trafo tap parameters
        # we assume side does not change after the controller is created
        self._set_read_write_flag(net)
        self._update_trafobus(net)
        # self._set_valid_controlled_index_and_bus(net)
        if self.nothing_to_do(net):
            return
        self._set_tap_parameters(net)
        self._set_tap_side_coeff(net)

    def _update_trafobus(self, net):
        self.trafobus = read_from_net(net, self.element, self.element_index, self.side + "_bus", self._read_write_flag)

    def nothing_to_do(self, net):
        element_in_service = read_from_net(net, self.element, self.element_index, "in_service", self._read_write_flag)
        ext_grid_bus = np.isin(self.trafobus, net.ext_grid.loc[net.ext_grid.in_service, "bus"].values)
        element_index_in_net = np.isin(self.element_index, net[self.element].index.values)
        self.controlled = np.logical_and(
            np.logical_and(element_in_service, element_index_in_net), np.logical_not(ext_grid_bus)
        )
        if isinstance(self.element_index, (np.int64, int)):
            # if the controller shouldn't do anything, return True
            return bool(
                not element_in_service
                or ext_grid_bus
                or not element_index_in_net
                or (self._read_write_flag != "single_index" and len(self.element_index) == 0)
            )
        else:
            # if the controller shouldn't do anything, return True
            return bool(
                np.all(~element_in_service[self.controlled])
                or np.all(ext_grid_bus[self.controlled])
                or np.all(~element_index_in_net[self.controlled])
                or (self._read_write_flag != "single_index" and len(self.element_index) == 0)
            )

    def _set_tap_side_coeff(self, net):
        tap_side = read_from_net(net, self.element, self.element_index, "tap_side", self._read_write_flag)
        tap_side_contains_na = pd.isna(tap_side) if pd.api.types.is_scalar(tap_side) else pd.isna(tap_side).any()
        if (
            tap_side_contains_na
            or (len(np.setdiff1d(tap_side, ["hv", "lv"])) > 0 and self.element == "trafo")
            or (len(np.setdiff1d(tap_side, ["hv", "lv", "mv"])) > 0 and self.element == "trafo3w")
        ):
            raise ValueError(
                f"Trafo tap side (in net.{self.element}) has to be either hv or lv, "
                f"but received: {tap_side} for trafo {self.element_index}"
            )

        if self._read_write_flag == "single_index":
            self.tap_side_coeff = 1 if tap_side == "hv" else -1
            if self.side == "hv":
                self.tap_side_coeff *= -1
            if pd.notna(self.tap_step_percent) and self.tap_step_percent < 0:
                self.tap_side_coeff *= -1
        else:
            self.tap_side_coeff = np.where(tap_side == "hv", 1, -1)
            self.tap_side_coeff[self.side == "hv"] *= -1
            self.tap_side_coeff[self.tap_step_percent < 0] *= -1

    def _set_side(self, side):
        if self.element == "trafo":
            if side not in ["hv", "lv"]:
                raise UserWarning(f"side has to be 'hv' or 'lv' for high/low voltage, received {side}")
        elif self.element == "trafo3w":
            if side not in ["hv", "mv", "lv"]:
                raise UserWarning(f"side has to be 'hv', 'mv' or 'lv' for high/middle/low voltage, received {side}")
        else:
            raise UserWarning(f"unknown trafo type, received {self.element}")

        self.side = side

    def _set_valid_controlled_index_and_bus(self, net):
        element_in_service = read_from_net(net, self.element, self.element_index, "in_service", self._read_write_flag)
        ext_grid_bus = np.isin(self.trafobus, net.ext_grid.loc[net.ext_grid.in_service, "bus"].values)
        element_index_in_net = np.isin(self.element_index, net[self.element].index.values)
        self.controlled = np.logical_and(
            np.logical_and(element_in_service, element_index_in_net), np.logical_not(ext_grid_bus)
        )
        if self._read_write_flag != "single_index":
            self.element_index = self.element_index[self.controlled]
            self.trafobus = self.trafobus[self.controlled]

        if np.all(~self.controlled):
            logger.warning("All controlled buses are not valid: controller has no effect")

    def _set_tap_parameters(self, net):
        self.tap_min = read_from_net(net, self.element, self.element_index, "tap_min", self._read_write_flag)
        self.tap_max = read_from_net(net, self.element, self.element_index, "tap_max", self._read_write_flag)
        self.tap_neutral = read_from_net(net, self.element, self.element_index, "tap_neutral", self._read_write_flag)
        self.tap_step_percent = read_from_net(
            net, self.element, self.element_index, "tap_step_percent", self._read_write_flag
        )
        self.tap_step_degree = read_from_net(
            net, self.element, self.element_index, "tap_step_degree", self._read_write_flag
        )

        self.tap_pos = read_from_net(net, self.element, self.element_index, "tap_pos", self._read_write_flag)
        if self._read_write_flag == "single_index":
            self.tap_sign = 1 if pd.isna(self.tap_step_degree) else np.sign(np.cos(np.deg2rad(self.tap_step_degree)))
            if (self.tap_sign == 0) | (np.isnan(self.tap_sign)):
                self.tap_sign = 1
            if pd.isna(self.tap_pos):
                self.tap_pos = self.tap_neutral
        else:
            self.tap_sign = np.where(
                pd.isna(self.tap_step_degree), 1, np.sign(np.cos(np.deg2rad(self.tap_step_degree)))
            )
            self.tap_sign = np.where((self.tap_sign == 0) | (np.isnan(self.tap_sign)), 1, self.tap_sign)
            self.tap_pos = np.where(np.isnan(self.tap_pos), self.tap_neutral, self.tap_pos)

        if np.any(pd.isna(self.tap_min)) or np.any(pd.isna(self.tap_max)) or np.any(pd.isna(self.tap_step_percent)):
            logger.error(
                "Trafo-Controller has been initialized with NaN values, check "
                "net.trafo.tap_pos etc. if they are set correctly!"
            )

    def _warn_if_no_tap_changer(self, net):
        """
        Logs a warning if a controlled transformer has no tap changer model (tap_changer_type is not set and no
        tap_dependency_table is used). The tap position of such a transformer has no effect on the power flow, so
        the controller would move tap_pos without changing any voltage.
        """
        table = net[self.element]
        index = np.atleast_1d(self.element_index)
        index = index[np.isin(index, table.index)]
        if not len(index):
            return
        if "tap_changer_type" in table.columns:
            tap_changer_type = table.loc[index, "tap_changer_type"]
            no_tap_changer = (tap_changer_type.isna() | tap_changer_type.eq("")).to_numpy(dtype=bool)
        else:
            no_tap_changer = np.ones(len(index), dtype=bool)
        if "tap_dependency_table" in table.columns:
            no_tap_changer = no_tap_changer & ~table.loc[index, "tap_dependency_table"].eq(True).to_numpy(
                dtype=bool, na_value=False
            )
        if no_tap_changer.any():
            logger.warning(
                f"Trafo-Controller controls {self.element} {index[no_tap_changer].tolist()} without "
                "tap_changer_type. The tap position of a transformer without tap changer model has no effect on "
                "the power flow, so the controller cannot change any voltage. Set tap_changer_type, e.g. to "
                "'Ratio' for an in-phase ratio changer."
            )

    def set_recycle(self, net):
        allowed_elements = ["trafo", "trafo3w"]
        if net.controller.at[self.index, "recycle"] is False or self.element not in allowed_elements:
            # if recycle is set to False by the user when creating the controller it is deactivated or when
            # const control controls an element which is not able to be recycled
            net.controller.at[self.index, "recycle"] = False
            return
        # these variables determine what is re-calculated during a time series run
        recycle = {"trafo": True, "gen": False, "bus_pq": False}
        net.controller.at[self.index, "recycle"] = recycle

    # def timestep(self, net):
    #     self.tap_pos = net[self.element].at[self.element_index, "tap_pos"]

    def __repr__(self):
        return f"{self.__class__.__name__} of {self.element} {self.element_index}"

    def __str__(self):
        return f"{self.__class__.__name__} of {self.element} {self.element_index}"
