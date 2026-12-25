# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

__all__ = ["to_ppc"]

import logging
from typing import Literal

import numpy.typing as npt
from numpy import allclose, any, delete, zeros

from pandapower.auxiliary import _add_ppc_options
from pandapower.network import pandapowerNet
from pandapower.opf.validate_opf_input import _check_necessary_opf_parameters
from pandapower.powerflow import _pd2ppc
from pandapower.pypower.idx_brch import BR_B_ASYM, BR_G, BR_G_ASYM, BR_R_ASYM, BR_X_ASYM, TAP

logger = logging.getLogger(__name__)


def to_ppc(
    net: pandapowerNet,
    calculate_voltage_angles: bool = True,
    trafo_model: Literal["t", "pi"] = "t",
    switch_rx_ratio: float = 2.0,
    check_connectivity: bool = True,
    voltage_depend_loads: bool = False,
    init: Literal["flat", "results"] = "results",
    mode: Literal["opf", "pf"] | None = None,
    take_slack_vm_limits: bool = True,
):
    """
    This function converts a pandapower net to a pypower case file.

    Parameters:
        net: The pandapower net.
        calculate_voltage_angles (bool, False): consider voltage angles in loadflow calculation If True, voltage angles
            of ext_grids and transformer shifts are considered in the loadflow calculation. Considering the voltage
            angles is only necessary in meshed networks that are usually found in higher networks.
        trafo_model: transformer equivalent circuit model pandapower provides two equivalent circuit models
            for the transformer:

            - "t" - transformer is modeled as equivalent with the T-model.
            - "pi" - transformer is modeled as equivalent PI-model.

            The "pi" - Model is not recommended, since it is less exact than the T-model. It is only recommended for
            validation with other software that uses the pi-model.
        switch_rx_ratio: rx_ratio of bus-bus-switches. If the impedance of switches defined in
            net.switch.z_ohm is zero, buses connected by a closed bus-bus switch are fused to model an ideal bus. Closed
            bus-bus switches, whose impedance z_ohm is not zero, are modelled as branches with resistance and reactance
            according to net.switch.z_ohm and switch_rx_ratio.
        check_connectivity: Perform an extra connectivity test after the conversion from pandapower to
            PYPOWER If True, an extra connectivity test based on SciPy Compressed Sparse Graph Routines is performed. If
            the check finds unsupplied buses, they are set out of service in the ppc
        voltage_depend_loads: consideration of voltage-dependent loads. If False,
            net.load.const_z_p_percent, net.load.const_i_p_percent, net.load.const_z_q_percent and
            net.load.const_i_q_percentare not considered, i.e. net.load.p_mw and net.load.q_mvar are considered as
            constant-power loads.
        init: initialization method of the converter pandapower ppc converter supports two methods for
            initializing the converter:

            - "flat" - flat start with voltage of 1.0pu and angle of 0° at all PQ-buses and 0° for PV buses as initial
              solution
            - "results" - voltage vector from net.res_bus is used as initial solution.

        mode: mode of power flow calculation type ("pf" - power flow, "opf" - optimal power flow or "sc" -
            short circuit). "mode" influences for instance whether opf cost data will be converted or which slack bus
            voltage limits are respected. If "mode" is None, cost data will be respected via mode="opf" if cost data
            exist.
        take_slack_vm_limits: Per default the voltage magnitude limits are assumed as setpoint of the slack
            unit (usually net.ext_grid.vm_pu). To replace that by values from net.bus[["min_vm_pu", "max_vm_pu"]],
            take_slack_vm_limits can be set to False.

    Returns:
        The Pypower casefile for usage with pypower

    Example:
        >>> from pandapower.converter.pypower.to_ppc import to_ppc
        >>> from pandapower.networks.power_system_test_cases import case9
        >>> net = case9()
        >>> ppc = to_ppc(net)
    """
    if mode == "opf" or (mode is None and not (net["poly_cost"].empty and net["pwl_cost"].empty)):
        mode = "opf"
        _check_necessary_opf_parameters(net, logger)
    else:
        mode = "pf"

    # check init values
    if init != "flat":
        if not net.res_bus.shape[0]:
            raise UserWarning(
                "res_bus is empty. Change the input parameter 'init' to 'flat' or "
                "add result values to allow initialization with 'results'."
            )
        elif len(net.bus.index.difference(net.res_bus.index)):
            raise ValueError(
                "The res_bus indices doesn't fit to the bus indices. Change the "
                "input parameter 'init' to flat or correct the res_bus table."
            )

    if mode is None:  # never, but mypy needs to understand that
        raise ValueError("mode is None, this should not happen.")

    # select elements in service
    net["_options"] = {}
    _add_ppc_options(
        net,
        calculate_voltage_angles=calculate_voltage_angles,
        trafo_model=trafo_model,
        check_connectivity=check_connectivity,
        mode=mode,
        switch_rx_ratio=switch_rx_ratio,
        init_vm_pu=init,
        init_va_degree=init,
        enforce_q_lims=True,
        enforce_p_lims=False,
        recycle=None,
        voltage_depend_loads=voltage_depend_loads,
    )

    if net["_options"]["voltage_depend_loads"] and not (
        allclose(net.load.const_z_p_percent.values, 0)
        and allclose(net.load.const_i_p_percent.values, 0)
        and allclose(net.load.const_z_q_percent.values, 0)
        and allclose(net.load.const_i_q_percent.values, 0)
    ):
        logger.error(
            "to_ppc() does not consider voltage depend loads. The i and z parts of "
            "voltage depend loads (MW and MVAr at rated voltage) are set to additional columns 13, 14 (p) and "
            "16, 17 (q) but the p/q part is still unchanged."
        )

    #  do the conversion
    _, ppci = _pd2ppc(net)

    # delete BR_G column as this is added to pandapower afterward, keeping it as extra variable
    # only keep the additional variables in ppc if any values are non-zero
    # todo: test saving & retrieving the data columns with to_ppc, from_ppc
    for ppc_name, brch_col in zip(
        ["branch_r_asym", "branch_x_asym", "branch_g", "branch_g_asym", "branch_b_asym"],
        [BR_R_ASYM, BR_X_ASYM, BR_G, BR_G_ASYM, BR_B_ASYM],
    ):
        if any(col := net._ppc["branch"][:, brch_col]):
            ppci[ppc_name] = col
    ppci["branch"] = delete(ppci["branch"], [BR_R_ASYM, BR_G_ASYM, BR_G, BR_G_ASYM, BR_B_ASYM], axis=1)
    # branches that originate from impedance elements are no transformers: in the pypower/matpower
    # format, a tap ratio of 0 denotes that there is no transformer (the default ratio of 1 would
    # denote a transformer without a tap changer), so mark them accordingly to let from_ppc()
    # convert them back to impedance elements
    branch_lookup = net._pd2ppc_lookups["branch"]
    if "impedance" in branch_lookup:
        start, end = branch_lookup["impedance"]
        # the lookup refers to the rows of the full ppc, while the ppci only contains the
        # in-service branches: build the mask in the coordinates of the full ppc and project
        # it onto the ppci rows with the same "branch_is" selection that created the ppci
        branch_is = ppci["internal"]["branch_is"]
        impedance_branches: npt.NDArray = zeros(len(branch_is), dtype=bool)
        impedance_branches[start:end] = True
        ppci["branch"][impedance_branches[branch_is], TAP] = 0
    if not take_slack_vm_limits:
        slack_bus = min(
            net.ext_grid.bus.loc[net.ext_grid.in_service].tolist()
            + net.gen.bus.loc[net.gen.slack & net.gen.in_service].tolist()
        )
        slack_bus_ppci_pos = net.bus.index[net.bus.in_service].get_loc(slack_bus)
        ppci["bus"][slack_bus_ppci_pos, 11] = net.bus.max_vm_pu.at[slack_bus]
        ppci["bus"][slack_bus_ppci_pos, 12] = net.bus.min_vm_pu.at[slack_bus]

    return ppci
