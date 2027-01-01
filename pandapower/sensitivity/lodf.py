# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

__all__ = [
    "run_lodf",
    "run_lodf_dc_n1",
    "verify_dc_n1_with_lodf",
    "verify_lodf",
]

import logging
from copy import deepcopy
from itertools import product

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.sparse.linalg import splu

from pandapower.create import create_load
from pandapower.network import pandapowerNet
from pandapower.pypower.make_b_dc import calc_b_from_branch
from pandapower.pypower.make_lodf import makeLODF
from pandapower.run import rundcpp
from pandapower.sensitivity.ptdf import _get_ptdf_perturb, _make_ptdf_ppci
from pandapower.sensitivity.utils import (
    BR_NAN_CHECK,
    BR_PTDF_MAPPING,
    BR_PTDF_MAPPING_1,
    BR_SIDE_MAPPING,
    BR_SIDE_MAPPING_1,
    DISCONNECTED_PADDING_VALUE,
    ELE_IX_TYPE,
    _get_branch_lookup,
    _get_outage_branch_ix,
    _get_trafo3w_lookup,
    branch_dict_to_ppci_branch_list,
)

logger = logging.getLogger(__name__)


def _get_lodf_direct(
    net: pandapowerNet,
    outage_branch_type: str,
    outage_branch_ix=None,
    using_sparse_solver=True,
    random_verify=False,
    branch_dict: dict[str, list[int] | None] | None = None,
    reduced=True,
) -> dict:
    """Calculate the LODF (ratio without unit) of a pp branch from the outage of a pp branch with pypower matrices."""
    if net.bus.shape[0] > 3000 and not using_sparse_solver:
        logger.warning("Calculating lodf for large network, switched to sparse solver!")
        using_sparse_solver = True

    selected = outage_branch_ix is not None
    if outage_branch_type is not None:
        outage_branch_ix = _get_outage_branch_ix(net, outage_branch_type, outage_branch_ix)

    lodf = None
    if (
        selected
        and using_sparse_solver
        and branch_dict is None
        and outage_branch_type in ("line", "trafo", "impedance")
    ):
        lodf = _get_selected_lodf(net, outage_branch_type, outage_branch_ix)
    if lodf is None:
        lodf = _get_lodf_from_ptdf(net, outage_branch_type, outage_branch_ix, using_sparse_solver, branch_dict, reduced)

    # Verify with random selection of branches
    if random_verify and outage_branch_ix.size >= 3:
        # Skip test if too few elements are calculated
        # Select three random branches and verify against perturb method
        rng = np.random.default_rng()
        verify_branch_ix = rng.choice(a=outage_branch_ix, size=3, replace=False)
        verify_lodf(
            net,
            outage_branch_type=outage_branch_type,
            outage_branch_ix=verify_branch_ix,
            lodf={key: data.loc[:, verify_branch_ix] for key, data in lodf.items()},
        )
    return lodf


def _bridge_branch_mask(ptdf_ppci: np.ndarray) -> np.ndarray:
    return np.any(np.isclose(np.abs(ptdf_ppci), 1, atol=1e-8), axis=1) | np.all(
        np.isclose(np.nan_to_num(ptdf_ppci), 0, atol=1e-8), axis=1
    )


def _get_selected_lodf(net: pandapowerNet, outage_branch_type: str, outage_branch_ix: np.ndarray) -> dict | None:
    """Use the DC power flow matrices for explicit outages on a single-reference AC network."""
    if not net.bus_dc.empty or net.ext_grid.in_service.sum() + (net.gen.slack & net.gen.in_service).sum() != 1:
        return None

    rundcpp(net)
    internal = net._ppc["internal"]
    if len(internal["ref"]) != 1:
        return None

    lookups = {
        name: rows for name in ("line", "trafo", "impedance") if (rows := _get_branch_lookup(net, name)) is not None
    }
    lookups.update(_get_trafo3w_lookup(net) or {})
    positions = net[outage_branch_type].index.get_indexer(outage_branch_ix)
    if np.any(positions < 0):
        raise KeyError(outage_branch_ix[positions < 0])
    outages = lookups[outage_branch_type][positions]
    columns = _solve_lodf_columns(internal, outages)
    results = {(name, outage_branch_type): columns[rows] for name, rows in lookups.items()}
    return _lodf_pp_np_to_df(net, results, outage_branch_type, outage_branch_ix)


def _solve_lodf_columns(internal: dict, outages: np.ndarray) -> np.ndarray:
    """Solve for a unit transfer between the endpoints of each requested in-service branch."""
    # The extra row maps disconnected monitored branches (lookup -1) to NaN.
    result = np.full((internal["Bf"].shape[0] + 1, len(outages)), DISCONNECTED_PADDING_VALUE)
    active = np.flatnonzero(outages >= 0)
    keep = np.arange(internal["Bbus"].shape[0]) != internal["ref"][0]
    if not active.size or not keep.any():
        return result

    lu = splu(internal["Bbus"][keep][:, keep].tocsc())
    bf = internal["Bf"][:, keep]
    cft = internal["Cft"][:, keep]
    # Factor once and bound the dense right-hand sides even for long outage lists.
    block_size = 32
    for start in range(0, len(active), block_size):
        stop = start + block_size
        cols = active[start:stop]
        ids = outages[cols]
        angles = lu.solve(cft[ids].toarray().T)
        transfer = bf @ angles
        # Bbus is symmetric, so scaling each solution by its branch susceptance
        # also gives the corresponding PTDF row for the existing bridge test.
        b = calc_b_from_branch(internal["branch"][ids], len(ids))
        bridges = _bridge_branch_mask(angles.T * b[:, None])
        own = (ids, np.arange(len(ids)))
        with np.errstate(divide="ignore", invalid="ignore"):
            transfer /= 1.0 - transfer[own]
        transfer[own] = -1.0
        transfer[:, bridges] = np.nan
        result[:-1, cols] = transfer
    return result


def _get_lodf_from_ptdf(
    net: pandapowerNet,
    outage_branch_type: str,
    outage_branch_ix,
    using_sparse_solver: bool,
    branch_dict: dict[str, list[int] | None] | None,
    reduced: bool,
) -> dict:
    # If branch_dict not None compute list of ppci branch indices and its branch type intervals as lookup
    branch_ppci_lookup: dict | None = None
    branch_id: list | None = None
    if branch_dict is not None:
        branch_id, branch_ppci_lookup = branch_dict_to_ppci_branch_list(net=net, branch_dict=branch_dict)
    else:
        reduced = False

    ptdf_ppci, ppci = _make_ptdf_ppci(
        net, using_sparse_solver=using_sparse_solver, result_side=0, branch_id=branch_id, reduced=reduced
    )

    # Set super small value to 0 for better numerical stability
    ptdf_ppci[np.isclose(ptdf_ppci, 0, atol=1e-10)] = 0
    # Identify bridge branches not allowed to outage
    bridge_branch_mask = _bridge_branch_mask(ptdf_ppci)

    # Create lodf ppci with ptdf ppci
    if reduced:
        lodf_ppci = makeLODF(ppci["branch"][branch_id], ptdf_ppci)
    else:
        lodf_ppci = makeLODF(ppci["branch"], ptdf_ppci)

    # Set results to default value of bridge branch
    lodf_ppci[:, bridge_branch_mask] = np.nan
    if branch_id is not None and not reduced:
        branch_id_complement = np.setdiff1d(
            np.arange(lodf_ppci.shape[0]), branch_id
        )  # all PPC branches minus the selected ones
        lodf_ppci[:, branch_id_complement] = np.nan
        lodf_ppci[branch_id_complement, :] = np.nan

    # Checkout ppci lodf to pp level
    # lodf pp contains all data
    # Convert numpy array to pandas dataframe with the pandapower element index
    if reduced:
        lodf_pp_np = _lodf_ppci_to_pp(net, lodf_ppci, branch_ppci_lookup=branch_ppci_lookup)
        lodf = _lodf_pp_np_to_df(net, lodf_pp_np, branch_dict=branch_dict)
    else:
        lodf_pp_np = _lodf_ppci_to_pp(net, lodf_ppci)
        lodf = _lodf_pp_np_to_df(net, lodf_pp_np)

    # Select only required data points according to the outage_branch_type
    if outage_branch_type is not None:
        if reduced:
            lodf = {key: value for key, value in lodf.items() if key[1] == outage_branch_type}
        else:
            lodf = {key: value.loc[:, outage_branch_ix] for key, value in lodf.items() if key[1] == outage_branch_type}
    return lodf


def _init_lodf_pp_np(net: pandapowerNet, outage_branch_type: str, num_outage_branch: int) -> dict:
    lodf_pp = {}
    for br_type in ("line", "dcline", "trafo", "impedance"):
        if not net[br_type].empty:
            lodf_pp[(br_type, outage_branch_type)] = np.zeros((net[br_type].shape[0], num_outage_branch), dtype=float)
    if not net.trafo3w.empty:
        for side in ("hv", "mv", "lv"):
            lodf_pp[("trafo3w_" + side, outage_branch_type)] = np.zeros(
                (net.trafo3w.shape[0], num_outage_branch), dtype=float
            )

    for data in lodf_pp.values():
        data[:] = np.nan
    return lodf_pp


def _lodf_ppci_to_pp(net: pandapowerNet, lodf_ppci: np.ndarray, branch_ppci_lookup: dict | None = None):
    # convert the branch sensitivity of the ppci layer to pandapower net layer
    if branch_ppci_lookup is not None:
        pp_ppci_branch_lookups: dict[str, npt.NDArray | range | None] = {
            br_type: range(branch_ppci_lookup[br_type][0], branch_ppci_lookup[br_type][1])
            for br_type in ("line", "trafo", "impedance")
            if br_type in branch_ppci_lookup
        }
        pp_ppci_trafo3w_lookups: dict[str, npt.NDArray | range] | None = {
            side: range(branch_ppci_lookup[side][0], branch_ppci_lookup[side][1])
            for side in ("trafo3w_hv", "trafo3w_mv", "trafo3w_lv")
            if side in branch_ppci_lookup
        }
    else:
        pp_ppci_branch_lookups = {
            br_type: _get_branch_lookup(net, br_type) for br_type in ("line", "trafo", "impedance")
        }
        pp_ppci_trafo3w_lookups = _get_trafo3w_lookup(net)

    lodf_ppci_padding = np.pad(lodf_ppci, ((0, 1), (0, 1)), mode="constant", constant_values=DISCONNECTED_PADDING_VALUE)

    results = {}
    available_branch_types = [br_type for br_type, lookup in pp_ppci_branch_lookups.items() if lookup is not None]

    for goal_br_type, source_br_type in product(available_branch_types, repeat=2):
        results[(goal_br_type, source_br_type)] = lodf_ppci_padding[pp_ppci_branch_lookups[goal_br_type], :][
            :, pp_ppci_branch_lookups[source_br_type]
        ]

    if pp_ppci_trafo3w_lookups is not None:
        # goal_trafo3w_side: ("trafo3w_hv", "trafo3w_mv", "trafo3w_lv")
        for source_br_type in available_branch_types:
            for goal_trafo3w_side in pp_ppci_trafo3w_lookups:
                results[(goal_trafo3w_side, source_br_type)] = lodf_ppci_padding[
                    pp_ppci_trafo3w_lookups[goal_trafo3w_side], :
                ][:, pp_ppci_branch_lookups[source_br_type]]
    return results


def _lodf_pp_np_to_df(
    net: pandapowerNet,
    res_pp_np,
    outage_branch_type: str | None = None,
    outage_branch_ix: ELE_IX_TYPE | None = None,
    branch_dict: dict[str, list[int] | None] | None = None,
) -> dict:
    res = {}
    for key, data in res_pp_np.items():
        data = res_pp_np[key]

        # Avoid inf
        data[np.isinf(data)] = np.nan
        # Find "columns" contains only NaN
        # ATTENTION: following two lines need to be commented out to neglect LODF of isolated lines
        # only_nan_mask = np.all(np.isnan(data), axis=0)
        # data[:, ~only_nan_mask] = np.nan_to_num(data[:, ~only_nan_mask])

        goal_element, source_element = key
        if outage_branch_type is not None:
            if source_element != outage_branch_type:
                # Skip unrequired data point
                continue

            if outage_branch_ix is None:
                outage_branch_ix = net[source_element].index.to_numpy()
        else:
            outage_branch_ix = net[source_element].index.to_numpy()

        goal_br_type = "trafo3w" if goal_element.startswith("trafo3w") else goal_element
        if branch_dict is not None:
            res[key] = pd.DataFrame(data=data, index=branch_dict[goal_br_type], columns=branch_dict[source_element])
        else:
            res[key] = pd.DataFrame(data=data, index=net[goal_br_type].index.to_numpy(), columns=outage_branch_ix)
    return res


def _get_lodf_perturb(
    net: pandapowerNet,
    outage_branch_type: str,
    outage_branch_ix: ELE_IX_TYPE | None = None,
    distributed_slack=True,
    recycle: str | None = "lodf",
) -> dict[tuple[str, str], pd.DataFrame]:
    """Calculate the LODF (ratio without unit) of a pp branch from the outage of a pp branch with the perturb method."""
    # No side selection needed
    THIS_RES_BR_SIDE_MAPPING = BR_SIDE_MAPPING
    net_mod = deepcopy(net)

    # Using net_mod for outage branch, net for original value
    rundcpp(net_mod, distributed_slack=distributed_slack, recycle=recycle)
    net_mod_n1 = deepcopy(net_mod)

    outage_branch_ix = _get_outage_branch_ix(net_mod, outage_branch_type, outage_branch_ix)

    # Init lodf array, Using Numpy array for better performance
    lodf_pp_np = _init_lodf_pp_np(net_mod, outage_branch_type, outage_branch_ix.shape[0])

    outage_res_table, outage_res_type = (
        "res_" + outage_branch_type,
        "p_" + THIS_RES_BR_SIDE_MAPPING[outage_branch_type] + "_mw",
    )

    # number of out of service buses
    num_out_of_service_bus: int = np.sum(np.isnan(net_mod.res_bus.va_degree.to_numpy()))
    # list with the indices of out of service buses
    # list_out_of_service_bus = list(net_mod.res_bus.va_degree[np.isnan(net_mod.res_bus.va_degree.to_numpy())].index)

    outage_p0_series = net_mod[outage_res_table][outage_res_type].copy()

    for ix, br_ix in enumerate(outage_branch_ix):
        if net[outage_branch_type].at[br_ix, "in_service"] == False:
            # Skip out of service branch
            continue
        else:
            if np.isclose(outage_p0_series.at[br_ix], 0, atol=1e-6) & (outage_branch_type != "dcline"):
                bus_0 = net_mod[outage_branch_type].at[br_ix, BR_SIDE_MAPPING[outage_branch_type] + "_bus"]
                bus_1 = net_mod[outage_branch_type].at[br_ix, BR_SIDE_MAPPING_1[outage_branch_type] + "_bus"]

                # If the branch flow close to zero
                # Fix low loading branch with ptdf
                this_ptdf = _get_ptdf_perturb(
                    net_mod, source_bus=np.array([bus_0, bus_1]), distributed_slack=distributed_slack
                )  # distributed slack is default True
                if np.abs(this_ptdf[outage_branch_type + BR_PTDF_MAPPING[outage_branch_type]].at[br_ix, bus_0]) > 0.1:
                    bus_to_add_load = bus_0
                elif (
                    np.abs(this_ptdf[outage_branch_type + BR_PTDF_MAPPING_1[outage_branch_type]].at[br_ix, bus_1]) > 0.1
                ):
                    bus_to_add_load = bus_1
                else:
                    bus_to_add_load = None

                if bus_to_add_load is not None:
                    create_load(net_mod, bus=bus_to_add_load, p_mw=-1)
                    create_load(net_mod_n1, bus=bus_to_add_load, p_mw=-1)
                    logger.info(f"Added load on {br_ix} to fix low loading branch")
                else:
                    logger.warning(f"Add load not possible on {br_ix} to fix low loading branch")
                    continue

                # Update branch p0 in n-0 net
                rundcpp(net_mod, distributed_slack=distributed_slack, recycle=recycle)
                outage_p0_series = net_mod[outage_res_table][outage_res_type].copy()

            elif np.isclose(outage_p0_series.at[br_ix], 0, atol=1e-6) & (outage_branch_type == "dcline"):
                # The flow of a dcline is fixed by its p_mw setpoint, not by the network state, so it cannot be
                # raised by adding an injection or a slack (an unsupplied terminal does not cause zero flow either).
                # With zero pre-outage flow the LODF (delta flow / p0) is undefined -> leave the column NaN.
                logger.warning(f"dcline {br_ix} has zero pre-outage flow (p_mw setpoint is 0), LODF is undefined")
                continue

            net_mod_n1[outage_branch_type].at[br_ix, "in_service"] = False
            rundcpp(
                net_mod_n1,
                outage_branch_type=outage_branch_type,
                outage_branch_ix=br_ix,
                distributed_slack=distributed_slack,
                recycle=recycle,
            )
            net_mod_n1[outage_branch_type].at[br_ix, "in_service"] = True

            if np.sum(np.isnan(net_mod_n1.res_bus.va_degree.to_numpy())) > num_out_of_service_bus:
                # outage of the considered line is resulting in islanding of the network
                logger.warning(f"Outage of line {br_ix} is causing isolated nodes!")

            # calculate the LODF factor
            for br_type in ("line", "dcline", "trafo", "impedance"):
                br_res_table, br_res_type, br_res_nan = (
                    "res_" + br_type,
                    "p_" + THIS_RES_BR_SIDE_MAPPING[br_type] + "_mw",
                    BR_NAN_CHECK[br_type],
                )
                if not net[br_type].empty:
                    lodf_pp_np[(br_type, outage_branch_type)][:, ix] = (
                        net_mod_n1[br_res_table][br_res_type].to_numpy() - net_mod[br_res_table][br_res_type].to_numpy()
                    ) / outage_p0_series.at[br_ix]
                    # replace LODF factors with NaN values,
                    # if the considered net element has NaN values in predefined columns
                    lodf_pp_np[(br_type, outage_branch_type)][net_mod_n1[br_res_table][br_res_nan].isna(), ix] = np.nan

            if not net.trafo3w.empty:
                for side in ("hv", "mv", "lv"):
                    br_res_type = "p_" + side + "_mw"
                    lodf_pp_np[("trafo3w_" + side, outage_branch_type)][:, ix] = (
                        net_mod_n1["res_trafo3w"][br_res_type].to_numpy()
                        - net_mod["res_trafo3w"][br_res_type].to_numpy()
                    ) / outage_p0_series.at[br_ix]
                    # replace LODF factors with NaN values,
                    # if the considered net element has NaN values in predefined columns
                    lodf_pp_np[("trafo3w_" + side, outage_branch_type)][
                        net_mod_n1["res_trafo3w"][br_res_type].isna(), ix
                    ] = np.nan

    # lodf pp contains only a subset
    lodf = _lodf_pp_np_to_df(net, lodf_pp_np, outage_branch_type=outage_branch_type, outage_branch_ix=outage_branch_ix)
    return lodf


# Example application function with LODF
def _get_dc_n1_with_lodf(
    net: pandapowerNet,
    outage_branch_type,
    outage_branch_ix: ELE_IX_TYPE | None = None,
    result_side: int = 0,
    lodf: dict | None = None,
):
    """Calculate p_mw of a side of a branch under the outage of another branch with the LODF method."""
    THIS_RES_BR_SIDE_MAPPING = BR_SIDE_MAPPING if result_side == 0 else BR_SIDE_MAPPING_1

    if lodf is None:
        lodf = _get_lodf_direct(
            net, outage_branch_type=outage_branch_type, outage_branch_ix=outage_branch_ix, random_verify=False
        )

    outage_branch_ix = _get_outage_branch_ix(net, outage_branch_type, outage_branch_ix)

    res_n1_pp_np = _init_lodf_pp_np(net, outage_branch_type, outage_branch_ix.shape[0])

    rundcpp(net, distributed_slack=True)
    outage_br_p0_series = net["res_" + outage_branch_type][
        "p_" + THIS_RES_BR_SIDE_MAPPING[outage_branch_type] + "_mw"
    ].copy()
    for ix, br_ix in enumerate(outage_branch_ix):
        for br_type in ("line", "trafo", "impedance"):
            if not net[br_type].empty:
                this_lodf = lodf[(br_type, outage_branch_type)].loc[:, br_ix].to_numpy()
                # Skip invalid branch and branch with zero flow
                if np.all(np.isnan(this_lodf)) or np.isclose(outage_br_p0_series.at[br_ix], 0, atol=1e-6):
                    logger.info(f"""{outage_branch_type}: {ix} skipped!
                                     p_mw: {np.abs(outage_br_p0_series.at[br_ix]):.2f}""")
                    continue
                res_n1_pp_np[(br_type, outage_branch_type)][:, ix] = (
                    net["res_" + br_type]["p_" + THIS_RES_BR_SIDE_MAPPING[br_type] + "_mw"]
                    + this_lodf * outage_br_p0_series.at[br_ix]
                )

        if not net.trafo3w.empty:
            for side in ("hv", "mv", "lv"):
                this_lodf = lodf[("trafo3w_" + side, outage_branch_type)].loc[:, br_ix].to_numpy()
                # Skip invalid outage branch
                if np.all(np.isnan(this_lodf)):
                    continue
                # Sign correction considered already in LODF
                res_n1_pp_np[("trafo3w_" + side, outage_branch_type)][:, ix] = (
                    net["res_trafo3w"]["p_" + side + "_mw"] + this_lodf * outage_br_p0_series.at[br_ix]
                )

    res_n1 = _lodf_pp_np_to_df(
        net, res_n1_pp_np, outage_branch_type=outage_branch_type, outage_branch_ix=outage_branch_ix
    )
    return res_n1


def run_lodf(
    net: pandapowerNet,
    outage_branch_type: str,
    outage_branch_ix: ELE_IX_TYPE | None = None,
    distributed_slack: bool = True,
    perturb: bool = False,
    recycle: str | None = None,
    using_sparse_solver: bool = True,
    random_verify: bool = False,
    branch_dict: dict[str, list[int] | None] | None = None,
    reduced: bool = True,
) -> dict[tuple[str, str], pd.DataFrame]:
    """
    Calculate the LODF (ratio without unit) of pp branches from the outage of a pp branch.

    The LODF is calculated with pypower matrices or with the perturb method. The LODF is defined as:
    (p_{side}_mw_new - p_{side}_mw_old) / (p_{side}_mw_outage) Side corresponds to the pandapower results
    definition, for LODF calculation both sides give the same result, thus no side definition required

    Parameters:
        net: A pandapower network
        outage_branch_type: The name of the type of the outage branch ("line", "trafo", "impedance")
        outage_branch_ix: The pandapower index of the outage branch (int/list/np.ndarray), if None then all branches
            will be used (except bridge branch and very low loading branch). With a single slack on an AC network,
            the sparse direct method solves only for the requested outages when branch_dict is None.
        distributed_slack: Only passed to the DC power flows of the perturb method, where it currently has no effect,
            since rundcpp does not support a distributed slack. The LODF does not depend on the slack, since an outage
            does not change the injections. The direct method logs a warning if this is True, so pass False with
            perturb=False.
        perturb: Set True to run a separate DC power flow for each outage.
        using_sparse_solver: Select whether sparse linear system should be used (more efficient for large network)
        random_verify: Set to True to check the direct version against perturb version with 3 randomly selected elements
        branch_dict: dictionary with keys "line", "trafo", "impedance", "trafo3w"; if not None the computation is
            restricted to the branch indices given in the dict
        reduced: if True, the output is reduced to the branches given in branch_dict
        recycle: if True, recycles the previous

    Returns:
        DataFrame(data=lodf, index=goal_branch_pp_index, columns=outage_branch_ix)} with goal_branch_type in ("line",
            "trafo", "impedance", "trafo3w_{hv,mv,lv}") and outage_branch_type in ("line", "trafo", "impedance")
    """
    if perturb and outage_branch_ix is None:
        logger.info("If a lot of branch required in lodf, please set perturb to False!")

    if perturb:
        if recycle == "lodf" and distributed_slack == True:
            logger.warning("distributed_slack deactivated! recycling does not allow distributed slack")
        lodf = _get_lodf_perturb(
            net,
            outage_branch_type=outage_branch_type,
            outage_branch_ix=outage_branch_ix,
            distributed_slack=distributed_slack,
            recycle=recycle,
        )
    else:
        if distributed_slack:
            logger.warning("distributed_slack deactivated! Distirbuted slacks are used as Vref! Only Perturb Possible")
        lodf = _get_lodf_direct(
            net,
            outage_branch_type=outage_branch_type,
            outage_branch_ix=outage_branch_ix,
            using_sparse_solver=using_sparse_solver,
            random_verify=random_verify,
            branch_dict=branch_dict,
            reduced=reduced,
        )

    if (
        outage_branch_ix is not None
        and (np.isscalar(outage_branch_ix) or len(outage_branch_ix) == 1)
        and np.all(np.isnan(lodf[("line", outage_branch_type)].to_numpy()))
    ):
        # if only one branch selected for outage,
        # raise an error when not allowed to outage
        # logger.error(f"{outage_branch_ix} is not allowed to outage!")
        raise UserWarning(f"{outage_branch_ix} is not allowed to outage!")

    # Update lodf on net
    net._lodf = {"branch": {"table": outage_branch_type, "element": None}}
    for (br_type, _), data in lodf.items():
        if net._lodf["branch"]["element"] is None:
            net._lodf["branch"]["element"] = data.columns.to_numpy(copy=True)
        net["lodf_" + br_type] = data
    return lodf


def verify_dc_n1_with_lodf(
    net: pandapowerNet,
    outage_branch_type: str,
    outage_branch_ix: ELE_IX_TYPE | None = None,
    result_side: int = 0,
    lodf: dict | None = None,
):
    """Verify the dc n-1 result with LODF against the perturb method, raise AssertionError on mismatches."""
    net = deepcopy(net)
    res_n1_lodf = run_lodf_dc_n1(net, outage_branch_type, outage_branch_ix, result_side, perturb=False, lodf=lodf)
    res_n1_perturb = run_lodf_dc_n1(
        net, outage_branch_type, outage_branch_ix, result_side, distributed_slack=True, perturb=True
    )

    if len(res_n1_lodf) == 0:
        raise AssertionError("Empty res n1 lodf, verification not possible!")
    for key in res_n1_lodf:
        no_nan_columns = ~res_n1_lodf[key].isna().any(axis=0)
        if not np.allclose(
            res_n1_lodf[key].loc[:, no_nan_columns],
            res_n1_perturb[key].loc[:, no_nan_columns],
            equal_nan=True,
            atol=1e-8,
        ):
            raise AssertionError(f"{key} verification failed!")
        logger.info(str(key) + " dc n-1 results verified!")
    logger.info("Run dc n-1 with LODF verified!")


def verify_lodf(
    net: pandapowerNet,
    outage_branch_type: str,
    outage_branch_ix: ELE_IX_TYPE | None = None,
    using_sparse_solver: bool = True,
    lodf: dict | None = None,
):
    """Verify the result of the LODF against the perturb method, raise AssertionError on mismatches."""
    net = deepcopy(net)
    if lodf is None:
        lodf = run_lodf(
            net,
            outage_branch_type,
            outage_branch_ix,
            perturb=False,
            using_sparse_solver=using_sparse_solver,
            random_verify=False,
        )
    lodf_perturb = run_lodf(net, outage_branch_type, outage_branch_ix, distributed_slack=True, perturb=True)

    if len(lodf) == 0:
        raise AssertionError("Empty lodf, verification not possible!")
    for key in lodf:
        filter_lodf = ~lodf[key].isna().any(axis=0)
        if not np.allclose(
            lodf[key].loc[:, filter_lodf], lodf_perturb[key].loc[:, filter_lodf], atol=1e-8, equal_nan=True
        ):
            raise AssertionError(f"{key} LODF results verification failed!")
        logger.info(str(key) + " LODF results verified!")
    logger.info("All LODF results verified with perturb method!")


def _get_dc_n1_perturb(
    net: pandapowerNet,
    outage_branch_type: str,
    outage_branch_ix: ELE_IX_TYPE | None = None,
    result_side: int = 0,
    distributed_slack: bool = True,
):
    """Calculate p_mw of a side of a branch under the outage of another branch with the perturb method."""
    THIS_RES_BR_SIDE_MAPPING = BR_SIDE_MAPPING if result_side == 0 else BR_SIDE_MAPPING_1
    # this_rundcpp = get_dcpp_runner(net, distributed_slack=distributed_slack)

    # Only net_mod is required in the function
    net_mod = deepcopy(net)
    outage_branch_ix = _get_outage_branch_ix(net_mod, outage_branch_type, outage_branch_ix)

    rundcpp(net_mod, distributed_slack=distributed_slack)
    num_out_of_service_bus: int = np.sum(np.isnan(net_mod.res_bus.va_degree.to_numpy()))
    outage_br_p0_series = net_mod["res_" + outage_branch_type][
        "p_" + THIS_RES_BR_SIDE_MAPPING[outage_branch_type] + "_mw"
    ].copy()

    res_n1_pp_np = _init_lodf_pp_np(net, outage_branch_type, outage_branch_ix.shape[0])
    for ix, br_ix in enumerate(outage_branch_ix):
        # Skip out-of-service line
        if net_mod[outage_branch_type].at[br_ix, "in_service"]:
            net_mod[outage_branch_type].at[br_ix, "in_service"] = False
            rundcpp(net_mod, distributed_slack=distributed_slack)
            net_mod[outage_branch_type].at[br_ix, "in_service"] = True
            if (
                np.isclose(outage_br_p0_series.at[br_ix], 0, atol=1e-6)
                or np.sum(np.isnan(net_mod.res_bus.va_degree.to_numpy())) > num_out_of_service_bus
            ):
                logger.info(f"""{outage_branch_type}: {ix} skipped!
                                   p_mw: {np.abs(outage_br_p0_series.at[br_ix]):.2f},
                                   num oos bus: {np.sum(np.isnan(net_mod.res_bus.va_degree.to_numpy()))}""")
                continue

            for br_type in ("line", "trafo", "impedance"):
                if not net[br_type].empty:
                    value_type = "p_" + THIS_RES_BR_SIDE_MAPPING[br_type] + "_mw"
                    res_n1_pp_np[(br_type, outage_branch_type)][:, ix] = net_mod["res_" + br_type][
                        value_type
                    ].to_numpy()
            if not net.trafo3w.empty:
                for side in ("hv", "mv", "lv"):
                    res_n1_pp_np[("trafo3w_" + side, outage_branch_type)][:, ix] = net_mod["res_trafo3w"][
                        "p_" + side + "_mw"
                    ].to_numpy()

    # Convert np array to pd dataframe with pp indexing
    res_n1 = _lodf_pp_np_to_df(
        net, res_n1_pp_np, outage_branch_type=outage_branch_type, outage_branch_ix=outage_branch_ix
    )
    return res_n1


def run_lodf_dc_n1(
    net: pandapowerNet,
    outage_branch_type: str,
    outage_branch_ix: ELE_IX_TYPE | None = None,
    result_side: int = 0,
    distributed_slack: bool = True,
    perturb: bool = False,
    lodf: dict | None = None,
):
    """
    Calculate p_mw of a side of a branch under the outage of another branch with the LODF.

    Parameters:
        net: A pandapower network
        outage_branch_type: The name of the type of the outage branch ("line", "trafo", "impedance")
        outage_branch_ix: The pandapower index of the outage branch (int/list/np.ndarray), if None then all branches
            will be used (except bridge branch and extra low loading branch)
        result_side: 0 means ("from", "hv") side, 1 means ("to", "lv") side
        distributed_slack: Only passed to the DC power flows of the perturb method (base case and each outage), where it
            currently has no effect, since rundcpp does not support a distributed slack: with several slack elements,
            all of them act as fixed voltage angle references. The direct method takes the base case flows from the same
            DC power flow, and the LODF does not depend on the slack, so both methods give the same flows.
        perturb: Set True to run a separate DC power flow for each outage.
        lodf: precomputed load matrices in dictionary, if None it will be calculated internally

    Returns:
        DataFrame(data=p_side_mw, index=goal_branch_pp_index, columns=outage_branch_pp_index)}
    """
    if perturb:
        res = _get_dc_n1_perturb(
            net,
            outage_branch_type=outage_branch_type,
            outage_branch_ix=outage_branch_ix,
            result_side=result_side,
            distributed_slack=distributed_slack,
        )
    else:
        res = _get_dc_n1_with_lodf(
            net,
            outage_branch_type=outage_branch_type,
            outage_branch_ix=outage_branch_ix,
            result_side=result_side,
            lodf=lodf,
        )

    res_renamed = {}
    THIS_RES_BR_SIDE_MAPPING = BR_SIDE_MAPPING if result_side == 0 else BR_SIDE_MAPPING_1
    for (br_type, _), value in res.items():
        if not br_type.startswith("trafo3w"):
            side = THIS_RES_BR_SIDE_MAPPING[br_type]
        else:
            side = br_type.split("_")[-1]
        res_renamed[(f"res_{br_type}", f"p_{side}_mw")] = value
    return res_renamed
