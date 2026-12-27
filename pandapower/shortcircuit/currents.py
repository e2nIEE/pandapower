# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

import logging
import warnings
from collections import deque

import numpy as np
import pandas as pd

from pandapower.auxiliary import Tabc, _sum_by_group
from pandapower.network import pandapowerNet
from pandapower.pypower.idx_brch import BR_STATUS, F_BUS, SHIFT, T_BUS, TAP
from pandapower.pypower.idx_brch_sc import (
    IKSS_ANGLE_F,
    IKSS_ANGLE_T,
    IKSS_F,
    IKSS_T,
    IP_F,
    IP_T,
    ITH_F,
    ITH_T,
    PKSS_F,
    PKSS_T,
    QKSS_F,
    QKSS_T,
    VKSS_ANGLE_F,
    VKSS_ANGLE_T,
    VKSS_MAGN_F,
    VKSS_MAGN_T,
)
from pandapower.pypower.idx_bus import BASE_KV, BUS_TYPE, PV, REF, VA, VM
from pandapower.pypower.idx_bus_sc import (
    C_MAX,
    C_MIN,
    IKCV,
    IKSS1,
    IKSS2,
    IP,
    ITH,
    K_SG,
    KAPPA,
    PHI_IKCV_DEGREE,
    PHI_IKSS1_DEGREE,
    PHI_IKSS2_DEGREE,
    R_EQUIV,
    R_EQUIV_OHM,
    SKSS,
    V_G,
    X_EQUIV,
    X_EQUIV_OHM,
    M,
)
from pandapower.shortcircuit.impedance import _calc_zbus_diag

logger = logging.getLogger(__name__)


def _calc_ikss(net: pandapowerNet, ppci, bus_idx):
    fault = net._options["fault"]
    case = net._options["case"]
    c = ppci["bus"][bus_idx, C_MIN] if case == "min" else ppci["bus"][bus_idx, C_MAX]
    baseI = ppci["internal"]["baseI"] = ppci["bus"][:, BASE_KV] * np.sqrt(3) / ppci["baseMVA"]

    # Only for test, should correspond to PF result
    baseZ = ppci["bus"][bus_idx, BASE_KV] ** 2 / ppci["baseMVA"]
    ppci["bus"][bus_idx, R_EQUIV_OHM] = baseZ * ppci["bus"][bus_idx, R_EQUIV]
    ppci["bus"][bus_idx, X_EQUIV_OHM] = baseZ * ppci["bus"][bus_idx, X_EQUIV]

    # init V0 for the superposition method
    # todo: explain the background better
    n_sc_bus = np.shape(bus_idx)[0]
    n_bus = ppci["bus"].shape[0]

    valid_V = True
    if net._options.get("use_pre_fault_voltage", False):
        V0 = np.full((n_bus, n_sc_bus), ppci["bus"][:, [VM]] * np.exp(np.deg2rad(ppci["bus"][:, [VA]]) * 1j))
    else:
        V0 = np.full((n_bus, n_sc_bus), ppci["bus"][bus_idx, C_MAX if case == "max" else C_MIN], dtype=np.complex128)

        if np.any(ppci["branch"][:, TAP] != 1):
            msg = (
                "Calculation does not support calculation of voltages and branch powers for grids that have"
                " transformers with rated voltages unequal to bus voltages. Change the transformer data or"
                "try using the superposition method by passing 'use_pre_fault_voltage=True'"
            )
            # raise NotImplementedError(msg)
            warnings.warn(msg)
            valid_V = False
    ppci["internal"]["valid_V"] = valid_V

    z_equiv = ppci["bus"][bus_idx, R_EQUIV] + ppci["bus"][bus_idx, X_EQUIV] * 1j  # removed the abs()
    ikss1 = V0[bus_idx, np.arange(n_sc_bus)] / z_equiv

    if fault == "3ph":
        if net["_options"]["inverse_y"]:
            Zbus = ppci["internal"]["Zbus"]
            # I don't know how to do this without reshape
            V_ikss = V0 - ikss1 * Zbus[:, bus_idx] if valid_V else -ikss1 * Zbus[:, bus_idx]
        else:
            ybus_fact = ppci["internal"]["ybus_fact"]
            V_ikss = np.zeros((n_bus, n_sc_bus), dtype=np.complex128)
            for ix, b in enumerate(bus_idx):
                ikss = np.zeros((n_bus, 1), dtype=np.complex128)
                ikss[b] = ikss1[ix]
                V_ikss[:, [ix]] = V0[:, [ix]] - ybus_fact(ikss) if valid_V else -ybus_fact(ikss)

        V_ikss[np.abs(V_ikss) < 1e-10] = 0
        # ikss1 = -Ybus.dot(V_ikss) / baseI.reshape(-1, 1)
        # ikss1 = ikss1[bus_idx]
        # ikss1 = c / z_equiv / ppci["bus"][bus_idx, BASE_KV] / np.sqrt(3) * ppci["baseMVA"]
        # ikss1 = c / z_equiv / baseI[bus_idx]  # should be same as above
        ikss1 /= baseI[bus_idx]
        # added abs here:
        ppci["bus"][bus_idx, IKSS1] = abs(ikss1)
        # added angle calculation in degree:
        ppci["bus"][bus_idx, PHI_IKSS1_DEGREE] = np.angle(ikss1, deg=True)
        ppci["internal"]["V_ikss"] = V_ikss
    elif fault == "2ph":
        ppci["bus"][bus_idx, IKSS1] = np.abs(c / z_equiv / ppci["bus"][bus_idx, BASE_KV] / 2 * ppci["baseMVA"])

    _current_source_current(net, ppci, bus_idx)

    ikss = ppci["bus"][bus_idx, IKSS1] + ppci["bus"][bus_idx, IKSS2]
    if fault == "3ph":
        ppci["bus"][bus_idx, SKSS] = np.sqrt(3) * ikss * ppci["bus"][bus_idx, BASE_KV]
    elif fault == "2ph":
        ppci["bus"][bus_idx, SKSS] = ikss * ppci["bus"][bus_idx, BASE_KV] / np.sqrt(3)

    # Correct voltage of generator bus inside power station
    if np.any(~np.isnan(ppci["bus"][:, K_SG])):
        gen_bus_idx = bus_idx[~np.isnan(ppci["bus"][bus_idx, K_SG])]
        ppci["bus"][gen_bus_idx, IKSS1] *= ppci["bus"][gen_bus_idx, V_G] / ppci["bus"][gen_bus_idx, BASE_KV]
        ppci["bus"][gen_bus_idx, SKSS] *= ppci["bus"][gen_bus_idx, V_G] / ppci["bus"][gen_bus_idx, BASE_KV]


def _calc_ikss_1ph(net: pandapowerNet, ppci, ppci_0, bus_idx):
    case = net._options["case"]
    c = ppci["bus"][bus_idx, C_MIN] if case == "min" else ppci["bus"][bus_idx, C_MAX]
    ppci["internal"]["baseI"] = ppci["bus"][:, BASE_KV] * np.sqrt(3) / ppci["baseMVA"]
    ppci_0["internal"]["baseI"] = ppci_0["bus"][:, BASE_KV] * np.sqrt(3) / ppci_0["baseMVA"]

    z_equiv = abs(
        (ppci["bus"][bus_idx, R_EQUIV] + ppci["bus"][bus_idx, X_EQUIV] * 1j) * 2
        + (ppci_0["bus"][bus_idx, R_EQUIV] + ppci_0["bus"][bus_idx, X_EQUIV] * 1j)
    )

    # Only for test, should correspond to PF result
    baseZ = ppci["bus"][bus_idx, BASE_KV] ** 2 / ppci["baseMVA"]
    ppci["bus"][bus_idx, R_EQUIV_OHM] = baseZ * ppci["bus"][bus_idx, R_EQUIV]
    ppci["bus"][bus_idx, X_EQUIV_OHM] = baseZ * ppci["bus"][bus_idx, X_EQUIV]
    ppci_0["bus"][bus_idx, R_EQUIV_OHM] = baseZ * ppci_0["bus"][bus_idx, R_EQUIV]
    ppci_0["bus"][bus_idx, X_EQUIV_OHM] = baseZ * ppci_0["bus"][bus_idx, X_EQUIV]

    # # ppci["bus"][bus_idx, IKSS1] = abs(c * ppci["internal"]["baseI"][bus_idx] * ppci["baseMVA"] / (z_equiv * baseZ))
    # # ppci_0["bus"][bus_idx, IKSS1] = abs(c * ppci_0["internal"]["baseI"][bus_idx] * ppci["baseMVA"] / (z_equiv * baseZ))
    # ppci["bus"][bus_idx, IKSS1] = abs(np.sqrt(3) * c / z_equiv / ppci["bus"][bus_idx, BASE_KV] * ppci["baseMVA"])
    # ppci_0["bus"][bus_idx, IKSS1] = abs(np.sqrt(3) * c / z_equiv / ppci_0["bus"][bus_idx, BASE_KV] * ppci["baseMVA"])
    ppci["bus"][bus_idx, IKSS1] = np.sqrt(3) * c / z_equiv / ppci["bus"][bus_idx, BASE_KV] * ppci["baseMVA"]
    ppci_0["bus"][bus_idx, IKSS1] = np.sqrt(3) * c / z_equiv / ppci_0["bus"][bus_idx, BASE_KV] * ppci_0["baseMVA"]
    ppci["bus"][bus_idx, PHI_IKSS1_DEGREE] = 0
    ppci_0["bus"][bus_idx, PHI_IKSS1_DEGREE] = 0

    _current_source_current(net, ppci, bus_idx)


def _current_source_current(net: pandapowerNet, ppci, bus_idx):
    case = net._options["case"]
    fault_impedance = net._options["fault_impedance"]
    ppci["bus"][:, IKCV] = 0
    ppci["bus"][:, PHI_IKCV_DEGREE] = -90
    ppci["bus"][:, IKSS2] = 0
    type_c = net._options["use_pre_fault_voltage"]
    # sgen current source contribution only for Type A and case "max" or type C:
    if case != "max" and not type_c:
        return

    bus_lookup = net["_pd2ppc_lookups"]["bus"]
    fault = net._options["fault"]
    # _is_elements_final exists for some reason, and weirdly it can be different than _is_elements.
    # it is not documented anywhere why it exists and I don't have any time to find out, but this here fixes the problem.

    if "current_source" not in net.sgen.columns or np.all(net.sgen.current_source.values):
        sgen = net.sgen[net._is_elements_final["sgen"]]
    else:
        sgen = net.sgen[net._is_elements_final["sgen"] & net.sgen.current_source]
    if len(sgen) == 0:
        return
    if any(pd.isnull(sgen.sn_mva)):
        raise ValueError("sn_mva needs to be specified for all sgens in net.sgen.sn_mva")
    if "current_angle_degree" in sgen.columns:
        sgen_angle = np.deg2rad(sgen.current_angle_degree.values)
    else:
        sgen_angle = None

    baseI = ppci["internal"]["baseI"]
    sgen_buses = sgen.bus.values
    sgen_buses_ppc = bus_lookup[sgen_buses]

    if "k" not in sgen:
        raise ValueError("Nominal to short-circuit current has to specified in net.sgen.k")
    if type_c and "kappa" not in sgen:
        raise ValueError(
            "Max. short-circuit current in p.u. must be specified in net.sgen.kappa for the "
            "short-circuit calculation with superposition method"
        )

    if type_c:
        # voltage difference between pre-fault condition and the voltage from the calculation with
        # rotating machines only is used to determine the current injection. The parameter kappa here
        # is used to denote the maximal current contribution of the sgen in the short-circuit case "Type C"
        V_ikss = ppci["internal"]["V_ikss"]
        i_sgen_n_pu = sgen.sn_mva.values.reshape(-1, 1) / net.sn_mva
        delta_V = ppci["bus"][sgen_buses_ppc][:, [VM]] - np.abs(V_ikss[sgen_buses_ppc])
        i_sgen_pu = np.where(
            sgen.k.values.reshape(-1, 1) * delta_V < sgen.kappa.values.reshape(-1, 1),
            sgen.k.values.reshape(-1, 1) * i_sgen_n_pu * delta_V,
            i_sgen_n_pu * sgen.kappa.values.reshape(-1, 1),
        )
        i_sgen_pu = np.abs(i_sgen_pu)
        extra_angle = ppci["bus"][sgen_buses_ppc, VA]
    else:
        i_sgen_pu = sgen.sn_mva.values / net.sn_mva * sgen.k.values
        extra_angle = 0

    if sgen_angle is not None and fault == "3ph":
        i_sgen_pu = i_sgen_pu * np.exp(sgen_angle * 1j)
    # if case == "min":
    #     i_sgen_pu *= 0

    buses, ikcv_pu, _ = _sum_by_group(sgen_buses_ppc, i_sgen_pu, i_sgen_pu)
    ikcv_pu = ikcv_pu.flatten()
    ppci["bus"][buses, [IKCV]] = ikcv_pu if sgen_angle is None else np.abs(ikcv_pu)
    if sgen_angle is not None and fault == "3ph":
        ppci["bus"][buses, PHI_IKCV_DEGREE] = np.angle(ikcv_pu, deg=True)

    if fault == "1ph" and "bus_shift_deg" in ppci["internal"]:
        ppci["bus"][buses, PHI_IKCV_DEGREE] = ppci["internal"]["bus_shift_deg"][buses]

    if net["_options"]["inverse_y"]:
        Zbus = ppci["internal"]["Zbus"]
        diagZ = np.diag(Zbus).copy()  # here diagZ is not writeable
        if sgen_angle is None and fault == "3ph":
            ppci["bus"][buses, PHI_IKCV_DEGREE] = -np.angle(diagZ[buses], deg=True) + extra_angle
        diagZ[bus_idx] += fault_impedance
        i_kss_2 = (
            1 / diagZ * np.dot(Zbus, ppci["bus"][:, IKCV] * np.exp(np.deg2rad(ppci["bus"][:, PHI_IKCV_DEGREE]) * 1j))
        )
    else:
        ybus_fact = ppci["internal"]["ybus_fact"]
        diagZ = _calc_zbus_diag(net, ppci)
        if sgen_angle is None and fault == "3ph":
            ppci["bus"][buses, PHI_IKCV_DEGREE] = -np.angle(diagZ[buses], deg=True) + extra_angle
        diagZ[bus_idx] += fault_impedance
        i_kss_2 = ybus_fact(ppci["bus"][:, IKCV] * np.exp(np.deg2rad(ppci["bus"][:, PHI_IKCV_DEGREE]) * 1j)) / diagZ

    ppci["bus"][:, IKSS2] = np.abs(i_kss_2 / baseI)
    ppci["bus"][:, PHI_IKSS2_DEGREE] = np.angle(i_kss_2, deg=True) if fault in ("3ph", "1ph") else 0
    ppci["bus"][buses, IKCV] /= baseI[buses]


def _calc_ip(net: pandapowerNet, ppci):
    ip = np.sqrt(2) * (ppci["bus"][:, KAPPA] * ppci["bus"][:, IKSS1] + ppci["bus"][:, IKSS2])
    ppci["bus"][:, IP] = ip


def _calc_ith(net: pandapowerNet, ppci):
    tk_s = net["_options"]["tk_s"]
    kappa = ppci["bus"][:, KAPPA]
    f = 50
    n = 1
    m = (np.exp(4 * f * tk_s * np.log(kappa - 1)) - 1) / (2 * f * tk_s * np.log(kappa - 1))
    m[np.nonzero(kappa > 1.99)] = 0
    ppci["bus"][:, M] = m
    ith = (ppci["bus"][:, IKSS1] + ppci["bus"][:, IKSS2]) * np.sqrt(m + n)
    ppci["bus"][:, ITH] = ith


def _calc_branch_currents(net: pandapowerNet, ppci, bus_idx):
    n_sc_bus = np.shape(bus_idx)[0]

    case = net._options["case"]
    minmax = np.nanmin if case == "min" else np.nanmax

    Yf = ppci["internal"]["Yf"]
    Yt = ppci["internal"]["Yt"]
    baseI = ppci["internal"]["baseI"]
    n_bus = ppci["bus"].shape[0]
    fb = np.real(ppci["branch"][:, 0]).astype(np.int64)
    tb = np.real(ppci["branch"][:, 1]).astype(np.int64)

    # calculate voltage source branch current
    if net["_options"]["inverse_y"]:
        Zbus = ppci["internal"]["Zbus"]
        V_ikss = (ppci["bus"][:, IKSS1] * baseI) * Zbus
        V_ikss = V_ikss[:, bus_idx]
    else:
        ybus_fact = ppci["internal"]["ybus_fact"]
        V_ikss = np.zeros((n_bus, n_sc_bus), dtype=np.complex128)
        for ix, b in enumerate(bus_idx):
            ikss = np.zeros(n_bus, dtype=np.complex128)
            ikss[b] = ppci["bus"][b, IKSS1] * baseI[b]
            V_ikss[:, ix] = ybus_fact(ikss)

    ikss1_all_f = np.conj(Yf.dot(V_ikss))
    ikss1_all_t = np.conj(Yt.dot(V_ikss))
    ikss1_all_f[abs(ikss1_all_f) < 1e-10] = 0.0
    ikss1_all_t[abs(ikss1_all_t) < 1e-10] = 0.0

    # add current source branch current if there is one
    current_sources = any(~np.isnan(ppci["bus"][:, IKCV])) and np.any(ppci["bus"][:, IKCV] != 0)
    if current_sources:
        current = np.tile(-ppci["bus"][:, IKCV], (n_sc_bus, 1))
        for ix, b in enumerate(bus_idx):
            current[ix, b] += ppci["bus"][b, IKSS2]

        # calculate voltage source branch current
        if net["_options"]["inverse_y"]:
            Zbus = ppci["internal"]["Zbus"]
            V = np.dot((current * baseI), Zbus).T
        else:
            ybus_fact = ppci["internal"]["ybus_fact"]
            V = np.zeros((n_bus, n_sc_bus), dtype=np.complex128)
            for ix, b in enumerate(bus_idx):
                V[:, ix] = ybus_fact(current[ix, :] * baseI)

        fb = np.real(ppci["branch"][:, 0]).astype(np.int64)
        tb = np.real(ppci["branch"][:, 1]).astype(np.int64)
        ikss2_all_f = np.conj(Yf.dot(V))
        ikss2_all_t = np.conj(Yt.dot(V))

        ikss_all_f = abs(ikss1_all_f + ikss2_all_f)
        ikss_all_t = abs(ikss1_all_t + ikss2_all_t)
    else:
        ikss_all_f = abs(ikss1_all_f)
        ikss_all_t = abs(ikss1_all_t)

    if net._options["return_all_currents"]:
        ppci["internal"]["branch_ikss_f"] = ikss_all_f / baseI[fb, None]
        ppci["internal"]["branch_ikss_t"] = ikss_all_t / baseI[tb, None]
    else:
        ikss_all_f[abs(ikss_all_f) < 1e-10] = np.nan
        ikss_all_t[abs(ikss_all_t) < 1e-10] = np.nan
        ppci["branch"][:, IKSS_F] = np.nan_to_num(minmax(ikss_all_f, axis=1) / baseI[fb])
        ppci["branch"][:, IKSS_T] = np.nan_to_num(minmax(ikss_all_t, axis=1) / baseI[tb])

    if net._options["ip"]:
        kappa = ppci["bus"][:, KAPPA]
        if current_sources:
            ip_all_f = np.sqrt(2) * (ikss1_all_f * kappa[bus_idx] + ikss2_all_f)
            ip_all_t = np.sqrt(2) * (ikss1_all_t * kappa[bus_idx] + ikss2_all_t)
        else:
            ip_all_f = np.sqrt(2) * ikss1_all_f * kappa[bus_idx]
            ip_all_t = np.sqrt(2) * ikss1_all_t * kappa[bus_idx]

        if net._options["return_all_currents"]:
            ppci["internal"]["branch_ip_f"] = abs(ip_all_f) / baseI[fb, None]
            ppci["internal"]["branch_ip_t"] = abs(ip_all_t) / baseI[tb, None]
        else:
            ip_all_f[abs(ip_all_f) < 1e-10] = np.nan
            ip_all_t[abs(ip_all_t) < 1e-10] = np.nan
            ppci["branch"][:, IP_F] = np.nan_to_num(minmax(abs(ip_all_f), axis=1) / baseI[fb])
            ppci["branch"][:, IP_T] = np.nan_to_num(minmax(abs(ip_all_t), axis=1) / baseI[tb])

    if net._options["ith"]:
        n = 1
        m = ppci["bus"][bus_idx, M]
        ith_all_f = ikss_all_f * np.sqrt(m + n)
        ith_all_t = ikss_all_t * np.sqrt(m + n)

        if net._options["return_all_currents"]:
            ppci["internal"]["branch_ith_f"] = ith_all_f / baseI[fb, None]
            ppci["internal"]["branch_ith_t"] = ith_all_t / baseI[tb, None]
        else:
            ppci["branch"][:, ITH_F] = np.nan_to_num(minmax(ith_all_f, axis=1) / baseI[fb])
            ppci["branch"][:, ITH_T] = np.nan_to_num(minmax(ith_all_t, axis=1) / baseI[fb])

    # Update bus index for branch results
    if net._options["return_all_currents"]:
        ppci["internal"]["br_res_ks_ppci_bus"] = bus_idx


def nan_minmax(a, rows, argminmax):
    # because numpy won't sort complex values by magnitude :(
    rows_allnan = np.isnan(a[rows, :]).all(axis=1)
    aa = a[rows, :]
    minmax_a = np.zeros(a.shape[0], dtype=np.complex128)
    minmax_a[~rows_allnan] = aa[~rows_allnan, argminmax(np.abs(aa[~rows_allnan, :]), axis=1)]
    return minmax_a


def _calc_branch_currents_complex(net: pandapowerNet, ppci, bus_idx):
    net["ppci"] = ppci  # todo remove this
    n_sc_bus = np.shape(bus_idx)[0]

    case = net._options["case"]
    minmax = np.nanmin if case == "min" else np.nanmax
    argminmax = np.nanargmin if case == "min" else np.nanargmax

    V_ikss = ppci["internal"]["V_ikss"]
    valid_V = ppci["internal"]["valid_V"]

    Yf = ppci["internal"]["Yf"]
    Yt = ppci["internal"]["Yt"]
    baseI = ppci["internal"]["baseI"]
    n_bus = ppci["bus"].shape[0]
    fb = np.real(ppci["branch"][:, 0]).astype(np.int64)
    tb = np.real(ppci["branch"][:, 1]).astype(np.int64)

    ikss1_all_f = Yf.dot(V_ikss)
    ikss1_all_t = Yt.dot(V_ikss)
    ikss1_all_f[np.abs(ikss1_all_f) < 1e-10] = 0.0
    ikss1_all_t[np.abs(ikss1_all_t) < 1e-10] = 0.0

    # add current source branch current if there is one
    current_sources = any(~np.isnan(ppci["bus"][:, IKCV])) and np.any(ppci["bus"][:, IKCV] != 0)
    if current_sources:
        ikcv = ppci["bus"][:, IKCV] * np.exp(np.deg2rad(ppci["bus"][:, PHI_IKCV_DEGREE]) * 1j)
        ikss2 = ppci["bus"][:, IKSS2] * np.exp(1j * np.deg2rad(ppci["bus"][:, PHI_IKSS2_DEGREE]))
        current = np.tile(ikcv, (n_sc_bus, 1))
        # np.fill_diagonal(current, current.diagonal() - ikss2)
        for ix, b in enumerate(bus_idx):
            # current[ix, b] -= ppci["bus"][b, IKSS2] * np.exp(np.deg2rad(ppci["bus"][b, PHI_IKSS2_DEGREE])*1j)
            current[ix, b] -= ikss2[b]

        # calculate voltage source branch current
        if net["_options"]["inverse_y"]:
            Zbus = ppci["internal"]["Zbus"]
            V = np.dot(Zbus, (current * baseI).T)
        else:
            ybus_fact = ppci["internal"]["ybus_fact"]
            V = np.zeros((n_bus, n_sc_bus), dtype=np.complex128)
            for ix, b in enumerate(bus_idx):
                V[:, ix] = ybus_fact(current[ix, :] * baseI)

        fb = np.real(ppci["branch"][:, 0]).astype(np.int64)
        tb = np.real(ppci["branch"][:, 1]).astype(np.int64)

        V[np.abs(V) < 1e-10] = 0

        ikss2_all_f = Yf.dot(V)
        ikss2_all_t = Yt.dot(V)
        ikss2_all_f[np.abs(ikss2_all_f) < 1e-10] = 0.0
        ikss2_all_t[np.abs(ikss2_all_t) < 1e-10] = 0.0

        V_ikss += V  # superposition

        ikss_all_f = ikss1_all_f + ikss2_all_f
        ikss_all_t = ikss1_all_t + ikss2_all_t

    else:
        ikss_all_f = ikss1_all_f
        ikss_all_t = ikss1_all_t

    # calculate active and reactive power, voltages
    skss_all_f = np.conj(ikss_all_f) * V_ikss[fb]
    pkss_all_f = skss_all_f.real
    qkss_all_f = skss_all_f.imag

    skss_all_t = np.conj(ikss_all_t) * V_ikss[tb]
    pkss_all_t = skss_all_t.real
    qkss_all_t = skss_all_t.imag

    rows_fb = np.arange(len(fb))
    rows_tb = np.arange(len(tb))
    minmax_vkss_all_f = V_ikss[fb][rows_fb, argminmax(np.abs(V_ikss[fb]), axis=1)].flatten()
    minmax_vkss_all_t = V_ikss[tb][rows_tb, argminmax(np.abs(V_ikss[tb]), axis=1)].flatten()

    ikss_all_f[abs(ikss_all_f) < 1e-10] = np.nan
    ikss_all_t[abs(ikss_all_t) < 1e-10] = np.nan
    minmax_ikss_all_f = nan_minmax(ikss_all_f, rows_fb, argminmax)
    minmax_ikss_all_t = nan_minmax(ikss_all_t, rows_tb, argminmax)

    if net._options["return_all_currents"]:
        ppci["internal"]["branch_ikss_f"] = np.nan_to_num(np.abs(ikss_all_f)) / baseI[fb, None]
        ppci["internal"]["branch_ikss_t"] = np.nan_to_num(np.abs(ikss_all_t)) / baseI[tb, None]

        ppci["internal"]["branch_ikss_angle_f"] = np.nan_to_num(np.angle(ikss_all_f, deg=True))
        ppci["internal"]["branch_ikss_angle_t"] = np.nan_to_num(np.angle(ikss_all_t, deg=True))

        if valid_V:
            ppci["internal"]["branch_pkss_f"] = np.nan_to_num(pkss_all_f) * ppci["baseMVA"]
            ppci["internal"]["branch_pkss_t"] = np.nan_to_num(pkss_all_t) * ppci["baseMVA"]

            ppci["internal"]["branch_qkss_f"] = np.nan_to_num(qkss_all_f) * ppci["baseMVA"]
            ppci["internal"]["branch_qkss_t"] = np.nan_to_num(qkss_all_t) * ppci["baseMVA"]

            ppci["internal"]["branch_vkss_f"] = np.nan_to_num(np.abs(V_ikss[fb]))
            ppci["internal"]["branch_vkss_t"] = np.nan_to_num(np.abs(V_ikss[tb]))

            ppci["internal"]["branch_vkss_angle_f"] = np.nan_to_num(np.angle(V_ikss[fb], deg=True))
            ppci["internal"]["branch_vkss_angle_t"] = np.nan_to_num(np.angle(V_ikss[tb], deg=True))
    else:
        ppci["branch"][:, IKSS_F] = np.abs(minmax_ikss_all_f) / baseI[fb]
        ppci["branch"][:, IKSS_ANGLE_F] = np.angle(minmax_ikss_all_f, deg=True)
        ppci["branch"][:, IKSS_T] = np.abs(minmax_ikss_all_t) / baseI[tb]
        ppci["branch"][:, IKSS_ANGLE_T] = np.angle(minmax_ikss_all_t, deg=True)

        if valid_V:
            ppci["branch"][:, PKSS_F] = np.nan_to_num(minmax(pkss_all_f, axis=1)) * ppci["baseMVA"]
            ppci["branch"][:, QKSS_F] = np.nan_to_num(minmax(qkss_all_f, axis=1)) * ppci["baseMVA"]

            ppci["branch"][:, PKSS_T] = np.nan_to_num(minmax(pkss_all_t, axis=1)) * ppci["baseMVA"]
            ppci["branch"][:, QKSS_T] = np.nan_to_num(minmax(qkss_all_t, axis=1)) * ppci["baseMVA"]

            ppci["branch"][:, VKSS_MAGN_F] = np.abs(minmax_vkss_all_f)
            ppci["branch"][:, VKSS_MAGN_T] = np.abs(minmax_vkss_all_t)

            ppci["branch"][:, VKSS_ANGLE_F] = np.angle(minmax_vkss_all_f, deg=True)
            ppci["branch"][:, VKSS_ANGLE_T] = np.angle(minmax_vkss_all_t, deg=True)

    if net._options["ip"]:
        kappa = ppci["bus"][:, KAPPA]
        if current_sources:
            ip_all_f = np.sqrt(2) * (ikss1_all_f * kappa[bus_idx] + ikss2_all_f)
            ip_all_t = np.sqrt(2) * (ikss1_all_t * kappa[bus_idx] + ikss2_all_t)
        else:
            ip_all_f = np.sqrt(2) * ikss1_all_f * kappa[bus_idx]
            ip_all_t = np.sqrt(2) * ikss1_all_t * kappa[bus_idx]

        if net._options["return_all_currents"]:
            ppci["internal"]["branch_ip_f"] = np.nan_to_num(np.abs(ip_all_f)) / baseI[fb, None]
            ppci["internal"]["branch_ip_t"] = np.nan_to_num(np.abs(ip_all_t)) / baseI[tb, None]
        else:
            ip_all_f[np.abs(ip_all_f) < 1e-10] = np.nan
            ip_all_t[np.abs(ip_all_t) < 1e-10] = np.nan
            ppci["branch"][:, IP_F] = np.nanmax(np.abs(ip_all_f), axis=1) / baseI[fb]
            ppci["branch"][:, IP_T] = np.nanmax(np.abs(ip_all_t), axis=1) / baseI[tb]

    if net._options["ith"]:
        n = 1
        m = ppci["bus"][bus_idx, M]
        ith_all_f = np.abs(ikss_all_f * np.sqrt(m + n))
        ith_all_t = np.abs(ikss_all_t * np.sqrt(m + n))

        if net._options["return_all_currents"]:
            ppci["internal"]["branch_ith_f"] = np.nan_to_num(np.abs(ith_all_f)) / baseI[fb, None]
            ppci["internal"]["branch_ith_t"] = np.nan_to_num(np.abs(ith_all_t)) / baseI[tb, None]
        else:
            ith_all_f[np.abs(ith_all_f) < 1e-10] = np.nan
            ith_all_t[np.abs(ith_all_t) < 1e-10] = np.nan
            ppci["branch"][:, ITH_F] = np.nanmax(np.abs(ith_all_f), axis=1) / baseI[fb]
            ppci["branch"][:, ITH_T] = np.nanmax(np.abs(ith_all_t), axis=1) / baseI[fb]

    # Update bus index for branch results
    if net._options["return_all_currents"]:
        ppci["internal"]["br_res_ks_ppci_bus"] = bus_idx


def _calc_bus_shift_angles(ppci) -> np.ndarray:
    """Compute per-bus no-load transformer phase shift angles (degrees) in ppci."""
    n_bus = ppci["bus"].shape[0]
    theta = np.zeros(n_bus, dtype=float)
    branch = ppci["branch"]
    active = branch[:, BR_STATUS].real != 0
    shifts = branch[active, SHIFT].real
    if not np.any(shifts != 0):
        return theta

    fb = branch[active, F_BUS].real.astype(np.int64)
    tb = branch[active, T_BUS].real.astype(np.int64)
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n_bus)]
    for f_b, t_b, s in zip(fb, tb, shifts):
        adj[int(f_b)].append((int(t_b), -float(s)))
        adj[int(t_b)].append((int(f_b), float(s)))

    visited = np.zeros(n_bus, dtype=bool)
    bus_types = ppci["bus"][:, BUS_TYPE].real
    seeds = np.concatenate(
        [
            np.flatnonzero(bus_types == REF),
            np.flatnonzero(bus_types == PV),
            np.arange(n_bus),
        ]
    )
    for root in seeds:
        if visited[root]:
            continue
        visited[root] = True
        queue = deque([int(root)])
        while queue:
            u = queue.popleft()
            for v, delta in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    theta[v] = theta[u] + delta
                    queue.append(v)
    return theta


def _solve_seq_bus_voltages(net: pandapowerNet, ppci_s, bus_idx, i_inj_pu: np.ndarray) -> np.ndarray:
    """Solve Ybus @ V = I for bus injections -i_inj_pu at bus_idx."""
    n_bus = ppci_s["bus"].shape[0]
    n_sc_bus = len(bus_idx)
    if net["_options"]["inverse_y"]:
        return -ppci_s["internal"]["Zbus"][:, bus_idx] * i_inj_pu
    ybus_fact = ppci_s["internal"]["ybus_fact"]
    v_seq = np.zeros((n_bus, n_sc_bus), dtype=np.complex128)
    for ix, b in enumerate(bus_idx):
        rhs = np.zeros(n_bus, dtype=np.complex128)
        rhs[b] = -i_inj_pu[ix]
        v_seq[:, ix] = ybus_fact(rhs)
    return v_seq


def _solve_cs_bus_voltages(net: pandapowerNet, ppci, current: np.ndarray) -> np.ndarray:
    """Solve Ybus @ V = I for multi-bus current-source injections (converted to p.u.)."""
    baseI = ppci["internal"]["baseI"]
    if net["_options"]["inverse_y"]:
        return np.dot(ppci["internal"]["Zbus"], (current * baseI).T)
    n_bus = ppci["bus"].shape[0]
    n_sc_bus = current.shape[0]
    ybus_fact = ppci["internal"]["ybus_fact"]
    v_cs = np.zeros((n_bus, n_sc_bus), dtype=np.complex128)
    for ix in range(n_sc_bus):
        v_cs[:, ix] = ybus_fact(current[ix, :] * baseI)
    return v_cs


def _store_branch_current_result(net, ppci, val_f, val_t, fb, tb, baseI, minmax, name, col_f, col_t):
    if net._options["return_all_currents"]:
        ppci["internal"][f"branch_{name}_f"] = val_f / baseI[fb, None]
        ppci["internal"][f"branch_{name}_t"] = val_t / baseI[tb, None]
    else:
        masked_f = np.where(val_f < 1e-10, np.nan, val_f)
        masked_t = np.where(val_t < 1e-10, np.nan, val_t)
        ppci["branch"][:, col_f] = np.nan_to_num(minmax(masked_f, axis=1) / baseI[fb])
        ppci["branch"][:, col_t] = np.nan_to_num(minmax(masked_t, axis=1) / baseI[tb])


def _calc_branch_currents_1ph(net: pandapowerNet, ppci, ppci_2, ppci_0, bus_idx):
    """Calculate single-phase-to-ground branch currents from zero, positive, and negative sequence networks."""
    n_sc_bus = np.shape(bus_idx)[0]
    case = net._options["case"]
    minmax = np.nanmin if case == "min" else np.nanmax

    baseI = ppci["internal"]["baseI"]
    fb = np.real(ppci["branch"][:, F_BUS]).astype(np.int64)
    tb = np.real(ppci["branch"][:, T_BUS]).astype(np.int64)

    bus_shift_deg = ppci["internal"].get("bus_shift_deg")
    phase_factor = np.exp(1j * np.deg2rad(bus_shift_deg[bus_idx])) if bus_shift_deg is not None else 1.0
    i_seq_pu = ppci["bus"][bus_idx, IKSS1] * baseI[bus_idx] / 3.0 * phase_factor

    v_0 = _solve_seq_bus_voltages(net, ppci_0, bus_idx, i_seq_pu)
    v_1 = _solve_seq_bus_voltages(net, ppci, bus_idx, i_seq_pu)
    i_0_f = ppci_0["internal"]["Yf"].dot(v_0)
    i_0_t = ppci_0["internal"]["Yt"].dot(v_0)
    i_1_f = ppci["internal"]["Yf"].dot(v_1)
    i_1_t = ppci["internal"]["Yt"].dot(v_1)
    if ppci_2 is ppci:
        i_2_f, i_2_t = i_1_f, i_1_t
    else:
        v_2 = _solve_seq_bus_voltages(net, ppci_2, bus_idx, i_seq_pu)
        i_2_f = ppci_2["internal"]["Yf"].dot(v_2)
        i_2_t = ppci_2["internal"]["Yt"].dot(v_2)

    i_abc_vs_f = np.einsum("ij,jkl->ikl", Tabc, np.array([i_0_f, i_1_f, i_2_f]))
    i_abc_vs_t = np.einsum("ij,jkl->ikl", Tabc, np.array([i_0_t, i_1_t, i_2_t]))

    current_sources = any(~np.isnan(ppci["bus"][:, IKCV])) and np.any(ppci["bus"][:, IKCV] != 0)
    if current_sources:
        ikcv = ppci["bus"][:, IKCV] * np.exp(1j * np.deg2rad(ppci["bus"][:, PHI_IKCV_DEGREE]))
        ikss2 = ppci["bus"][:, IKSS2] * np.exp(1j * np.deg2rad(ppci["bus"][:, PHI_IKSS2_DEGREE]))
        current = np.tile(ikcv, (n_sc_bus, 1))
        for ix, b in enumerate(bus_idx):
            current[ix, b] -= ikss2[b]
        v_cs = _solve_cs_bus_voltages(net, ppci, current)
        i_1_cs_f = ppci["internal"]["Yf"].dot(v_cs)
        i_1_cs_t = ppci["internal"]["Yt"].dot(v_cs)
        i_abc_cs_f = Tabc[:, 1, None, None] * i_1_cs_f[None, :, :]
        i_abc_cs_t = Tabc[:, 1, None, None] * i_1_cs_t[None, :, :]
        i_abc_f = i_abc_vs_f + i_abc_cs_f
        i_abc_t = i_abc_vs_t + i_abc_cs_t
    else:
        i_abc_f = i_abc_vs_f
        i_abc_t = i_abc_vs_t

    ikss_all_f = np.max(np.abs(i_abc_f), axis=0)
    ikss_all_t = np.max(np.abs(i_abc_t), axis=0)
    ikss_all_f[ikss_all_f < 1e-10] = 0.0
    ikss_all_t[ikss_all_t < 1e-10] = 0.0

    _store_branch_current_result(net, ppci, ikss_all_f, ikss_all_t, fb, tb, baseI, minmax, "ikss", IKSS_F, IKSS_T)

    if net._options["ip"]:
        kappa = ppci["bus"][:, KAPPA]
        if current_sources:
            ip_abc_f = np.sqrt(2) * (i_abc_vs_f * kappa[bus_idx] + i_abc_cs_f)
            ip_abc_t = np.sqrt(2) * (i_abc_vs_t * kappa[bus_idx] + i_abc_cs_t)
        else:
            ip_abc_f = np.sqrt(2) * i_abc_vs_f * kappa[bus_idx]
            ip_abc_t = np.sqrt(2) * i_abc_vs_t * kappa[bus_idx]
        ip_all_f = np.max(np.abs(ip_abc_f), axis=0)
        ip_all_t = np.max(np.abs(ip_abc_t), axis=0)
        _store_branch_current_result(net, ppci, ip_all_f, ip_all_t, fb, tb, baseI, minmax, "ip", IP_F, IP_T)

    if net._options["ith"]:
        n = 1
        m = ppci["bus"][bus_idx, M]
        ith_all_f = ikss_all_f * np.sqrt(m + n)
        ith_all_t = ikss_all_t * np.sqrt(m + n)
        _store_branch_current_result(net, ppci, ith_all_f, ith_all_t, fb, tb, baseI, minmax, "ith", ITH_F, ITH_T)

    if net._options["return_all_currents"]:
        ppci["internal"]["br_res_ks_ppci_bus"] = bus_idx
