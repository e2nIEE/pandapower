# Copyright 1996-2015 PSERC. All rights reserved.
# Use of this source code is governed by a BSD-style
# license that can be found in the LICENSE file.

# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.


"""Solves AC optimal power flow using PIPS."""

from numpy import absolute, conj, exp, full, inf, int64, ones, pi, r_, rint, zeros
from numpy import flatnonzero as find

from pandapower.pypower.dcpf import dcpf
from pandapower.pypower.idx_brch import BR_R, BR_X, F_BUS, MU_SF, MU_ST, PF, PT, QF, QT, RATE_A, SHIFT, T_BUS
from pandapower.pypower.idx_bus import BUS_TYPE, LAM_P, LAM_Q, MU_VMAX, MU_VMIN, REF, VA, VM
from pandapower.pypower.idx_cost import MODEL, NCOST, PW_LINEAR
from pandapower.pypower.idx_gen import GEN_BUS, MU_PMAX, MU_PMIN, MU_QMAX, MU_QMIN, PG, QG, VG
from pandapower.pypower.make_b_dc import makeBdc
from pandapower.pypower.make_y_bus import makeYbus
from pandapower.pypower.opf_consfcn import opf_consfcn
from pandapower.pypower.opf_costfcn import opf_costfcn
from pandapower.pypower.opf_hessfcn import opf_hessfcn
from pandapower.pypower.pips import pips
from pandapower.pypower.util import sub2ind


def _no_load_angles(bus, branch):
    """
    Voltage angles in radians without any load: the reference angle, moved by the phase shifts of the transformers.

    They are the start of the OPF. The solver rarely converges if the start ignores a phase shift of 150 degrees, as
    transformers of vector group Dyn5 have.
    """
    is_ref = bus[:, BUS_TYPE] == REF
    if not branch[:, SHIFT].any():
        return full(bus.shape[0], bus[is_ref, VA][0] * (pi / 180))
    # DC power flow without injections. The impedance is used because the reactance of a branch can be zero.
    branch = branch.copy()
    branch[:, BR_X] = absolute(branch[:, BR_R] + 1j * branch[:, BR_X])
    Bbus, _, Pbusinj, *_ = makeBdc(bus, branch)
    others = find(~is_ref)
    return dcpf(Bbus, -Pbusinj, bus[:, VA] * (pi / 180), find(is_ref), others[:0], others)


def pipsopf_solver(om, ppopt, out_opt=None):
    """Solves AC optimal power flow using PIPS.

    Inputs are an OPF model object, a PYPOWER options vector and
    a dict containing keys (can be empty) for each of the desired
    optional output fields.

    outputs are a C{results} dict, C{success} flag and C{raw} output dict.

    C{results} is a PYPOWER case dict (ppc) with the usual baseMVA, bus
    branch, gen, gencost fields, along with the following additional
    fields:
        - C{order}      see 'help ext2int' for details of this field
        - C{x}          final value of optimization variables (internal order)
        - C{f}          final objective function value
        - C{mu}         shadow prices on ...
            - C{var}
                - C{l}  lower bounds on variables
                - C{u}  upper bounds on variables
            - C{nln}
                - C{l}  lower bounds on nonlinear constraints
                - C{u}  upper bounds on nonlinear constraints
            - C{lin}
                - C{l}  lower bounds on linear constraints
                - C{u}  upper bounds on linear constraints

    C{success} is C{True} if solver converged successfully, C{False} otherwise

    C{raw} is a raw output dict in form returned by MINOS
        - xr     final value of optimization variables
        - pimul  constraint multipliers
        - info   solver specific termination code
        - output solver specific output information

    @see: L{opf}, L{pips}

    @author: Ray Zimmerman (PSERC Cornell)
    @author: Carlos E. Murillo-Sanchez (PSERC Cornell & Universidad
    Autonoma de Manizales)
    @author: Richard Lincoln
    """
    ##----- initialization -----
    ## optional output
    if out_opt is None:
        out_opt = {}

    ## options
    verbose = ppopt["VERBOSE"]
    feastol = ppopt["PDIPM_FEASTOL"]
    gradtol = ppopt["PDIPM_GRADTOL"]
    comptol = ppopt["PDIPM_COMPTOL"]
    costtol = ppopt["PDIPM_COSTTOL"]
    max_it = ppopt["PDIPM_MAX_IT"]
    max_red = ppopt["SCPDIPM_RED_IT"]
    init = ppopt["INIT"]
    step_control = ppopt["OPF_ALG"] == 565  ## OPF_ALG == 565, PIPS-sc
    if feastol == 0:
        feastol = ppopt["OPF_VIOLATION"]
    opt = {
        "feastol": feastol,
        "gradtol": gradtol,
        "comptol": comptol,
        "costtol": costtol,
        "max_it": max_it,
        "max_red": max_red,
        "step_control": step_control,
        "cost_mult": 1e-4,
        "verbose": verbose,
    }

    ## unpack data
    ppc = om.get_ppc()
    baseMVA, bus, gen, branch, gencost = ppc["baseMVA"], ppc["bus"], ppc["gen"], ppc["branch"], ppc["gencost"]
    vv, _, nn, _ = om.get_idx()

    ## problem dimensions
    nb = bus.shape[0]  ## number of buses
    nl = branch.shape[0]  ## number of branches
    ny = om.getN("var", "y")  ## number of piece-wise linear costs

    ## linear constraints
    A, l, u = om.linear_constraints()

    ## bounds on optimization vars
    x0, xmin, xmax = om.getv()

    ## build admittance matrices
    Ybus, Yf, Yt = makeYbus(baseMVA, bus, branch)

    ## try to select an interior initial point if init is not available from a previous powerflow
    va0 = _no_load_angles(bus, branch)
    if init not in ("pf", "results"):
        ll, uu = xmin.copy(), xmax.copy()
        ll[xmin == -inf] = -1e10  ## replace Inf with numerical proxies
        uu[xmax == inf] = 1e10
        x0 = (ll + uu) / 2
        x0[vv["i1"]["Va"] : vv["iN"]["Va"]] = va0
        if ny > 0:
            ipwl = find(gencost[:, MODEL] == PW_LINEAR)
            #         PQ = r_[gen[:, PMAX], gen[:, QMAX]]
            #         c = totcost(gencost[ipwl, :], PQ[ipwl])
            c = gencost.flatten("F")[
                sub2ind(gencost.shape, ipwl, NCOST + 2 * gencost[ipwl, NCOST])
            ]  ## largest y-value in CCV data
            x0[vv["i1"]["y"] : vv["iN"]["y"]] = max(c) + 0.1 * abs(max(c))
    #        x0[vv["i1"]["y"]:vv["iN"]["y"]] = c + 0.1 * abs(c)
    else:
        ## power flow results are between -180 and 180 degrees, but angle difference limits need angles without jumps
        va = x0[vv["i1"]["Va"] : vv["iN"]["Va"]]
        x0[vv["i1"]["Va"] : vv["iN"]["Va"]] = va + 2 * pi * rint((va0 - va) / (2 * pi))

    ## find branches with flow limits
    il = find((branch[:, RATE_A] != 0) & (branch[:, RATE_A] < 1e10))
    nl2 = len(il)  ## number of constrained lines

    ##-----  run opf  -----
    def f_fcn(x, return_hessian=False):
        return opf_costfcn(x, om, return_hessian)

    def gh_fcn(x):
        return opf_consfcn(x, om, Ybus, Yf[il, :], Yt[il, :], ppopt, il)

    def hess_fcn(x, lmbda, cost_mult):
        return opf_hessfcn(x, lmbda, om, Ybus, Yf[il, :], Yt[il, :], ppopt, il, cost_mult)

    solution = pips(f_fcn, x0, A, l, u, xmin, xmax, gh_fcn, hess_fcn, opt)
    x, f, info, lmbda, output = solution["x"], solution["f"], solution["eflag"], solution["lmbda"], solution["output"]

    success = info > 0

    ## update solution data
    Va = x[vv["i1"]["Va"] : vv["iN"]["Va"]]
    Vm = x[vv["i1"]["Vm"] : vv["iN"]["Vm"]]
    Pg = x[vv["i1"]["Pg"] : vv["iN"]["Pg"]]
    Qg = x[vv["i1"]["Qg"] : vv["iN"]["Qg"]]

    V = Vm * exp(1j * Va)

    ##-----  calculate return values  -----
    ## update voltages & generator outputs
    bus[:, VA] = (Va - 2 * pi * rint(Va / (2 * pi))) * 180 / pi  # between -180 and 180 degrees, like the power flow
    bus[:, VM] = Vm
    gen[:, PG] = Pg * baseMVA
    gen[:, QG] = Qg * baseMVA
    gen[:, VG] = Vm[gen[:, GEN_BUS].astype(int64)]

    ## compute branch flows
    Sf = V[branch[:, F_BUS].astype(int64)] * conj(Yf * V)  ## cplx pwr at "from" bus, p["u"].
    St = V[branch[:, T_BUS].astype(int64)] * conj(Yt * V)  ## cplx pwr at "to" bus, p["u"].
    branch[:, PF] = Sf.real * baseMVA
    branch[:, QF] = Sf.imag * baseMVA
    branch[:, PT] = St.real * baseMVA
    branch[:, QT] = St.imag * baseMVA

    ## line constraint is actually on square of limit
    ## so we must fix multipliers
    muSf = zeros(nl)
    muSt = zeros(nl)
    if len(il) > 0:
        muSf[il] = 2 * lmbda["ineqnonlin"][:nl2] * branch[il, RATE_A] / baseMVA
        muSt[il] = 2 * lmbda["ineqnonlin"][nl2 : nl2 + nl2] * branch[il, RATE_A] / baseMVA

    ## update Lagrange multipliers
    bus[:, MU_VMAX] = lmbda["upper"][vv["i1"]["Vm"] : vv["iN"]["Vm"]]
    bus[:, MU_VMIN] = lmbda["lower"][vv["i1"]["Vm"] : vv["iN"]["Vm"]]
    gen[:, MU_PMAX] = lmbda["upper"][vv["i1"]["Pg"] : vv["iN"]["Pg"]] / baseMVA
    gen[:, MU_PMIN] = lmbda["lower"][vv["i1"]["Pg"] : vv["iN"]["Pg"]] / baseMVA
    gen[:, MU_QMAX] = lmbda["upper"][vv["i1"]["Qg"] : vv["iN"]["Qg"]] / baseMVA
    gen[:, MU_QMIN] = lmbda["lower"][vv["i1"]["Qg"] : vv["iN"]["Qg"]] / baseMVA

    bus[:, LAM_P] = lmbda["eqnonlin"][nn["i1"]["Pmis"] : nn["iN"]["Pmis"]] / baseMVA
    bus[:, LAM_Q] = lmbda["eqnonlin"][nn["i1"]["Qmis"] : nn["iN"]["Qmis"]] / baseMVA
    branch[:, MU_SF] = muSf / baseMVA
    branch[:, MU_ST] = muSt / baseMVA

    ## package up results
    nlnN = om.getN("nln")

    ## extract multipliers for nonlinear constraints
    kl = find(lmbda["eqnonlin"] < 0)
    ku = find(lmbda["eqnonlin"] > 0)
    nl_mu_l = zeros(nlnN)
    nl_mu_u = r_[zeros(2 * nb), muSf, muSt]
    nl_mu_l[kl] = -lmbda["eqnonlin"][kl]
    nl_mu_u[ku] = lmbda["eqnonlin"][ku]

    mu = {
        "var": {"l": lmbda["lower"], "u": lmbda["upper"]},
        "nln": {"l": nl_mu_l, "u": nl_mu_u},
        "lin": {"l": lmbda["mu_l"], "u": lmbda["mu_u"]},
    }

    results = ppc
    results["bus"], results["branch"], results["gen"], results["om"], results["x"], results["mu"], results["f"] = (
        bus,
        branch,
        gen,
        om,
        x,
        mu,
        f,
    )

    pimul = r_[
        results["mu"]["nln"]["l"] - results["mu"]["nln"]["u"],
        results["mu"]["lin"]["l"] - results["mu"]["lin"]["u"],
        -ones(int(ny > 0)),
        results["mu"]["var"]["l"] - results["mu"]["var"]["u"],
    ]
    raw = {"xr": x, "pimul": pimul, "info": info, "output": output}

    return results, success, raw
