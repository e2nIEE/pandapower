# Copyright 1996-2015 PSERC. All rights reserved.
# Use of this source code is governed by a BSD-style
# license that can be found in the LICENSE file.

# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

# Builds the DC PTDF matrix for a given choice of slack.


from sys import stderr

import numpy as np
from numpy import arange, dot, isscalar, ix_, zeros
from numpy import flatnonzero as find
from numpy.linalg import solve
from scipy.sparse.linalg import factorized, spsolve

from .idx_bus import BUS_I, BUS_TYPE, REF
from .make_b_dc import makeBdc


def makePTDF(
    baseMVA,
    bus,
    branch,
    slack=None,
    result_side: int = 0,
    using_sparse_solver: bool = False,
    branch_id=None,
    reduced: bool = False,
):
    """Builds the DC PTDF matrix for a given choice of slack.
    Returns the DC PTDF matrix for a given choice of slack. The matrix is
    C{nbr x nb}, where C{nbr} is the number of branches and C{nb} is the
    number of buses. The C{slack} can be a scalar (single slack bus) or an
    C{nb x 1} column vector of weights specifying the proportion of the
    slack taken up at each bus. If the C{slack} is not specified the
    reference bus is used by default.
    For convenience, C{slack} can also be an C{nb x nb} matrix, where each
    column specifies how the slack should be handled for injections
    at that bus.
    To restrict the PTDF computation to a subset of branches, supply a list of ppci branch indices in C{branch_id}.
    If C{reduced==True}, the output is reduced to the branches given in C{branch_id}, otherwise the unselected rows are zero.
    @see: L{makeLODF}
    @author: Ray Zimmerman (PSERC Cornell)
    """
    if reduced and branch_id is None:
        raise ValueError("'reduced=True' is only valid if branch_id is not None")

    ## use reference bus for slack by default
    if slack is None:
        slack = find(bus[:, BUS_TYPE] == REF)
        slack = slack[0]

    ## set the slack bus to be used to compute initial PTDF
    if isscalar(slack):
        slack_bus = slack
    else:
        slack_bus = 0  ## use bus 1 for temp slack bus

    nb = bus.shape[0]
    nbr = branch.shape[0]
    noref = slice(1, None)  ## use bus 1 for voltage angle reference
    noslack = find(arange(nb) != slack_bus)

    ## check that bus numbers are equal to indices to bus (one set of bus numbers)
    if any(bus[:, BUS_I] != arange(nb)):
        stderr.write("makePTDF: buses must be numbered consecutively")

    Bbus, Bf, *_ = makeBdc(bus, branch, return_csr=not using_sparse_solver)
    # Select the monitored branches while Bf is still sparse.
    if branch_id is not None:
        Bf = Bf[branch_id, :]
    if result_side == 1:
        Bf *= -1

    H = zeros((Bf.shape[0] if reduced else nbr, nb))
    rows = arange(Bf.shape[0]) if branch_id is None or reduced else ix_(branch_id)[0]
    Bbus = Bbus.real if using_sparse_solver else Bbus.real.toarray()
    Bbus = Bbus[noslack, noref].T
    if using_sparse_solver and nbr >= 2000:
        # Reuse the factorization and only densify one batch of right-hand sides at a time.
        Bbus_fact = factorized(Bbus)
        Bf = Bf.real[:, noref].tocsr()
        for i in range(0, Bf.shape[0], 32):
            batch = slice(i, i + 32)
            H[ix_(rows[batch], noslack)] = Bbus_fact(Bf[batch].toarray().T).T
    else:
        solver = spsolve if using_sparse_solver else solve
        H[ix_(rows, noslack)] = solver(Bbus, Bf.real.toarray()[:, noref].T).T

    ## distribute slack, if requested
    if not isscalar(slack):
        slack = np.asarray(slack)
        if slack.ndim == 1:  ## slack is a vector of weights
            slack = slack / slack.sum()  ## normalize weights

            ## conceptually, we want to do ...
            ##    H = H * (eye(nb, nb) - slack * ones((1, nb)))
            ## ... we just do it more efficiently
            v = dot(H, slack)
            for k in range(nb):
                H[:, k] = H[:, k] - v
        else:
            H = dot(H, slack)

    return H
