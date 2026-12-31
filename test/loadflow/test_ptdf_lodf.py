# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

import numpy as np
import pytest
from scipy.sparse import csc_matrix, csr_matrix

from pandapower.networks.power_system_test_cases import case9, case30, case9241pegase
from pandapower.pd2ppc import _pd2ppc
from pandapower.pypower.make_lodf import makeLODF, makeOTDF, outage_results_OTDF
from pandapower.pypower.make_ptdf import makePTDF
from pandapower.run import rundcpp
from pandapower.topology.create_graph import create_nxgraph
from pandapower.topology.graph_searches import find_graph_characteristics, lines_on_path


def test_PTDF():
    net = case30()
    rundcpp(net)
    _, ppci = _pd2ppc(net)

    ptdf = makePTDF(ppci["baseMVA"], ppci["bus"], ppci["branch"], using_sparse_solver=False)
    _ = makePTDF(ppci["baseMVA"], ppci["bus"], ppci["branch"], result_side=1, using_sparse_solver=False)
    ptdf_sparse = makePTDF(ppci["baseMVA"], ppci["bus"], ppci["branch"], using_sparse_solver=True)
    ptdf_reduced = makePTDF(
        ppci["baseMVA"], ppci["bus"], ppci["branch"], using_sparse_solver=False, branch_id=list(range(15)), reduced=True
    )
    ptdf_reduced_sparse = makePTDF(
        ppci["baseMVA"], ppci["bus"], ppci["branch"], using_sparse_solver=True, branch_id=list(range(15)), reduced=True
    )

    if not np.allclose(ptdf, ptdf_sparse):
        raise AssertionError("Sparse PTDF has differenct result against dense PTDF")
    if ptdf.shape != (ppci["branch"].shape[0], ppci["bus"].shape[0]):
        raise AssertionError("PTDF has wrong dimension")
    if not np.all(~np.isnan(ptdf)):
        raise AssertionError("PTDF has NaN value")
    if ptdf_reduced.shape != (15, ppci["bus"].shape[0]):
        raise AssertionError("Reduced PTDF has wrong dimension")
    if ptdf_reduced_sparse.shape != (15, ppci["bus"].shape[0]):
        raise AssertionError("Sparse reduced PTDF has wrong dimension")
    np.testing.assert_allclose(ptdf_reduced, ptdf[:15], rtol=0, atol=1e-12)
    np.testing.assert_allclose(ptdf_reduced_sparse, ptdf[:15], rtol=0, atol=1e-12)


@pytest.mark.parametrize("reduced", [True, False])
def test_PTDF_branch_subset(monkeypatch, reduced):
    net = case30()
    rundcpp(net)
    _, ppci = _pd2ppc(net)
    # Parallel copies exercise the large-network solver on a small bus matrix.
    branch = np.tile(ppci["branch"], (50, 1))
    args = ppci["baseMVA"], ppci["bus"], branch
    full = makePTDF(*args, slack=2)
    # A non-contiguous selection with one row in the last batch.
    branch_id = np.linspace(len(branch) - 1, 0, 33, dtype=int)

    for matrix in (csc_matrix, csr_matrix):

        def check_batch_size(self, *args, toarray=matrix.toarray, **kwargs):
            assert self.shape[0] <= 32
            return toarray(self, *args, **kwargs)

        monkeypatch.setattr(matrix, "toarray", check_batch_size)

    actual = makePTDF(*args, slack=2, result_side=1, using_sparse_solver=True, branch_id=branch_id, reduced=reduced)
    if reduced:
        expected = -full[branch_id]
    else:
        expected = np.zeros_like(full)
        expected[branch_id] = -full[branch_id]
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


def test_PTDF_large():
    net = case9241pegase()
    rundcpp(net)
    _, ppci = _pd2ppc(net)

    ptdf_sparse = makePTDF(ppci["baseMVA"], ppci["bus"], ppci["branch"], using_sparse_solver=True)
    if ptdf_sparse.shape != (ppci["branch"].shape[0], ppci["bus"].shape[0]):
        raise AssertionError("PTDF has wrong dimension")


def test_LODF():
    net = case9()
    rundcpp(net)
    _, ppci = _pd2ppc(net)

    ptdf = makePTDF(ppci["baseMVA"], ppci["bus"], ppci["branch"])
    lodf = makeLODF(ppci["branch"], ptdf)
    if lodf.shape != (ppci["branch"].shape[0], ppci["branch"].shape[0]):
        raise AssertionError("LODF has wrong dimension")


def test_OTDF():
    net = case9()
    mg = create_nxgraph(net, respect_switches=True)

    c = find_graph_characteristics(g=mg, roots=net.ext_grid.bus.values, characteristics=["bridges"])
    bridges = np.array([lines_on_path(mg, p) for p in c["bridges"]]).flatten()

    outage_lines = np.array([i for i in net.line.index.values if i not in bridges])
    rundcpp(net)
    _, ppci = _pd2ppc(net)
    ptdf = makePTDF(ppci["baseMVA"], ppci["bus"], ppci["branch"])
    lodf = makeLODF(ppci["branch"], ptdf)
    OTDF = makeOTDF(ptdf, lodf, outage_lines)
    Pbus = -net.res_bus.p_mw.values  # must be in generation reference frame

    # Test selected outages
    n_lines = len(net.line)
    for outage, line in enumerate(outage_lines):
        otdf_outage_result = OTDF[outage * n_lines : outage * n_lines + n_lines, :] @ Pbus

        # Run power flow for the outage scenario
        net.line.at[line, "in_service"] = False
        rundcpp(net)
        pf_outage_result = net.res_line.p_from_mw.values
        net.line.at[line, "in_service"] = True

        # Compare the results
        assert np.allclose(otdf_outage_result, pf_outage_result, rtol=0, atol=1e-12)


def test_OTDF_outage_results():
    net = case9()
    mg = create_nxgraph(net, respect_switches=True)
    # roots = np.r_[net.ext_grid.bus.values, net.gen.bus.values]
    # stubs = determine_stubs(net, roots=roots, mg=mg, respect_switches=True)  # no lines are stubs here?
    # stubs = toolbox.get_connected_elements(net, "line", roots)  # because not n-1 lines here are those
    c = find_graph_characteristics(g=mg, roots=net.ext_grid.bus.values, characteristics=["bridges"])
    bridges = np.array([lines_on_path(mg, p) for p in c["bridges"]]).flatten()
    # outage_lines = [i for i in net.line.index.values if i not in stubs and i not in bridges]
    outage_lines = np.array([i for i in net.line.index.values if i not in bridges])
    rundcpp(net)
    _, ppci = _pd2ppc(net)
    ptdf = makePTDF(ppci["baseMVA"], ppci["bus"], ppci["branch"])
    lodf = makeLODF(ppci["branch"], ptdf)
    OTDF = makeOTDF(ptdf, lodf, outage_lines)
    Pbus = -net.res_bus.p_mw.values  # must be in generation reference frame
    nminus1_otdf = outage_results_OTDF(OTDF, Pbus, outage_lines)

    # now obtain the outage results by performing power flow calculations:
    nminus1_pf = []
    for i in outage_lines:
        net.line.at[i, "in_service"] = False
        rundcpp(net)
        nminus1_pf.append(net.res_line.p_from_mw.values.copy())
        net.line.at[i, "in_service"] = True

    nminus1_pf = np.vstack(nminus1_pf)

    assert np.allclose(nminus1_otdf, nminus1_pf, rtol=0, atol=1e-12)


if __name__ == "__main__":
    pytest.main([__file__, "-xs"])
