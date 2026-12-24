# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

from __future__ import annotations

__all__ = [
    "create_bus_trace",
    "create_dcline_trace",
    "create_edge_center_trace",
    "create_line_trace",
    "create_scale_trace",
    "create_trafo_trace",
    "create_weighted_marker_trace",
    "draw_traces",
    "get_line_neutral",
    "sum_line_length",
]

import logging
import math
import sys
from collections.abc import Callable, Iterable
from importlib.util import find_spec
from itertools import pairwise
from typing import Any

import geojson
import numpy as np
import pandas as pd

from pandapower.auxiliary import soft_dependency_error
from pandapower.network import ADict, pandapowerNet
from pandapower.plotting.plotly.get_colors import get_plotly_cmap, get_plotly_color, get_plotly_colorscale
from pandapower.plotting.plotly.mapbox_plot import _on_map_test

if find_spec("plotly"):
    from plotly.graph_objs import Figure, Layout
    from plotly.graph_objs.layout import XAxis, YAxis
    from plotly.graph_objs.scatter import Line, Marker
    from plotly.graph_objs.scatter.marker import ColorBar
    from plotly.graph_objs.scattermap import Line as scmLine
    from plotly.graph_objs.scattermap import Marker as scmMarker

    PLOTLY_INSTALLED = True
else:
    PLOTLY_INSTALLED = False

logger = logging.getLogger(__name__)


def _in_ipynb():
    """
    An auxiliary function which checks if plot is called from a jupyter-notebook or not
    """
    try:
        from IPython import get_ipython

        return get_ipython().__class__.__name__ == "ZMQInteractiveShell"
    except ImportError:
        return False


def sum_line_length(pts):
    def pt_diff(p):
        return (p[0][0] - p[1][0], p[0][1] - p[1][1])

    diffs = map(pt_diff, pairwise(pts))
    line_length = sum(math.hypot(d1, d2) for d1, d2 in diffs)
    return line_length


def get_line_neutral(coord):
    if len(coord) == 1:
        return coord[0]
    half_length = sum_line_length(coord) / 2.0
    length = 0.0
    ind = 0
    while length < half_length:
        ind += 1
        length = sum_line_length(coord[:ind])

    start_coord = coord[ind - 2]
    end_coord = coord[ind - 1]
    mid = [(a1 + a2) / 2.0 for a1, a2 in zip(start_coord, end_coord)]

    return mid


def create_edge_center_trace(
    line_trace,
    size=1,
    patch_type="circle",
    color="white",
    infofunc=None,
    trace_name="edge_center",
    use_line_geo=False,
    showlegend=False,
    legendgroup=None,
    hoverlabel=None,
):
    """
    Creates a plotly trace of pandapower buses.

    Parameters:
        line traces (from pandapowerNet): The already generated line traces with center geodata
        size (int, 5): patch size
        patch_type (str, "circle"): patch type, can be
            - "circle" for a circle
            - "square" for a rectangle
            - "diamond" for a diamond
            - much more patch types at https://plot.ly/python/reference/#scatter-marker
        infofunc (pd.Series, None): hoverinfo for each trace element. Indices should correspond to the pandapower
            element indices
        trace_name (String, "buses"): name of the trace which will appear in the legend
        color (String, "blue"): color of buses in the trace
    """

    center_trace = {
        "type": "scatter",
        "text": [],
        "mode": "markers",
        "hoverinfo": "text",
        "name": trace_name,
        "marker": {"color": color, "size": size, "symbol": patch_type},
        "showlegend": showlegend,
        "legendgroup": legendgroup,
    }
    if hoverlabel is not None:
        center_trace.update({"hoverlabel": hoverlabel})

    if not use_line_geo:
        center_trace["x"], center_trace["y"] = (line_trace[0]["x"][1::4], line_trace[0]["y"][1::4])
    else:
        x, y = [], []
        for trace in line_trace:
            coord = list(zip(trace["x"], trace["y"]))
            mid_coord = get_line_neutral(coord)
            x.append(mid_coord[0])
            y.append(mid_coord[1])

        center_trace["x"], center_trace["y"] = (x, y)

    center_trace["text"] = infofunc

    return center_trace


def create_bus_trace(
    net,
    buses=None,
    size=5,
    patch_type="circle",
    color="blue",
    infofunc=None,
    trace_name="buses",
    legendgroup=None,
    cmap=None,
    cmap_vals=None,
    cbar_title=None,
    cmin=None,
    cmax=None,
    cpos=1.0,
    colormap_column="vm_pu",
):
    """
    Creates a plotly trace of pandapower buses. It is a wrapper function for the more generic _create_node_trace
    function.

    Parameters:
        net (pandapowerNet): The pandapower network
        buses (list, None): The buses for which the collections are created. If None, all buses in the network are
            considered.
        size (int, 5): patch size
        patch_type (str, "circle"): patch type, can be
            - "circle" for a circle
            - "square" for a rectangle
            - "diamond" for a diamond
            - all types for plots at https://plotly.com/python/reference/#scatter-marker-symbol
            - all types for maps at https://plotly.com/python/reference/#scatter-marker-symbol
        infofunc (pd.Series, None): hoverinfo for bus elements. Indices should correspond to the pandapower element
            indices
        trace_name (String, "buses"): name of the trace which will appear in the legend
        color (String, "blue"): color of buses in the trace
        cmap (String, None): name of a matplotlib or plotly colormap
            (Greys, YlGnBu, Greens, YlOrRd, Bluered, RdBu, Reds, Blues, Picnic, Rainbow,
            Portland, Jet, Hot, Blackbody, Earth, Electric, Viridis) alternatively a custom
            discrete colormap can be used. Append "_r" for inversion.
        cmap_vals (list, None): values used for coloring using colormap
        cbar_title (String, None): title for the colorbar
        cmin (float, None): colorbar range minimum
        cmax (float, None): colorbar range maximum
        cpos (float, 1.1): position of the colorbar
        colormap_column (str, "vm_pu"): set color of bus according to this variable
    """
    node_element = "bus"
    branch_element = "line"
    return _create_node_trace(
        net,
        nodes=buses,
        size=size,
        patch_type=patch_type,
        color=color,
        infofunc=infofunc,
        trace_name=trace_name,
        legendgroup=legendgroup,
        cmap=cmap,
        cmap_vals=cmap_vals,
        cbar_title=cbar_title,
        cmin=cmin,
        cmax=cmax,
        cpos=cpos,
        colormap_column=colormap_column,
        node_element=node_element,
        branch_element=branch_element,
    )


def _create_node_trace(
    net,
    nodes=None,
    size=5,
    patch_type="circle",
    color="blue",
    infofunc=None,
    trace_name="nodes",
    legendgroup=None,
    cmap=None,
    cmap_vals=None,
    cbar_title=None,
    cmin=None,
    cmax=None,
    cpos=1.0,
    colormap_column="vm_pu",
    node_element="bus",
    branch_element="line",
):
    """
    Creates a plotly trace of node elements. In pandapower, it should be called by create_bus_traces. The rather
    generic, non-power net specific names were introduced to make it usable in other packages, e.g. for pipe
    networks.

    Parameters:
        net: The network
        nodes (list, None): The nodes for which the collections are created. If None, all nodes in the network are
            considered.
        size (int, 5): patch size
        patch_type (str, "circle"): patch type, can be
            - "circle" for a circle
            - "square" for a rectangle
            - "diamond" for a diamond
            - much more patch types at https://plot.ly/python/reference/#scatter-marker
        infofunc (pd.Series, None): hoverinfo for node elements. Indices should correspond to the node element indices
        trace_name (String, "buses"): name of the trace which will appear in the legend
        color (String, "blue"): color of nodes in the trace
        cmap (String, None): name of a matplotlib or plotly colormap
            (Greys, YlGnBu, Greens, YlOrRd, Bluered, RdBu, Reds, Blues, Picnic, Rainbow,
            Portland, Jet, Hot, Blackbody, Earth, Electric, Viridis) alternatively a custom
            discrete colormap can be used
        cmap_vals (list, None): values used for coloring using colormap
        cbar_title (String, None): title for the colorbar
        cmin (float, None): colorbar range minimum
        cmax (float, None): colorbar range maximum
        cpos (float, 1.1): position of the colorbar
        colormap_column (str, "vm_pu"): set color of bus according to this variable
        node_element (str, "bus"): name of the node element in the net. In a pandapower net, this is always "bus"
        branch_element (str, "line"): name of the branch element in the net. In a pandapower net, this is always "line"
    """
    if not PLOTLY_INSTALLED:
        soft_dependency_error(str(sys._getframe().f_code.co_name) + "()", "plotly")
    color = get_plotly_color(color)
    node_trace = {
        "type": "scatter",
        "text": [],
        "mode": "markers",
        "hoverinfo": "text",
        "name": trace_name,
        "marker": {"color": color, "size": size, "symbol": patch_type},
    }
    nodes = net[node_element].index.tolist() if nodes is None else list(nodes)
    node_plot_index = [b for b in nodes if b in list(set(nodes) & set(net[node_element]["geo"].index))]
    node_trace["x"], node_trace["y"] = zip(
        *net[node_element]
        .loc[node_plot_index, "geo"]
        .dropna()
        .apply(geojson.loads)
        .apply(geojson.utils.coords)
        .apply(next)
        .to_list()
    )
    if not isinstance(infofunc, pd.Series) and isinstance(infofunc, Iterable) and len(infofunc) == len(nodes):
        infofunc = pd.Series(index=nodes, data=infofunc)
    node_trace["text"] = net[node_element].loc[node_plot_index, "name"] if infofunc is None else infofunc.loc[nodes]
    if legendgroup:
        node_trace["legendgroup"] = legendgroup
    # if color map is set
    if cmap is not None:
        # TODO: introduce discrete colormaps (see contour plots in plotly)
        # if cmap_vals are not given

        cmap = "Jet" if cmap is True else cmap

        if cmap_vals is None:
            if net["res_" + branch_element].shape[0] == 0:
                if branch_element == "line":
                    logger.error(
                        "There are no power flow results for buses voltage magnitudes which are"
                        "default for bus colormap coloring..."
                        "set cmap_vals input argument if you want colormap according to some "
                        "specific values..."
                    )
                else:
                    logger.error(
                        f"There are no simulation results which are default for {node_element} colormap coloring..."
                        f"set cmap_vals input argument if you want colormap according to some specific values..."
                    )
            cmap_vals = net["res_" + node_element].loc[node_plot_index, colormap_column].values

        cmap_vals = net["res_" + node_element].loc[node_plot_index, colormap_column] if cmap_vals is None else cmap_vals

        cmin = cmap_vals.min() if cmin is None else cmin
        cmax = cmap_vals.max() if cmax is None else cmax

        node_trace["marker"] = Marker(
            size=size,
            color=cmap_vals,
            cmin=cmin,
            cmax=cmax,
            colorscale=get_plotly_colorscale(cmap),
            colorbar=ColorBar(thickness=10, x=cpos),
            symbol=patch_type,
        )

        if cbar_title:
            node_trace["marker"]["colorbar"]["title"] = cbar_title

        node_trace["marker"]["colorbar"]["title"]["side"] = "right"
    return [node_trace]


def _get_branch_geodata_plotly(
    net: pandapowerNet, branches, use_branch_geodata, branch_element="line", node_element="bus"
):
    xs: list[float | None] = []
    ys: list[float | None] = []
    if use_branch_geodata:
        for line_ind, _ in branches.iterrows():
            line_coords = list(geojson.utils.coords(geojson.loads(net[branch_element].at[line_ind, "geo"])))
            line_x, line_y = list(zip(*line_coords))
            xs += line_x
            xs += [None]
            ys += line_y
            ys += [None]
    else:
        # getting x and y values from bus_geodata for from and to side of each line
        n = node_element
        from_n = "from_" + n
        to_n = "to_" + n
        from_node_xy = (
            net[n].loc[branches[from_n], "geo"].apply(geojson.loads).apply(geojson.utils.coords).apply(next).tolist()
        )
        to_node_xy = (
            net[n].loc[branches[to_n], "geo"].apply(geojson.loads).apply(geojson.utils.coords).apply(next).tolist()
        )
        from_node_x, from_node_y = zip(*from_node_xy)
        to_node_x, to_node_y = zip(*to_node_xy)
        # center point added because of the hovertool
        center = (np.array(from_node_x) + np.array(to_node_x)) / 2
        none_list = [None] * len(from_node_x)
        xs = np.array([from_node_x, center, to_node_x, none_list]).T.flatten().tolist()

        # center point added because of the hovertool
        center = (np.array(from_node_y) + np.array(to_node_y)) / 2
        none_list = [None] * len(from_node_y)
        ys = np.array([from_node_y, center, to_node_y, none_list]).T.flatten().tolist()

    # [:-1] is because the trace will not appear on maps if None is at the end
    return xs[:-1], ys[:-1]


def create_line_trace(
    net,
    lines=None,
    use_line_geo=True,
    respect_switches=False,
    width=1.0,
    color="grey",
    infofunc=None,
    trace_name="lines",
    legendgroup="lines",
    cmap=None,
    cbar_title=None,
    show_colorbar=True,
    cmap_vals=None,
    cmin=None,
    cmax=None,
    cpos=1.1,
    cmap_vals_category="loading_percent",
    hoverlabel=None,
    dash="solid",
):
    """
    Creates a plotly trace of pandapower lines. It is a power net specific wrapper function for the more generic
    _create_line_trace function.

    Parameters:
        net (pandapowerNet): The pandapower network
        lines (list, None): The lines for which the collections are created. If None, all lines in the network are
            considered.
        width (int, 1): line width
        infofunc (pd.Series, None): hoverinfo for line elements. Indices should correspond to the pandapower element
            indices
        trace_name (String, "lines"): name of the trace which will appear in the legend
        color (String, "grey"): color of lines in the trace
        legendgroup (String, None): defines groups of layers that will be displayed in a legend
            e.g. groups according to voltage level (as used in `vlevel_plotly`)
        cmap (String, None): name of a matplotlib or plotly colormap if set to True default `Jet`
            colormap is used, alternative colormaps : Greys, YlGnBu, Greens, YlOrRd,
            Bluered, RdBu, Reds, Blues, Picnic, Rainbow, Portland, Jet, Hot, Blackbody, Earth, Electric, Viridis
            To revert the color map, append "_r" to the name.
        cmap_vals (list, None): values used for coloring using colormap
        show_colorbar (bool, False): flag for showing or not corresponding colorbar
        cbar_title (String, None): title for the colorbar
        cmin (float, None): colorbar range minimum
        cmax (float, None): colorbar range maximum
        cpos (float, 1.1): position of the colorbar
    """

    branch_element = "line"
    node_element = "bus"
    separator_element = "switch"

    return _create_branch_trace(
        net=net,
        branches=lines,
        use_branch_geodata=use_line_geo,
        respect_separators=respect_switches,
        width=width,
        color=color,
        infofunc=infofunc,
        trace_name=trace_name,
        legendgroup=legendgroup,
        cmap=cmap,
        cbar_title=cbar_title,
        show_colorbar=show_colorbar,
        cmap_vals=cmap_vals,
        cmin=cmin,
        cmax=cmax,
        cpos=cpos,
        branch_element=branch_element,
        separator_element=separator_element,
        node_element=node_element,
        cmap_vals_category=cmap_vals_category,
        hoverlabel=hoverlabel,
        dash=dash,
    )


def create_dcline_trace(
    net,
    dclines=None,
    width=1.0,
    color="grey",
    infofunc=None,
    trace_name="hvdc lines",
    legendgroup="dclines",
    cmap=None,
    cbar_title=None,
    show_colorbar=True,
    cmap_vals=None,
    cmin=None,
    cmax=None,
    cpos=1.1,
    cmap_vals_category="loading_percent",
    hoverlabel=None,
):
    """
    Creates a plotly trace of pandapower dclines. It is a power net specific wrapper function for the more generic
    _create_line_trace function.

    Parameters:
        net (pandapowerNet): The pandapower network
        dclines (list, None): The lines for which the collections are created. If None, all lines in the network are
            considered.
        width (int, 1): line width
        infofunc (pd.Series, None): hoverinfo for dcline elements. Indices should correspond to the pandapower element
            indices
        trace_name (String, "lines"): name of the trace which will appear in the legend
        color (String, "grey"): color of dclines in the trace
        legendgroup (String, None): defines groups of layers that will be displayed in a legend
            e.g. groups according to voltage level (as used in `vlevel_plotly`)
        cmap (String, None): name of a matplotlib or plotly colormap if set to True default `Jet`
            colormap is used, alternative colormaps : Greys, YlGnBu, Greens, YlOrRd,
            Bluered, RdBu, Reds, Blues, Picnic, Rainbow, Portland, Jet, Hot, Blackbody, Earth, Electric, Viridis
            To revert the color map, append "_r" to the name.
        cmap_vals (list, None): values used for coloring using colormap
        show_colorbar (bool, False): flag for showing or not corresponding colorbar
        cbar_title (String, None): title for the colorbar
        cmin (float, None): colorbar range minimum
        cmax (float, None): colorbar range maximum
        cpos (float, 1.1): position of the colorbar
    """

    branch_element = "dcline"
    node_element = "bus"
    separator_element = "switch"

    return _create_branch_trace(
        net=net,
        branches=dclines,
        use_branch_geodata=False,
        width=width,
        color=color,
        infofunc=infofunc,
        trace_name=trace_name,
        legendgroup=legendgroup,
        cmap=cmap,
        cbar_title=cbar_title,
        show_colorbar=show_colorbar,
        cmap_vals=cmap_vals,
        cmin=cmin,
        cmax=cmax,
        cpos=cpos,
        branch_element=branch_element,
        separator_element=separator_element,
        node_element=node_element,
        cmap_vals_category=cmap_vals_category,
        hoverlabel=hoverlabel,
    )


def _create_branch_trace(
    net,
    branches=None,
    use_branch_geodata=True,
    respect_separators=False,
    width=1.0,
    color="grey",
    infofunc=None,
    trace_name="lines",
    legendgroup=None,
    cmap=None,
    cbar_title=None,
    show_colorbar=True,
    cmap_vals=None,
    cmin=None,
    cmax=None,
    cpos=1.1,
    branch_element="line",
    separator_element="switch",
    node_element="bus",
    cmap_vals_category="loading_percent",
    hoverlabel=None,
    dash="solid",
):
    """
    Creates a plotly trace of branch elements. The rather generic, non-power net specific names were introduced to
    make it usable in other packages, e.g. for pipe networks.

    Parameters:
        net (pandapowerNet): The network
        branches (list, None): The branches for which the collections are created. If None, all branches in the network
            are considered.
        use_branch_geodata (bool, True): whether the geodata of the branch tables should be used
        respect_separators (bool, True): whether separating elements like switches should be considered
        width (int, 1): branch width
        color (String, "grey"): color of lines in the trace
        infofunc (pd.Series, None): hoverinfo for line elements. Indices should correspond to the pandapower element
            indices
        trace_name (String, "lines"): name of the trace which will appear in the legend
        legendgroup (String, None): defines groups of layers that will be displayed in a legend
            e.g. groups according to voltage level (as used in `vlevel_plotly`)
        cmap (String, None): name of a matplotlib or plotly colormap if set to True default `Jet`
            colormap is used, alternative colormaps : Greys, YlGnBu, Greens, YlOrRd,
            Bluered, RdBu, Reds, Blues, Picnic, Rainbow, Portland, Jet, Hot, Blackbody, Earth, Electric, Viridis
        cmap_vals (list, None): values used for coloring using colormap
        show_colorbar (bool, False): flag for showing or not corresponding colorbar
        cbar_title (String, None): title for the colorbar
        cmin (float, None): colorbar range minimum
        cmax (float, None): colorbar range maximum
        cpos (float, 1.1): position of the colorbar
        branch_element (str, "line"): name of the branch element in the net. In a pandapower net, this is always "line"
        separator_element (str, "switch"): name of the separator element in the net. In a pandapower net, this is always
            "switch"
        node_element (str, "bus"): name of the node element in the net. In a pandapower net, this is always "bus"
            (net.bus)
    """
    if not PLOTLY_INSTALLED:
        soft_dependency_error(str(sys._getframe().f_code.co_name) + "()", "plotly")

    color = get_plotly_color(color)

    # defining branches (lines) to be plotted
    branches = net[branch_element].index.tolist() if branches is None else list(branches)
    if len(branches) == 0:
        return []

    if infofunc is not None:
        if not isinstance(infofunc, pd.Series) and isinstance(infofunc, Iterable) and len(infofunc) == len(branches):
            infofunc = pd.Series(index=branches, data=infofunc)
        if len(infofunc) != len(branches) and len(infofunc) != len(net[branch_element]):
            raise UserWarning(f"Different amount of hover info than {branch_element}s to plot")
        assert isinstance(infofunc, pd.Series), (
            f"infofunc should be a pandas series with the net.{branch_element}.index to the infofunc contents"
        )
    no_go_branches = set()
    if respect_separators:
        if separator_element == "switch":
            no_go_branches = set(branches) & set(
                net[separator_element].element[
                    (net[separator_element].et == "l") & (net[separator_element].closed == 0)
                ]
            )
        elif separator_element == "valve":
            no_go_branches = set(branches) & set(
                net[separator_element][(~net[separator_element].in_service) | (net[separator_element].opened)]
            )
        else:
            raise NotImplementedError(
                "respect separators is only implements for switches, not for {{separator_element}}s."
            )
    branches_to_plot = net[branch_element].loc[list(set(net[branch_element].index) & (set(branches) - no_go_branches))]
    no_go_branches_to_plot = None
    use_branch_geodata = use_branch_geodata if net[branch_element]["geo"].dropna().shape[0] > 0 else False
    if use_branch_geodata:
        branches_to_plot = branches_to_plot.loc[np.intersect1d(branches_to_plot.index, net[branch_element].index)]
    else:
        branches_with_geodata = branches_to_plot["from_" + node_element].isin(
            net[node_element].dropna(subset=["geo"]).index
        ) & branches_to_plot["to_" + node_element].isin(net[node_element].dropna(subset=["geo"]).index)
        branches_to_plot = branches_to_plot.loc[branches_with_geodata]
    cmap_branches = None
    if cmap is not None:
        # workaround: if colormap plot is used, each line need to be separate scatter object because
        # plotly still doesn't support appropriately colormap for line objects
        # TODO: correct this when plotly solves existing github issue about Line colorbar

        cmap = "jet" if cmap is True else cmap

        if cmap_vals is not None:
            if not isinstance(cmap_vals, np.ndarray):
                cmap_vals = np.asarray(cmap_vals)
        else:
            if net["res_" + branch_element].shape[0] == 0:
                logger.error(
                    f"There are no simulation results for branches which are default for {branch_element}"
                    "colormap coloring..."
                    "set cmap_vals input argument if you want colormap according to some specific "
                    "values..."
                )
            cmap_vals = net["res_" + branch_element].loc[branches_to_plot.index, cmap_vals_category].values

        cmap_branches = get_plotly_cmap(cmap_vals, cmap_name=cmap, cmin=cmin, cmax=cmax)
        if len(cmap_branches) == len(net[branch_element]):
            # some branches are not plotted although cmap_value were provided for all branches
            branch_idx_map = dict(zip(net[branch_element].loc[branches].index.tolist(), range(len(branches))))
            cmap_branches = [cmap_branches[branch_idx_map[idx]] for idx in branches_to_plot.index]
        else:
            assert len(cmap_branches) == len(branches_to_plot), (
                "Different amounts of cmap values and branches to plot were supplied"
            )
    branch_traces = []
    for col_i, (idx, branch) in enumerate(branches_to_plot.iterrows()):
        line_color = color
        line_info = branch["name"] if infofunc is None else infofunc.at[idx]
        if cmap is not None:
            try:
                line_color = cmap_branches[col_i]
            except IndexError:
                logger.warning(
                    "No color and info for {} {:d} (name: {}) available".format(branch_element, idx, branch["name"])
                )

        line_trace = {
            "type": "scatter",
            "text": line_info,
            "hoverinfo": "text",
            "mode": "lines",
            "name": trace_name,
            "line": Line(width=width, color=line_color, dash=dash),
            "showlegend": False,
            "legendgroup": legendgroup,
            "x": (
                _get_branch_geodata_plotly(
                    net, branches_to_plot.loc[idx:idx], use_branch_geodata, branch_element, node_element
                )
            )[0],
            "y": (
                _get_branch_geodata_plotly(
                    net, branches_to_plot.loc[idx:idx], use_branch_geodata, branch_element, node_element
                )
            )[1],
        }

        branch_traces.append(line_trace)

    if not branch_traces:
        return []

    # enable legend for one element to make the legend group show up in the legend:
    branch_traces[0]["showlegend"] = True

    if show_colorbar and cmap is not None:
        cmin = cmap_vals.min() if cmin is None else cmin
        cmax = cmap_vals.max() if cmax is None else cmax
        try:
            # TODO for custom colormaps
            cbar_cmap_name = "Jet" if cmap == "jet" else cmap
            # workaround to get colorbar for branches (an unvisible node is added)
            # get x and y of first line.from_bus:
            from_bus_idx = net[branch_element][f"from_{node_element}"].iloc[0]
            bus_geo = net[node_element].loc[from_bus_idx, "geo"]
            x, y = next(geojson.utils.coords(geojson.loads(bus_geo)))
            branches_cbar = {
                "type": "scatter",
                "x": [x],
                "y": [y],
                "mode": "markers",
                "marker": Marker(
                    size=0,
                    cmin=cmin,
                    cmax=cmax,
                    color="rgb(255,255,255)",
                    opacity=0,
                    colorscale=get_plotly_colorscale(cbar_cmap_name),
                    colorbar=ColorBar(thickness=10, x=cpos),
                ),
            }
            if cbar_title:
                branches_cbar["marker"]["colorbar"]["title"] = cbar_title

            branches_cbar["marker"]["colorbar"]["title"]["side"] = "right"

            branch_traces.append(branches_cbar)
        except Exception:  # noqa: BLE001, S110
            pass
    if len(no_go_branches) > 0:
        ng_traces = []
        no_go_branches_to_plot = net[branch_element].loc[list(no_go_branches)]
        for idx, branch in no_go_branches_to_plot.iterrows():
            line_color = color
            line_trace = {
                "type": "scatter",
                "text": [],
                "hoverinfo": "text",
                "mode": "lines",
                "name": "disconnected branches",
                "line": Line(width=width / 2, color="grey", dash="dot"),
                "legendgroup": "disconnected " + legendgroup,
                "showlegend": False,
            }

            line_trace["x"], line_trace["y"] = _get_branch_geodata_plotly(
                net, no_go_branches_to_plot.loc[idx:idx], use_branch_geodata, branch_element, node_element
            )

            line_trace["line"]["color"] = line_color
            try:
                line_trace["text"] = infofunc.loc[idx]
            except (KeyError, IndexError, AttributeError):
                line_trace["text"] = branch["name"]

            ng_traces.append(line_trace)
        # enable legend for one element to make the legend group show up in the legend:
        ng_traces[0]["showlegend"] = True
        branch_traces += ng_traces

    # sort infofunc so that it is the correct order lines_to_plot + no_go_lines_to_plot
    if infofunc is not None:
        if (
            not isinstance(infofunc, pd.Series)
            and isinstance(infofunc, Iterable)
            and len(infofunc) == len(net[branch_element])
        ):
            infofunc = pd.Series(index=net[branch_element].index, data=infofunc)
        assert isinstance(infofunc, pd.Series), (
            f"infofunc should be a pandas series with the net.{branch_element}.index to the infofunc contents"
        )
        sorted_idx = branches_to_plot.index.tolist()
        if no_go_branches_to_plot is not None:
            sorted_idx += no_go_branches_to_plot.index.tolist()
        infofunc = infofunc.loc[sorted_idx]
    center_trace = create_edge_center_trace(
        branch_traces,
        color=color,
        infofunc=infofunc,
        use_line_geo=use_branch_geodata,
        showlegend=False,
        legendgroup=legendgroup,
        hoverlabel=hoverlabel,
    )
    branch_traces.append(center_trace)

    return branch_traces


def create_trafo_trace(
    net,
    trafos=None,
    color="green",
    trafotype="2W",
    width=5,
    infofunc=None,
    cmap=None,
    trace_name="2W transformers",
    cmin=None,
    cmax=None,
    cmap_vals=None,
    matching_params=None,
    use_line_geo=None,
):
    """
    Creates a plotly trace of pandapower trafos.

    Parameters:
        net (pandapowerNet): The pandapower network
        trafos (list, None): The trafos for which the collections are created. If None, all trafos in the network are
            considered.
        trafotype (String, "2W"): trafotype can be 2W or 3W and can define which transformer table is taken (trafo or
            trafo3w)
        width (int, 5): line width
        infofunc (pd.Series, None): hoverinfo for trafo elements. Indices should correspond to the pandapower element
            indices
        trace_name (String, "lines"): name of the trace which will appear in the legend
        color (String, "green"): color of lines in the trace
        cmap (bool, False): name of a colormap which exists within matplotlib or plotly (Greys, YlGnBu,
            Greens, YlOrRd, Bluered, RdBu, Reds, Blues, Picnic, Rainbow, Portland, Jet, Hot,
            Blackbody, Earth, Electric, Viridis)
        cmap_vals (list, None): values used for coloring using colormap
        cbar_title (String, None): title for the colorbar
        cmin (float, None): colorbar range minimum
        cmax (float, None): colorbar range maximum
    """
    if not PLOTLY_INSTALLED:
        soft_dependency_error(str(sys._getframe().f_code.co_name) + "()", "plotly")

    color = get_plotly_color(color)

    if trafotype == "2W":
        trafotable = "trafo"

        trafo_buses_with_geodata = net.trafo.hv_bus.isin(net.bus.geo.dropna().index) & net.trafo.lv_bus.isin(
            net.bus.geo.dropna().index
        )
        connections = [["hv_bus", "lv_bus"]]
    elif trafotype == "3W":
        trafotable = "trafo3w"
        trafo_buses_with_geodata = (
            net.trafo3w.hv_bus.isin(net.bus.dropna(subset=["geo"]).index)
            & net.trafo3w.mv_bus.isin(net.bus.dropna(subset=["geo"]).index)
            & net.trafo3w.lv_bus.isin(net.bus.dropna(subset=["geo"]).index)
        )
        connections = [["hv_bus", "lv_bus"], ["hv_bus", "mv_bus"], ["mv_bus", "lv_bus"]]

    else:
        raise UserWarning("trafo_type should be 2W or 3W")
    # defining lines to be plot
    trafos = net[trafotable].index.tolist() if trafos is None else list(trafos)
    if len(trafos) == 0:
        return []

    trafos_mask = net[trafotable].index.isin(trafos)
    trafos_to_plot = net[trafotable].loc[trafo_buses_with_geodata & trafos_mask]

    if infofunc is not None:
        if not isinstance(infofunc, pd.Series) and isinstance(infofunc, Iterable) and len(infofunc) == len(trafos):
            infofunc = pd.Series(index=trafos, data=infofunc)
        assert isinstance(infofunc, pd.Series), (
            "infofunc should be a pandas series with the net.trafo.index to the infofunc contents"
        )
        infofunc = infofunc.loc[trafos_to_plot.index]

    cmap_colors = []
    if cmap is not None:
        cmap = "jet" if cmap is None else cmap

        cmin = 0 if cmin is None else cmin
        cmax = 100 if cmin is None else cmax

        if cmap_vals is None:
            if net["res_" + trafotable].shape[0] == 0:
                logger.error(
                    "There are no power flow results for lines which are default for line colormap coloring..."
                    "set cmap_vals input argument if you want colormap according to some specific values..."
                )
            cmap_vals = net["res_" + trafotable].loc[trafos_to_plot.index, "loading_percent"].values

        cmap_colors = get_plotly_cmap(cmap_vals, cmap_name=cmap, cmin=cmin, cmax=cmax)

    trafo_traces = []

    for col_i, (idx, trafo) in enumerate(trafos_to_plot.iterrows()):
        if cmap is not None:
            color = cmap_colors[col_i]
        for from_bus1, to_bus1 in connections:
            trafo_trace = {
                "type": "scatter",
                "text": trafo["name"] if infofunc is None else infofunc.loc[idx],
                "line": Line(width=width, color=color),
                "hoverinfo": "text",
                "mode": "lines",
                "name": trace_name,
                "legendgroup": trace_name,
                "showlegend": False,
            }

            from_bus = next(geojson.utils.coords(geojson.loads(net.bus.loc[trafo[from_bus1], "geo"])))
            to_bus = next(geojson.utils.coords(geojson.loads(net.bus.loc[trafo[to_bus1], "geo"])))
            trafo_trace["x"] = [from_bus[0], (from_bus[0] + to_bus[0]) / 2, to_bus[0]]
            trafo_trace["y"] = [from_bus[1], (from_bus[1] + to_bus[1]) / 2, to_bus[1]]

            trafo_traces.append(trafo_trace)
    trafo_traces[0]["showlegend"] = True

    center_trace = create_edge_center_trace(
        trafo_traces,
        color=color,
        infofunc=infofunc,
        use_line_geo=use_line_geo,
        showlegend=False,
        legendgroup=trace_name,
    )
    trafo_traces.append(center_trace)
    return trafo_traces


def create_weighted_marker_trace(
    net: ADict,
    elm_type: str = "load",
    elm_ids: list[int] | None = None,
    column_to_plot: str = "p_mw",
    sizemode: str = "area",
    color: str | tuple[int, int, int] = "red",
    patch_type: str = "circle",
    marker_scaling: float = 1.0,
    trace_name: str = "",
    infofunc: pd.Series[Any] | Callable | None = None,
    node_element: str = "bus",
    show_scale_legend: bool = True,
    scale_marker_size: float | list[float] | None = None,
    scale_marker_color: str | None = None,
    scale_legend_unit: str | None = None,
    trace_kwargs: dict | None = None,
) -> dict:
    """
    Create a single-color plotly trace markers/patches (e.g., bubbles) of value-dependent size.

    If present in the respective pandapower-net table, the "in_service" and "scaling" column will be
    taken into account as factors to calculate the markers' weights.
    Negative values might lead to unexpected results, especially when pos. and neg. values are
    mixed in one column! All values are treated as absolute values.
    If value = 0, no marker will be created.

    Parameters:
        net: the net where the elements are located
        elm_type: the element table in the net that holds the values to plot
        elm_ids: the element IDs of the elm_type table for which markers will be created.
            If None, all IDs in net[elm_type] that are not 0 or NaN in the
            `column_to_plot` will be used.
        column_to_plot: the column in the `net[elm_type]` table that will be plotted.
            The suffix (everything behind the last '_' in the column name) will be
            used as the unit in the infofunc.
        sizemode: whether the markers' "area" or "diameter"  will be proportional to the represented value
        color: color for the markers
        patch_type: plotly marker style that will be used (other options are triangle-up,
            triangle-down and many more; for non-filled markers, append "-open" cf. https://plotly.com/python/marker-style/)
        marker_scaling: factor to scale the size of all markers
        trace_name: trace name for the legend. If empty, elm_type will be used.
        infofunc: hover-infofuction to overwrite the internal infofunction
        node_element: the name of node elements in the net. "bus" for pandapower networks
        show_scale_legend: display a marker legend at the top right of the plot
        scale_marker_size: adjust the size of the scale, gets multiplied with `marker_scaling`.
            Default size is the average size of the respective weighted markers rounded to 5.
            A list of values will result in several scale marker legends.
        scale_marker_color: specify the color of the scale legend marker. If None, `color` will be used.
        scale_legend_unit: specifies the unit shown in the scale legend marker's string.
            It does not trigger any unit conversions! If None, the last part of `column_to_plot` will be used (all upper case).
        trace_kwargs: additional/updated entries for the marker trace that is created in this function, e.g. {"visible": "legendonly"}

    Returns:
        dict for the plotly trace
    """
    # filter for relevant elements:
    elm_ids = (
        net[elm_type].loc[~net[elm_type][column_to_plot].isna()].index.tolist() if elm_ids is None else list(elm_ids)
    )

    # apply the scaling and in_service column, if available
    elms_df = net[elm_type].loc[elm_ids]
    scaling = elms_df.scaling if "scaling" in elms_df.columns else 1
    in_service = elms_df.in_service if "in_service" in elms_df.columns else 1
    elms_df["values_scaled"] = elms_df[column_to_plot] * in_service * scaling

    # get sum per bus, if not a bus table already:
    if elm_type not in [node_element, "res_" + node_element]:
        values_by_bus = elms_df.groupby("bus").sum().values_scaled
    else:
        values_by_bus = elms_df.values_scaled
    values_by_bus = values_by_bus.loc[values_by_bus != 0]

    if any(values_by_bus < 0):
        logger.warning(
            "A marker trace cannot be created for negative values!\n"
            "They will be considered as absolute values. Items with negative values:\n"
            + str(values_by_bus.loc[values_by_bus < 0])
        )

    # add geodata:
    xy_list = (
        net[node_element]
        .loc[values_by_bus.index, "geo"]
        .dropna()
        .apply(geojson.loads)
        .apply(geojson.utils.coords)
        .apply(next)
    )
    x_list, y_list = zip(*xy_list)

    # set up hover info:
    unit = column_to_plot.split("_")[-1]
    unit = unit.upper()
    trace_name = trace_name if len(trace_name) else elm_type
    if infofunc is None:
        infofunc = values_by_bus.apply(lambda x: f"{trace_name} {x:.2f} {unit}")
    if (
        not isinstance(infofunc, pd.Series)
        and isinstance(infofunc, Iterable)
        and len(infofunc) == len(values_by_bus.index)  # type: ignore[arg-type]
    ):
        infofunc = pd.Series(index=values_by_bus.index, data=infofunc)

    # set up the marker trace:
    marker_trace = {
        "type": "scatter",
        "text": infofunc,
        "mode": "markers",
        "hoverinfo": "text",
        "name": trace_name,
        "x": list(x_list),
        "y": list(y_list),
        "marker": {
            "color": color,
            "size": values_by_bus.abs() * marker_scaling,
            "symbol": patch_type,
            "sizemode": sizemode,
        },
    }

    # additional info for the create_scale_trace function:
    if not isinstance(scale_marker_size, Iterable):
        scale_marker_size = [scale_marker_size]  # type: ignore[list-item]

    marker_trace["meta"] = {
        "marker_scaling": marker_scaling,
        "column_to_plot": column_to_plot,
        "scale_legend_unit": scale_legend_unit or column_to_plot.split("_")[1].upper(),
        "show_scale_legend": show_scale_legend,
        "scale_marker_size": scale_marker_size,
        "scale_marker_color": scale_marker_color or color,
    }
    if trace_kwargs is not None:
        marker_trace.update(trace_kwargs)
    return marker_trace


def create_scale_trace(net: pandapowerNet, weighted_trace, down_shift=0):
    """Create a scale (marker size legend) for a weighted_marker_trace.

    The default reference marker is of average size of all weighted markers, rounded to the next 5,
    and comes with a string with the respective reference value and unit.

    Parameters:
        net (pandapowerNet): the pandapower net of the plot
        weighted_trace (dict): weighted plotly trace
        down_shift (int): shift to align different scales below each other (prop. to y-offset)
    """
    marker = weighted_trace["marker"]
    scale_info = weighted_trace["meta"]
    unit = scale_info["scale_legend_unit"]  # p_mw...q_mvar ..

    # scale trace
    bus_x, bus_y = zip(*net.bus.geo.dropna().apply(geojson.loads).apply(geojson.utils.coords).apply(next))
    x_max, y_max = max(bus_x), max(bus_y)
    x_min, y_min = min(bus_x), min(bus_y)
    x_pos = x_max + (x_max - x_min) * 0.2
    x_pos2 = x_max + ((x_max - x_min) * 0.2 * 2)

    y_pos_original = y_max - (0.2 * (y_max - y_min) * down_shift)
    y_pos = y_pos_original
    scale_traces = []
    for idx, sze in enumerate(scale_info["scale_marker_size"]):
        # default is the average rounded to 5
        if not sze:
            scale_size = math.ceil(marker["size"].mean() / 5) * 5
        else:
            scale_size = sze * scale_info["marker_scaling"]

        y_pos -= scale_size / 20000
        # TODO: y_pos increment not scaled properly to avoid overlap

        # second (dummy) position is needed for correct marker sizing
        scale_trace = {
            "type": "scatter",
            "x": [x_pos, x_pos2],
            "y": [y_pos, y_pos],
            "mode": "markers+text",
            "hoverinfo": "skip",
            "marker": {
                "size": [scale_size, 0],
                "color": scale_info.get("scale_marker_color"),
                "symbol": marker["symbol"],
                "sizemode": marker["sizemode"],
            },
            "text": [f"{scale_size / scale_info['marker_scaling']:.0f} {unit}", ""],
            "textposition": "top center",
            "showlegend": False,
            "textfont": {"family": "Helvetica", "size": 14, "color": "DarkSlateGrey"},
        }
        scale_traces.append(scale_trace)

    return scale_traces, y_pos - y_pos_original


def draw_traces(
    traces,
    on_map=False,
    map_style="basic",
    showlegend=True,
    figsize=1,
    aspectratio="auto",
    filename="temp-plot.html",
    auto_open=True,
    **kwargs,
):
    """
    plots all the traces to PLOTLY (see https://plot.ly/python/)

    Parameters:
        traces: list of dicts which correspond to plotly traces generated using:
            :func:`create_bus_trace`, :func:`create_line_trace`, :func:`create_trafo_trace`
        on_map (bool, False): enables using mapLibre plot in plotly
        map_style (str, 'basic'): enables using mapLibre plot in plotly

            - 'basic'
            - 'carto-darkmatter'
            - 'carto-darkmatter-nolabels'
            - 'carto-positron'
            - 'carto-positron-nolabels'
            - 'carto-voyager'
            - 'carto-voyager-nolabels'
            - 'dark'
            - 'light'
            - 'open-street-map'
            - 'outdoors'
            - 'satellite''
            - 'satellite-streets'
            - 'streets'

        showlegend (bool, 'True'): enables legend display
        figsize (float, 1): aspectratio is multiplied by it in order to get final image size
        aspectratio (tuple, 'auto'): when 'auto' it preserves original aspect ratio of the network geodata any custom
            aspectration can be given as a tuple, e.g. (1.2, 1)
        filename (str, "temp-plot.html"): plots to a html file called filename. If None, no file will be created, just a
            plotly.Figure object will be returned
        auto_open (bool, 'True'): automatically open plot in browser

    Returns:
        graph_objs._figure.Figure: figure object
    """
    if not PLOTLY_INSTALLED:
        soft_dependency_error(str(sys._getframe().f_code.co_name) + "()", "plotly")
    if on_map:
        try:
            on_map = _on_map_test(traces[0]["x"][0], traces[0]["y"][0])
        except ImportError:
            logger.warning(
                "Test if geo-data are in lat/long cannot be performed using geopy -> plot errors are possible."
            )

        if on_map is False:
            logger.warning(
                "Existing geodata are not real lat/lon geographical coordinates. -> "
                "plot on maps is not possible.\n"
                "Use convert_crs(net, epsg_in=projection) to transform geodata from specific projection."
            )

    if on_map:
        # change traces for mapLibre
        # change trace_type to scattermap and rename x to lat and y to lon
        for trace in traces:
            if "x" in trace:
                trace["lon"] = trace.pop("x")
            if "y" in trace:
                trace["lat"] = trace.pop("y")
            trace["type"] = "scattermap"
            if "line" in trace and isinstance(trace["line"], Line):
                # scattermap plot lines do not support dash for some reason, make it a red line instead
                # TODO: maybe Dash is working now?
                if "dash" in trace["line"]._props:
                    _prps = dict(trace["line"]._props)
                    _prps.pop("dash")
                    if trace["line"]._props["dash"] != "solid":
                        _prps["color"] = "red"
                    trace["line"] = scmLine(_prps)
                else:
                    trace["line"] = scmLine(dict(trace["line"]._props))
            elif "marker" in trace and isinstance(trace["marker"], Marker):
                trace["marker"] = scmMarker(trace["marker"]._props)

    # setting Figure object
    fig = Figure(
        data=traces,  # edge_trace
        layout=Layout(
            title_font={"size": 16},
            showlegend=showlegend,
            autosize=(aspectratio == "auto"),
            hovermode="closest",
            margin={"b": 5, "l": 5, "r": 5, "t": 5},
            xaxis=XAxis(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=YAxis(showgrid=False, zeroline=False, showticklabels=False),
            legend={"itemsizing": "constant"},
        ),
    )
    a = kwargs.get("annotation")
    if a:
        fig.add_annotation(a)

    # check if geodata are real geographical lat/lon coordinates using geopy
    if on_map:
        fig["layout"]["map"] = {
            "bearing": 0,
            "center": {
                "lat": pd.Series(traces[0]["lat"]).dropna().mean(),
                "lon": pd.Series(traces[0]["lon"]).dropna().mean(),
            },
            "style": map_style,
            "pitch": 0,
            "zoom": kwargs.pop("zoomlevel", 11),
        }

    # default aspectratio: if on_map use auto, else use 'original'
    aspectratio = "original" if not on_map and aspectratio == "auto" else aspectratio

    if aspectratio != "auto":
        if aspectratio == "original":
            # TODO improve this workaround for getting original aspectratio
            xs = []
            ys = []
            for trace in traces:
                xs += trace.get("x") or trace.get("lon") or []
                ys += trace.get("y") or trace.get("lat") or []
            xs_arr = np.array(xs)
            ys_arr = np.array(ys)
            xrange = np.nanmax(xs_arr) - np.nanmin(xs_arr)
            yrange = np.nanmax(ys_arr) - np.nanmin(ys_arr)

            # the ratio only makes sense, if xrange and yrange != 0
            if xrange == 0 and yrange == 0:
                aspectratio = (1, 1)
            elif xrange == 0:
                aspectratio = (0.35, 1)
            elif yrange == 0:
                aspectratio = (1, 0.35)

            else:
                ratio = xrange / yrange
                if ratio < 1:
                    aspectratio = (ratio, 1.0)
                else:
                    aspectratio = (1.0, 1 / ratio)

        aspectratio = np.array(aspectratio) / max(aspectratio)
        fig["layout"]["width"], fig["layout"]["height"] = [ar * figsize * 700 for ar in aspectratio]

    # check if called from ipynb or not in order to consider appropriate plot function
    if _in_ipynb() and auto_open:
        from plotly.offline import init_notebook_mode
        from plotly.offline import iplot as plot

        init_notebook_mode()
        plot(fig, filename=filename)
    elif filename is not None:
        from plotly.offline import plot

        plot(fig, filename=filename, auto_open=auto_open)
    return fig
