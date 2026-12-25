Change Log
=============

[upcoming 4.0.0] - 2026-..-..
-------------------------------
- [FIXED] Newton-Raphson power flow with ``voltage_depend_loads=True``: the Jacobian did not contain the derivative of the constant-current and constant-impedance load parts with respect to the voltage magnitude, so the method converged only linearly (e.g. 8 instead of 4 iterations for ``case118`` with constant-impedance loads) and could fail to converge within ``max_iteration``
- [FIXED] voltage-dependent loads (``voltage_depend_loads=True``): the ZIP shares of the loads at a bus were averaged by the number of loads and applied to the total power of all elements at the bus. Now the constant-current and constant-impedance parts of each load (``p_mw * scaling * const_i_p_percent / 100`` etc.) are summed per bus and only these parts depend on the voltage, so each load follows its own ZIP model and sgens, storages, wards, motors, asymmetric loads and constant-power loads at the same bus stay constant power. This also applies to loads at buses that are fused by closed bus-bus switches, where the shares of one of the buses were used for all of them before. Results change for buses with more than one load or with other power elements next to a ZIP load; a single ZIP load per bus gives the same results as before. (#3187)
- [CHANGED] the ppc bus columns ``CID_P``, ``CZD_P``, ``CID_Q`` and ``CZD_Q`` (13, 14, 16, 17) contain the constant-current and constant-impedance parts of the loads in MW / MVAr at rated voltage instead of shares of ``PD`` / ``QD``; ``to_ppc`` with ``voltage_depend_loads=True`` exports these values (#3187)
- [FIXED] Newton-Raphson power flow (``nr``, ``iwamoto_nr``) with ``voltage_depend_loads=True``: the mismatch of the start values was evaluated with the loads at rated voltage, so a warm start (``init="results"``) from a solution without voltage-dependent loads stopped at iteration 0 and returned that solution
- [FIXED] ``run_contingency`` records the outage that produced the maximum loading and uses ``None`` and ``-1`` when no N-1 loading was observed (#3388)
- [FIXED] typos in the documentation
- [FIXED] typos in comments and docstrings
- [FIXED] short-circuit ``calc_sc`` with ``fault="1ph"`` or ``"2ph"``, ``branch_results=True`` and ``inverse_y=False``: the current source contribution of sgens was scaled with the base current of the faulted bus instead of the base current of each bus, so branch results were wrong if the sgens and the faulted bus are at different voltage levels (e.g. 50 kA instead of 4 kA for a line in ``mv_oberrhein(include_substations=True)``). The results now match those with ``inverse_y=True``
- [FIXED] ``import pandapower`` raised ``NameError: name 'RegularPolygon' is not defined`` on Python 3.11 to 3.13 if the optional dependency matplotlib is not installed, as the return annotations of ``load_patches`` and ``xward_patches`` referred to matplotlib classes unquoted
- [CHANGED] ``from_excel`` logs a warning when the geodata of a bus is not a geojson Point, as ``create_bus`` does for LineString ``coords`` (#2466)
- [FIXED] cim2pp: ``from_cim`` with ``cgmes_version="3.0"`` failed with ``AttributeError: 'DataFrame' object has no attribute 'inService'`` for models with ACLineSegments or DCLineSegments, ``Equipment.inService`` of the lines is now read from the SSH profile (#3322)
- [FIXED] restoring a table from json no longer raises pandas' deprecation warning about ``select_dtypes`` including ``str`` columns when ``object`` is requested; the same columns are converted as before
- [FIXED] ``from_ppc`` / ``from_mpc``: the tap ratio and phase shift of a ppc branch are at its from bus. For transformer branches from the lv to the hv bus, the tap ratio was applied at the hv side without referring the impedances to the tap side, and the phase shift had the wrong sign. The tap ratio, impedances and magnetizing admittance are now converted for the tap side of the pandapower transformer (``tap_side``, "hv" or "lv") and the phase shift refers to the hv bus, so that the transformers have the admittances of the ppc branches. This affects e.g. the PYPOWER / pglib-opf cases case24_ieee_rts, case57 and case300 (whose OPF did not converge with PowerModels). The stored reference results of the converter test grids case6, case57, case24_ieee_rts and case300 are replaced by PYPOWER power flow results, and case300 is part of the converter tests again (#1740)
- [FIXED] ``pf_res_plotly`` now accepts colormap names from either the matplotlib or the plotly registry: line and trafo traces no longer raise a ``KeyError`` for plotly-only names such as ``'algae'`` (they are sampled with ``plotly.colors.sample_colorscale``), and bus markers no longer raise a ``ValueError`` for matplotlib-only names such as ``'gnuplot'`` (they are sampled to an explicit colorscale list). A name unknown to both registries now raises a ``ValueError`` (#2567)
- [CHANGED] a negative ``i0_percent`` of ``net.trafo`` and ``net.trafo3w`` denotes a capacitive magnetizing susceptance of the same magnitude (before, the sign was ignored and the susceptance was always inductive). The schema of ``net.trafo`` accepts negative values, the ``invalid_values`` check of the diagnostic no longer reports them, and the new default diagnostic check ``negative_i0_percent`` (``NegativeI0Percent``) prints a warning for transformers with negative ``i0_percent``
- [FIXED] ``from_ppc`` / ``from_mpc``: a positive (capacitive) susceptance ``BR_B`` of transformer branches was converted to an inductive magnetizing current (``i0_percent``). It is now converted to a negative ``i0_percent``, so that the charging is part of the transformer flows, loading and OPF flow limits and follows tap changes as in the pi model of the branch. E.g. the pglib-opf cases case118_ieee and case300_ieee contain such branches. To obtain the MATPOWER / PowerModels OPF result of a converted case, the ``ext_grid`` must be controllable, since the MATPOWER slack is a dispatchable generator with voltage limits (#1740)
- [CHANGED] diagnostic: ``invalid_values`` builds the rows of each element table once instead of once per checked column (1.8 s to 0.7 s for ``case9241pegase``), with the same results
- [CHANGED] diagnostic: ``different_voltage_levels_connected`` compares the bus voltages of all lines and bus-bus switches at once instead of row by row (2.8 s to 1 ms for ``case9241pegase``), with the same results
- [FIXED] ``runpm_storage_opf``: a controllable storage was optimized twice, by the PowerModels storage model and as an additional generator without power limits at the storage bus. The generator is now deactivated, so only the storage model is optimized. Non-controllable storages are no longer added to the storage model and keep their fixed power. The apparent power limit (``thermal_rating``) of the storage model is ``sn_mva`` or, if not given, derived from the power limits instead of ``max_e_mwh``, and missing or NaN values in ``max_p_mw``, ``min_p_mw``, ``max_q_mvar`` and ``min_q_mvar`` fall back to ``|p_mw|`` / ``|q_mvar|``. Power ranges the storage model cannot represent (``min_p_mw > 0`` or ``max_p_mw < 0``) of in service storages raise an error, the element lookups of a previous run are cleared before a PowerModels conversion, the active power costs (``poly_cost`` / ``pwl_cost``) of the storages are passed in ``pm["storage"]`` in the format of the PowerModels gen costs (``model``, ``ncost``, ``cost`` as a function of the storage power ``ps``), so that PandaModels.jl can add them to the objective, ``res_bus`` contains the optimized storage power and ``read_pm_storage_results`` returns NaN as state of charge of storages which are not optimized (PandaModels.jl#124)
- [FIXED] fix symmetrical PST: before they were handled as asymmetric tap changer, now as proper symmetrical according to UCTE-DEF
- [ADDED] transformer documentation: overview table of the tap changer models with the columns to set
- [FIXED] fix PF2pp converter to work with pandapower 4.0: added init_results into it and fixed std_type saving
- [CHANGED] ideal phase shifters only use ``tap_step_degree`` as angle per tap step. ``tap_step_percent`` must be NaN or 0
- [REMOVED] ``tap_phase_shifter`` / ``tap2_phase_shifter``: phase shifters are only defined by ``tap_changer_type`` / ``tap2_changer_type``
- [ADDED] added a sensitivity package, it provides LODF, PSDF and PTDF calculation based on the DC power flow
- [ADDED] TDPF: top-oil and hot-spot temperatures of ``net.trafo`` and ``net.trafo3w``, based on IEC 60076-7 and the optional ``transformer-thermal-model`` package (``pip install pandapower[tdpf]``); the thermal model runs as post-processing on the solved loading, so ``r_sc`` is unchanged and voltages/flows do not change; new input columns ``cooling_type`` (ONAN/ONAF, default ONAN) and ``air_temperature_degree_celsius`` (default 35) and new result columns ``top_oil_temperature_degree_celsius``, ``hot_spot_temperature_degree_celsius`` (2W) / ``hot_spot_temperature_degree_celsius_hv|mv|lv`` (3W) and ``temperature_degree_celsius``; without the package a warning is logged and line TDPF is unaffected
- [FIXED] ``res_dcline``: a terminal at an unsupplied bus (island without slack) now has ``NaN`` as voltage magnitude and angle, consistent with ``res_bus``, instead of ``0``
- [FIXED] branch voltage angle difference constraints (MATPOWER ``ANGMIN``/``ANGMAX``) were lost in the pypower/matpower converters and ignored by the OPF: the new optional columns ``min_angle_degree`` and ``max_angle_degree`` in ``net.line``, ``net.trafo``, ``net.trafo3w`` and ``net.impedance`` are considered by ``runopp``/``rundcopp`` and by ``to_pm``, and ``from_ppc``/``to_ppc``/``to_mpc`` preserve them (#2385). For ``net.trafo3w`` the limit bounds each internal star branch (hv -> star and star -> mv/lv) separately, so the terminal difference can reach twice the configured value. OPF results of networks imported from MATPOWER/PYPOWER cases with angle limits change accordingly; pass ``OPF_IGNORE_ANG_LIM=True`` to ``runopp`` to ignore the limits.
- [FIXED] matpower/pypower converter: transformers without a tap changer (tap ratio 1) were converted to impedance elements by a to_mpc/from_mpc (and to_ppc/from_ppc) round trip, since a tap ratio of 1 was not recognized as a transformer when importing. The converters now follow the matpower convention (a tap ratio of 0 denotes "no transformer", any other ratio denotes a transformer): ``to_mpc`` keeps the tap ratio of transformer branches, ``from_mpc`` no longer rewrites tap ratios of 0, ``to_ppc`` marks branches of impedance elements with a tap ratio of 0, and ``from_ppc`` only imports branches without a tap ratio and without a phase shift that connect different voltage levels as impedances. The tap ratio marking also stays correct when branches are filtered out of the internal ppc (out-of-service or disconnected branches). A transformer with a tap ratio of 1 between buses of the same voltage level still cannot be distinguished from a line in the ppc/matpower format and keeps being converted to a line on the way back, as before (#2620)
- [FIXED] short-circuit tutorial and docs: explain why meshed and radial results are equal with kappa method C in the example ring, show method B, complete the method C description and document ``kappa_method`` in ``calc_sc`` (#2621)
- [FIXED] ``runpp_3ph``: ``gen`` results failed with an ``IndexError`` if the ``gen`` index was not ``0, 1, 2, ...``, and the results of an in-service ``ext_grid`` were written to an out-of-service ``ext_grid`` listed before it (#1474)
- [FIXED] ``runpp_3ph`` ignored loads and sgens whose ``type`` is not "wye" or "delta", such as an sgen created by ``create_sgen`` without a type, and failed when the ``type`` column had missing values; they are now wye elements, as in ``runpp``
- [FIXED] ``runpp_3ph`` returned NaN results for a ``gen`` with ``vm_pu=1.0`` and failed with ``xward`` elements, and ``calc_sc`` failed for 1ph faults with ``xward`` elements: the zero and negative sequence voltages of gen and xward buses are no longer initialised with the voltage set point, the xward impedance uses the 3ph base impedance, and the xward branch is added to the zero sequence system
- [FIXED] get_element_limits now reads the N-1 loading limit from "max_loading_percent_nminus1" (as run_contingency does), keeping "max_loading_nminus1_percent" as fallback
- [FIXED] docstrings of detect_power_station_unit and elements_on_path now match their parameters
- [CHANGED] ran ruff format for whole project
- [CHANGED] moved test module to top level
- [ADDED] pandera network validation
- [ADDED] ``validate_network`` with ``collect_errors=True`` collects all validation issues of a network instead of raising on the first one, and returns human readable ``ValidationIssue`` objects that can be printed or formatted with ``format_validation_errors``
- [ADDED] diagnostic: new default check ``schema_validation`` (``SchemaValidation``) that validates all element tables against the pandera ``network_schema`` schemas and reports every structural, data type and value range violation of the network at once
- [FIXED] ``Diagnostic.register_function``: the ``argument_names`` and ``name`` parameters are now optional as documented, so ``register_function(some_function())`` no longer raises ``TypeError``
- [CHANGED] removed deprecated trafo support characteristics table (replaced by trafo_characteristc_table)
- [ADDED] create function for trafo characteristic entries
- [ADDED] converter for trafo characteristics
- [CHANGED] tolerance_mva now called tolerance as it is a unitless value.
- [FIXED] create_gen and create_gens now use connected bus voltage limits as generator voltage-limit defaults.
- [ADDED] runpp: bipolar VSC (create_vsc_bipolar) connected between a plus and a minus DC bus instead of ground, enables bipolar HVDC systems with dedicated metallic return (DMR); the DMR current is calculated by the power flow
- [CHANGED] vsc_bipolar: control parameters changed to control_mode_ac, control_value_ac, control_mode_dc, control_value_dc (same as vsc); the element was not considered in the power flow before; networks stored in the old format are converted on load by convert_format
- [CHANGED] runpp: the DC grid is solved with current balance equations and a revised Jacobian; several VSC in DC voltage control at the same DC bus share the current equally
- [DEPRECATED] create_vsc_stacked and DmrControl, use create_vsc_bipolar instead
- [FIXED] runpp: out of service VSC in AC slack mode defined a slack bus
- [CHANGED] State Estimation: estimate() returns a dict with "success", "num_iterations" and "time" (ISO 8601, UTC) instead of a bool; the dict is always truthy, use result["success"] to detect a failed estimation

[upcoming release] - 2026-..-..
-------------------------------
- [FIXED] Ideal three-winding transformer taps at the star point now preserve their phase shift when moved to the equivalent transformer side (#2692).
- [FIXED] initialized out-of-service short-circuit branch result padding to zero.
- [CHANGED] PandaModels.jl interface: the network is sent in MATPOWER units (MW, MVAr, degrees, ``per_unit=False``) and converted to per unit by PandaModels.jl, which is now required in version >= 0.10. The new keyword ``pm_base_mva`` (default ``net.sn_mva``) sets the per unit base; Ipopt is much faster on a base fitting the grid (e.g. case118: 0.1 s at 100 MVA instead of 2.2 s at 1 MVA).
- [CHANGED] time series optimizations (``runpm_storage_opf``, ``runpm_multi_vstab``, ``runpm_multi_qflex``) store their results in ``net.res_ts_opt`` as dict ``"res_<table>.<column>"`` -> DataFrame (index: time steps, columns: element indices) instead of one copy of the net per time step. Reading the results is several times faster.
- [CHANGED] ``juliapkg.json`` is shipped with the pandapower package; PandaModels.jl is no longer installed or built at runtime. ``pdm_dev_mode`` is deprecated; a local checkout is registered with ``juliapkg.add(..., path=..., dev=True)``.
- [ADDED] new ``runpm_redispatch`` function: keeps generators close to a base dispatch while respecting network constraints; supports both squared-deviation and cost-weighted objectives.
- [FIXED] PandaModels.jl interface: bus shunts and branch conductances were scaled wrongly for ``sn_mva != 1``.
- [FIXED] PandaModels.jl interface: ``ne_line`` construction costs overwrote the ``BR_G`` column; ``opf_flow_lim="I"`` used a different current rating for ``ne_line`` than for lines.
- [FIXED] PandaModels.jl interface: time series optimizations with ``from_time_step != 0`` used the time series values of the wrong time steps.
- [FIXED] PandaModels.jl interface: ``read_pm_storage_results`` treated the stored energy as a fraction; ``soc_mwh`` and ``soc_percent`` were only correct for 1 MWh storages.
- [FIXED] PandaModels.jl interface: the native power flows (``pm_model="ACNative"/"DCNative"``) were reported as not converged; SOC models wrote ``w = vm^2`` as ``vm``.
- [FIXED] contingency limit checks now align results by constrained element index, including partial or reordered limits.
- [FIXED] ``ConstControl`` now raises a ``ValueError`` if ``element_index`` contains indices that are not in the element table. Previously a missing single index silently added a row with NaN values, and the time series failed later with an unclear numba error (#1857)
- [FIXED] ``compute_switch_flows`` read ``z_ohm`` by row position instead of by switch index, so with a non-default ``net.switch`` index it raised ``IndexError``, left zero-impedance switches without results or overwrote the results of switches with ``z_ohm > 0``
- [FIXED] ``create_load_dc`` now allocates and validates indexes against ``load_dc``, preventing overwrites and false ``source_dc`` conflicts.
- [FIXED] OPF cleaned up in case of non convergence
- [FIXED] ``create_continuous_bus_index`` (and other toolbox functions relying on ``element_bus_tuples``) now also update the ``bus`` column of the ``ssc`` element table; it was previously missing from the list of bus-referencing elements
- [FIXED] speedup dump_to_geojson_node_branch
- [FIXED] added the LV Schutterwald network to the network documentation.
- [FIXED] restored ``OpenDSSDirect.py`` to the ``all``/``dev`` extras so the OpenDSS converter is exercised (and its coverage reported) in CI again; it was dropped in #3062 because installing it alongside ``pytest~=9.1`` crashed the pytest process on Windows. Root cause (see `dss-extensions/OpenDSSDirect.py#148 <https://github.com/dss-extensions/OpenDSSDirect.py/issues/148>`_): pytest enables Python's ``faulthandler`` by default, which intercepts a first-chance Windows structured exception that OpenDSSDirect.py's native backend raises -- and normally handles itself -- during import, and misreports it as fatal. Bracketing the import with ``faulthandler.disable()``/``.enable()`` avoids the false crash while leaving ``faulthandler`` protecting the rest of the test run; the converter now runs on Windows instead of merely skipping there.
- [ADDED] OpenDSS converter: series (bus-to-bus) ``Reactor`` elements are now imported as a fixed-impedance ``line``, the pattern some feeder libraries (e.g. EPRI's Ckt5/Ckt7) use to model the substation's Thevenin-equivalent source impedance instead of a ``Transformer``.
- [FIXED] impedance element docs: the ``z_tf`` equation used ``rft_pu`` instead of ``rtf_pu``, and the ``gt_pu``/``bt_pu``/``gt0_pu``/``bt0_pu`` shunt parameters were described as being at the ``from_bus`` instead of the ``to_bus``.
- [FIXED] fixed tutorial for plotting with pyqt
- [FIXED] ``PPJSONEncoder.default`` passed ``self`` twice to ``json.JSONEncoder.default``, so unserializable objects raised ``TypeError: JSONEncoder.default() takes 2 positional arguments but 3 were given`` instead of ``Object of type X is not JSON serializable``

[3.5.4] - 2026-07-08
-------------------------------
- [UPDATED] versions of dependent libraries
- [FIXED] improved from_json even further

[3.5.3] - 2026-07-07
-------------------------------
- [FIXED] moved a misleading logger.warning message

[3.5.2] - 2026-07-06
-------------------------------
- [REMOVED] direct dependency to helmpy, if you want to use it, you have to install it manually or uncomment the line in pyproject.toml. Otherwise pypi.org rejects the package.

[3.5.1] - 2026-07-06
-------------------------------
- [FIXED] upload pipeline

[3.5.0] - 2026-07-06
-------------------------------
- [ADDED] toolbox: :code:`compute_switch_flows` computes power flow through zero-impedance bus-bus switches via nodal balance
- [ADDED] Redispatch optimizer based on a custom formulation in pandamodels.jl, supports cost based and power based redispatch.
- [ADDED] OpenDSS converter: ``from_opendss`` imports an OpenDSS feeder into a balanced positive-sequence pandapower net (revisits #1442).
- [FIXED] OPF: fixed generalized cost Hessian evaluation in ``opf_costfcn``.
- [FIXED] kwargs handling in pandamodels functions
- [ADDED] added optional init_pq parameter to the PandaModels opf runpm wrappers for active/reactive power starts
- [ADDED] zigzag earthing transformer vector groups (`ZNyn`, `ZNd`, `ZNy`, `ZN`) in the zero-sequence short-circuit model. Per the YNzn zero-sequence model (IEC / transformer references), the zigzag winding completely decouples the primary and secondary zero sequences, presenting a low-impedance shunt-to-ground at its terminal: the HV-winding leakage portion (`si0_hv_partial`) in series with the neutral earthing impedance `3·(rn_ohm + j·xn_ohm)` at the star point. An earthed-wye secondary (`ZNyn`) gets its own decoupled zero-sequence path to ground (LV leakage portion + zero-sequence magnetising); a delta / unearthed secondary (`ZNd`/`ZNy`) has none. Enables single-phase earth-fault studies on delta-fed systems earthed via a zigzag transformer.
- [ADDED] `rn_ohm` (resistive neutral earthing impedance) for two-winding transformers; the neutral earthing impedance `(rn_ohm + j*xn_ohm)` is now applied as `3*Z_N` to the zero sequence of all earthed-star vector groups in the short-circuit calculation (previously `xn_ohm` was only considered for power station unit transformers, and only as a reactance). Enables modelling neutral earthing resistors (NER/NGR) for single-phase earth-fault studies.
- [FIXED] gen for 3ph load flow, so load flow is run without errors.
- [ADDED] hardening of from_json function with a white list
- [FIXED] (Log)SplineCharacteristic now have their own de-/serializer
- [ADDED] HELMpy as an additional solver
- [CHANGED] sql_io now requires single dsn string for database connection instead of separate host, user, etc. keywords.
- [FIXED] sql_io not working with version of psycopg installed
- [FIXED] cim2pp add GeographicalRegion from eqbd profile
- [FIXED] behavior of PowerFactory2pp-converter if coordinates are saved at cpSubstat.
- [CHANGED] differing behavior for :code:`in_service=False` depending on `voltage_depend_loads` has been fixed. Out of Service elements for res_bus now always contain `nan` as result.
- [FIXED] `DiscreteTapControl` to work with `negative tap_step_percent`.
- [CHANGED] updated the contributing file and documentation
- [ADDED] `allow_duplicate_index` parameter to `reindex_buses` with default to `false`.
- [ADDED] `add_basic_std_types` parameter to `from_excel`
- [FIXED] runopp(init="results") now preserves the warm-start vector in the PIPS-backed AC OPF solver
- [ADDED] added more functions to diagnostic
- [ADDED] check to check if vkr_percent values are reasonable (see issue #786).
- [FIXED] cim2pp shift_lv_degree was translated from wrong entry
- [FIXED] UnboundLocalError in _from_ppc_branch when creating impedance elements
- [FIXED] incompatible network versions (i.e. networks with newer format versions than the currently installed pandapower version) are identified in convert_format and raise an error
- [ADDED] LTDS support
- [FIXED] ucte2pp: voltage setpoints from gens connected to the same busbar are now averaged
- [FIXED] ucte2pp: small X values are clipped to 0.05 Ohm (according to UCTE-DEF) to increase convergence
- [FIXED] ucte2pp: symmetrical tap changers are now handled as symmetrical tap changers in pandapower (not ideal phase shifters)
- [FIXED] ucte2pp: prevent nan values for impedances and transformers for B/G/P_fe/i0
- [FIXED] cim2pp: CimConverter backwards-compatible (default value for cim_version)
- [FIXED] jao converter: calculation of trafo parameters is based on primary side (hv) now
- [ADDED] toolbox: :code:`get_all_elements` returns all elements of a pp.pandapowerNet as a DataFrame
- [ADDED] plotting: highlighting feature and hovering functionality to :code:`simple_plot()`
- [FIXED] pf2pp: :code:`app.GetActiveScenario().loc_name` can be :code:`None`
- [FIXED] pf2pp: static generator without a bus does not cause import errors (it is ignored)
- [ADDED] plotting: added a toggleable colormap feature to :code:`simple_plot`
- [ADDED] introducing pypowsybl to pandapower converter
- [ADDED] cim2pp: mapping SV data to the assets with flag use_sv_data_for_assets=True

[3.4.0] - 2026-02-09
-------------------------------
- [FIXED] `mag0_percent` is treated as a percent instead of ratio, consistent with its name.
- [CHANGED] setup: remove extra dependencies from `all` set.
- [ADDED] setup: add `dev` set for all dependencies required for development.
- [ADDED] runpp: enforce_p_lims optional argument to consider max & min p limits for gen and sgen elements (from min/max_p_mw parameters)
- [CHANGED] runpp: expanded enforce_q_lims functionality to consider max & min q limits for sgen elements (from either net.sgen.min/max_q_mvar parameters or reactive power capability curves)
- [FIXED] cim2pp: prevent crash with comments in xml, by dropping them via library
- [FIXED] cim2pp: ACLineSegments with invalid terminals no longer cause all valid lines to be discarded
- [FIXED] pf2pp: create_switch removed and create_vsc fixed (changed to create_pp_vsc)
- [ADDED] rundcpp: Added DC elements to DC powerflow
- [ADDED] python: support for version 3.14 added to the test pipelines
- [FIXED] renamed b2b_vsc to vsc_stacked
- [ADDED] Station Controller support for power factor control and tangens control
- [CHANGED] attribute voltage_ctrl in Station Controller to control_modus to select new control modi. Changed the type from boolean to enum class

[3.3.2] - 2026-01-13
-------------------------------
- [FIXED] fixing the scipy version to <1.16 since python 3.10 is only compatible with scipy 1.15

[3.3.1] - 2026-01-13
-------------------------------
- [FIXED] short circuit calculation failed, bug in scipy did calculate zbus = inv(ybus) incorrectly.

[3.3.0] - 2025-12-15
-------------------------------
- [ADDED] network_structure, load_create, sgen_create: seperate nominal mva attributes for each phase `sn_a_mva`, `sn_b_mva`, `sn_c_mva`. While existing total nominal mva `sn_mva` is also retained.
- [FIXED] julia implementation, now using juliacall
- [CHANGED] diagnostics restructured for better extensibility
- [FIXED] implausible impedance test results never showing in report
- [ADDED] load_case_engine for matpower converter
- [FIXED] added a check for droop controller that ensure the correct convergence for VDroop controller and Q(U) controller
- [FIXED] typo in ieee_european_lv_asymmetric
- [ADDED] pf2pp: added possibility to export pf_area and pf_zone to busses
- [FIXED] remove not used method in test_rundcpp
- [FIXED] add missing tests for runpp_3ph parameters
- [FIXED] remove never used parameter from runpp_3ph method signature
- [CHANGED] Documentation configuration to support custom keywords
- [CHANGED] Offset for weighted marker legend
- [ADDED] pf2pp: possibility to convert a specific variant and scenario
- [ADDED] pf2pp: min/max q_mvar and min/max p_mw limits for sgens and gen will be converted
- [ADDED] Static Var Compensator with Voltage Control
- [CHANGED] refactored diagnostic and diagnostic_report for cleaner output
- [FIXED] legacy np.random.random uses
- [FIXED] SonarCube reliability complaints
- [FIXED] remove imports from converter init, change code usage and docu accordingly
- [FIXED] fixed broken converter import in runpm
- [REMOVED] deprecated functions removed: wrapper for deepcopy, get_connected_lines, get_connected_switches, connected_bus_in_line, get_line_path
- [FIXED] diagnostic: increase readability
- [CHANGED] removed general imports again
- [CHANGED] updated all tutorials to remove general imports
- [FIXED] toolbox: increase readability
- [FIXED] io_utils: increase readability
- [ADDED] cim2pp: added EquipmentContainer to BusbarSection and Junction, added max and min p to sgen, updated schemas
- [FIXED] network_structure: id_q_capability_characteristic -> pd.Int64Dtype(), id_characteristic_table -> pd.Int64Dtype()
- [FIXED] cim2pp: extracting the additional info about referencePrios, modes and targetValues for ext_grid / gen / sgen
- [CHANGED] create.py: refactored to create module with smaller files. Backwards compatible, importing does not require change!
- [FIXED] cim2pp: update docu with correct dependency install
- [FIXED] cim2pp: fixed using the trafo characteristics for the correct tap changer at 2w trafos
- [ADDED] cim2pp: additional info about referencePrios, modes and targetValues for ext_grid / gen / sgen
- [ADDED] cim2pp: added ratedCurrent as in_ka to switch
- [ADDED] cim2pp: added CurrentLimit values and OperationalLimitType to trafo and trafo3w

[3.2.1] - 2025-10-27
-------------------------------
- [HOTFIX] Fixed changelog, added lxml back.
- [ADDED] Feature to plot multiple layers for buses using plotly
- [CHANGED] Plotly is switching from mapbox to maplibre. This was also changed in our plotting functions.
- [FIXED] Fixed res_trafo_3ph, including converter since it was wrong in code and did not adhere to documentation: 'p_a_l_mw' is now 'pl_a_mw', same for ql and all phases.
- [FIXED] Fixed res_line_3ph, including converter since it was wrong in code and did not adhere to documentation: 'p_a_l_mw' is now 'pl_a_mw', same for ql and all phases.
- [FIXED] Transformer Phase shift in negative sequence is reversed.
- [FIXED] Transformer LV currents in result table are now taken from ppc isntead of adding load currents, as transformers are no more out-of-service in zero sequence
- [FIXED] In zero-sequence transformers are no more out-of-service, but having very large impedance
- [FIXED] Zero-Sequence parameters of traformers added to "branch" in ppc instead of bus for loadflow
- [FIXED] Added "p_c_mw" attribute in res_line_3ph in network_structure.py
- [ADDED] pf2pp: ElmLodlvp partial loads in lv loads inkl. night heat storage is implemented for conversion to pp
- [ADDED] Station Controller for local voltage control with droop, adjusted powerfactory import
- [FIXED] Case5 tests, now the calculated values are compared to results from powerfactory
- [FIXED] FACTS tests through restructuring all of the tests
- [ADDED] Load_dc and Source_dc, which represent a conventional load and a generator in dc
- [ADDED] DMR controller, which calculates the current on metallic return lines
- [ADDED] Back2Back VSC converter, including extensive tests
- [FIXED] Setting the correct Dtype in io_utils for sql databases
- [ADDED] std_types as a dict to be fetched from the network_structure
- [ADDED] Station controller support for measurements on trafo3w and impedance
- [CHANGED] Station controller with measurements at switches: added a topological search to find nearby line or transformer and relocated measurement to avoid small impedances on switches
- [FIXED] Station controller bug with Q(U) (wrong sign in equation for droop calculation)
- [ADDED] python: support for version 3.13 added to the test pipelines
- [FIXED] create_buses_dc: incorrect handling of geodata
- [ADDED] postgresql: support for setting a port for the connection
- [FIXED] ensure proper handling of `indent` parameter for PPJSONEncoder, fixing compatibility with Python3.13
- [FIXED] Case5 tests, now the calculated values are compared to results from powerfactory
- [FIXED] FACTS tests through restructuring all of the tests
- [ADDED] Load_dc and Source_dc, which represent a conventional load and a generator in dc
- [ADDED] DMR controller, which calculates the current on metallic return lines
- [ADDED] Back2Back VSC converter, including extensive tests
- [ADDED] description for `slack` argument in docstring of create_gen function
- [FIXED] pf2pp: dc-lines geodata error is fixed, outdated line_dc_geodata field replaced by newer geo-column
- [FIXED] pf2pp: zip load import error fixed by replacing unknown ga() function with actual GetAttribute-function
- [FIXED] pf2pp: Ipython tutorial converter_powerfactory import statements (pf) corrected by directly importing powerfactory as pf
- [ADDED] pf2pp: Ipython tutorial converter_powerfactory now has additional text description and uses a standard 14-bus network example network
- [REMOVED] kwargs in basic controller class
- [ADDED] name attribute in basic controller class
- [FIXED] remove print statement from results_bus.py
- [FIXED] cim2pp: Make sure that the controllable flag is never nan for any generators
- [FIXED] saturate_sn_mva parameter in DER controller
- [CHANGED] move pandapower network pandas structure dict from create_empty_network to its own file
- [FIXED] cim2pp: use pandapower network pandas structure dict to set needed dtypes instead of hardcoded values
- [ADDED] cim2pp: export trafo `tap_step_degree` parameter
- [ADDED] cim2pp: export trafo tap changer parameters for trafos with two tap changers
- [CHANGED] renamed q_capability_curve_characteristic to q_capability_characteristic to fix the 31 character length limit from Excel
- [ADDED] added documentation for q_capability_characteristic and q_capability_curve_table DataFrames in the pandapower net
- [FIXED] cim2pp: add GeneratingUnit to SSH profile, add new cim16 schema
- [FIXED] issue on case9 grid: Missing columns id_characteristic_table and step_dependency_table at shunt leading to errors when adding them
- [CHANGED] separate voltage dependencies for P and Q for loads: const_z_percent --> const_z_p_percent, const_z_q_percent, const_i_percent --> const_i_p_percent, const_i_q_percent
- [FIXED] fixed convert_format for missing information (in gen, sgen, shunt) and tables (q_capability_characteristic, q_capability_curve_table, id_characteristic_table, step_dependency_table)
- [ADDED] added tests for q_capability_curve_table in cim2pp and convert_format.py for format_version 3.1.0
- [FIXED] deserialising q_capability_characteristic in from_excel and added test for it
- [ADDED] pf2pp: possibility to convert a specific varaint and scenario
- [ADDED] Static Var Compensator with Voltage Control
- [ADDED] pf2pp: min/max q_mvar and min/max p_mw limits for sgens and gen will be converted
- [ADDED] Static Var Compensator with Voltage Control
- [FIXED] make network structure more accessible, including needed adaptation in pandapowerNet constructor
- [FIXED] cim2pp: add more dtype parameters, fix some tests
- [FIXED] convert_format fix check when net version is below format version
- [FIXED] json io test with new network structure dict
- [FIXED] DC OPF bug if verbose = True
- [CHANGED] cim2pp conversion of SVC parameter active power: p is set to 0, instead of using the p-value from the SV-profile
- [ADDED] Parellel contingency analysis using multiple cores through a multiprocessing worker pool
- [Changed] DC-line mode to handle negative values in 2 different ways, inversing the line direction or considering powerflow always to correlate with the given from_bus 
- [FIXED] type annotations in create methods
- [CHANGED] drop_inactive_elements performance improvements: using pandas methods instead of looping
- [ADDED] add a few more tests for the grid modification functions
- [FIXED] cim2pp: minor speed increase through faster dict creation and removal of not needed .keys() call
- [Fixed] JAO converter: rename_locnames table updated to suit newest JAO network, _multi_str_repl function was refactored
- [CHANGED] file_io.to_json: allow passing through sort_keys argument
- [FIXED] create.py: remove needlessly slow dict(zip) constructs in favor of fast literal dict creation, some other small code refactoring
- [ADDED] cim2pp: new shema files, added Junctions and shorcuts for busbars
- [FIXED] create.pu set_multiple_entries remove not needed dict translation

[3.1.2] - 2025-06-16
-------------------------------
- [ADDED] iteration count for convergence as an output dict parameter
- [FIXED] pf2pp converter - corrected consideration of line temperature during import
- [FIXED] corrected create_continuous_elements_index to consider trafo_characteristic_tables correctly
- [FIXED] pp control - handle NaN in 'enabled' column when computing 'controlEnabled' to ensure safe boolean evaluation
- [FIXED] State Estimation: optimized SE code to minimize RAM usage
- [FIXED] State Estimation: optimized SE code to speed-up calculations
- [FIXED] State Estimation: converted internal matrices into sparse for better performance
- [FIXED] State Estimation: changed Jacobian creation to avoid useless computations for not existing measurements
- [ADDED] State Estimation: introduced option to run state estimation in debug mode and print relevant information during WLS iterations
- [FIXED] State Estimation: optimized merge computations for multiple measurements at the same element
- [ADDED] State Estimation: introduced multiple options for automatic creation of zero injection measurements
- [FIXED] State Estimation: fixed bugs with AF-WLS estimator
- [FIXED] State Estimation: fixed bugs with automatic test creation

[3.1.1] - 2025-05-26
-------------------------------
- [FIXED] URL for digital attestation

[3.1.0] - 2025-05-26
-------------------------------
- [ADDED] pf2pp converter - import of shunt characteristic tables
- [ADDED] pf2pp converter - considering tap dependent impedance
- [FIXED] cim2pp converter - set sgen 'controllable' flag as False when converting energySources to avoid ValueError when executing create_sgen
- [ADDED] pf2pp converter - added columns `origin_id` in multiple equipment (ext_net, coup, load, (s)gen, shunts, zpu, vac, svc)
- [FIXED] pf2pp converter - trafo characteristic: Fixed tap changer type and included an if-clause that removes the zero sequence components in measurement report (for now)
- [FIXED] corrected implementation of tap changer at star point with tap changer tables
- [ADDED] cim2pp converter - extract 'controlenabled' flag from CGMES SSH profile and populate 'controllable' flag for gen and sgen elements
- [ADDED] add function to determine qmin and qmax based on current active power in build_gen and update the dataframe with the determined values
- [ADDED] parameter include_type_id to dump_to_geojson, to produce geojson features without the pp_index and pp_type field
- [FIXED] added a fix which hinders selection of a subsection of busses for plotting
- [ADDED] cim2pp converter - additional column "EquipmentContainer_id" in line table
- [ADDED] cim2pp: add tests for buses and switches for node breaker test net, add node breaker test net to CGMES folder
- [FIXED] DC loadflow after AC loadflow, had ambiguous results still present in net
- [ADDED] add three columns: id_q_capability_curve_table, reactive_capability_curve, curve_style in gen and sgen
- [ADDED] create q capability curve characteristics and diagnostics function
- [ADDED] cim2pp converter - import reactive power capability curve data synchronousMachinesCim16.py
- [ADDED] cim2pp converter - export parameter "governorSCD" in additional column in gen table
- [FIXED] a problem with create_nxgraph
- [ADDED] parameter slack_as_gen for `from_ucte()` converter (changed the default behavior)
- [FIXED] cim2pp: the `ignore_errors` parameter was not respected in the `CimParser`
- [FIXED] cim2pp: keep the busbar names and IDs for node breaker and bus branch models
- [FIXED] cim2pp: extend cim data structure with missing parameters
- [FIXED] cim2pp: better vector group assignment
- [FIXED] cim2pp: refactor cim2pp test
- [FIXED] cim2pp: manage crash when importing not supported dy profile
- [ADDED] cim2pp: add tests for short circuit parameters
- [FIXED] add vector_group to zero-sequence parameters in create_trafo()
- [ADDED] ucte2pp: consider G&B values in impedances
- [ADDED] cim2pp: add normalSections for shunts at CIM100 and removed old schema
- [ADDED] cim2pp: add DCLine component to cim16 and cim100 datastructures
- [FIXED] cim2pp: fix deprecation warning in cim_classes.py and fix bug in measurements
- [ADDED] possibility to directly compare "geo" columns of dataframes (not assume geojson strings)

[3.0.0] - 2025-03-06
-------------------------------
- [ADDED] cim2pp converter - extract measurements for load, sgen, gen, shunt, ext_grid, ward and xward elements
- [ADDED] cim2pp converter - extract 'Terminal' and 'description' Analog fields in net.measurement
- [FIXED] cim2pp converter - removed nan rows in net.measurement
- [ADDED] Static Var Compensator with Voltage Control
- [ADDED] pf2pp: min/max q_mvar and min/max p_mw limits for sgens and gen will be converted
- [FIXED] Allow to consider all oos components in nx graph creation
- [REMOVED] Excluding tests and test_files from built packages
- [ADDED] Static Var Compensator with Voltage Control
- [CHANGED] updated PowerFactory to pandapower converter to export measurement reports and reflect changes in trafo/trafo3w tap changer logic
- [ADDED] shunt_characteristic_spline table
- [CHANGED] renamed characteristic table to trafo_characteristic_spline table and changed its structure so that there is one row with all spline characteristic objects per trafo/trafo3w
- [ADDED] step_dependency_table flag for shunt elements
- [CHANGED] renamed tap_dependent_impedance flag to tap_dependency_table for trafo and trafo3w elements
- [ADDED] id_characteristic_spline optional variable for shunt elements
- [REMOVED] vk_hv_percent_characteristic, vk_mv_percent_characteristic, vk_lv_percent_characteristic, vkr_hv_percent_characteristic, vkr_mv_percent_characteristic and vkr_lv_percent_characteristic variables from trafo3w table
- [REMOVED] vk_percent_characteristic and vkr_percent_characteristic variables from trafo table
- [ADDED] id_characteristic_spline optional variable for trafo and trafo3w elements
- [ADDED] id_characteristic_table variable for shunt elements
- [CHANGED] renamed id_characteristic variable to id_characteristic_table for trafo and trafo3w elements
- [ADDED] shunt_characteristic_table lookup table for step dependent values for shunt elements
- [CHANGED] renamed characteristic_temp lookup table to trafo_characteristic_table for trafo and trafo3w elements
- [CHANGED] cim2pp converter - removed default creation of trafo spline characteristics
- [ADDED] cim2pp converter - export NonlinearShuntCompensatorPoint values for shunt elements
- [FIXED] cim2pp converter - correctly populate step, max_step and q_mvar / p_mw values per step for shunt elements
- [ADDED] cim2pp converter - added tap changer type classification for trafo and trafo3w elements
- [FIXED] cim2pp converter - correctly populate tap_step_degree and shift_degree variables for trafo and trafo3w elements
- [ADDED] tap_changer_type variable for net.trafo and net.trafo3w tables (supporting "Ratio", "Symmetrical", "Ideal" and "Tabular" tap changer types)
- [REMOVED] tap_phase_shifter bool variable from net.trafo table
- [ADDED] Implementation of Allocation Factor WLS (AF-WLS) for non observable distribution grids
- [FIXED] Deletion of multiple measurements at the same bus or branch
- [FIXED] Creation of zero injection measurements in WLS estimator
- [FIXED] Divergence of WLS estimator with flat start for highly loaded grids
- [ADDED] Computation of matrix conditioning and warning in case of ill-conditioning
- [FIXED] Issue with initialization of WLS estimator
- [FIXED] Handling of current magnitude measurements in WLS estimator
- [ADDED] Created estimation results for shunt elements
- [FIXED] Fixed issue with power injection results in WLS estimator
- [FIXED] cim2pp add missing description to dcline
- [ADDED] pandas series accessor for geo column
- [FIXED] Increasing geojson precision as the default precision might cause problems with pandahub
- [ADDED] pf2pp: min/max q_mvar and min/max p_mw limits for sgens and gen will be converted
- [ADDED] converter for European EHV grid data from JAO, the "Single Allocation Platform (SAP) for all European Transmission System Operators (TSOs) that operate in accordance to EU legislation"
- [ADDED] Add GeographicalRegion and SubGeographicalRegion names and ids to bus df in cim converter
- [ADDED] API function rename_std_type()
- [CHANGED] Capitalize first letter of columns busbar_id, busbar_name and substation_id in bus df for cim converter
- [CHANGED] required standard type parameters are made available by function :code:`required_std_type_parameters()`
- [CHANGED] toolbox replace functions (e.g. gen replacement by sgens): improved result table implementation and added profiles consideration
- [FIXED] Do not modify pandas options when importing pandapower
- [FIXED] fixed copy-paste error in contingency results "max_limit_nminus1" and "min_limit_nminus1"
- [FIXED] default elements in toolbox function add_zones_to_elements()
- [ADDED] improved lightsim2grid documentation including compatibitliy issues
- [FIXED] avoid duplicated keys in kwargs and pf_options in run_contingency()
- [ADDED] improved lightsim2grid documentation including compatibility issues
- [FIXED] cim2pp: set default xml encoding to None to avoid error after changing to lxml
- [FIXED] Lightsim2grid version
- [FIXED] geopandas version
- [FIXED] scipy version
- [FIXED] PandaModels OPF with 'bus_dc' key errors
- [FIXED] julia tests
- [FIXED] copy array element to standard python scalar
- [FIXED] passing literal json to 'read_json' is deprecated
- [FIXED] replacing deprecated in1d with isin
- [ADDED] A switch to disable updating the vk and vkr values for trafo3w
- [FIXED] cast the column to the correct type before assigning values
- [FIXED] replacement for deprecated namespaces scipy.sparse.csc and scipy.sparse.csr
- [FIXED] copy array element to standard python scalar
- [REMOVED] python 3.8 support
- [CHANGED] geopandas version to >= 1.0
- [ADDED] station controller functionality with voltage and reactive power control with and without droop and pf import support
- [ADDED] creating series capacitor added in pf to pp converter
- [FIXED] using loc to remove the warning
- [FIXED] replacing deprecated H and A from scipy.sparse.csc_matrix
- [ADDED] low voltage grid Schutterwald
- [FIXED] trafo3w with tap changer at star point corrected
- [FIXED] namespace changes from numpy 2.0 release
- [FIXED] ensure that pp.plotting.set_line_geodata_from_bus_geodata() can also handle cases where all geodata are available already
- [CHANGED] inf to np.full(...) with value inf for array operations in pypower folder
- [CHANGED] node existence check for multiple branch elements from mixed array and set operations to set operations only
- [FIXED] geopandas version
- [FIXED] scipy version
- [ADDED] DERController with multiple options to define DER reactive power provision depending on P and V
- [ADDED] switch results p and q
- [ADDED] PowerFactory converter: option to export lines with sections as a single line with averaged-out impedance, or export line sections as separate individual lines
- [ADDED] extend plotly function: add zoomlevel-parameter, dash-lines and hvdc lines
- [ADDED] extend plotly draw traces: add trace kwargs, e.g. visibility="legendonly" to not show the trace by default
- [ADDED] extend plotly draw traces: if filename=None, no HTML will be created and just a ploty.Figure object is returned
- [ADDED] added support for reading cgmes v3.0 files
- [ADDED] added support for converting cgmes v3.0
- [CHANGED] plotting for voltage profile considers also gens that are slacks and only ext_grids and slack gens that are in service
- [CHANGED] switched from setup.py to pyproject.toml
- [CHANGED] updated upload_release.py to not call setup.py anymore (see https://packaging.python.org/en/latest/discussions/setup-py-deprecated/)
- [CHANGED] updated upload_release.py to install the uploaded package and print the version
- [CHANGED] updated MANIFEST.in to exclude the ci files from the wheel distribution
- [CHANGED] cim data structure method in cim converter changed to blueprint approach
- [CHANGED] cim converter: Avoid huge logging output when ignore_errors = True
- [CHANGED] cim parser: Refactor parse source file method
- [FIXED] massive performance drag in large grids due to initializing Ybus for FACTS with np.zeros instead of using sparse matrix initialization
- [FIXED] further futurewarnings and deprecation warnings
- [FIXED] minor issues in geojson exporter
- [CHANGED] e2n logo and naming is updated due to its official renaming
- [CHANGED] use of bus_geodata and line_geodata tables to geo column in bus and line table
- [CHANGED] update most geodata dependant functions to use geo column
- [ADDED] geodata to geojson converter
- [CHANGED] dump_to_geojson now requires the geodata to be present in the geo column of a network (see :code:`convert_geodata_to_geojson`)
- [CHANGED] updated simple_plot to use geojson data instead of bus_geo and line_geo
- [CHANGED] minor changes to the example networks (mainly added names to identify them in tests)
- [CHANGED] dataframes_equal adapted to properly compare geojson data
- [FIXED] k documentation of sgen
- [FIXED] error during unbalanced powerflow due to out of service external grids
- [FIXED] PowerFactory converter: fix trafo3w tap dependent impedance
- [ADDED] PowerFactory converter: support load types (constI, constZ) and the setting whether to consider voltage dependency of loads
- [CHANGED] considering trafo controller and improve implementation for other (bus element) controller at grid_equivalent creation
- [CHANGED] vectorization of y_bus reordering in _calculate_equivalent_Ybus() within get_equivalent()
- [FIXED] deprecation of matplotlib.cm.get_cmap(name) -> matplotlib.colormaps[name]
- [FIXED] merge_nets failing if net2 has custom DataFrame that is not present in net1
- [CHANGED] grid_equivalent creation: improved consideration of controller
- [CHANGED] create consistent parameter names (element and element_index) in controllers -> Changes for TrafoController: trafotable & trafotype -> element, tid -> element_index
- [CHANGED] parameter renaming in net.group: element -> element_index
- [CHANGED] in to_ppc(), the default of calculate_voltage_angles is True now (as in previously changed in runpp()).
- [FIXED] fixed some small bugs in the CGMES converter and improved its speed
- [CHANGED] vectorization of switch bus and element checks in create_switches()
- [CHANGED] trigger a numpy error in makeYbus, makeBbus, _wye_delta instead of warning
- [ADDED] transformer tap hunting detection for DiscreteTapControl
- [CHANGED] diagnostic for implausible impedance values includes xward, trafo, trafo3w
- [CHANGED] PowerFactory converter has workarounds for implausible impedance values
- [CHANGED] split BR_B in ppc['branch'] (complex number) into BR_B and BR_G, BR_G is added as a new column, ppc['branch'] dtype changed to float64
- [ADDED] the possibility to have unequal values for branch G and B for from and to buses by means of new columns in ppc['branch'] BR_B_ASYM and BR_G_ASYM
- [ADDED] shunt components G and B for impedance elements, also supports unequal G and B parameters for from and to bus
- [ADDED] support for unequal leakage resistance and reactance for HV and LV sides of a 2W-transformer
- [ADDED] Add VSC element, dc buses, dc lines, and hybrid AC/DC power flow calculation
- [CHANGED] accelerate _integrate_power_elements_connected_with_switch_buses() in get_equivalent()
- [ADDED] Added vectorgroup Dynyn and corrected vectorgroup Ynyy
- [FIXED] index error during unbalanced powerflow if multiple external grids are present
- [CHANGED] accelerate distributed slack power flow calculation by using sparse-aware operations in _subnetworks()
- [CHANGED] Trafo Controllers can now be added to elements that are out of service, changed self.nothing_to_do()
- [ADDED] Discrete shunt controller for local voltage regulation with shunt steps
- [ADDED] fix lengths missmatch of output if ignore_zero_length is False in plotting utility function coords_from_node_geodata() and rename ignore_zero_length by ignore_no_geo_diff
- [FIXED] from_powerfactory() converter: error that crept in `obj.GetAttributes(a)` instead of `obj.GetAttribute(a)`
- [ADDED] converter for European EHV grid data from JAO, the "Single Allocation Platform (SAP) for all European Transmission System Operators (TSOs) that operate in accordance to EU legislation"
- [ADDED] UCTE-DEF (UCTE Data Exchange Format) converter
- [ADDED] cim2pp converter: Using lxml to parse XML files (better performance)
- [FIXED] OC relay name attribute error
- [FIXED] cim2pp: fixed missing nominal voltages at SeriesCompensator
- [FIXED] cim2pp: set voltages at StaticVarCompensators with sVCControlMode==reactivePower to NaN

[2.14.11] - 2024-07-08
-------------------------------
- [FIXED] Lightsim2grid version

[2.14.10] - 2024-07-08
-------------------------------
- [FIXED] geopandas version

[2.14.9] - 2024-06-25
-------------------------------
- [FIXED] scipy version


[2.14.7] - 2024-06-14
-------------------------------
- [ADDED] added PathPatch TextPatch and Affine2D imports needed for ward and xward patches
- [ADDED] added ward_patches function to mark wards in a plot
- [ADDED] added ward_patches function to mark wards in a plot
- [ADDED] added ward_patches and xward_patches imports used in the wad and xward collections
- [ADDED] added create_ward_collection function to enable plotting wards
- [ADDED] added create_xward_collection function to enable plotting xwards
- [FIXED] git issue #2199: List of colors does not apply to Polygon Patches
- [CHANGED] Sonar Lint issues for spacing

[2.14.6] - 2024-04-02
-------------------------------
- [FIXED] more futurewarnings and deprecation warnings

[2.14.5] - 2024-03-28
-------------------------------
- [CHANGED] added possibility to provide custom weights to switches and transformers (before - always zero) when creating a graph
- [FIXED] many futurewarnings and deprecation warnings

[2.14.4] - 2024-03-28
-------------------------------
- [FIXED] internal pgm test returns ANOTHER error when using python 3.8
- [FIXED] added setuptools to relying tests

[2.14.3] - 2024-03-28
-------------------------------
- [FIXED] internal pgm test checked wrong result
- [FIXED] 2.14.0 - 2.14.3 just minor release fixes to improve workflow

[2.14.0] - 2024-03-26
-------------------------------
- [ADDED] function to search std_types from the basic standard type library
- [ADDED] Documentation for running powerflow using power-grid-model
- [ADDED] exporting to :code:`GeoJSON` with all properties from :code:`bus`, :code:`res_bus` and :code:`line`, :code:`res_line`
- [ADDED] function to run powerflow using the power-grid-model library
- [FIXED] short-circuit calculation: wrong results when :code:`ext_grid` and :code:`gen` elements are connected to the same bus
- [ADDED] comparison of "dict" attributes in :code:`pandapower.toolbox.comparisons.nets_equal` with :code:`DeepDiff`
- [FIXED] loading net from xlsx with MultiIndex
- [FIXED] numba version check
- [FIXED] deprecation warnings for numba (set nopython=True in jit calls)
- [FIXED] setting MultiIndex when loading empty DataFrame from JSON, getting next index from DataFrame with MultiIndex
- [FIXED] some fixes and small updates at cim2pp
- [CHANGED] add numba in the dependencies for Python 3.11 for GitHub test and release actions; revise numba version checks
- [ADDED] improved documentation for short-circuit calculation (description of the function and the element results)
- [FIXED] bug in :code:`pp.select_subnet` when using tap dependent impedance
- [ADDED] extensive unit tests for cim2pp converter (element parameter and load flow results)
- [FIXED] bug in :code:`cim2pp.build_pp_net` when setting default values for converted xwards
- [FIXED] bug in :code:`cim2pp.build_pp_net` when controller for gen is at TopologicalNode instead of ConnectivityNode
- [CHANGED] adjust default iterations for runpp_3ph
- [CHANGED] always convert RATE_A to ppc in build_branch (not only when mode == 'opf' as before)
- [FIXED] in converter from PowerFactory, collect all buses (even not relevant for the calculation) for connectivity issues
- [FIXED] bug in coords conversion in cim2pp, small fixes
- [CHANGED] cim2pp: added support for multi diagram usage for DL profiles
- [CHANGED] cim2pp: made build_pp_net modular by introducing classes
- [ADDED] cim2pp: added option to opt out of internal powerflow calculation
- [FIXED] error handling in :code:`plotly/mapbox_plot.py` not raising :code`ImportError` if :code:`geopy`  or :code:`pyproj` are missing
- [FIXED] powerfactory2pandapower-converter error if a line has two identical coordinates
- [ADDED] logger messages about the probabilistic load flow calculation (simultaneities) in the powerfactory2pandapower-converter for low voltage loads
- [ADDED] matplotlib v3.8.0 support (fixed :code:`plotting_colormaps.ipynb`)
- [FIXED] bug in plotting_toolbox.py (fixed :code:`coords_from_node_geodata` and :code:`set_line_geodata_from_bus_geodata`)
- [CHANGED] PowerFactory converter - name :code:`for_name` as :code:`equipment` for all elements; also add to line
- [ADDED] option to use a second tap changer for the trafo element
- [CHANGED] parameters of function merge_internal_net_and_equivalent_external_net()
- [FIXED] :code:`convert_format.py`: update the attributes of the characteristic objects to match the new characteristic
- [FIXED] fixed the wrong id numbers for pypower powerflow algorithms fdxb and fdbx
- [FIXED] additional arguments from mpc saved to net._options: create "_options" if it does not exist
- [CHANGED] cim2pp: extracted getting default classes, added generic setting datatypes from CGMES XMI schema
- [ADDED] function :code:`getOTDF` to obtain Outage Transfer Distribution Factors, that can be used to analyse outages using the DC approximation of the power system
- [ADDED] function :code:`outage_results_OTDF` to obtain the matrix of results for all outage scenarios, with rows as outage scenarios and columns as branch power flows in that scenario
- [FIXED] add some safeguards for TDPF to avoid numerical issues in some cases
- [CHANGED] numba version check during init phase, not during calculation, saving about 3% calculation time for a loadflow
- [FIXED] avoid attaching elements as duplicates to a group where some of the elements already exist
- [ADDED] the function :code:`run_contingency` can raise a captured error if parameter :code:`raise_errors` is passed
- [FIXED] bugfix for tap dependent impedance characteristics so that not all characteristics columns are necessary
- [ADDED] add kwargs passing of get_equivalent() to runpp_fct()
- [ADDED] auxiliary functions ets_to_element_types() and element_types_to_ets() as well as toolbox function get_connected_buses_at_switches() and extension to get_connected_switches()
- [FIXED] in function :code:`toolbox.replace_zero_branches_with_switches`, use absolute for the parameters of impedance elements in case they are negative nonzero values
- [FIXED] in :code:`reindex_elements`: fixed index error when reindexing line_geodata
- [FIXED] bug in :code:`cim2pp`: Changed zero prioritized generators with voltage controller to sgens (like PowerFactory does)
- [ADDED] cim2pp: added description fields for each asset and added BusbarSection information to nodes
- [CHANGED] cim2pp: reformat documentation for reading in files
- [CHANGED] allow providing grid_tables as a parameter to the function that downloads net from PostgreSQL
- [FIXED] avoid FutureWarning of pandas 2.2
- [FIXED] compatibility with lightsim2grid after new version 0.8.0
- [ADDED] allow passing custom runpp-function to pp.diagnostic

[2.13.1] - 2023-05-12
-------------------------------
- [FIXED] missing test files for CIM converter test in the release files


[2.13.0] - 2023-05-12
-------------------------------
- [FIXED] another correction of shunt values in CIGRE HV
- [FIXED] deprecated np.typedict to np.sctypedict in cim converter
- [ADDED] reporting for cim2pp converter
- [ADDED] interfaces for repair functions for cim2pp converter
- [ADDED] using PandaModels to optimize reactive power provision for loading reduction
- [FIXED] several bugs in cim2pp converter, e.g. non linear tap changer issue
- [FIXED] shape issues when calculating SC with the superposition method
- [FIXED] typos in cim2pp tutorial
- [FIXED] creating geo coordinates form GL profile when ConnectivityNode is only in tp/tp_bd profile for cim2pp converter
- [FIXED] bugfix in _get_bus_v_results where vm_pu was not set for DC power flow, leading to old results staying in the bus results table
- [ADDED] simple cim2pp converter test
- [CHANGED] run ac pf instead of dc pf in estimation when parameter fuse_buses_with_bb_switch != 'all'
- [REMOVED] support for deprecated functions in :code:`groups.py`: :code:`check_unique_group_names`, :code:`append_to_group`


[2.12.1] - 2023-04-18
-------------------------------
- [FIXED] add minimum Python version (3.8) explicitly to setup.py
- [FIXED] remove :code:`import pandapower.test` from :code:`__init__`
- [FIXED] matplotlib imports are optional (but required for plotting)
- [FIXED] missing numpy int imports
- [FIXED] documentation; needed change: group functions parameter :code:`raise_` is renamed by :code:`raise_error`

[2.12.0] - 2023-04-06
-------------------------------
- [ADDED] feature: storing to json and restoring of nets with pandas multiindex dataframes and series
- [ADDED] several 'marker size legends' sizes + a spec. color can be passed to weighted_marker_traces
- [CHANGED] changed default optimization method in the estimation module from OptAlgorithm to "Newton-CG"
- [CHANGED] cim2pp converter documentation fixes
- [CHANGED] make legend item size constant in :code:`simple_plotly`
- [FIXED] add (nan) field "coords" to bus geodata in create_cigre_network_hv to avoid fatal error when exporting to Excel
- [FIXED] documentation of powerfactory converter
- [FIXED] create.py: if optional arguments are None or nan, the optional columns will not be added
- [FIXED] add tap_dependent_impedance attributes to trafo3w instead of trafo, in create.create_transformer3w and create.create_transformer3w_from_parameters
- [CHANGED] renamed functions: drop_from_group() -> detach_from_group(), append_to_group() -> attach_to_group(), check_unique_group_names() -> check_unique_group_rows()
- [CHANGED] attach_to_group(): enable handling of different reference_column passed than existing
- [ADDED] toolbox function :code:`count_elements`, :code:`drop_elements`, :code:`res_power_columns`
- [ADDED] new group functions :code:`element_associated_groups`, :code:`attach_to_groups`, :code:`group_res_power_per_bus`, :code:`group_index`
- [CHANGED] __repr__ (used by print(net)) now considers groups appropriately
- [ADDED] documentation of DeprecationWarning process
- [ADDED] add TDPF parameters as optional parameters for create line functions in create.py
- [CHANGED] remove support for Python 3.7 and add Python 3.11
- [CHANGED] split toolbox.py -> better overview, avoiding circular imports
- [CHANGED] aim for toolbox parameter name consistency: element_types, element_index (changes to mandatory parameters only)
- [CHANGED] output type of toolbox function :code:`element_bus_tuples`: set -> list
- [ADDED] import of internal packages such as control or converter
- [ADDED] group consideration in toolbox replace element functionality
- [ADDED] implementation of the "recycle" functionality for DC power flow and timeseries with run=pp.rundcpp
- [ADDED] calculate branch results for current magnitude and angle, voltage magnitude and angle, active and reactive power for short circuit calculation
- [ADDED] implement the superposition method ("Type C") for the short circuit calculation - consider pre-fault voltages
- [FIXED] Trafo control stepping direction for side=="hv"
- [ADDED] feature: protection - implementation of over-current relay
- [FIXED] Shunt admittance modelling for 3 phase calculations
- [ADDED] bulk creation function create_storages and create_wards
- [ADDED] FACTS devices Shunt Var Compensator (SVC) and Thyristor-Controlled Series Capacitor (TCSC) as new pandapower elements net.svc and net.tcsc

[2.11.1] - 2023-01-02
-------------------------------
- [ADDED] a 'marker size legend' (scale_trace) can be displayed for weighted_marker_traces with plotly
- [FIXED] bugfix in toolbox._merge_nets_deprecated
- [CHANGED] added tests for pp.control.Characteristic, removed Characteristic.target

[2.11.0] - 2022-12-14
-------------------------------
- [ADDED] plotting function for dclines (create_dcline_collection), also added in simple_plot
- [ADDED] calculation of overhead line temperature in Newton-Raphson with two simplified methods (Frank et al. and Ngoko et al.)
- [ADDED] group functionality
- [ADDED] auxiliary function warn_and_fix_parameter_renaming to throw a derpecation warning (not an Error) if old name of a parameter is used
- [ADDED] zero-sequence parameters for net.impedance
- [ADDED] File I/O: Can now save and load pandapower serializable objects to Excel, PostgreSQL
- [ADDED] additional_traces (prepared by the user) can be passed to simple_plotly
- [ADDED] Added converter CGMES v2.4.15 to pandapower
- [CHANGED] TDPF: rename r_theta to r_theta_kelvin_per_mw, add r_theta_kelvin_per_mw to net.res_line
- [CHANGED] Compatibility with pandas 1.5, dropped "six" dependency
- [CHANGED] from_ppc(): revision of indexing and naming of elements
- [CHANGED] Complete revision of validate_from_ppc()
- [ADDED] helper functions for contingency calculation
- [CHANGED] Improve defaults, add docstrings and rename parameters of plot_voltage_profile() and plot_loading()
- [CHANGED] merge_nets(): revised for groups and new behavior regarding indexing; reindex_elements(): revised for groups, don't overwrite column "index" and feature parameter lookup
- [FIXED] Bug with user_pf_options: _init_runpp_options in auxiliary.py ignored user_pf_options when performing sanity checks

[2.10.1] - 2022-07-31
-------------------------------
- [FIXED] remove the parameter ignore_order in DeepDiff (__eq__), add __hash__ to JSONSerializableClass
- [ADDED] store and restore functionality of dataframe index names with to_json() and from_json()
- [ADDED] generalization from_json() with parameter empty_dict_like_object

[2.10.0] - 2022-07-29
-------------------------------
- [ADDED] added arbitrary keyword arguments, ``**kwargs``, in all create-functions
- [ADDED] groups functionality to allow grouping pandapower net elements and enable functionality to such groups
- [FIX] from_ppc() converter and power system test cases: add missing factor for tap_side=="lv"; change tap_side to "hv" for all test cases (were converted without new factor, so as the tap_side is "hv")
- [ADDED] from_mpc() converter: added functionality to import .m files via external package
- [CHANGED] from_ppc() converter: added option of tap_side and essential speed up
- [CHANGED] drop support of pandas versions < 1.0
- [ADDED] parameter in_ka for rated switch current
- [ADDED] current and loading result for switches
- [FIXED] bug for disabled continous tap controllers
- [ADDED] File I/O download and upload pandapowerNet to PostgreSQL
- [ADDED] __eq__ method for JSONSerializableClass using deepdiff library, and adjusted pp.nets_equal to use it. Requires deepdiff
- [CHANGED] enable calculating PTDF for a subset of branches
- [ADDED] in from_json one can pass a new variable of type dict called 'replace_elements'. Dict values replace the key in the loaded json string.

[2.9.0]- 2022-03-23
----------------------
- [ADDED] added support for Python 3.10
- [ADDED] added a function to pandapower.plotting to set line geodata from the geodata of the connected buses
- [ADDED] plotly hover information will indicate parallel lines, if parallel > 1
- [ADDED] 'showlegend' option for simple_plotly
- [CHANGED] rename u by vm (voltage magnitude) in file and functions names
- [FIX] plotly: only one legend entry for all lines/trafos instead of single entries for each one
- [FIX] fixed deprecation warning for pandas indexing with set (sets changed to lists inside .loc)
- [FIX] fixed hover information for lines in plotly
- [ADDED] functions to obtain grid equivalents (power system reduction with REI, Ward, X-Ward methods)
- [CHANGED] use numpy to vectorize trafo_control
- [ADDED] generic functions in pandapower.toolbox to read and write data to/from elements
- [CHANGED] remove code duplication in const_control, characteristic_control
- [ADDED] added the functionality to import grid data from PowerFactory
- [FIXED] failing tests for PowerModels integration due to the missing pm option "ac"

[2.8.0]- 2022-02-06
----------------------
- [ADDED] toolbox functions false_elm_links() and false_elm_links_loop()
- [FIXED] poly_cost and pwl_cost consideration in merge_nets()
- [ADDED] "results" initialization for runopp()
- [CHANGED] toolbox function nets_equal()
- [ADDED] toolbox function merge_same_bus_generation_plants()
- [ADDED] new object table "characteristic", new class "Characteristic" and "SplineCharacteristic" that are callable and return a value based on input according to a specified curve
- [FIXED] toolbox replace_ward_by_internal_elements() index usage
- [ADDED] TapDependentImpedance controller that adjusts the transformer parameters (e.g. vk_percent, vkr_percent) according to the tap position, based on a specified characteristic
- [ADDED] tap dependent impedance internally in build_branch: transformer (2W, 3W) parameters (e.g. vk_percent, vkr_percent) are adjusted according to the tap position based on a specified characteristic in the optional columns
- [ADDED] multiple costs check in create functions and runopp
- [ADDED] correct_dtypes() function for fileIO convert
- [FIXED] revise to_ppc() and to_mpc() init behaviour
- [CHANGED] import requirements / dependencies
- [ADDED] with the option "distributed_slack" for pp.runpp: distributed slack calculation to newton-raphson load flow; new column "slack_weights" for ext_grid, gen and xward; only 1 reference bus is allowed, any further reference buses are converted to PV buses internally
- [CHANGED] improved the integration with the package lightim2grid (fast power flow backend written in C++), add the test coverage for using lightsim2grid (for both versions, single slack and distributed slack, see https://lightsim2grid.readthedocs.io/en/latest/ on how to install and use lightsim2grid) #1455
- [FIXED] checks for when to activate and deactivate lightsim2grid in pp.runpp, added tests
- [ADDED] from_mpc: import additional variables from MATPOWER file as keys in net._options
- [FIXED] output_writer: bugfix for "res_{element}_3ph" to also run timeseries with runpp_3ph
- [FIXED] DeprecationWarning in pandas: use pandas.Index instead of pandas.Int64Index
- [FIXED] scipy version requirement: cancel the version limit
- [CHANGED] drop support for Python 3.6
- [FIXED] bugfix in timeseries calculations with recycle=True #1433
- [CHANGED] run tests in GuitHub Actions for pull requests to all branches
- [FIXED] net.unser_pf_options: bugfix for overruling the parameters that are in user_pf_options
- [ADDED] add_zero_impedance_parameters(): convenience function to add all required zero-sequence data for runpp_3ph from std_types and apply realistic assumptions
- [CHANGED] adjusted create.py functions to also include zero-sequence parameters
- [CHANGED] new tutorials for the voltage deviation model and the power flow calculation with PowerModels.jl
- [CHANGED] create_lines: enable batch creating of multiple lines now with multiole std_type entries instead of using the same std_type
- [CHANGED] OPF parameter "OPF_FLOW_LIM" now accessible through kwargs
- [CHANGED] Included DC line elements and results in to_html
- [FIXED] bugfix for currents of transformers in 3ph power flow #1343
- [CHANGED] check the dtype of the tap_pos column in the control_step of the transformer controller #1335
- [FIXED] net.sn_mva corrected for power_system_test_cases #1317
- [FIXED] fixed bugs in automatically identifying power station units (short-circuit calculation enhancements are still in progress)

[2.7.0]- 2021-07-15
----------------------
- [ADDED] Optimized the calculation of single/selected buses in 1ph/2ph/3ph short-circuit calculation
- [ADDED] Power station units with gen and trafo designated with "ps_trafo_ix" for short-circuit calculation
- [ADDED] Multiple example networks and network variations from IEC 60909-4
- [ADDED] OR-Tools implementation of linprog solver
- [ADDED] Efficient PTDF calculation on large grid
- [ADDED] toolbox function replace_pq_elmtype()
- [ADDED] Alternative constructor for DiscreteTapControl to use net.trafo.tap_step_percent to determine vm_lower_pu and vm_upper_pu based on vm_set_pu
- [ADDED] Characteristic object that represents a piecewise-linear characteristic
- [ADDED] CharacteristicControl that implements adjusting values in net based on some other input values in the grid
- [ADDED] USetTapControl that adjusts the setpoint for a transformer tap changer, based on a specified result variable (e.g. i_lv_ka)
- [CHANGED] Short-circuit gen calculation parameter "rkss_pu" to "rkss_ohm" according to IEC 60909 example
- [CHANGED] ConstControl can now also change attributes of other controllers, if the parameter "variable" is defined in the format "object.attribute" (e.g. "object.vm_set_pu")
- [CHANGED] ConstControl is initialized with level=-1 and order=-1 by default to make sure that it runs before other controllers
- [CHANGED] ConstControl now writes values from the datasource to net at time_step instead of control_step, which ensures that the values for the time step are set before running the initial power flow
- [CHANGED] replaced naming for "inductive" or "ind" by "underexcited" and "capacitive" or "cap" for "overexcited"

[2.6.0]- 2021-03-09
----------------------
- [ADDED] Factorization mode instead of inversion of Ybus in short-circuit calculation.
- [ADDED] Optimized the calculation of single/selected buses in 1ph/2ph/3ph short-circuit calculation.
- [ADDED] New options for run_control to 'continue on divergence' and 'check each level' PR #1104.
- [ADDED] Check for necessary and valid parameters to calculate 3ph powerflow.
- [ADDED] Toolbox method get_connecting_branches to determine branches which connect two sets of buses.
- [CHANGED] Deleting set_q_from_cosphi from ConstControl and deprecation warning. Use a separate ConstControl for setting Q timeseries instead.
- [CHANGED] Removed official Python 3.5 support due to end of its life #994.
- [FIXED] matching_params was missing in basic controller.
- [FIXED] Order of latitude and longitude in plotly mapbox plot.
- [FIXED] Dependencies of powerflow result plotting.
- [FIXED] init_ne_line to work with switches and parallel lines. Needed for PowerModels TNEP.

[2.5.0]- 2021-01-08
----------------------
- [ADDED] github actions for tests added.
- [ADDED] tests for PowerModels.jl interface (julia tests).
- [ADDED] documentation on how to install Gurobi as a PowerModels.jl solver.
- [ADDED] the voltage set point of external grids can now be optimized by the OPF by setting net.ext_grid.controllable to True.
- [ADDED] the Powermodels AC OPF can now be used with line loading constraints formulated with respect to the maximum current net.line.max_i_ka by using  pp.runpm_ac_opf(net, opf_flow_lim="I").
- [ADDED] for easier debugging of the Powermodels interface, you can now save your .json file and specify the file name by using pp.runpm(net, delete_buffer_file=False, pm_file_path="filename.json").
- [CHANGED] The create-module now contains some functions for standardized checks and procedures in all create functions.
- [CHANGED] all controllers and output writers do not have net as attribute any more.
- [CHANGED] due to multi net implementations in pandapipes, time series functions have been adapted drastically in order to minimize duplicated code.
- [CHANGED] internal data structure tutorial contains now an example of a spy plot to visualize the admittance matrix Ybus.
- [CHANGED] introduce abstract node/branch formulation for the plotly functions.
- [FIXED] issue # 905 fixed (If powerflow not necessary, e.g. two ext_grids/pv-nodes with only two buses) powerflow is bypassed and the solution is trivial.
- [FIXES] issue # 954 fixed (Update bus IDs for net.asymmetric_load and net.asymmetric_sgen when merging nets in toolbox.py).
- [FIXED] issue # 780 fixed (passing the shape to pypower solves the problem)
- [FIXED] excel engine pd.ExcelFile not working in new pandas version. Adaptation in file_io with new module openpyxl. openpyxl needs to be installed. Requirements are adapted accordngly.
- [FIXED] in io_utils functions with no clear class name can be de-serialized as well.
- [FIXED] fixed generic coordinates creation when respect_switches is set.
- [FIXED] recycle values None and False are considered equally --> recycle usage is skipped.
- [FIXED] control_diagnostic distinguishes between two winding and three winding transformers.
- [FIXED] toolbox functions, e.g. get_connected_elements, consider switches for three winding transformers.
- [FIXED] json load for broken geom columns in bus_geodata.

[2.4.0]- 2020-09-01
----------------------
- [CHANGED] signing system in state estimation: bus p,q measurement in consumption reference (load is positive) #893
- [ADDED] new element "net.motor" to model asynchronous machines #244
- [ADDED] possibility to calculate all branch currents in short-circuit calculations #862
- [ADDED] more flexibility in the create_generic_geodata function

[2.3.1]- 2020-08-19
----------------------
- [ADDED] Missing dependencies xlswriter, xlrd, cryptography
- [FIXED] Bug in rundcpp result table initialization
- [CHANGED] PTDF/LODF calculation to improve performance
- [FIXED] Signing system for P/Q values in net.res_bus_3ph
- [FIXED] JSON I/O handling of controllers with NaN values

[2.3.0]- 2020-08-11
----------------------
- [ADDED] Create functions for multiple gens, sgens, lines, trafos and switches
- [ADDED] Unbalanced power flow runpp_3ph
- [ADDED] Zero sequence power flow models for ext_grid, transformer, line, asymmetric_load, asymmetric_sgen
- [ADDED] Minimal 1ph fault calculation according to IEC 60909
- [CHANGED] OPF calculate_voltage_angles defaults to True instead of False
- [ADDED] lightsim2grid interface in NR power flow thanks to @BDonnot https://github.com/BDonnot/lightsim2grid
- [FIXED] PowerModels.jl solver interface call functions. Added OPFNotConverged to Powermodels.jl call
- [FIXED] pandas 1.0 and 1.1 support
- [CHANGED] revision of toolbox function drop_out_of_service_elements()
- [ADDED] toolbox function drop_measurements_at_elements()
- [ADDED] Encryption for JSON I/O
- [FIXED] Bug in converting measurements of out-of-service branch in state estimation #859
- [FIXED] Bug in using initialization option "results" in state estimation #859
- [CHANGED] In state estimation power flow results will not be renamed anymore
- [ADDED] New feature for defining the number of logging columns for an eval_function of an outputwriter log variable. Example: See log_variable docstring

[2.2.2]- 2020-03-17
----------------------
- [CHANGED] reset_results empties result tables per default
- [CHANGED] nan values result tables of power system test cases are emptied
- [ADDED] dclines and considering given branch indices by create_nxgraph()
- [ADDED] use_umfpack and permc_spec option from scipy spsolve in Newton-Raphson power flow
- [FIXED] Changed the __deepcopy__ for pandapowerNet back to using copy.deepcopy, fixed the issue that caused the switch to json #676
- [FIXED] Potential memory leaks due to circular references in JSONSerializableObjects, fixed by using weakref #677

[2.2.1]- 2020-01-29
----------------------
- [FIXED] Missing csv files #625
- [FIXED] deepcopy speed and missing DataFrames in net #620, #631
- [FIXED] simple plotly error with generic coords #619
- [FIXED] create line with passed geodata #610
- [FIXED] ConstControl write to and all_index attribute #609
- [FIXED] collection plotting issue #608


[2.2.0]- 2020-01-17
----------------------
- [ADDED] control and timeseries module
- [ADDED] Support phasor measurement in state estimation
- [ADDED] Support recycle in state estimation
- [ADDED] PowerModels.jl converter callable without running the PowerModels optimization
- [ADDED] Other PowerModels features via interface callable (e.g. network data check and different solver)
- [ADDED] toolbox function select_subnet now also copies cost data and net parameters
- [ADDED] toolbox functions replace_ward_by_internal_elements and replace_xward_by_internal_elements
- [ADDED] consideration of result tables in toolbox functions drop
- [ADDED] new jupyter notebook examples for time series, controller and PowerModels.jl interface
- [ADDED] reindex_buses() toolbox function

- [FIXED] Bugfixes in PowerModels conversion, OPF in general and tests
- [FIXED] renew opf_task() toolbox function which got outdated
- [FIXED] dtype at element parameter in cost tables
- [FIXED] convert_format.py: added the renaming of controller column and of the controller attributes, added tests for version 2.1.0

- [CHANGED] Unified the mesurement unit conversion of state estimation in ppc conversion
- [CHANGED] OPF bounds and settings for gens. limits or fixed values can now be enforced. See #511
- [CHANGED] OPF documentation and _check_necessary_opf_parameters()
- [CHANGED] JSON I/O: pandapower objects that are derived from JSONSerializableClass are now instantiated using __new__ instead of __init__ (as before), and the serialization has been adjusted; self.update_initialized(locals()) is not necessary anymore and has been removed; restore_json_objects is not needed anymore and has been removed
- [CHANGED] column name in net.controller: "controller" -> "object"
- [CHANGED] variable names in ContinuousTapControl ("u_set" -> "vm_set_pu") and in DiscreteTapControl ("u_lower" -> "vm_lower_pu", "u_upper" -> "vm_upper_pu")
- [CHANGED] __version__ is now changed to 2.2.0

[2.1.0]- 2019-07-08
----------------------
- [ADDED] calc_single_sc function to analyse a single fault instead of vectorized fault
- [ADDED] convenience function for logarithmic colormaps in plotting
- [CHANGED] corrected spelling 'continous' to 'continuous' in several functions
- [ADDED] additional standard types for overhead lines
- [CHANGED] make pp.to_json format closer to the JSON standard #406
- [ADDED] PowerModels.jl storage interface for time series based storage optimization.
- [ADDED] PowerModels.jl OTS interface for optimize transmission switching optimization.
- [ADDED] PowerModels.jl TNEP interface for transmission expansion optimization. See Jupyter Notebook
- [ADDED] pytest slow marker for tests and functions to run all, slow or fast tests
- [ADDED] Graph-Tool interface
- [ADDED] Multiple new algorithms and robust estimators in state estimation
- [ADDED] Support measurements for trafo3w in state estimation
- [ADDED] Auto zero-injection bus handling in state estimation

[2.0.1]- 2019-03-28
----------------------
- [FIXED] bug in short-circuit impedance of gens
- [ADDED] use estimation of rdss_pu defined in IEC 60909 of gens if not defined

[2.0.0]- 2019-03-21
----------------------
- [CHANGED] units from kW/kVAr/kVA to MW/MVAr/MVA in all elements #73
- [CHANGED] signing system from load to generation in gen, sgen and ext_grid #208
- [CHANGED] all trafo tap parameters from 'tp' to 'tap', tp_mid to tap_neutral #246
- [CHANGED] all trafo short-circuit voltage parameter names from "vsc" to "vk" #246
- [CHANGED] definition of cost functions #211
- [CHANGED] definition of measurements in measurement table #343
- [ADDED] interface to PowerModels.jl for OPF #207
- [CHANGED] removed Python 2 support #224
- [ADDED] load flow and OPF for user-defined temperature of lines, with the optional columns in line table "alpha" and "temperature_degree_celsius" #283
- [ADDED] z_ohm parameter in net.switch to assign resistance to switches #259
- [FIXED] initializing from results also considers auxiliary buses #236
- [ADDED] trafo3w switches are supported in create_nxgraph #271
- [CHANGED] create_nxgraph adds edges in multigraph with key=(element, idx) instead of key=0,1.. #85
- [CHANGED] patch size in create_bus_collection is not duplicated for rectangles anymore #181

[1.6.1] - 2019-02-18
----------------------
- [CHANGED] Patch size in create_bus_collection is not duplicated for rectangles anymore #181
- [CHANGED] Mask colormap z array to ensure nan handling
- [FIXED] active power distribution in DC OPF for multiple generators at one bus
- [ADDED] support for networkx graphs in json IO
- [ADDED] support for shapely objects in json IO
- [ADDED] switches for three winding transformers #30
- [ADDED] net.bus_geodata.coords to store line representation of busbars and create_busbar_collection to plot them
- [CHANGED] draw_collections also supports tuples of collections
- [ADDED] OPF logging output for verbose=True
- [ADDED] compatibility for pandas 0.24
- [FIXED] bug for single bus networks in DC PF #288

[1.6.0] - 2018-09-18
----------------------
- [CHANGED] Cost definition changed for optimal powerflow, see OPF documentation (https://pandapower.readthedocs.io/en/v1.6.0/powerflow/opf.html) and opf_changes-may18.ipynb
- [ADDED] OPF data (controllable, max_loading, costs, min_p_kw, ...) in Power System Test Cases
- [ADDED] case_ieee30, case5, case_illinois200
- [FIXED] 1 additional Trafo in case39, vn_kv change in case118, sgen indices in polynomial_cost in case 1888rte, case2848rte
- [ADDED] toolbox functions replace_impedance_by_line(), replace_line_by_impedance() and get_element_indices() including tests
- [CHANGED] new implementation of to_json, from_json for loading and saving grids using functools.singledispatch
- [FIXED] checking similar to "if x: ..." or "x = x or ..." when it is meant "if x is None: ...", because it is potentially problematic with some types
- [FIXED] convert_format: some older pandapower grids had "0" as "tp_side" in net.trafo, this is checked now as well
- [FIXED] create_buses: accepts a single tuple (set the same geodata for all buses) or an array of the corresponding shape (for individual geodata)
- [CHANGED] create_ext_grid_collection (plotting): ext_grid and ext_grid buses can be specified if a collection should only include some of ext grids
- [ADDED] ability to define phase shifting transformers with tp_st_percent #117
- [ADDED] support for multiple voltage controlling elements (ext_grid, gen, dcline) at one bus #134
- [CHANGED] reduced number of arguments in runpp by moving some less important arguments to kwargs #122
- [ADDED] parameters init_vm_pu and init_va_degree to allow independent initialization of bus magnitude and angle #113
- [ADDED] number of power flow iterations are now saved
- [ADDED] calculation of r, x and z for networkx branches
- [ADDED] support for plotly 3.2
- [FIXED] plotly bugfixes for trafo traces and result representation
- [ADDED] Iwamoto algorithm for solving ill-conditioned power flow problems

[1.5.1] - 2018-05-04
----------------------
- [FIXED] delta-wye transformation for 3W-transformers #54
- [ADDED] bus-bus switches collection #76
- [FIXED] some broken documentation links

[1.5.0] - 2018-04-25
----------------------
- [FIXED] plotly hover function for edges (only if use_line_geodata == False)
- [FIXED] from_ppc trafo parameter calculation now also considers baseMVA != 100
- [CHANGED] update create_collection docstrings
- [CHANGED] update HV/MV transformer standard type data
- [ADDED] pp_elements() toolbox function
- [ADDED] new parameter g_us_per_km to model dielectric losses in lines
- [ADDED] single phase short-circuit calculation with negative sequence models
- [ADDED] generic storage model (sgen/load like element with negative / positive power allowed)
- [ADDED] modelling of the complex (voltage magnitude and angle) tap changer for cross control
- [ADDED] modelling of the tap changer of a 3-winding transformer at star point or terminals
- [ADDED] losses of 3W transformers can be modeled at star point, HV, MV or LV side

[1.4.3] - 2018-02-06
----------------------
- [CHANGED] change of collection function names
- [ADDED] sgen collections and ration functionality for sgen and load collections
- [ADDED] cosphi_from_pq toolbox function
- [ADDED] create_nxgraph: respect_switches includes transformer switches

[1.4.2] - 2017-12-05
----------------------
- [ADDED] compatbility with networkx 2.0 (see #82)
- [ADDED] compatibility with pandas 0.21 (see #83)
- [CHANGED] implementation of ZIP loads changed to constant current magnitude paradigm (see #62)
- [ADDED] max_step parameter for shunt
- [ADDED] added warning for large bus index values
- [FIXED] bug in short-circuit results of trafo3w
- [FIXED] bugfix in find_bridges and refactoring
- [CHANGED] faster implementation of result cleanup
- [CHANGED] faster implementation of line index handling in power flow
- [FIXED] bug in plotly label display (#75)
- [ADDED] several fixes, extensions, tests for toolbox
- [ADDED] additional MV line standard types
- [FIXED] kerber extrem vorstadtnetz mv bus voltage
- [FIXED] removed incorrect estimation result tables for load, sgen, gen

[1.4.1] - 2017-09-19
----------------------
- [FIXED] ZIP load issue that led to incorrect calculation of I part with voltage angle shifts
- [FIXED] Bug that set voltage constraints to 0.9/1.2 if no voltage constraints was given in OPF
- [ADDED] possibility to access J matrix after power flow
- [ADDED] opf cost conversion
- [ADDED] opf costs in power system test cases

[1.4.0] - 2017-07-27
----------------------

- [ADDED] possibility to save networks to an sql database
- [CHANGED] major change in fileIO: all networks are converted to a uniform dataframe only version before they are saved as excel, json or sql. Old files can still be loaded, but all files saved with v1.4 can only be loaded with v1.4!
- [FIXED] all tests now pass if numba is not installed (although pandapower might be slow without numba)
- [FIXED] state estimation bug with phase shift transformers
- [CHANGED] OPF now raises specific warning if parameters are missing instead of generic exception
- [ADDED] geographical data for cigre and IEEE case networks
- [ADDED] Dickert LV Networks

[1.3.1] - 2017-06-16
----------------------
- [CHANGED] to_pickle saves only python datatypes and no pickle objects
- [ADDED] html representation of pandapower nets
- [ADDED] collections for trafos, loads, ext_grids
- [CHANGED] renamed create_shunt_as_condensator to create_shunt_as_capacitor
- [FIXED] mock problem in create docstrings
- [ADDED] Synthetic Voltage Control LV Networks

[1.3.0] - 2017-05-10
----------------------
- [ADDED] ZIP loads integrated in power flow
- [ADDED] numba implementation of dissolving switch buses
- [ADDED] Current source representation of full converter elements in short circuit calculations
- [ADDED] Method C for calculation of factor kappa in short circuit calculation
- [CHANGED] Speedup for calculation of branch short circuit currents
- [CHANGED] Branch results for minimum short circuit calculations are calculated as minimal currents
- [ADDED] Interactive plots with plotly
- [CHANGED] included pypower files for power flow and index files
- [FIXED] compatibility with numpy 1.12
- [CHANGED] -1 is a valid value for net.bus_geodata.x
- [CHANGED] allow transformers with negative xk to provide large scale IEEE cases (RTE, PEGASE, Polish)
- [ADDED] large scale IEEE cases (RTE, PEGASE, Polish)
- [ADDED] rated voltage and step variable for shunts
- [ADDED] lagrange multiplier included in bus results after OPF

[1.2.2] - 2017-03-22
--------------------
- [CHANGED] Minor refactoring in pd2ppc
- [ADDED] Technical Report

[1.2.1] - 2017-03-21
--------------------
- [FIXED] Readme for PyPi

[1.2.0] - 2017-03-21
--------------------
- [CHANGED] net.line.imax_ka to net.line.max_i_ka for consistency reasons
- [ADDED] net.line.tp_st_degree for phase shift in trafo tap changers
- [ADDED] sn_kva parameter in create_empty network for per unit system reference power
- [ADDED] parameter parallel for trafo element
- [ADDED] connectivity check for power flow to deal with disconnected network areas
- [ADDED] backward/forward sweep power flow algorithm specially suited for radial and weakly-meshed networks
- [ADDED] linear piece wise and polynomial OPF cost functions
- [ADDED] possibility to make loads controllable in OPF
- [ADDED] to_json and from_json functions to save/load networks with a JSON format
- [ADDED] generator lookup to allow multiple generators at one bus
- [CHANGED] Initialization of calculate_voltage_angles and init for high voltage networks
- [ADDED] bad data detection for state estimation
- [CHANGED] from_ppc: no detect_trafo anymore, several gen at each node possible
- [CHANGED] validate_from_ppc: improved validation behaviour by means of duplicated gen and branch rearangement
- [ADDED] networks: case33bw, case118, case300, case1354pegase, case2869pegase, case9241pegase, GBreducednetwork, GBnetwork, iceland, cigre_network_mv with_der='all' der
- [ADDED] possibility to add fault impedance for short-circuit current calculation
- [ADDED] branch results for short circuits
- [ADDED] static generator model for short circuits
- [ADDED] three winding transformer model for short circuits
- [FIXED] correctly neglecting shunts and tap changer position for short-circuits
- [ADDED] two phase short-circuit current calculation
- [ADDED] tests for short circuit currents with validation against DIgSILENT PowerFactory


[1.1.1] - 2017-01-12
----------------------
- [ADDED] installation description and pypi files from github
- [ADDED] automatic inversion of active power limits in convert format to account for convention change in version 1.1.0
- [CHANGED] install_requires in setup.py


[1.1.0] - 2017-01-11
----------------------
- [ADDED] impedance element can now be used with unsymetric impedances zij != zji
- [ADDED] dcline element that allows modelling DC lines in PF and OPF
- [ADDED] simple plotting function: call pp.simple_plot(net) to directly plot the network
- [ADDED] measurement table for networks. Enables the definition of measurements for real-time simulations.
- [ADDED] estimation module, which provides state estimation functionality with weighted least squares algorithm
- [ADDED] shortcircuit module in beta version for short-circuit calculation according to IEC-60909
- [ADDED] documentation of model validation and tests
- [ADDED] case14, case24_ieee_rts, case39, case57 networks
- [ADDED] mpc and ppc converter
- [CHANGED] convention for active power limits of generators. Generator with max. feed in of 50kW before: p_min_kw=0, p_max_kw=-50. Now p_max_kw=0, p_min_kw=50
- [ADDED] DC power flow function pp.rundcopp
- [FIXED] bug in create_transformer function for tp_pos parameter
- [FIXED] bug in voltage ratio for low voltage side tap changers
- [FIXED] bug in rated voltage calculation for opf line constraints

[1.0.2] - 2016-11-30
----------------------

- [CHANGED] changed in_service dtype from f8 to bool for shunt, ward, xward
- [CHANGED] included i_from_ka and i_to_ka in net.res_line
- [ADDED] recycle parameter added. ppc, Ybus, _is_elements and bus_lookup can be reused between multiple powerflows if recycle["ppc"] == True, ppc values (P,Q,V) only get updated.
- [FIXED] OPF bugfixes: cost scaling, correct calculation of res_bus.p_kw for sgens
- [ADDED] loadcase added as pypower_extension since unnecessary deepcopies were removed
- [CHANGED] supress warnings parameter removed from loadflow, casting warnings are automatically supressed

[1.0.1] - 2016-11-09
----------------------

- [CHANGED] update short introduction example to include transformer
- [CHANGED] included pypower in setup.py requirements (only pypower, not numpy, scipy etc.)
- [CHANGED] mpc / ppc renamed to ppci / ppc
- [FIXED] MANIFEST.ini includes all relevant doc files and exclude report
- [FIXED] handling of tp_pos parameter in create_trafo and create_trafo3w
- [FIXED] init="result" for open bus-line switches
