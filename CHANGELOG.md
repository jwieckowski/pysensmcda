# Changelog

## Unreleased

### Fixed

- `ranking.ranking_alteration` stopped the search for a criterion as soon as one direction reached the bounds of the weights, so a ranking change reachable by moving the weight the other way was reported as no change. Both directions are now searched until each reaches the bounds (Maliene et al., 2018, change the weights both up and down).
- `ranking.ranking_promotion` and `ranking.ranking_demotion` treat `max_modification` as the percentage of the initial value given in their docstrings; the limit was `value * max_modification * direction`, which decreased cost criteria far below zero. Decreasing a nonnegative value stops before zero. An integer decision matrix no longer truncates the modified values, so the reported change is the evaluated one.
- `ranking.ranking_alteration`, `ranking.ranking_promotion` and `ranking.ranking_demotion` no longer modify the `call_kwargs` dictionary passed by the caller.
- `alternative.remove_alternatives` without `indexes` iterated over the number of criteria instead of alternatives.
- `alternative.percentage_modification` and `criteria.percentage_modification` applied the direction of the first criterion of a group to every criterion of the group.
- `criteria.percentage_modification` follows Triantaphyllou and Sánchez (1997): only the modified weights change and the weights are renormalized; changes that make a weight negative are skipped. Spreading the change equally over the other criteria returned negative weights, e.g. `(1.2, -0.1, -0.1)`.
- `criteria.range_modification` skips values for which the other weights would become negative.
- `criteria.generate_weights_scenarios` requires `1 / step` to be an integer; with step 0.15 the weights summed to 0.9.
- `probabilistic.perturbed_matrix` with a scalar `perturbation_scale` (the default) raised a `ValueError` for every non-square matrix.
- `compromise.improved_borda` accepts `preference_types` and `norm_types` as arrays, as its signature states.
- `robustness.bp_coefficient` clips a reference position outside the observed range to -1 or 1, as documented.

### Changed

- Tests reproduce the published values of `compromise.HQ_compromise` (Tables 4, 5 and 12 of Mohammadi and Rezaei, 2020) and `compromise.improved_borda` (Wu et al., 2018). The printed equations of Mohammadi and Rezaei do not give their tables (Eq. (13) divides by 2K² and Table 1 gives exp(-s²/σ²)); the implementation follows the tables.

## 2.0.0

### Added

**`sampling`** - weight space and decision matrix generation, kept separate from the analyses that consume it.

- `uniform_simplex` - uniform sampling of the weight simplex (sorted uniforms construction)
- `dirichlet_weights` - Dirichlet sampling with concentration control
- `ordered_simplex` - ordinal preference information, analytic sampler
- `spherical_simplex` - alternative weight space geometry
- `weight_constraints` - partial preference information of types 1-4 as `A w <= b`
- `hit_and_run` - uniform sampling from an arbitrary linearly constrained weight space
- `simplex_grid`, `simplex_grid_size` - exhaustive weight enumeration with a size guard
- `uniform_matrix` - uncertain criteria values, absolute and relative tolerances
- `ordinal_values` - cardinal values consistent with a stated ordering
- `project_to_simplex`, `local_neighborhood` - building blocks for local sensitivity

**`smaa`** - the SMAA family.

- `simulate` - the shared Monte Carlo loop, returning `SimulationResult`
- `rank_acceptability` - `b_i^r`, optionally with Monte Carlo standard errors
- `central_weights` - `w_i^c`, optionally with standard errors
- `weight_bounds` - sampled favourable weight ranges, with a quantile variant
- `confidence_factors`, `cross_confidence_factors` - `p_i^c` and the full `p_ik^c` matrix
- `holistic_acceptability`, `metaweights` - `a_i^h` with centroid, linear, inverse and elitist families
- `kbr_acceptability`, `central_kbr_weights` - the `k` best ranks measures
- `smaa2` - the standard SMAA-2 measure set in one call
- `smaa_o` - mixed ordinal and cardinal criteria
- `exact_acceptability`, `exact_efficiency`, `exact_weight_bounds` - exact linear programming route for additive models with deterministic criteria values

**`eors`** - the Exhaustive Objective Ranking Solution.

- `eors` - exhaustive weight exploration with KDE smoothing and degrees of confidence
- `kde_modes` - modal preference values, grid search by default
- `degrees_of_confidence` - single, cross and aggregated
- `local_sensitivity` - simplex-projected finite differences around a reference weight vector
- `criterion_sensitivity_index`, `fragility_index` - criterion and alternative level summaries

**`robustness`** - metrics over any collection of rankings.

- `rs_coefficient`, `bp_coefficient` - ranking stability and balance point
- `pairwise_winning_indices` - `c_ik`
- `entropy_choice`, `entropy_ranking` - decision entropy

**`methods`** - the calling convention shared by every function taking a `method` argument.

- `MCDAMethod` protocol, `is_reverse_ranking`, `rank_preferences`, `wrap_method`

**`graphs`** - six new visualizations.

- `rank_acceptability_barplot`, `central_weights_plot`, `preference_density`,
  `sensitivity_heatmap`, `coefficient_barplot`, `ranking_ranges`

**Examples** - `examples/robustness_examples.ipynb`, a walkthrough of the four new submodules on one decision problem.

### Changed

- **`compromise.iterative_compromise`** takes `methods` as `dict[str, MCDAMethod]` - a mapping from a name to a ready-to-call method - replacing the nested dictionary of initialisation and call parameters. **This breaks version 1 code.** Methods needing one-time setup, such as `COMET`, are wrapped in a plain function following the `method(matrix, weights, types)` convention; see the docstring for an example.
- Ranking direction is no longer assumed. Functions read it from the method where it advertises one, and accept an explicit `reverse_ranking` argument that always wins. Methods ranking by lowest preference value, such as VIKOR and SPOTIS, therefore need no special handling.
- `pymcdm` input validation is skipped inside simulation loops, so weight vectors that do not sum to one - which sensitivity analysis produces by design - no longer raise.

### Fixed

- `criteria.scenarios` built temporary file paths with a hardcoded Windows separator and an invalid escape sequence, which raised a `SyntaxWarning` on Python 3.12 and created a file with a backslash in its name on Linux and macOS.
