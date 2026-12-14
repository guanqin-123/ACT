"""Typed BaB sections shared by profile construction and the flat runtime config.

A section describes defaults and field metadata. Its values may depend on other
sections, so validation belongs to the assembled BaBConfig. Keep the declaration
order stable within each section for the existing positional constructor.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final, Literal


NO_REFINEMENT_MODE: Final[str] = "none"
FRONTIER_MEM_HELP: Final = (
    "CUDA memory fraction for the BaB frontier planner in [0, 1]. "
    "Zero disables the planner without an allocator ceiling."
)
# The single-instance runner installs a ceiling on shared-memory GPUs or
# when explicitly requested. Large models may fit only one live lane.
CAPPED_FRONTIER_MEM_SAFETY: Final = 0.8
CAPPED_AUTO_BATCH_FLOOR: Final = 1
RUNNER_FRONTIER_MEM_HELP: Final = (
    f"{FRONTIER_MEM_HELP} With a ceiling (automatic on GB10 or set by "
    f"--cuda-memory-mib), zero selects {CAPPED_FRONTIER_MEM_SAFETY} and a positive "
    f"fraction is preserved. Any ceiling sets the auto batch floor to {CAPPED_AUTO_BATCH_FLOOR}."
)


@dataclass
class FrontierOptions:
    """Pool limits, branching heuristics and node ordering."""

    max_depth: int = 20
    max_nodes: int = 2000
    frontier_cap: int = 0
    frontier_mem_safety: float = 0.0
    """CUDA planner fraction. The runner resolves zero before search if it sets an allocator ceiling."""
    frontier_offload: bool = True
    """Allow host frontier storage when the CUDA memory planner is enabled."""
    frontier_lane_window: int = 0
    """Recent waves whose measured bytes per lane set the planner's lane estimate;
    zero keeps the maximum over every wave of the run."""
    spec_row_lanes: bool = False
    """Give each spec row left unproven by the root presolve its own BaB lane, so
    every row gets its own split tree instead of one tree shared by all rows
    for properties whose rows must all hold. UNSAFE_LINEAR keeps one lane.
    Global CLIMB must be off because cores are valid only for their own row."""
    top_k: int = 0
    """Cap on how many pooled subproblems a single BaB wave may pop, independently
    of the batch size. 0 = unbounded. Honoured by the TopKBounding family
    (depth_bound_blend / greedy / annealed / diverse_split_signs); raises
    ValueError with random / mcts, which do not rank the pool by an order
    function. Unlike frontier_cap this never discards work: the remainder stays
    pooled, so a smaller top_k only re-sorts priorities more often."""

    input_split_fanout: int = 2

    branching_method: str = "random"
    kfsb_candidates: int = 7
    kfsb_reduceop: Literal["max", "min"] = "max"
    bounding: str = "random"
    bounding_depth_weight: float = 0.5
    bounding_bound_weight: float = 0.5
    sa_cooling_rate: float = 0.99
    mcts_exploration: float = 1.0
    mcts_lambda: float = 0.5
    mcts_virtual_loss: float = 1.0


@dataclass
class TerminalOptions:
    """Solver tier and terminal LP and MILP limits."""

    # Dual-tier solver knobs — support solver_tier="dual_alpha_eta" with
    # Iterative slope + Lagrange-multiplier optimization for the dual backward pass.
    solver_tier: str = "lp"
    """Solver tier for BaB bound computation.
    Valid: 'lp', 'dual', 'dual_alpha', 'dual_alpha_eta'."""

    terminal_lp_enabled: bool = False
    """Solve candidate-less lanes with independently checked terminal LP evidence."""
    climb_terminal_cores: bool = True
    """Publish root-box terminal LP cores; theta-budget subsets need their own LP proof."""
    milp_escalation: bool = False
    """Try a bounded exact ReLU MILP after unresolved root tiers, before BaB."""
    milp_max_variables: int = 2000
    """Maximum variables, including ReLU binaries, in the optional MILP."""
    milp_max_constraints: int = 2000
    """Maximum linear constraints in the optional MILP."""
    milp_timeout: float = 60.0
    """MILP seconds, additionally capped by the shared remaining deadline."""


@dataclass
class ClimbOptions:
    """Certificate storage, replay, propagation and merging."""

    climb_enabled: bool = False
    """Enable query-local CLIMB certificate replay and core propagation."""
    climb_tensor_frontier: bool = False
    """Store plain CLIMB frontier rows in a compact activation-column slab."""
    climb_tensor_lift: bool = False
    """Match learned cores directly on activation columns; requires the tensor frontier."""
    climb_core_source: str = "replay"
    """Core evidence: 'replay' re-runs certified rows; 'mask' reads the plain-mode branching
    pass's zero-cost literals; 'mask+check' computes both and asserts they agree.
    Both mask modes require root_bounds_reuse='plain', climb_theta=0 and climb_recheck_k=0."""
    climb_relations: str = "off"
    """Root relations r_j <= r_i of ReLU pairs with lb(z_i - z_j) > 0: 'cores' inserts each
    empty sign pair {z_j >= 0, z_i <= 0} as a core before the search; 'cores+bound' also adds
    lambda * (r_j - r_i), lambda >= 0 optimized with eta per row, to every bound.
    Requires CLIMB with root_bounds_reuse='plain'. Independent replay currently
    admits plain CPU float32/float64 Dense/ReLU chains on explicit input boxes."""
    climb_relation_pairs_cap: int = 64
    """Maximum sample-ordered candidates replayed per ReLU layer."""
    climb_tensor_merge: bool = False
    """Merge complementary rows directly on the tensor frontier's columns; requires
    climb_tensor_frontier. Whether to merge at all stays with climb_merge_enabled."""
    climb_merge_guard: str = "undo"
    """Pairs allowed to merge: 'undo' refuses a union that rebuilds a bounded unresolved row
    unless propagation restricted a side since; 'revision' requires that the core revision
    grew since either row last changed (requires climb_tensor_merge)."""
    climb_fold: str = "off"
    """'columns': at each wave start, columns on which every live row has the same nonzero
    sign join the plan row m; the root bounds of those neurons are clamped once, Lift ignores
    them, and a core read afterwards is stored as c plus m. Requires climb_tensor_frontier and
    no climb_complement_bounding."""
    climb_wave_blocks: int = 1
    """Bound each popped wave in this many blocks, in pop order. Block b is lifted against the
    cores as they stood after block b - 2 (rows it removes are never bounded); its unresolved
    rows branch into the frontier for the next wave. Values above 1 require climb_tensor_lift."""
    climb_wave_overlap: bool = False
    """Run the wave blocks' Lift on a second CUDA stream, overlapping the bound of the block
    before; same rows and results as without it. Requires climb_wave_blocks > 1."""
    climb_profile_syncs: bool = False
    """Count the host synchronizations of every CLIMB wave on CUDA (climb_host_syncs in the
    metadata and trace) through CUDA sync debug mode, which warns on each one; a profiling
    switch that slows the run. Off, climb_host_syncs reads 0."""
    climb_coarsening_enabled: bool = True
    """Apply literal-budget coarsening before admitting replay-certified cores."""
    climb_propagation_enabled: bool = True
    """Apply learned cores to pending and active subproblems; false also disables merging."""
    climb_merge_enabled: bool = False
    """Merge complementary root-domain rows to a fixed point on an unseen core, then rebound."""
    climb_merge_min_proof_rate: float = 0.05
    """Pause merging when the fraction of newly proved merged rows falls below this threshold."""
    climb_complement_bounding: bool = False
    """Bound each new core's deepest-decision complement once on the root domain."""
    climb_steer: bool = False
    """Bias finite BranchingScores by core frequency without changing conditions."""
    climb_presplit_propagation_enabled: bool = True
    """Run propagation and merge before splitting; false defers both to the next pre-bound step."""
    climb_theta: float = 0.0
    """Fraction of slack available to the vector deletion budget; exact zero costs need none."""
    climb_delta_abs: float = 1e-9
    """Absolute deletion-budget margin: delta = climb_delta_abs + climb_delta_rel * |slack|."""
    climb_delta_rel: float = 1e-7
    """Relative deletion-budget margin: delta = climb_delta_abs + climb_delta_rel * |slack|."""
    climb_recheck_k: int = 0
    """Maximum dual lanes given one extra direct replay after budget coarsening."""
    climb_max_cores: int = 1024
    """Maximum retained cores after subsumption and deterministic eviction."""
    climb_propagate_core_chunk: int = 4096
    """Cores per propagate matmul chunk (memory only; the fixpoint is chunk-independent)."""


@dataclass
class RefinementOptions:
    """Bound reuse, refinement budgets and child optimization."""

    provenance_enabled: bool = False
    """Track logical BaB node ids and parent ids in TopKBounding."""

    eta_only_children: bool = False
    """Freeze alpha in child subproblems (depth > 0): children inherit the
    parent's optimized alpha and refine only the split multipliers (eta).
    Cuts the per-node Adam graph and, combined with root_bounds_reuse,
    removes the per-iteration forward pass entirely."""

    presplit_levels: int = 0
    """Pre-split the root's top-k scored unstable neurons into all 2^k sign
    combinations before the main loop (LEAPS-style leap: descendants are
    materialized directly, intermediate tree levels are never bounded). The
    combinations exactly partition the root region, so soundness is
    unaffected. Requires a dual tier with neuron branching state."""

    intermediate_refine: str = NO_REFINEMENT_MODE
    """Backward refinement of intermediate pre-activation bounds at the root:
    'none' (off), 'auto' (refine activation layers whose mean width exceeds
    intermediate_refine_ratio x the median - targets wide fan-in
    concretization loss), 'all' (every unstable activation layer)."""

    intermediate_refine_ratio: float = 10.0
    """Width-blowup threshold multiplier for intermediate_refine='auto'."""
    intermediate_refine_max_tensor_mib: float = 0.0
    """Extra refinement tensor budget in MiB; zero leaves existing chunks unchanged."""
    intermediate_refine_iters: int = 20
    """Adam iterations per root refinement chunk; 0 = one fixed-slope backward pass."""

    root_bounds_reuse: str = "none"
    """Reuse of the root box's forward bounds by descendants (dual tiers).
    Valid: 'none', 'plain', 'split_refresh', 'split_refresh_linear'.

    Sound by monotonicity: a child box is contained in the root box, so the
    root's per-layer bounds remain valid over-approximations. Children only
    override the INPUT/INPUT_SPEC bounds with their own sub-box; intermediate
    ReLU relaxations stay at root tightness, with branching gains recovered by
    the input-term concretization and the eta split multipliers. Eliminates
    the per-node forward pass (the dominant time and memory cost).

    'none' re-propagates per node. All reuse modes override the INPUT and
    INPUT_SPEC entries of the reused dict with each lane's own sub-box;
    'plain' stops there, while 'split_refresh' additionally hardens the dict
    with the split-derived interval refresh plus per_subproblem_refine. So
    'plain' is the split-independent reference: it skips only the
    split-derived tightening, not the per-lane input override.
    'split_refresh_linear' additionally uses affine/ReLU-chain halfspaces;
    unsupported graphs retain the conservative interval refresh."""

    climb_lin_support_refinement: bool = True
    """Keep only sufficient winning halfspace supports in linear refresh.
    False retains all same-frame halfspace dependencies conservatively."""

    per_subproblem_refine: str = NO_REFINEMENT_MODE
    """Per-subproblem sparse backward refinement of intermediate bounds in the
    BaB loop (requires root_bounds_reuse != 'none'): 'none' (off), 'tail' (last two
    unstable activation layers), 'all' (every unstable activation layer). For
    each child batch, the split-hardened bounds are re-tightened by a K-lane
    backward pass over the unstable-neuron union only (stable phases are
    exact, so refining them gains nothing), so splits propagate relationally
    downstream instead of only through the interval refresh."""

    per_subproblem_refine_iters: int = 0
    """Adam iterations for per-subproblem refine rows (0 = single fixed-slope
    backward, cheapest)."""

    per_subproblem_refine_rows_cap: int = 64
    """Max refined neurons per layer per batch (top-cap by interval width);
    bounds the K x 2*cap backward cost."""

    presolve_time_fraction: float = 0.0
    """Root work window as a fraction of the BaB timeout, measured from BaB
    entry. 0.0 means the root may use the remaining total timeout."""

    child_n_iters: int = 0
    """Alpha/eta iterations for optimized all-child batches. 0 uses
    ``DualConfig.n_iters`` on every batch."""

    root_warm_n_iters: int = 0
    """Alpha/eta iterations for a root batch warm-started from the root presolve.
    0 uses ``DualConfig.n_iters``."""


@dataclass
class BatchOptions:
    """Batch sizing and simultaneous split widths."""

    auto_batch_safety: float = 0.55
    """Fraction of GPU memory the auto batch sizer (max_batch_size='auto') may
    target; lowered on a shared GPU. The sizer also never exceeds 90% of the
    currently-reclaimable memory (free + this process's reserved cache)."""

    auto_batch_cap: int = 1024
    """Hard upper bound on the auto-sized batch (also the CPU fallback)."""

    auto_batch_floor: int = 8
    """Lower bound on the auto-sized batch before any runner allocator limit."""

    multi_split_levels: int = 1
    """Joint split width for eligible neuron branches. A lane with k chosen
    neurons produces all 2^k sign combinations. kFSB uses a single split."""

    ramp_split_levels: int = 1
    """Joint splits per step while a convolutional frontier is narrow. A wave's
    cost there barely depends on K, so widening early spends fewer waves."""

    ramp_split_lanes: int = 0
    """Branching lanes below which ``ramp_split_levels`` applies; 0 disables it."""


@dataclass
class ProbeOptions:
    """Optional steering requests and their resource limits."""

    llm_probe_enabled: bool = False
    llm_probe_backend: str = "mock"
    llm_probe_model: str = ""
    llm_probe_base_url: str = ""
    llm_probe_api_key_env: str = ""
    llm_probe_temperature: float = 0.0
    llm_probe_timeout: float = 30.0
    llm_probe_max_candidates: int = 8
    llm_probe_max_candidates_total: int = 1024
    llm_probe_neuron_topk: int = 512
    llm_probe_cadence: int = 1
    llm_probe_history: int = 8
    llm_probe_max_failures: int = 3
    llm_probe_decisions: str = "split,frontier,refine"
    """Comma-separated decision types the LLM may steer: 'split' (joint neuron
    split depth), 'frontier' (wave width), 'refine' (per-subproblem refinement),
    'neuron' (joint neuron-group selection), 'input_split' (which input
    dimension to bisect and its fanout, input-domain-splitting BaB only)."""
    llm_probe_log: bool = False


@dataclass
class SearchOptions:
    """Optional root, recovery, cut and row-local search strategies."""

    method: str | None = None
    # Optional search and bound refinement strategies.
    kfsb_top2: bool = field(default=False, metadata={"vnncomp": "probe two distinct candidates"})
    kfsb_compact: bool = field(default=False, metadata={"vnncomp": "reuse shared intervals during probes"})
    phase_cuts: bool = field(
        default=False, metadata={"vnncomp": "propagate certified two- and three-neuron implications"})
    multi_bounds: bool = field(
        default=False, metadata={"vnncomp": "project cached joint supports onto child intervals"})
    multi_dual: bool = field(default=False, metadata={"vnncomp": "add sparse joint ReLU cuts to the optimized dual"})
    recover_witness: bool = field(default=False, metadata={"vnncomp": "recover feasible witnesses from dual iterates"})
    phase_lp: bool = field(
        default=False, metadata={"vnncomp": "recover primal candidates from fixed ReLU patterns before root refinement"})
    interval_root: bool = field(
        default=False, metadata={"vnncomp": "seed backward refinement from cheap interval bounds"})
    root_screen_only: bool = False
    column_cuts: bool = field(
        default=False, metadata={"vnncomp": "allocate objective slack to correlated residual bounds"})
    shifted_cuts: bool = field(default=False, metadata={"vnncomp": "share dual slack with unbranched preactivations"})
    expand_cuts: bool = field(
        default=False, metadata={"vnncomp": "widen the residual basis when a short first pass cannot close a row"})
    reuse_dual: bool = field(
        default=False, metadata={"vnncomp": "start from projected sign tables and replay inherited column prices"})
    replay_prices: bool = field(
        default=False, metadata={"vnncomp": "inherit column price proposals with fresh child support checks"})
    bias_columns: bool = field(
        default=False, metadata={"vnncomp": "prioritize negative residual coefficients when expanding column cuts"})
    full_columns: bool = field(
        default=False, metadata={"vnncomp": "expand replay to all residual columns within the matrix budget"})
    lane_columns: bool = field(
        default=False, metadata={"vnncomp": "split and replay residual columns independently in each live domain"})
    climb_lift_rows: bool = field(
        default=False, metadata={"vnncomp": "replay partial activation proofs before bounding new children"})
    pattern_pivot: bool = field(
        default=False, metadata={"vnncomp": "try nearby activation patterns after a near-tie in the root LP"})
    screen_rows: bool = field(
        default=False, metadata={"vnncomp": "optimize only rows unresolved by the initial fixed dual pass"})
    substitute: bool = field(default=False, metadata={"vnncomp": "try affine residual substitution for open root rows"})
    substitution_candidates: int = field(
        default=128, metadata={"vnncomp": "maximum number of preactivation rows in the substitution basis"})
    climb_probes: bool = field(
        default=False, metadata={"vnncomp": "apply certified phase exclusions from kFSB to the same parent's children"})
    climb_by_row: bool = field(default=False, metadata={"vnncomp": "isolate CLIMB libraries by original output row"})
    child_policy: Literal["full", "shared", "adaptive"] = field(
        default="full", metadata={"vnncomp": "choose a child relaxation policy"})
    profile_search: bool = field(default=False, metadata={"vnncomp": "emit component timings and root rows"})

    def requires_optimized_search(self) -> bool:
        """These searches need root reuse and an optimized ReLU relaxation."""
        return (self.substitute or self.screen_rows or self.phase_cuts or self.multi_bounds
                or self.multi_dual or self.climb_probes or self.climb_by_row or self.child_policy != "full")


@dataclass
class BaBSections:
    """Editable options for a run, validated together by BaBConfig.from_sections.

    Each section owns disjoint scalar fields. No mutable state is shared with
    the resulting flat config or with a snapshot taken by config.to_sections().
    """

    frontier: FrontierOptions = field(default_factory=FrontierOptions)
    terminal: TerminalOptions = field(default_factory=TerminalOptions)
    climb: ClimbOptions = field(default_factory=ClimbOptions)
    refinement: RefinementOptions = field(default_factory=RefinementOptions)
    batch: BatchOptions = field(default_factory=BatchOptions)
    probe: ProbeOptions = field(default_factory=ProbeOptions)
    search: SearchOptions = field(default_factory=SearchOptions)
