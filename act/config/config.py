from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, fields, replace
from importlib import import_module
import math
from pathlib import Path
from typing import Any, Final, get_args, get_type_hints

import yaml

from act.config.bab_options import (
    CAPPED_AUTO_BATCH_FLOOR,
    CAPPED_FRONTIER_MEM_SAFETY,
    NO_REFINEMENT_MODE,
    BaBSections,
    BatchOptions,
    ClimbOptions,
    FrontierOptions,
    ProbeOptions,
    RefinementOptions,
    SearchOptions,
    TerminalOptions,
)

_BACKEND_YAML = Path(__file__).parent / "backend.yaml"
_NETGEN_YAML = Path(__file__).parent / "gen_act_net.yaml"
_PIPELINE_YAML = Path(__file__).parent / "pipeline.yaml"
_FRONTEND_YAML = Path(__file__).parent / "frontend.yaml"


class ConfigError(ValueError):
    """Invalid configuration; CLIs exit with status 2."""


_VALID_SOLVERS = {"auto", "gurobi", "torchlp", "dual", "hybridz"}
_VALID_DEVICES = {"cpu", "cuda", "gpu"}
_VALID_DTYPES = {"float32", "float64"}
_VALID_REGISTRY_MODES = {"intersection", "union"}
_VALID_COVERAGE_MODES = {"basic", "full"}
VALID_SOLVER_TIERS: Final[tuple[str, ...]] = ("lp", "dual", "dual_alpha", "dual_alpha_eta")
CLIMB_SOLVER_TIER: Final[str] = VALID_SOLVER_TIERS[-1]
_CHILD_POLICIES: Final = get_args(get_type_hints(SearchOptions)["child_policy"])
_KFSB_REDUCTIONS: Final = get_args(get_type_hints(FrontierOptions)["kfsb_reduceop"])
# Descendant reuse of the root box's forward bounds (``bab.root_bounds_reuse``).
#
#   value          | root dict passed to children | split-derived refresh
#   ---------------|------------------------------|----------------------------
#   none           | no (children re-propagate)   | n/a
#   plain          | yes, untouched               | no
#   split_refresh  | yes                          | tf_forward.refresh_bounds +
#                  |                              | per_subproblem_refine
#   split_refresh_linear adds affine halfspaces when supported.
VALID_ROOT_BOUNDS_REUSE: Final[tuple[str, ...]] = (
    "none", "plain", "split_refresh", "split_refresh_linear",
)
VALID_CLIMB_CORE_SOURCES: Final[tuple[str, ...]] = ("replay", "mask", "mask+check")
VALID_CLIMB_RELATIONS: Final[tuple[str, ...]] = ("off", "cores", "cores+bound")
VALID_CLIMB_MERGE_GUARDS: Final[tuple[str, ...]] = ("undo", "revision")
VALID_CLIMB_FOLDS: Final[tuple[str, ...]] = ("off", "columns")
VNNCOMP_CLIMB_PRESETS: Final[tuple[str, ...]] = ("climb_plain", "climb_tensor")
# BaB subproblem-pool selection strategies (``--bab-bounding``).
#
#   value                | pool class          | order function                       | --bab-top-k | reference
#   ---------------------|---------------------|--------------------------------------|-------------|----------
#   depth_bound_blend    | TopKBounding        | DepthLowerBoundOrder (depth+urgency) | honoured    | default
#   greedy               | TopKBounding        | GreedyOrder (best-first on |lb|)     | honoured    | Oliva-Greedy, ECOOP 2025
#   annealed             | TopKBounding        | SAOrder (Gumbel, cooling_rate**step) | honoured    | Oliva-SA, ECOOP 2025
#   diverse_split_signs  | DiverseTopKBounding | any order + split-sign repulsion     | honoured    | PR #106
#   random               | RandomBounding      | none (uniform sampling)              | ValueError  | baseline
#   mcts                 | MCTSBounding        | DepthLowerBoundOrder (pinned)        | ValueError  | docs/design/mcts_bab.md
#
# The first four share the TopKBounding pool and therefore honour ``top_k``;
# ``random`` and ``mcts`` do not rank by an order function, so passing
# ``top_k`` with them is a configuration error rather than a silent no-op.
VALID_BOUNDINGS: Final[tuple[str, ...]] = (
    "depth_bound_blend",
    "greedy",
    "annealed",
    "diverse_split_signs",
    "random",
    "mcts",
)
TOP_K_BOUNDINGS: Final[tuple[str, ...]] = VALID_BOUNDINGS[:4]
NEURON_BRANCHING_METHODS: Final[tuple[str, ...]] = (
    "babsr",
    "fsb",
    "kfsb",
    "gain",
    "witness_residual",
)
TOP_K_INCOMPATIBLE_BOUNDINGS: Final[tuple[str, ...]] = VALID_BOUNDINGS[4:]


def _load_yaml(path: Path) -> dict[str, Any]:
    with open(path) as handle:
        return yaml.safe_load(handle) or {}


_PIPELINE_YAML_MISSING: Final[str] = "Pipeline config not found: {path}\nExpected: act/config/pipeline.yaml"


def _read_config_yaml(
    config_path: str | Path | None,
    default_path: Path,
    missing: str,
) -> dict[str, Any]:
    """Read a config YAML, ``default_path`` when no path is given.

    Raises:
        FileNotFoundError: ``missing`` formatted with the resolved ``path``.
    """
    path = Path(config_path) if config_path else default_path
    if not path.exists():
        raise FileNotFoundError(missing.format(path=path))
    return _load_yaml(path)


BERT_METHOD_TIERS: Final[dict[str, str]] = {
    "planar": "dual",
    "rule": "dual",
    "alpha": "dual_alpha",
    "ibp": "dual",
    "discrete": "dual",
}
VALID_BERT_METHODS: Final[tuple[str, ...]] = tuple(BERT_METHOD_TIERS)


def normalize_bert_method(method: str) -> str:
    """Normalize a public BERT method name."""
    key = method.strip().lower().replace("-", "_")
    if key not in BERT_METHOD_TIERS:
        valid = ", ".join(name.replace("_", "-") for name in VALID_BERT_METHODS)
        raise ConfigError(f"Invalid bert method {method!r}; expected one of: {valid}")
    return key


def select_bert_method(method: str) -> tuple[str, str]:
    """Resolve a user-facing SST/Yelp method into ACT back-end settings."""
    normalized = normalize_bert_method(method)
    return normalized, BERT_METHOD_TIERS[normalized]


# ---------------------------------------------------------------------------
# BaBConfig — Branch-and-Bound algorithm parameters
# ---------------------------------------------------------------------------


# Direct prerequisites. Validate the chain before allocating solver state.
SEARCH_DEPENDENCIES: Final = {
    "pattern_pivot": ("phase_lp",),
    "column_cuts": ("substitute",),
    "climb_lift_rows": ("climb_by_row", "column_cuts"),
    "shifted_cuts": ("column_cuts",),
    "expand_cuts": ("column_cuts",),
    "reuse_dual": ("expand_cuts",),
    "bias_columns": ("expand_cuts",),
    "replay_prices": ("reuse_dual",),
    "full_columns": ("replay_prices",),
    "lane_columns": ("replay_prices",),
}


@dataclass
class BaBConfig(
    SearchOptions, ProbeOptions, BatchOptions, RefinementOptions,
    ClimbOptions, TerminalOptions, FrontierOptions,
):
    """Flat runtime and serialization API for the typed BaB sections.

    Dataclasses collect fields in reverse base-class order. This keeps the
    original constructor, field order, CLI metadata and pickle path intact.
    New profiles can use BaBSections and validate once after combining them.
    """

    @classmethod
    def from_sections(cls, sections: BaBSections) -> BaBConfig:
        """Combine independent sets of options and validate their dependencies."""
        values = {}
        for group in fields(BaBSections):
            section = getattr(sections, group.name)
            if type(section) is not group.default_factory:
                raise ConfigError(f"Invalid BaB section {group.name!r}")
            declared = {item.name for item in fields(section)}
            extra = vars(section).keys() - declared
            if extra:
                names = ", ".join(sorted(extra))
                raise ConfigError(f"Unknown option(s) in BaB section {group.name!r}: {names}")
            values.update(vars(section))
        return cls(**values)

    def to_sections(self) -> BaBSections:
        """Return a detached profile for editing without changing an active run."""
        sections = BaBSections()
        for group in fields(sections):
            section = getattr(sections, group.name)
            for option in fields(section):
                setattr(section, option.name, getattr(self, option.name))
        return sections

    def apply_allocator_limit(self, allocator_bytes: int | None) -> None:
        """Adapt this run's wave and refinement budgets to an installed CUDA ceiling.

        This applies equally to a user ceiling and an automatic shared-memory
        ceiling. Reserve at most one sixty-fourth for each refinement tensor
        with a one-MiB minimum chunk. Retain any smaller explicit chunk size.
        """
        if allocator_bytes is None:
            return
        self.auto_batch_floor = CAPPED_AUTO_BATCH_FLOOR
        if self.frontier_mem_safety == 0:
            self.frontier_mem_safety = CAPPED_FRONTIER_MEM_SAFETY
        refine_cap = max(1, allocator_bytes // (64 * 2**20))
        self.intermediate_refine_max_tensor_mib = min(
            self.intermediate_refine_max_tensor_mib or refine_cap, refine_cap)

    def __post_init__(self) -> None:
        self.validate()
        if self.method is not None:
            self.method, solver_tier = select_bert_method(self.method)
            if self.solver_tier == "lp":
                self.solver_tier = solver_tier

    def validate(self) -> None:
        """Recheck mutable options before search, preserving the first error reported."""
        self._validate_search_dependencies()
        self._validate_solver_and_branching()
        self._validate_climb_modes()
        self._validate_resource_limits()
        self._validate_climb_budgets()
        self._validate_iteration_budgets()
        if self.top_k > 0 and self.bounding in TOP_K_INCOMPATIBLE_BOUNDINGS:
            raise ConfigError(
                f"top_k={self.top_k} is not supported by bounding={self.bounding!r}; "
                f"it applies only to the order-ranked pools {TOP_K_BOUNDINGS}"
            )

    def _validate_search_dependencies(self) -> None:
        if self.child_policy not in _CHILD_POLICIES:
            raise ConfigError("unknown child policy")
        if type(self.substitution_candidates) is not int or self.substitution_candidates < 1:
            raise ConfigError("substitution_candidates must be a positive integer")
        if self.requires_optimized_search():
            if (self.solver_tier != CLIMB_SOLVER_TIER or self.root_bounds_reuse == "none"
                    or self.climb_enabled or self.climb_tensor_frontier):
                raise ConfigError("experimental search requires dual_alpha_eta, root reuse and no global CLIMB")
        if (self.kfsb_top2 or self.kfsb_compact or self.climb_probes) and self.branching_method != "kfsb":
            raise ConfigError("probe options require kfsb branching")
        if self.climb_by_row and not self.spec_row_lanes:
            raise ConfigError("row-local CLIMB requires spec_row_lanes")
        if self.climb_by_row and (self.bounding not in TOP_K_BOUNDINGS
                                  or self.branching_method not in NEURON_BRANCHING_METHODS
                                  or self.per_subproblem_refine != NO_REFINEMENT_MODE):
            raise ConfigError("row-local CLIMB requires a top-k pool, neuron branching and no per-node refinement")
        for option, required in SEARCH_DEPENDENCIES.items():
            if getattr(self, option):
                for parent in required:
                    if not getattr(self, parent):
                        raise ConfigError(f"{option} requires {parent}")

    def _validate_solver_and_branching(self) -> None:
        if (isinstance(self.kfsb_candidates, bool)
                or not isinstance(self.kfsb_candidates, int) or self.kfsb_candidates < 1):
            raise ConfigError("kfsb_candidates must be a positive integer")
        if self.kfsb_reduceop not in _KFSB_REDUCTIONS:
            raise ConfigError("kfsb_reduceop must be max or min")
        if self.solver_tier not in VALID_SOLVER_TIERS:
            raise ConfigError(
                f"Invalid solver_tier {self.solver_tier!r}; expected {VALID_SOLVER_TIERS}"
            )
        if self.bounding not in VALID_BOUNDINGS:
            raise ConfigError(
                f"Invalid bounding {self.bounding!r}; expected {VALID_BOUNDINGS}"
            )
        if self.root_bounds_reuse not in VALID_ROOT_BOUNDS_REUSE:
            raise ConfigError(
                f"Invalid root_bounds_reuse {self.root_bounds_reuse!r}; "
                f"expected {VALID_ROOT_BOUNDS_REUSE}"
            )

    def _validate_climb_modes(self) -> None:
        if self.climb_core_source not in VALID_CLIMB_CORE_SOURCES:
            raise ConfigError(
                f"Invalid climb_core_source {self.climb_core_source!r}; "
                f"expected {VALID_CLIMB_CORE_SOURCES}"
            )
        if self.climb_relations not in VALID_CLIMB_RELATIONS:
            raise ConfigError(
                f"Invalid climb_relations {self.climb_relations!r}; "
                f"expected {VALID_CLIMB_RELATIONS}"
            )
        if (isinstance(self.climb_relation_pairs_cap, bool)
                or not isinstance(self.climb_relation_pairs_cap, int)
                or self.climb_relation_pairs_cap < 1):
            raise ConfigError("climb_relation_pairs_cap must be a positive integer")
        if self.climb_merge_guard not in VALID_CLIMB_MERGE_GUARDS:
            raise ConfigError(
                f"Invalid climb_merge_guard {self.climb_merge_guard!r}; "
                f"expected {VALID_CLIMB_MERGE_GUARDS}"
            )
        if self.climb_fold not in VALID_CLIMB_FOLDS:
            raise ConfigError(
                f"Invalid climb_fold {self.climb_fold!r}; expected {VALID_CLIMB_FOLDS}"
            )
        if (isinstance(self.climb_wave_blocks, bool) or not isinstance(self.climb_wave_blocks, int)
                or self.climb_wave_blocks < 1):
            raise ConfigError("climb_wave_blocks must be a positive integer")

    def _validate_resource_limits(self) -> None:
        if self.top_k < 0:
            raise ConfigError(f"top_k must be non-negative, got {self.top_k}")
        if not math.isfinite(self.frontier_mem_safety) or not 0.0 <= self.frontier_mem_safety <= 1.0:
            raise ConfigError("frontier_mem_safety must be finite and in [0, 1]")
        if self.frontier_lane_window < 0:
            raise ConfigError(
                f"frontier_lane_window must be non-negative, got {self.frontier_lane_window}"
            )
        if self.spec_row_lanes and (self.climb_enabled or self.climb_tensor_frontier):
            raise ConfigError(
                "spec_row_lanes requires climb_enabled and climb_tensor_frontier off: "
                "a CLIMB core proved for one spec row does not hold for another"
            )
        if (not math.isfinite(self.intermediate_refine_max_tensor_mib)
                or self.intermediate_refine_max_tensor_mib < 0.0):
            raise ConfigError("intermediate_refine_max_tensor_mib must be finite and non-negative")
        for name in ("milp_max_variables", "milp_max_constraints"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ConfigError(f"{name} must be a positive integer")
        if not math.isfinite(self.milp_timeout) or self.milp_timeout <= 0.0:
            raise ConfigError("milp_timeout must be finite and positive")

    def _validate_climb_budgets(self) -> None:
        if not math.isfinite(self.climb_theta) or not 0.0 <= self.climb_theta <= 1.0:
            raise ConfigError("climb_theta must be finite and in [0, 1]")
        if not math.isfinite(self.climb_delta_abs) or self.climb_delta_abs < 0.0:
            raise ConfigError("climb_delta_abs must be finite and non-negative")
        if not math.isfinite(self.climb_delta_rel) or self.climb_delta_rel < 0.0:
            raise ConfigError("climb_delta_rel must be finite and non-negative")
        if self.climb_recheck_k < 0:
            raise ConfigError("climb_recheck_k must be non-negative")
        if not 0.0 <= self.climb_merge_min_proof_rate <= 1.0:
            raise ConfigError("climb_merge_min_proof_rate must be in [0, 1]")
        if self.climb_max_cores < 1:
            raise ConfigError("climb_max_cores must be positive")
        if self.climb_propagate_core_chunk < 1:
            raise ConfigError("climb_propagate_core_chunk must be positive")

    def _validate_iteration_budgets(self) -> None:
        if (
            not math.isfinite(self.presolve_time_fraction)
            or not 0.0 <= self.presolve_time_fraction <= 1.0
        ):
            raise ConfigError(
                "presolve_time_fraction must be finite and in [0, 1], got "
                f"{self.presolve_time_fraction}"
            )
        if self.child_n_iters < 0:
            raise ConfigError(
                f"child_n_iters must be non-negative, got {self.child_n_iters}"
            )
        if self.root_warm_n_iters < 0:
            raise ConfigError(
                f"root_warm_n_iters must be non-negative, got {self.root_warm_n_iters}"
            )
        if self.intermediate_refine_iters < 0:
            raise ConfigError(
                f"intermediate_refine_iters must be non-negative, got {self.intermediate_refine_iters}"
            )


def _validate_bab_presets(
    raw_presets: Any,
    config_path: Path,
) -> dict[str, dict[str, Any]]:
    """Validate and copy named sparse ``BaBConfig`` presets."""
    if raw_presets is None:
        return {}
    if not isinstance(raw_presets, dict):
        raise ConfigError(f"bab_presets in {config_path} must be a YAML mapping")

    valid_keys = {fld.name for fld in fields(BaBConfig)}
    presets: dict[str, dict[str, Any]] = {}
    for name, values in raw_presets.items():
        if not isinstance(name, str) or not isinstance(values, dict):
            raise ConfigError(
                f"BaB preset {name!r} in {config_path} must be a YAML mapping"
            )
        unknown = set(values) - valid_keys
        if unknown:
            names = ", ".join(sorted(unknown))
            raise ConfigError(
                f"Unknown BaB preset key(s) in {config_path} preset {name!r}: {names}"
            )
        copied = deepcopy(values)
        BaBConfig(**copied)
        presets[name] = copied
    return presets


def load_bab_presets(
    config_path: str | Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Load and validate named BaB presets from a backend YAML file."""
    path = Path(config_path) if config_path else _BACKEND_YAML
    if not path.exists():
        raise FileNotFoundError(f"Backend config not found: {path}")
    return _validate_bab_presets(_load_yaml(path).get("bab_presets"), path)


def _select_bab_preset(
    name: str,
    presets: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    if name not in presets:
        available = ", ".join(sorted(presets)) or "(none)"
        raise ConfigError(
            f"Unknown BaB preset {name!r}; available presets: {available}"
        )
    return deepcopy(presets[name])


def load_bab_preset(
    name: str,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load one named BaB preset, listing available names on failure."""
    return _select_bab_preset(name, load_bab_presets(config_path))


# ---------------------------------------------------------------------------
# GenerationConfig — network generation (net_factory) parameters
# ---------------------------------------------------------------------------

@dataclass
class GenerationConfig:
    """Configuration for network generation via ``NetFactory``.

    Controls network generation knobs and the architecture-sampling DSL loaded
    from ``act/config/gen_act_net.yaml``.
    """

    output_dir: str = "act/back_end/examples/nets"
    num_instances: int = 15
    base_seed: int = 42
    name_prefix: str = "cfg_seed"
    tf_targets: list[str] | None = None
    registry_mode: str = "intersection"
    coverage_mode: str = "basic"
    coverage_max_attempts: int = 1000
    coverage_report: bool = True
    write_manifest: bool = True

    net_factory: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.registry_mode not in _VALID_REGISTRY_MODES:
            raise ConfigError(
                f"Invalid registry_mode {self.registry_mode!r}; "
                f"expected one of {_VALID_REGISTRY_MODES}"
            )
        if self.coverage_mode not in _VALID_COVERAGE_MODES:
            raise ConfigError(
                f"Invalid coverage_mode {self.coverage_mode!r}; "
                f"expected one of {_VALID_COVERAGE_MODES}"
            )

@dataclass
class HybridZConfig:
    timeout: float | None = None
    tolerance: float = 1e-7
    max_input_dim: int = 1024
    sigmoid_segments: int = 2
    fuse_sigmoid_affine: bool = False


@dataclass
class GurobiConfig:
    time_limit: float | None = None
    mip_gap: float = 1e-4
    threads: int = 0
    output_flag: int = 0


@dataclass
class DualConfig:
    n_iters: int = 50
    """Number of Adam iterations for α/η optimization in BaB dual tiers."""

    lr_alpha: float = 0.1
    """Adam learning rate for α (slope) variables."""

    lr_beta: float = 0.1
    """Adam learning rate for η (split-constraint KKT multipliers)."""

    lr_decay: float = 0.98
    """Multiplicative learning-rate decay applied each Adam iteration."""

    stagnation_patience: int = 0
    """Stop after this many non-improving iterations; zero disables stopping."""

    stagnation_tol: float = 1e-5
    """Minimum bound improvement that resets the stagnation counter."""

    stop_when_verified: bool = False
    """Stop once every lane is certified."""
    cuda_graph: bool = False
    """Allow CUDA graph replay during dual iterations."""

    max_time: float = 0.0
    """Optimization time limit in seconds; zero disables the limit."""

    per_class_alpha: bool = True
    """Allocate separate α tensors per output class rather than sharing one α."""

    incremental_start_enabled: bool = True
    """Reuse α/η tensors from the parent subproblem as the child initialization."""

    fast_kernels: bool = False
    """One-call Conv2D backward and the fused ReLU relaxation in BaB bound passes
    (``act.back_end.dual_tf.kernels``); off keeps the reference kernels."""

    interval_conv: bool = False
    """Triton Conv2D and supported ConvTranspose2D forward enclosures on CUDA.
    Transposed windows accumulate both signed tracks and error scales in FP64."""

    forward_lin_max_perturbed: int = 100
    """Cap on the number of perturbed input dims for which the forward pass
    keeps an explicit linear bound; above it, interval-only."""

    def __post_init__(self) -> None:
        for name in ("stagnation_patience", "stagnation_tol", "max_time"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ConfigError(f"{name} must be finite and non-negative, got {value}")
        if self.forward_lin_max_perturbed < 0:
            raise ConfigError(
                "forward_lin_max_perturbed must be non-negative, got "
                f"{self.forward_lin_max_perturbed}"
            )


@dataclass
class TorchLPConfig:
    rho_eq: float = 10.0
    rho_ineq: float = 10.0
    max_iter: int = 2000
    tol_feas: float = 1e-4
    lr: float = 1e-2
    beta1: float = 0.9
    beta2: float = 0.999
    weight_decay: float = 0.0
    large_n_threshold: int = 20000
    large_n_max_iter: int = 800
    large_n_tol: float = 1e-3
    stagnation_patience: int = 300
    stagnation_tol: float = 1e-5
    feas_check_stride: int = 5


_BACKEND_SUBCONFIGS: Final[dict[str, tuple[type[Any], str]]] = {
    "bab": (BaBConfig, "bab_"),
    "generation": (GenerationConfig, "gen_"),
    "hybridz": (HybridZConfig, "hybridz_"),
    "gurobi": (GurobiConfig, "gurobi_"),
    "torchlp": (TorchLPConfig, "torchlp_"),
    "dual": (DualConfig, "dual_"),
}
_BACKEND_SUBCONFIG_PREFIX: Final[dict[str, str]] = {
    name: prefix for name, (_, prefix) in _BACKEND_SUBCONFIGS.items()
}


def generation_overrides(path: str | Path) -> dict[str, Any]:
    """Load generation YAML below CLI and environment overrides."""
    try:
        values = _load_yaml(Path(path))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"Cannot load generation config {path}: {exc}") from exc
    names = {f.name for f in fields(GenerationConfig)}
    if not isinstance(values, dict) or values.keys() - names:
        raise ConfigError(f"Expected gen_act_net.yaml fields in {path}")
    if "net_factory" in values:
        factory = values["net_factory"]
        if not isinstance(factory, dict) or not isinstance(factory.get("common"), dict):
            raise ConfigError(f"Expected a net_factory.common mapping in {path}")
    prefix = _BACKEND_SUBCONFIG_PREFIX["generation"]
    return {prefix + name: value for name, value in values.items()}


# ---------------------------------------------------------------------------
# BackendConfig — unified back-end configuration
# ---------------------------------------------------------------------------


@dataclass
class BackendConfig:
    """Unified configuration for the ACT back-end.

    Covers runtime selectors (solver / device / dtype), verification timeout,
    and nested BaB settings.  The canonical source is ``act/config/backend.yaml``;
    CLI flags and environment variables override it at load time.

    Construction::

        BackendConfig()                     # programmatic defaults
        BackendConfig.from_yaml()           # load from default YAML
        BackendConfig.from_yaml(path, **kw) # custom YAML + overrides
    """

    solver: str = "auto"
    device: str = "cpu"
    dtype: str = "float64"
    verbose: bool = False
    timeout: float = 300.0

    bab_preset: str | None = None

    bab_enabled: bool = False
    bab: BaBConfig = field(default_factory=BaBConfig)

    # -- batched-API knobs (C11) --------------------------------------------
    lp_enabled: bool = True
    """Enable the LP-batched tier (tier 2) in the 3-tier cascade.

    Set to False to skip verify_lp_batched and fall through directly to BaB.
    Must be False when solver='gurobi' (Gurobi solve_batch is N=1 only;
    see commit af797ff / C6).
    """

    bab_max_batch_size: int | str = 8
    """Maximum K for BaB sub-problem batching (tier 3).

    BaB dispatches up to K sub-problems per solve_batch call.  Set to 1 to
    disable batching inside BaB (equivalent to the legacy sequential loop).
    "auto" chooses K from the existing adaptive batch policy.
    Must be 1 when solver='gurobi' (same N=1 restriction as lp_enabled).
    """

    generation: GenerationConfig = field(default_factory=GenerationConfig)
    hybridz: HybridZConfig = field(default_factory=HybridZConfig)
    gurobi: GurobiConfig = field(default_factory=GurobiConfig)
    torchlp: TorchLPConfig = field(default_factory=TorchLPConfig)
    dual: DualConfig = field(default_factory=DualConfig)

    method: str | None = None

    # -- validation ---------------------------------------------------------

    def __post_init__(self) -> None:
        if self.solver not in _VALID_SOLVERS:
            raise ConfigError(
                f"Invalid solver {self.solver!r}; expected one of {_VALID_SOLVERS}"
            )
        if self.bab_max_batch_size != "auto" and (
            isinstance(self.bab_max_batch_size, bool)
            or not isinstance(self.bab_max_batch_size, int)
            or self.bab_max_batch_size < 1
        ):
            raise ConfigError("bab_max_batch_size must be a positive integer or 'auto'")
        if self.device not in _VALID_DEVICES:
            raise ConfigError(
                f"Invalid device {self.device!r}; expected one of {_VALID_DEVICES}"
            )
        if self.dtype not in _VALID_DTYPES:
            raise ConfigError(
                f"Invalid dtype {self.dtype!r}; expected one of {_VALID_DTYPES}"
            )
        if self.method is not None:
            self.method, solver_tier = select_bert_method(self.method)
            self.bab.method = self.method
            self.bab.solver_tier = solver_tier
        # Gurobi solve_batch is restricted to N=1 (commit af797ff / C6).
        # Fail loud at config-load time rather than at the first batched call.
        if self.solver == "gurobi":
            if self.lp_enabled:
                raise ConfigError(
                    "BackendConfig: solver='gurobi' is incompatible with "
                    "lp_enabled=True.  GurobiSolver.solve_batch raises for N>1 "
                    "(Gurobi does not expose a truly parallel multi-LP API for "
                    "varying constraint matrices; see commit af797ff).  "
                    "Either set lp_enabled=False or switch to solver='torchlp'."
                )
            if self.bab_max_batch_size != 1:
                raise ConfigError(
                    f"BackendConfig: solver='gurobi' is incompatible with "
                    f"bab_max_batch_size={self.bab_max_batch_size!r}; expected 1.  "
                    f"GurobiSolver.solve_batch raises for N>1.  "
                    f"Either set bab_max_batch_size=1 or switch to solver='torchlp'."
                )

    # -- YAML I/O -----------------------------------------------------------

    @classmethod
    def from_yaml(
        cls,
        config_path: str | Path | None = None,
        **overrides,
    ) -> BackendConfig:
        """Load backend YAML and apply keyword overrides.

        YAML layout::

            backend:
              solver: "torchlp"
              ...
              bab:
                enabled: true
                ...
            generation settings are loaded from act/config/gen_act_net.yaml

        Override naming:
          - ``bab_<field>`` → ``BaBConfig.<field>``
          - ``gen_<field>`` → ``GenerationConfig.<field>``
          - ``hybridz_<field>`` → ``HybridZConfig.<field>``
          - ``gurobi_<field>`` → ``GurobiConfig.<field>``
          - ``torchlp_<field>`` → ``TorchLPConfig.<field>``
          - ``dual_<field>`` → ``DualConfig.<field>``
          - ``bab_enabled`` → top-level ``bab_enabled``
        """
        raw = _read_config_yaml(config_path, _BACKEND_YAML, "Backend config not found: {path}")
        # Named presets always come from the canonical file, even when a run
        # supplies its own backend settings. Reuse the document on the common path.
        bab_presets = (
            load_bab_presets() if config_path
            else _validate_bab_presets(raw.get("bab_presets"), _BACKEND_YAML)
        )
        top = raw.get("backend", {})
        sections = {}
        for name in _BACKEND_SUBCONFIGS:
            if name == "generation":
                sections[name] = _load_yaml(_NETGEN_YAML) if _NETGEN_YAML.exists() else {}
            else:
                sections[name] = top.pop(name, {})
        enabled = sections["bab"].pop("enabled", None)
        if enabled is not None:
            top["bab_enabled"] = enabled

        subconfigs = {}
        for name, (kind, prefix) in _BACKEND_SUBCONFIGS.items():
            explicit = _strip_prefixed_overrides(overrides, prefix, include_none=True)
            subconfigs[name] = kind(**_merge_dataclass_fields(kind, sections[name], explicit))

        # Keep top-level names such as bab_enabled and bab_max_batch_size.
        # A caller cannot bypass validation by supplying an entire subsection.
        values = _merge_dataclass_fields(cls, top, overrides)
        values.update(subconfigs)
        config = cls(**values)
        if config.bab_preset is not None:
            _select_bab_preset(config.bab_preset, bab_presets)
        return config

    def bab_preset_values(self, name: str) -> dict[str, Any]:
        """Return a validated named preset from the canonical backend YAML."""
        return load_bab_preset(name)


def build_vnncomp_bab_config(
    config_label: str,
    *,
    llm_backend: str = "mock",
    llm_decisions: str = "split,frontier,refine,input_split",
    llm_timeout: float = 30.0,
    llm_model: str = "",
    llm_cadence: int = 1,
    llm_neuron_topk: int = 0,
    llm_log: bool = False,
    multi_split_levels: int = 4,
    max_depth: int = 1_000_000,
    max_nodes: int = 1_000_000_000,
    solver_tier: str = "dual_alpha_eta",
    dual_n_iters: int = 100,
) -> tuple[BaBConfig, DualConfig]:
    """BaBConfig for real VNNLIB instances (the VNN-COMP runner profile):
    ``fsb``/``babsr`` keep single-neuron splits, ``gain``/``gain+llm`` use joint-split
    depth, ``climb_plain`` and ``climb_tensor`` apply that backend preset over ``babsr``
    (keeping the requested solver tier), and only ``gain+llm`` enables the LLM probe."""
    branching_method = (
        "babsr" if config_label in VNNCOMP_CLIMB_PRESETS
        else config_label if config_label in ("fsb", "babsr") else "gain"
    )
    profile = BaBSections(
        frontier=FrontierOptions(
            branching_method=branching_method,
            bounding="depth_bound_blend",
            frontier_cap=25000,
            max_depth=max_depth,
            max_nodes=max_nodes,
        ),
        terminal=TerminalOptions(solver_tier=solver_tier),
        refinement=RefinementOptions(root_bounds_reuse="split_refresh", intermediate_refine="all"),
        batch=BatchOptions(multi_split_levels=max(1, int(multi_split_levels))),
    )
    dual_cfg = DualConfig(
        n_iters=dual_n_iters,
        lr_alpha=0.25,
        lr_beta=0.1,
        lr_decay=0.98,
        incremental_start_enabled=True,
        per_class_alpha=True,
    )
    if config_label == "gain+llm":
        profile.probe = ProbeOptions(
            llm_probe_enabled=True,
            llm_probe_backend=llm_backend,
            llm_probe_decisions=llm_decisions,
            llm_probe_timeout=llm_timeout,
            llm_probe_cadence=llm_cadence,
            llm_probe_neuron_topk=llm_neuron_topk,
            llm_probe_log=llm_log,
        )
        if llm_model:
            profile.probe.llm_probe_model = llm_model

    cfg = BaBConfig.from_sections(profile)
    if config_label in VNNCOMP_CLIMB_PRESETS:
        preset = load_bab_preset(config_label)
        preset.pop("solver_tier", None)
        cfg = replace(cfg, **preset)
    return cfg, dual_cfg


# ---------------------------------------------------------------------------
# Pipeline configuration
# ---------------------------------------------------------------------------


FuzzingConfig = Any


@dataclass
class ValidationConfig:
    solvers: list[str]
    tf_modes: list[str]
    samples: int
    per_neuron_topk: int
    bounds_tolerance: str
    batch_sizes: list[int | None] | None


@dataclass
class PipelineConfig:
    fuzzing: FuzzingConfig
    bab: BaBConfig
    dual: DualConfig
    validation: ValidationConfig

    @classmethod
    def from_yaml(
        cls,
        config_path: str | Path | None = None,
        **overrides: Any,
    ) -> "PipelineConfig":
        yaml_data = _read_config_yaml(config_path, _PIPELINE_YAML, _PIPELINE_YAML_MISSING)
        FuzzingConfig = import_module("act.pipeline.fuzzing.actfuzzer").FuzzingConfig

        fuzz_overrides = _strip_prefixed_overrides(overrides, "fuzz_")
        bab_overrides = _strip_prefixed_overrides(overrides, "bab_")
        dual_overrides = _strip_prefixed_overrides(overrides, "dual_")
        val_overrides = _strip_prefixed_overrides(overrides, "val_")

        fuzzing = FuzzingConfig.from_mapping(
            yaml_data.get("fuzzing") or {}, **fuzz_overrides
        )
        verification_data = yaml_data.get("verification") or {}
        bab_data = verification_data.get("bab") or {}
        dual_data = verification_data.get("dual") or {}
        validation_data = yaml_data.get("validation") or {}

        bab = BaBConfig(**_merge_dataclass_fields(BaBConfig, bab_data, bab_overrides))
        dual = DualConfig(**_merge_dataclass_fields(DualConfig, dual_data, dual_overrides))
        validation = ValidationConfig(
            **_merge_dataclass_fields(ValidationConfig, validation_data, val_overrides)
        )
        return cls(fuzzing=fuzzing, bab=bab, dual=dual, validation=validation)


def _strip_prefixed_overrides(
    overrides: dict[str, Any], prefix: str, *, include_none: bool = False,
) -> dict[str, Any]:
    """Pipeline treats None as unspecified. Backend callers may explicitly clear values."""
    return {
        key[len(prefix):]: value
        for key, value in overrides.items()
        if key.startswith(prefix) and (include_none or value is not None)
    }


def _merge_dataclass_fields(
    dataclass_type: type,
    yaml_values: dict[str, Any],
    overrides: dict[str, Any],
) -> dict[str, Any]:
    valid_keys = {field.name for field in fields(dataclass_type)}
    merged = {key: value for key, value in yaml_values.items() if key in valid_keys}
    merged.update({key: value for key, value in overrides.items() if key in valid_keys})
    return merged


def read_fuzzing_section(config_path: str | Path | None = None) -> dict[str, Any]:
    """Read the ``fuzzing`` section of the pipeline YAML.

    config.py is the single reader of the config YAML files; FuzzingConfig (in
    act.pipeline.fuzzing.actfuzzer) routes its YAML access through here.
    """
    return _read_config_yaml(config_path, _PIPELINE_YAML, _PIPELINE_YAML_MISSING).get("fuzzing") or {}


# ---------------------------------------------------------------------------
# Front-end configuration loading
# ---------------------------------------------------------------------------


@dataclass
class FrontEndConfig:
    specs: dict[str, dict[str, Any]] = field(default_factory=dict)
    text_verification: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_yaml(
        cls,
        config_path: str | Path | None = None,
        **overrides: Any,
    ) -> "FrontEndConfig":
        raw = _read_config_yaml(config_path, _FRONTEND_YAML, "Front-end config not found: {path}")

        specs = deepcopy(raw.get("specs", {}))
        text_verification = deepcopy(raw.get("text_verification", {}))
        text_verification.update(
            {k: v for k, v in overrides.items() if k in text_verification and v is not None}
        )
        return cls(specs=specs, text_verification=text_verification)

    def spec_config(self, name: str | None) -> dict[str, Any]:
        key = name or "default"
        if key not in self.specs:
            raise KeyError(f"Unknown front-end spec config: {key}")
        return deepcopy(self.specs[key])
