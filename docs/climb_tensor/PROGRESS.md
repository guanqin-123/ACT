# CLIMB tensor progress

## Step 0 — Ground truth, presets, and counters

Added `climb_plain` (exact zero-cost deletion, no optional deletion probes,
complement bounds or steering) and `climb_tensor` (the same preset in Step 0).
No change to existing preset values, bound selection, branching, replay,
admission or early-stop policy. `climb_ab` records deterministic verdicts,
metadata and wave traces, with byte diagnostics stored separately. Added the
six-ReLU fixture and a scripted-order integration self-test.

### Strengthened A/B gate

The active baseline is `step0_ref2` / `step0_new2`; it supersedes the
count-only A/B gate below. Every wave records the incoming pool bounds, raw
evaluated bounds (before inheritance can mask a change), and effective bounds,
in pop order, plus the best and worst evaluated bounds. The post-wave
frontier minimum is recorded separately from the conservative full-domain
lower bound: the latter uses the root presolve value during search and the
certification threshold if the completed run proves it. The summary also
records the root value and the extrema across evaluated waves, so a presolve
exit still has numerical evidence. Floating-point values in the comparable
payload use `float.hex()`, including nested metadata values; timings and byte
counters remain outside the comparison. Missing keys remain informational.
The observation uses the BaB trace append boundary so the unchanged reference
checkout can supply numeric values, including on early counterexample waves.

The five seeds vary hidden width, depth, and the number of repeated pairs.
Seed 71 is an ordinary random MLP with no repeated pairs. The runner requires
every seed to branch and at least four distinct shapes under the same
`climb_plain` preset and threshold index 0.

| Seed | Wave shape `(popped, branched, proved)` |
|---|---|
| 11 | `(1,1,0) (2,0,2)` |
| 29 | `(1,1,0) (2,2,0) (4,0,4)` |
| 47 | `(1,1,0) (2,2,0) (4,4,0) (4,0,4) (4,0,4)` |
| 71 | `(1,1,0) (2,2,0) (4,2,2) (4,1,3) (2,1,1) (2,0,2)` |
| 113 | `(1,1,0) (2,2,0) (4,0,4)` |

Commands, from `/home/guanqin/Downloads/ACT`:

```bash
root=/home/guanqin/Downloads/ACT
ref="${root}-e5a2c18"
tmp=/tmp/ulw-climb-run.uDU8GZ
py=/home/guanqin/envs/act-py312/bin/python
ab="$root/.omo/climb-bench/ab"
env CUDA_VISIBLE_DEVICES= PYTHONPATH="$ref" TMPDIR="$tmp" PYTHONDONTWRITEBYTECODE=1 taskset -c 0-3 "$py" "$root/act/back_end/bab/climb_ab.py" --act-root "$ref" run --out "$ab/step0_ref2" --device cpu --dtype float64
env CUDA_VISIBLE_DEVICES= PYTHONPATH="$root" TMPDIR="$tmp" PYTHONDONTWRITEBYTECODE=1 taskset -c 0-3 "$py" -m act.back_end.bab.climb_ab run --out "$ab/step0_new2" --device cpu --dtype float64
env CUDA_VISIBLE_DEVICES= PYTHONPATH="$root" TMPDIR="$tmp" PYTHONDONTWRITEBYTECODE=1 taskset -c 0-3 "$py" -m act.back_end.bab.climb_ab compare "$ab/step0_ref2" "$ab/step0_new2"
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 bash "$tmp/ci_climb.sh" "$root" "$tmp/ci_step0_exact_final"
```

Both checkouts reported:

```text
Runs: 81; branching random MLP runs: 33
Distinct branching shapes: 4/5 (climb_plain, threshold 0)
```

Exact A/B output:

```text
B only: $.metadata.climb_adam_iterations
B only: $.metadata.climb_host_syncs
B only: $.metadata.climb_nu_pass_rows
B only: $.metadata.climb_replay_rows
B only: $.trace[].climb_adam_iterations
B only: $.trace[].climb_complement_row_passes
B only: $.trace[].climb_host_syncs
B only: $.trace[].climb_main_bound_row_passes
B only: $.trace[].climb_nu_pass_rows
B only: $.trace[].climb_recheck_row_passes
B only: $.trace[].climb_replay_rows
IDENTICAL
```

The CPU-only CI rerun finished with all eight checks passing:

```text
CI parity rc=0 4.2s
CI climb_selftest rc=0 10.2s
CI climb_mlp rc=0 177.1s
CI climb_mlp_nocoarsen rc=0 9.0s
CI reuse_climb rc=0 4.0s
CI reuse_climb_refined rc=0 3.9s
CI reuse_climb_split rc=0 3.9s
CI reuse_climb_split_lin rc=0 4.8s
CI_CLIMB_DONE
```

Each checkout recorded 317 waves and 822 evaluated rows, with 44 certified,
15 falsified, and 22 unknown runs. Worktree totals: 4,776 Adam iterations,
903 ν rows, 239 replay rows, 120 recheck rows, zero complement rows and CPU
host syncs, and 16,510,175 pool bytes copied.

Drift detection: copied one `step0_ref2` dump into two separate directories,
changed only the last hex mantissa digit of the first evaluated bound in the
second copy, and compared the directories:

```bash
env CUDA_VISIBLE_DEVICES= PYTHONPATH="$root" TMPDIR="$tmp" PYTHONDONTWRITEBYTECODE=1 taskset -c 0-3 "$py" -m act.back_end.bab.climb_ab compare "$tmp/climb-ab-proof-clean" "$tmp/climb-ab-proof-mutated"
```

```text
random_mlp_11__0__climb_plain.json: $.trace[0].evaluated_lower_bounds[0]: '-0x1.79fbee1477933p-1' != '-0x1.79fbee1477932p-1'
compare exit: 1
```

CUDA devices were hidden after the first A/B startup failed in a PyTorch
optimizer stream check before writing any records. The exact comparison was
not relaxed.

### Original gate evidence (before numeric trace and seed diversity)

Run from `/home/guanqin/Downloads/ACT`:

```bash
env PYTHONPATH=/home/guanqin/Downloads/ACT-e5a2c18 TMPDIR=/tmp/ulw-climb-run.uDU8GZ PYTHONDONTWRITEBYTECODE=1 taskset -c 0-3 /home/guanqin/envs/act-py312/bin/python /home/guanqin/Downloads/ACT/act/back_end/bab/climb_ab.py --act-root /home/guanqin/Downloads/ACT-e5a2c18 run --out /home/guanqin/Downloads/ACT/.omo/climb-bench/ab/step0_ref --device cpu --dtype float64
env PYTHONPATH=/home/guanqin/Downloads/ACT TMPDIR=/tmp/ulw-climb-run.uDU8GZ PYTHONDONTWRITEBYTECODE=1 taskset -c 0-3 /home/guanqin/envs/act-py312/bin/python -m act.back_end.bab.climb_ab run --out /home/guanqin/Downloads/ACT/.omo/climb-bench/ab/step0_new --device cpu --dtype float64
env PYTHONPATH=/home/guanqin/Downloads/ACT TMPDIR=/tmp/ulw-climb-run.uDU8GZ PYTHONDONTWRITEBYTECODE=1 taskset -c 0-3 /home/guanqin/envs/act-py312/bin/python -m act.back_end.bab.climb_ab compare /home/guanqin/Downloads/ACT/.omo/climb-bench/ab/step0_ref /home/guanqin/Downloads/ACT/.omo/climb-bench/ab/step0_new
```

```text
ACT checkout: /home/guanqin/Downloads/ACT-e5a2c18
Runs: 81; branching random MLP runs: 30
ACT checkout: /home/guanqin/Downloads/ACT
Runs: 81; branching random MLP runs: 30
B only: $.metadata.climb_adam_iterations
B only: $.metadata.climb_host_syncs
B only: $.metadata.climb_nu_pass_rows
B only: $.metadata.climb_replay_rows
B only: $.trace[].climb_adam_iterations
B only: $.trace[].climb_complement_row_passes
B only: $.trace[].climb_host_syncs
B only: $.trace[].climb_main_bound_row_passes
B only: $.trace[].climb_nu_pass_rows
B only: $.trace[].climb_recheck_row_passes
B only: $.trace[].climb_replay_rows
IDENTICAL
```

```bash
PYTHONDONTWRITEBYTECODE=1 bash /tmp/ulw-climb-run.uDU8GZ/ci_climb.sh /home/guanqin/Downloads/ACT /tmp/ulw-climb-run.uDU8GZ/ci_step0
```

```text
CI parity rc=0 3.7s
CI climb_selftest rc=0 8.9s
CI climb_mlp rc=0 46.4s
CI climb_mlp_nocoarsen rc=0 5.3s
CI reuse_climb rc=0 4.2s
CI reuse_climb_refined rc=0 4.1s
CI reuse_climb_split rc=0 4.0s
CI reuse_climb_split_lin rc=0 4.2s
CI_CLIMB_DONE
```

```bash
env PYTHONPATH=/home/guanqin/Downloads/ACT TMPDIR=/tmp/ulw-climb-run.uDU8GZ PYTHONDONTWRITEBYTECODE=1 taskset -c 0-3 /home/guanqin/envs/act-py312/bin/python -m act.back_end.bab.climb_running
```

```text
z1: ACT (-2.0, 2.0); section 8.1 (-2, 2)
z2: ACT (-2.0, 2.0); section 8.1 (-2, 2)
z3: ACT (-3.0, 1.0); section 8.1 (-3, 1)
z4: ACT (-1.0, 3.0); section 8.1 (-1, 3)
z5: ACT (-2.0, 2.0); section 8.1 (-2, 2)
z6: ACT (-1.0, 3.0); section 8.1 (-1, 3)
Root lb of f: ACT -1.5; section 8.1 -1.5
z6 first: CERTIFIED; main bound rows 7/7
z5 first: CERTIFIED; main bound rows 3/3
```

Self-test exit: 0. The intervals and objective bound are reported, not forced;
the self-test asserts the verdicts and plain-search row counts. The assertion
uses `y = -f <= 1e-6`; the displayed lower bound is for `f`, not threshold
slack. With the output coefficient changed from 3 to 4 in memory, the self-test
reported `FALSIFIED` and failed its verdict assertion. The relation, cache and
Fold expectations are not Step 0 checks.

### Original CPU float64 measurements (`step0_new`)

All three presets: 15 certified, 6 falsified, and 6 unknown each. Totals are
over three thresholds per net. Adam iterations count evaluated optimizer loop
iterations (including a terminating evaluation that need not apply an update),
not rows or calls to `optimizer.step`. Adam and ν metadata include root
presolve; wave deltas do not. The ν counter measures additional fixed branching
passes, including the refreshed branch-bounds path. Main, replay, recheck and
complement counts are in subproblem rows, not specification rows.

| Preset | Waves | Main rows | Adam iters | ν rows | Replay rows | Recheck rows | Complement rows | Host syncs | Pool bytes copied |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `climb_plain` | 84 | 198 | 1,332 | 225 | 45 | 6 | 0 | 0 | 5,381,783 |
| `climb_refined` | 84 | 198 | 1,332 | 225 | 43 | 41 | 0 | 0 | 5,377,251 |
| `climb` | 84 | 198 | 1,332 | 225 | 42 | 41 | 0 | 0 | 5,459,495 |
| All 81 runs | 252 | 594 | 3,996 | 675 | 130 | 88 | 0 | 0 | 16,218,529 |

Suite per-run medians in the same order: 2 waves, 3 main rows, 36 Adam
iterations, 4 ν rows, 2 replay rows, 0 recheck rows, 0 complement rows,
0 host syncs, 1,069 pool bytes. Largest pool write count in one wave: 904,524
bytes.

| Instance (all thresholds and presets) | Waves | Main rows | Adam iters | ν rows | Replay rows | Recheck rows | Pool bytes copied |
|---|---:|---:|---:|---:|---:|---:|---:|
| `random_mlp_11` | 15 | 21 | 288 | 30 | 12 | 8 | 6,921 |
| `random_mlp_29` | 15 | 21 | 288 | 30 | 12 | 8 | 6,921 |
| `random_mlp_47` | 15 | 21 | 288 | 30 | 12 | 8 | 6,921 |
| `random_mlp_71` | 15 | 21 | 288 | 30 | 12 | 8 | 6,921 |
| `random_mlp_113` | 15 | 21 | 288 | 30 | 12 | 8 | 6,921 |
| `mlp_plain_3x8_64x64_3962224133` | 72 | 216 | 972 | 225 | 0 | 0 | 4,429,926 |
| `layer_testing_climb_reuse` | 18 | 27 | 324 | 36 | 18 | 12 | 4,149 |
| `cnn2d_plain_4x1x8x8_32x8x16_4023708073` | 36 | 99 | 540 | 108 | 20 | 10 | 11,539,976 |
| `layer_testing_climb_running` | 51 | 147 | 720 | 156 | 32 | 26 | 209,873 |

Peak resident bytes/row, independently by field. Each observation divides
actual backing storage by resident rows; maxima need not be simultaneous.
Pool copy bytes are destination payloads from TopK gathers, pushes and
propagation writes, including replacement gathers. They exclude the root
push, allocator scratch, and physical DRAM traffic or host transfers.

| Field | Suite maximum | Six-ReLU example maximum |
|---|---:|---:|
| `lb` | 512 | 16 |
| `ub` | 512 | 16 |
| `depths` | 8 | 8 |
| `incremental_alpha` | 18,432 | 48 |
| `incremental_eta` | 512 | 48 |
| `split_signs` | 512 | 48 |
| `parent_margins` | 8 | 8 |
| `lower_bound` | 8 | 8 |
| `node_id` | 0 | 0 |
| `parent_id` | 0 | 0 |
| `decision_literals` | 64 | 48 |
| `warm_state_present` | 1 | 1 |
| `propagation_revision` | 8 | 8 |

Profiler labels: `climb::lift`, `climb::bound`, `climb::nu`, `climb::core`,
`climb::branch` (neuron child materialization), `climb::merge`, `climb::pool`.
The ν range nests inside the bound range. CUDA host syncs count events covered
by CUDA synchronization debug warnings, not all possible synchronizations;
the CPU path does not install synchronization tracking. If CUDA strict debug
mode is already active, it is left intact. GPU profiling was not run.

### Deviations and scope

- The previous A/B scripts and exact-fraction example were unavailable. This
  suite uses five fixed random MLP seeds, sample 0 of each serialized fixture,
  and section 8.1 as the running-example reference. The old checkout receives
  the same fixture definition and the same plain overrides, while its own ACT
  package executes the verification. The original fixture threshold is among
  the three tested per net.
- Preset parity and the prescribed CLIMB CI commands were run locally; no GPU,
  baseline campaign, commit, or changes to the reference tree were needed.
- Existing large engine files were kept intact to limit Step 0 to
  instrumentation; the new CLI, profiling state and example self-test are in
  separate modules.
