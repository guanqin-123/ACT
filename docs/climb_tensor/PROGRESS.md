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

## Step 1 — Column plan and int8 frontier slab

`climb_tensor_frontier` is off by default and enabled in `climb_tensor`.
Plain root-bound reuse, CLIMB, a neuron brancher and a TopK pool are required.
`frontier.py` plans unstable ReLU columns against the final root bounds,
stores one root box and compact per-slot state, and adapts selected rows to
the unchanged solver. `frontier_pool.py` preserves ranking, tie/input order
and TopK caps with slot indices; propagation updates phases and revisions in
place. `bab.py` wires the pool and compact child phases into the wave.
`frontier_memory.py` budgets slab allocation and rank scratch separately from
legacy pop copies. `climb.py`, `config.py` and `backend.yaml` validate and
configure the flag. `climb_ab.py` accepts a selected preset and overrides;
no-argument run selection remains the Step 0 suite.

### CPU float64 gates

```bash
root=/home/guanqin/Downloads/ACT
tmp=/tmp/ulw-climb-run.uDU8GZ
py=/home/guanqin/envs/act-py312/bin/python
ab="$root/.omo/climb-bench/ab"
cpu() {
  env CUDA_VISIBLE_DEVICES= PYTHONPATH="$root" TMPDIR="$tmp" PYTHONDONTWRITEBYTECODE=1 \
    taskset -c 0-3 "$py" "$@"
}
cpu -m act.back_end.bab.climb_ab run --out "$ab/step1_off" --config climb_plain --device cpu --dtype float64
cpu -m act.back_end.bab.climb_ab run --out "$ab/step1_on" --config climb_plain --set climb_tensor_frontier=true --device cpu --dtype float64
cpu -m act.back_end.bab.climb_ab compare "$ab/step1_off" "$ab/step1_on"
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 bash "$tmp/ci_climb.sh" "$root" "$tmp/ci_step1"
```

Each variant produced 27 runs, with 11 branching random MLP cases and four
distinct threshold-0 seed shapes. `compare`: **IDENTICAL**. The suite had
15 CERTIFIED, 5 FALSIFIED and 7 UNKNOWN outcomes. Each variant took 104 waves:
267 main bound rows, 1,572 Adam iterations, 294 ν rows, 78 replay rows,
6 recheck rows, zero complement rows and zero CPU CUDA host-sync events.
Lift scanned 175 rows, skipped 93, wrote 4 units and discharged 0 rows at
either hook. There were 75 core insertions; neither relation nor terminal
sources were enabled on this suite.

```text
CI parity rc=0
CI climb_selftest rc=0
CI climb_mlp rc=0
CI climb_mlp_nocoarsen rc=0
CI reuse_climb rc=0
CI reuse_climb_refined rc=0
CI reuse_climb_split rc=0
CI reuse_climb_split_lin rc=0
CI_CLIMB_DONE
```

Supplemental CPU checks: random MLP 71 at three thresholds with
`bounding=diverse_split_signs` and `top_k=2` also compared `IDENTICAL`.
`cpu "$tmp/check_step1_slots.py"` returned `SLOT_ROLLBACK_AND_CONVERSION_OK`
after a slot discharge, a phase write, rollback and lossless conversion to
the legacy pool.

| Fixture (three thresholds) | Waves | Main rows | Pool copy bytes off → on |
|---|---:|---:|---:|
| CI conv | 12 | 33 | 3,819,244 → 1,510,619 |
| CI reuse | 6 | 9 | 1,383 → 7,965 |
| Running example | 17 | 49 | 72,979 → 103,949 |
| CI MLP | 24 | 72 | 1,476,642 → 484,224 |
| Random 11 | 5 | 7 | 1,475 → 5,647 |
| Random 29 | 7 | 15 | 6,051 → 17,367 |
| Random 47 | 9 | 23 | 15,675 → 31,283 |
| Random 71 | 17 | 44 | 67,534 → 80,386 |
| Random 113 | 7 | 15 | 8,955 → 18,927 |
| Total | 104 | 267 | 5,469,938 → 2,260,367 |

Median copy bytes/wave increased from 2,857 to 5,330; maximum fell from
863,402 to 210,580. Median copy bytes/run were 2,949 → 8,603. Small
frontiers can lose because padded dense storage charges all slab columns
up front; the two largest fixtures account for the total reduction.
Peak bytes per resident row by field, independently across fixtures:

| Field | Off | On |
|---|---:|---:|
| Input lower / upper (each) | 512 | 0 (shared) |
| Split signs | 512 | 960 |
| Alpha | 18,432 | 7,680 |
| Eta | 512 | 7,680 |
| Decisions | 64 | 72 |
| Depth / revision (each) | 8 | 4 |
| Lower bound / parent margin (each) | 8 | 8 |
| Warm-state presence | 1 | 1 |
| Live flag / free slot | — | 1 / 4 |
| Node and parent IDs | 0 | 0 |

Pool copy counts cover destination payloads, not physical traffic. Push and
pop move only incoming/selected **row payloads** instead of repacking the
remaining frontier; ranking and ordered slot metadata still scale with
frontier length. Legacy Lift adapters still visit all stale rows, potentially
all `N`, before `K` is chosen. Thus payload cost including those adapters is
`O(K + stale rows)`, not unconditionally `O(K)`; direct Lift is Step 2.

CPU profiler range totals for the three random-71 cases (milliseconds,
inclusive; ν nests under bound): bound 2,030 → 1,458, ν 89.6 → 60.4,
core 251.8 → 209.3, Lift 103.9 → 121.7, merge 0.62 → 0.47,
pool 28.2 → 40.3, branch 42.8 → 20.3. These are profiled ranges on shared
cores, not a throughput claim. The full-suite profile was stopped after
collection grew to about 8 GB; exactness was run without it.

### GPU 0 float32, TF32 off

```bash
nets=(mlp_plain_3x8_64x64_3962224133 cnn2d_plain_4x1x8x8_32x8x16_4023708073)
for i in 0 1; do
  for tag in off on; do
    flag=false; if [ "$tag" = on ]; then flag=true; fi
    env CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$root" TMPDIR="$tmp" PYTHONDONTWRITEBYTECODE=1 \
      taskset -c 0-3 "$py" "$tmp/measure_step1.py" gpu run \
      --out "$ab/step1_gpu_${tag}_${i}" --config climb_plain --device cuda --dtype float32 \
      --net "${nets[$i]}" --batch-size 1024 --set max_nodes=48 --set frontier_mem_safety=0.8 \
      --set "climb_tensor_frontier=$flag" > "$tmp/step1_gpu_${tag}_${i}.log" 2>&1
  done
done
```

All four runs exited 0. Verdicts, node counts and hex bound summaries
matched in all six paired cases. MLP: UNKNOWN at 48 nodes for every threshold.
Conv: CERTIFIED at 9, UNKNOWN at 48, CERTIFIED at 1.

| Fixture/path | Slab `N_cap` | Max estimated memory-only K | Max planned K | ACT peak allocated MiB | Device peak MiB | Mean GPU util | Mean W |
|---|---:|---:|---:|---:|---:|---:|---:|
| MLP off | — | 144,201 | 17 | 16.93 | 17,888 | 85.3% | 211.3 |
| MLP on | 49 | 147,897 | 17 | 16.94 | 17,888 | 66.4% | 166.7 |
| Conv off | — | 29,324 | 17 | 44.28 | 17,940 | 59.8% | 154.0 |
| Conv on | 49 | 29,173 | 17 | 44.28 | 17,956 | 46.6% | 141.5 |

The memory-only estimate is the maximum pre-relief
`(available - measured budget + common budget) // lane_bytes`, not an
attempted wave size. The common budget is the lowest observed in the
paired windows: 5,923,661,414 bytes for MLP and 5,902,899,609 for conv.
`N_cap` was bounded by the search limit, not that budget.
GPU CSV windows on December 10, 2026 were 23:28:47.477–23:28:58.884,
23:29:03.358–23:29:09.073, 23:29:11.932–23:29:17.933 and
23:29:21.493–23:29:29.751 local time, in table order (11, 5, 6, 8 samples).
Device memory, utilization and power are device-wide saturation signals;
they include unrelated GPU 0 activity. The ACT allocator peaks are
per-process. These short searches were work-limited, not memory-limited,
and do not demonstrate saturation or a larger achievable wave. No separate
sampler or kernel profiler was started.

### Scope and deviations

- Legacy merge, offload and unsupported warm payloads (e.g. mixed alpha
  cohorts or non-ReLU alpha trees) use the compatibility pool so neither
  domains nor optimizer state are silently discarded. Retirement and
  certification rules are unchanged. Dividing available headroom between
  slab and wave avoids reserving the entire budget in a non-reclaimable
  slab. No memory-pressure fallback fired on these GPU runs.
- The compact branch path covers the normal binary decision. Joint,
  presplit, terminal-fallback and progress-observed branch construction
  still use their existing child adapter before packing into free slots.
  No `DualSolver` changes. No commit.

## Step 1 fix — Memory-bounded slab growth

The initial slab is limited to four planned batches (or all root rows if
larger), the search limit and the current memory allowance. A compatible push
that would fill the slab doubles its capacity, or requests enough for the
whole push if larger. The budget must fit the full replacement alongside the
old allocation: half of unallocated CUDA budget (safety 1.0 when the wave
planner is disabled) or the existing host-memory allowance. When it cannot fit,
the pool follows its existing legacy conversion and memory-relief path.
Growth preserves resident slot indices, the order vector and reuse order.
Slab growth is included in memory-peak reporting, but not in the per-lane
solver calibration.

Decision storage is limited by both the configured depth and the padded
root-unstable width. The slab stores `int32` for codecs whose signed literal
IDs fit, and widens to `int64` at the existing batch boundary. A codec whose
IDs exceed `int32` retains `int64` storage.

### CPU float64 gate commands

```bash
root=/home/guanqin/Downloads/ACT-smoke
tmp=/tmp/ulw-climb-run.uDU8GZ
py=/home/guanqin/envs/act-py312/bin/python
ab=/home/guanqin/Downloads/ACT/.omo/climb-bench/ab
cd "$root"
export CUDA_VISIBLE_DEVICES= PYTHONPATH="$root" TMPDIR="$tmp" PYTHONDONTWRITEBYTECODE=1
cpu() { taskset -c 0-3 "$py" "$@"; }
climb_ab() { cpu -m act.back_end.bab.climb_ab "$@"; }

# (a)
cpu -u "$tmp/climb_resnet_smoke.py"
# (b)
climb_ab run --out "$ab/fix1_default" --device cpu --dtype float64
climb_ab compare "$ab/step0_ref2" "$ab/fix1_default"
# (c)
climb_ab run --out "$ab/fix1_off" --config climb_plain --device cpu --dtype float64
climb_ab run --out "$ab/fix1_on" --config climb_plain --set climb_tensor_frontier=true --device cpu --dtype float64
climb_ab compare "$ab/fix1_off" "$ab/fix1_on"
cpu "$tmp/climb_ab_tiny.py" run --out "$ab/fix1_tiny" --config climb_plain --set climb_tensor_frontier=true --device cpu --dtype float64
climb_ab compare "$ab/fix1_off" "$ab/fix1_tiny"
# (d)
bash "$tmp/ci_climb.sh" "$root" "$tmp/ci_fix1"

cpu "$tmp/check_fix1_slots.py"
```

Default presets versus `step0_ref2`: 81 paired runs, 30 branching random
MLP cases, and `IDENTICAL` on verdicts, exact bounds and search traces.

The CIFAR100 ResNet smoke command exited 0. Both configurations returned
`UNKNOWN` under the 60-second CPU budget (`climb_plain`: 61.3 s elapsed;
`climb_plain` with the slab: 64.7 s). Both recorded zero main-bound rows.
The slab initialized at 64 rows and peaked at 64, with zero growths and zero
overflows. The planner's estimate fell from **10,028,846 to 2,033,958
bytes/row**: decision storage went from 1,000,001 `int64` entries to 1,280
`int32` entries; the other per-row terms are unchanged. This was an
allocation smoke test, not a search-throughput measurement.

Both `climb_plain` comparisons printed `IDENTICAL`. Each arm ran 27 cases
and took 104 waves: 15 CERTIFIED, 5 FALSIFIED, and 7 UNKNOWN. One case
finished at root presolve without a slab. The remaining 26 started at 16
slots in automatic mode or one slot in tiny mode; both peaked at 25 slots
across the suite (the search limit in this gate). Automatic mode grew four
times across four cases. Tiny mode grew 55 times across 21 cases, with up
to five growths in one case. Neither mode overflowed. The tiny run overrides
only initial capacity; there is no new production configuration option.

The separate slot check forced growth between checkpoint and rollback and
forced the host budget below the next push's requirement:

```text
GROWTH_ROLLBACK_OK
BUDGET_OVERFLOW_ORDER_OK
```

CPU CLIMB CI exited 0:

```text
CI parity rc=0 4.7s
CI climb_selftest rc=0 14.4s
CI climb_mlp rc=0 187.5s
CI climb_mlp_nocoarsen rc=0 7.2s
CI reuse_climb rc=0 4.0s
CI reuse_climb_refined rc=0 3.8s
CI reuse_climb_split rc=0 3.8s
CI reuse_climb_split_lin rc=0 3.8s
CI_CLIMB_DONE
```

## Step 2 — Lift directly on the slab

`climb_tensor_lift` is off by default, requires `climb_tensor_frontier`,
and is enabled in `climb_tensor`. `frontier_lift.py` mirrors the canonical
core antichain as int8 columns and lengths, refreshing on a library revision
change at a Lift boundary. It matches pending slab phases and the compact
active wave together, accumulating chunk votes before each write. A round
can fill only zeros; two opposed votes on an open column discharge the row.
`frontier_pool.py` shares ordered slot publication and rollback with the
compatibility path. `climb.py` dispatches both Lift hooks, preserves the merge
guard, and checks a chain, a direct discharge, an opposed-unit discharge,
and an already-closed row in the self-test. `config.py` and `backend.yaml`
wire the flag and preset. No changes to the solver, core admission, existing
presets, slab capacity, or decision width.

### CPU float64 gate (`e9b0512` base)

```bash
root=/home/guanqin/Downloads/ACT
tmp=/tmp/ulw-climb-run.uDU8GZ
py=/home/guanqin/envs/act-py312/bin/python
ab="$root/.omo/climb-bench/ab"
cpu() {
  env CUDA_VISIBLE_DEVICES= PYTHONPATH="$root" TMPDIR="$tmp" PYTHONDONTWRITEBYTECODE=1 \
    taskset -c 0-3 "$py" "$@"
}
cpu -m act.back_end.bab.climb_ab run --out "$ab/step2_e9_off" --config climb_plain --set climb_tensor_frontier=true --device cpu --dtype float64
cpu -m act.back_end.bab.climb_ab run --out "$ab/step2_e9_on" --config climb_plain --set climb_tensor_frontier=true --device cpu --dtype float64 --set climb_tensor_lift=true
cpu -m act.back_end.bab.climb_ab compare "$ab/step2_e9_off" "$ab/step2_e9_on"
cpu -m act.back_end.bab.climb_ab run --out "$ab/step2_e9_defaults" --device cpu --dtype float64
cpu -m act.back_end.bab.climb_ab compare "$ab/step0_ref2" "$ab/step2_e9_defaults"
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 bash "$tmp/ci_climb.sh" "$root" "$tmp/ci_step2"
```

- Slab off/on: 27 runs each, 11 branching random MLP cases and four distinct
  threshold-0 seed shapes. `IDENTICAL`, including hex lower bounds.
- Default suite: 81 runs, 33 branching random MLP cases and four distinct
  threshold-0 seed shapes. `IDENTICAL` to `step0_ref2`.
- All eight CI checks returned `rc=0`:

```text
CI parity rc=0 3.7s
CI climb_selftest rc=0 8.8s
CI climb_mlp rc=0 41.1s
CI climb_mlp_nocoarsen rc=0 5.1s
CI reuse_climb rc=0 3.9s
CI reuse_climb_refined rc=0 3.7s
CI reuse_climb_split rc=0 4.0s
CI reuse_climb_split_lin rc=0 3.7s
CI_CLIMB_DONE
```

- The direct Lift self-test failed at its survivor assertion when
  opposed-unit discharge was disabled in memory.

### CPU measurements

Both slab runs had 15 CERTIFIED, 5 FALSIFIED, and 7 UNKNOWN results. Neither
had a discharge in the A/B suite; the self-test exercises both ways to
discharge. The suite recorded 175 legacy-accounted scans, 93 skipped pending
rows, and 4 unit writes. It had 77 bound core sources (no forward-only,
terminal, or relation sources) and 75 canonical insertions. The CPU CUDA
host-sync counter was zero in every wave for both variants.

| Fixture (three thresholds) | Waves | Main / ν / replay / recheck / complement rows | Unit writes | Bound sources / insertions | Pool copy bytes off → on |
|---|---:|---:|---:|---:|---:|
| Random 11 | 5 | 7 / 10 / 4 / 0 / 0 | 0 | 4 / 4 | 5,503 → 5,503 |
| Random 29 | 7 | 15 / 18 / 8 / 0 / 0 | 0 | 8 / 8 | 16,935 → 16,935 |
| Random 47 | 9 | 23 / 26 / 12 / 0 / 0 | 0 | 12 / 12 | 30,563 → 30,095 |
| Random 71 | 17 | 44 / 47 / 21 / 0 / 0 | 0 | 21 / 21 | 78,730 → 70,976 |
| Random 113 | 7 | 15 / 18 / 8 / 0 / 0 | 0 | 8 / 8 | 18,495 → 18,495 |
| CI MLP | 24 | 72 / 75 / 0 / 0 / 0 | 0 | 0 / 0 | 586,512 → 586,512 |
| CI reuse | 6 | 9 / 12 / 6 / 0 / 0 | 0 | 6 / 6 | 7,749 → 7,749 |
| CI conv | 12 | 33 / 36 / 7 / 0 / 0 | 0 | 6 / 6 | 1,770,875 → 1,768,713 |
| Running example | 17 | 49 / 52 / 12 / 6 / 0 | 4 | 12 / 10 | 101,645 → 90,129 |
| **Total** | **104** | **267 / 294 / 78 / 6 / 0** | **4** | **77 / 75** | **2,617,007 → 2,595,107** |

Per-run medians: 3 waves, 7 / 8 / 2 / 0 / 0 bound rows by kind, 48 Adam
iterations (1,572 total), 2 bound core sources and 2 insertions, zero unit
writes and discharges, and zero CUDA host-sync events. Median copy bytes per
wave were 5,186 → 5,162. Counts track copied payload, not physical traffic.

Peak resident bytes per row by field (independent maxima, unchanged off/on):
S 960, alpha 7,680, eta 7,680, decisions 36, depth 4, rev 4, lower bound 8,
parent margin 8, free slot 4, live flag 1, warm flag 1, node/parent IDs 0.
The input box remains shared. The mirror adds one byte per padded column and
two bytes per core length on this suite; neither is a per-frontier-row cost.

Separate timing runs used thread CPU time over the `climb::` ranges
(`step2_timed_off` / `step2_timed_on` output and
`$tmp/measure_step2_{off,on}.log`). Values are inclusive milliseconds summed
over the three thresholds; ν is nested inside Bound. Direct publication now
falls under Lift rather than the pool range. These are phase timings, not
wall-clock throughput or GPU results.

| Fixture | Lift | Bound | ν | Core | Branch | Merge | Pool |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random 11 | 0 → 0 | 241 → 229 | 6.1 → 5.7 | 16 → 12 | 1.6 → 1.2 | 0 → 0 | 3.4 → 3.0 |
| Random 29 | 0 → 0 | 346 → 336 | 11.8 → 12.1 | 20 → 21 | 2.7 → 3.3 | 0 → 0 | 4.9 → 6.2 |
| Random 47 | 1.8 → 2.1 | 531 → 634 | 19.0 → 22.5 | 33 → 40 | 3.2 → 3.5 | 0 → 0 | 7.6 → 8.6 |
| Random 71 | 36.4 → 22.8 | 839 → 743 | 28.8 → 24.7 | 117 → 110 | 10.4 → 9.2 | 0.20 → 0.21 | 22.1 → 14.2 |
| Random 113 | 0 → 0 | 449 → 431 | 16.9 → 15.0 | 22 → 23 | 2.9 → 2.7 | 0 → 0 | 7.0 → 5.8 |
| CI MLP | 0 → 0 | 1,216 → 1,162 | 41.0 → 39.6 | 3.9 → 4.0 | 19.7 → 18.3 | 0 → 0 | 27.4 → 25.9 |
| CI reuse | 0 → 0 | 227 → 207 | 7.7 → 6.5 | 20 → 18 | 2.0 → 1.6 | 0 → 0 | 3.9 → 3.4 |
| CI conv | 3.7 → 3.4 | 1,208 → 1,215 | 45.5 → 51.9 | 46 → 46 | 9.0 → 8.0 | 0.02 → 0.03 | 15.0 → 13.9 |
| Running example | 63.7 → 31.6 | 1,025 → 1,031 | 36.7 → 39.5 | 92 → 104 | 9.8 → 9.1 | 0.31 → 0.30 | 29.5 → 17.9 |
| **Suite total** | **105.6 → 59.9** | **6,083 → 5,988** | **213 → 218** | **369 → 377** | **61.2 → 56.8** | **0.54 → 0.55** | **120.6 → 98.9** |
| Median per run | 0 → 0 | 166 → 145 | 5.7 → 5.2 | 8.4 → 6.4 | 1.29 → 1.30 | 0 → 0 | 2.35 → 2.53 |

Median Lift CPU time among the seven runs with Lift work was 11.4 → 8.5 ms.
The total reduction comes from avoiding pending-row materialization, the
literal union/repack, and repeated core densification. No gain in Bound
is attributed to this step.

### Deviations

- The CUDA closure loop has no intermediate device-to-host read. It uses
  device masks and a finite round bound: each core can force at most once
  per row, since the new sign permanently opposes that core. The CPU can
  exit early using its local mask, and compacts stale pending rows before
  multiplication. CUDA masks fresh rows but still includes them in the
  fixed-shape products. CUDA was not benchmarked.
- The implementation publishes once **per Lift hook**, not strictly once
  per BaB wave on CUDA. H1 must publish before host planning/pop, and H3
  can first determine its survivors after Bound has added cores. Both may
  discharge in one wave: with core `{+1,+2}`, a joint split can lose its
  `++` child at H1; a new core `{-1,-2}` can then discharge the `--` row
  at H3. Preserving exact planning and branching order leaves these as
  separate publication boundaries. The CPU gate does not verify a CUDA
  synchronization budget.
- Only the currently retained antichain is allocated in the mirror. In
  this wave schedule the library can replace or evict cores between hooks;
  there is no asynchronous core insertion during a closure. Core admission
  and provenance remain in the canonical library and existing counters.
  A converted compatibility pool still uses legacy Lift.

### Additional end-to-end check

`mlp_plain_3x8_64x64_3962224133` under `climb_plain` with the slab, 250
sub-problems, batch 16, depth 14, `DualConfig(n_iters=20)`, CPU float64,
Lift off vs on: same verdict (UNKNOWN at the node cap) and identical
non-timer metadata, including 58 inserted cores, 108 resolved cores and 80
covering resolutions. Neither variant discharged a row or wrote a unit in
this run: with exact zero-cost deletion the plain-mode cores stay long, so
end-to-end discharges are rare on these nets. Restrict is exercised by the
suite (4 unit writes) and discharge by the focused self-test.

## Step 3 — Core read from the certifying evaluation

`climb_core_source` selects where a learned core comes from: `replay`
(default; unchanged), `mask` or `mask+check`. Both mask modes require
`root_bounds_reuse='plain'`, `climb_theta=0` and `climb_recheck_k=0`
(`validate_climb_config`). `climb_tensor` enables `mask`.

- `solver_dual.py`: the plain-mode branching ν pass also returns its own
  backward margins (`DualBatchResult.nu_dual_margins`). This is the one
  `DualSolver` change; no other solver behaviour changed.
- `climb.py`: `learn` reads the mask from that pass. Slack is the pass's
  backward margins minus thresholds with `certificate_replay`'s adjustments
  (`certification_tolerance` for closed kinds, the pinned row for
  `UNSAFE_LINEAR`; shared through `_certificate_slack`), costs come from
  `_literal_costs` over the root intervals, and the core is
  `coarsen(theta=0, recheck_k=0)`. Rows the optimizer proved but the pass's
  own margins do not, keep their full literal rows (`climb_mask_full_rows`;
  forward-only rows are unchanged). No replay and no recheck run.
  `mask+check` replays and rechecks as well and asserts equal certified rows,
  equal retained literals and zero replay fallbacks.
- `config.py`, `backend.yaml`: the field, its validation and the preset entry.
- `climb_ab.py`: `compare --ignore KEY` skips a named counter; the ignored
  keys are printed with the result.

### CPU float64 gate

```bash
root=/home/guanqin/Downloads/ACT
tmp=/tmp/ulw-climb-run.uDU8GZ
py=/home/guanqin/envs/act-py312/bin/python
ab="$root/.omo/climb-bench/ab"
cpu() {
  env CUDA_VISIBLE_DEVICES= PYTHONPATH="$root" TMPDIR="$tmp" PYTHONDONTWRITEBYTECODE=1 \
    taskset -c 0-3 "$py" "$@"
}
run() { cpu -m act.back_end.bab.climb_ab run --device cpu --dtype float64 "$@"; }
FL="--set climb_tensor_frontier=true --set climb_tensor_lift=true"
for s in replay mask mask+check; do
  tag=${s/+/_}; tag=${tag/mask_check/check}
  run --out "$ab/step3_$tag" --config climb_plain --set climb_core_source=$s
  run --out "$ab/step3_${tag}_fl" --config climb_plain $FL --set climb_core_source=$s
done
run --out "$ab/step3_default"
IGN="--ignore climb_replay_rows --ignore climb_recheck_row_passes --ignore climb_recheck_calls --ignore climb_mandatory_admissions"
cpu -m act.back_end.bab.climb_ab compare "$ab/step3_replay" "$ab/step3_mask" $IGN
cpu -m act.back_end.bab.climb_ab compare "$ab/step3_replay_fl" "$ab/step3_mask_fl" $IGN
cpu -m act.back_end.bab.climb_ab compare "$ab/step3_mask" "$ab/step3_check" $IGN
cpu -m act.back_end.bab.climb_ab compare "$ab/step3_mask_fl" "$ab/step3_check_fl" $IGN
cpu -m act.back_end.bab.climb_ab compare "$ab/step0_ref2" "$ab/step3_default"
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 bash "$tmp/ci_climb.sh" "$root" "$tmp/ci_step3"
```

The ignored keys are the replay and recheck counters that the mask removes
by design.

1. `mask+check` never failed: both suites (`climb_plain`, and with frontier
   and Lift) exited 0 over 27 runs each, with zero replay fallbacks.
   `mask+check` versus `mask`: **IDENTICAL** in both configurations.
2. `mask` versus `replay`: 26 of 27 runs are bitwise identical, in both
   configurations. In the 27th, `cnn2d_plain_4x1x8x8_32x8x16_4023708073`
   at threshold variant 1, verdict (UNKNOWN), bound summary and every
   wave of the trace are bitwise equal. The core metadata differs: `mask`
   admits one more core (7 vs 6 insertions; 13 vs 7 original literals),
   because there replay itself does not reproduce the certificate (see
   Deviations). Following section 11, that run is gated on verdict and
   trace equality.
3. Default suite against `step0_ref2`: **IDENTICAL** (81 runs).
4. CLIMB CI, all `rc=0`:

```text
CI parity rc=0 3.7s
CI climb_selftest rc=0 8.4s
CI climb_mlp rc=0 97.2s
CI climb_mlp_nocoarsen rc=0 7.8s
CI reuse_climb rc=0 4.1s
CI reuse_climb_refined rc=0 3.8s
CI reuse_climb_split rc=0 4.0s
CI reuse_climb_split_lin rc=0 3.9s
CI_CLIMB_DONE
```

Slab on versus off under `mask` (`step3_mask` against `step3_mask_fl`)
is also IDENTICAL.

The self-test adds a two-ReLU product net (`MUL` of two ReLU outputs) where
both inactive splits prove `y <= 1/4`. The ν pass prices both literals at
zero, since the product reads the phase-hardened operand boxes rather than
a multiplier. An empty core would be unsound (`x = 3/4` gives `9/16`). The
test asserts that such nets keep replay and admit `{-1, -2}`; with the
guard removed in memory, it fails.

### CPU measurements (`climb_plain`)

All six arms: 15 CERTIFIED, 5 FALSIFIED, 7 UNKNOWN; 104 waves; 267 main
bound rows, 1,572 Adam iterations, 294 ν rows, 0 complement rows,
4 unit writes, 0 discharges at either Lift hook, 0 CPU host syncs.

| Arm | Replay rows | Recheck rows | Bound core sources | Insertions | Literals original → retained |
|---|---:|---:|---:|---:|---:|
| `replay` | 78 | 6 | 77 | 75 | 231 → 223 |
| `mask` | **0** | **0** | 78 | 76 | 237 → 229 |
| `mask+check` | 113 | 16 | 78 | 76 | 237 → 229 |

`mask+check` replays every lane of each wave (see Deviations), hence its
higher counts. Mask-only rows (`climb_mask_full_rows`), forward-only and
terminal sources were zero. Bytes per row by field are unchanged from
Step 2: this step changes no storage.

Learn time is the `climb::core` range, measured as thread CPU time in
separate runs (`$tmp/measure_step3.py`, output `step3_timed_{replay,mask}`,
logs `$tmp/measure_step3_{replay,mask}.log`). Values are milliseconds
summed over three thresholds:

| Fixture | Replay / recheck rows | Insertions | Learn ms, replay → mask |
|---|---:|---:|---:|
| Random 11 | 4 / 0 → 0 / 0 | 4 / 4 | 17.2 → 10.9 |
| Random 29 | 8 / 0 → 0 / 0 | 8 / 8 | 18.7 → 15.4 |
| Random 47 | 12 / 0 → 0 / 0 | 12 / 12 | 39.5 → 25.4 |
| Random 71 | 21 / 0 → 0 / 0 | 21 / 21 | 111.2 → 98.7 |
| Random 113 | 8 / 0 → 0 / 0 | 8 / 8 | 20.5 → 15.5 |
| CI MLP | 0 / 0 → 0 / 0 | 0 / 0 | 3.6 → 3.4 |
| CI reuse | 6 / 0 → 0 / 0 | 6 / 6 | 21.1 → 20.6 |
| CI conv | 7 / 0 → 0 / 0 | 6 / 7 | 41.9 → 29.8 |
| Running example | 12 / 6 → 0 / 0 | 10 / 10 | 105.0 → 63.1 |
| **Suite total** | **78 / 6 → 0 / 0** | **75 / 76** | **378.6 → 282.9** |

The per-run median of learn time went from 9.11 to 7.26 ms. Over the whole
suite: Bound 6,251 → 5,960 ms, ν 223 → 207, Lift 121 → 127, Branch 72 → 67,
Pool 114 → 113, Merge 0.5 → 0.6. Only the learn change is attributed to
this step: one replay pass per certified batch, plus a recheck pass on the
running example. The remaining learn time is packing, coarsening and
library insertion, which dominate on these small nets. The other ranges
moved within run-to-run variation on shared cores. These are CPU phase
times, not GPU or wall-clock results.

### Deviations

- **Replay is not always the certifying evaluation.** In plain mode the
  root bounds have one lane. `backward_maxpool2d` uses its forward cache
  (argmax pass-through) only when the cached box has the caller's batch
  shape and is bit-equal. A replay of one row therefore uses the cached
  relaxation, while a solve of K ≥ 2 rows uses the constant fallback that
  α was optimized for. On CI conv variant 1, a row with slack +0.00102 in
  the solve and the ν pass replays at −0.00090 alone. With the same α, η
  and signs, any batch of two or more lanes gives +0.00102, and the clamp
  mode makes no difference. Both bounds are sound; they are different
  relaxations. The cause is in `tf_cnn.py`, outside this step; changing
  it would change the default presets, so it is left as a follow-up.
  Consequences:
  - `mask+check` replays and rechecks the **whole wave**, the solve's own
    lane layout, so it checks the mask against the evaluation that proved
    the row. With a one-row replay the check failed on that instance;
    with the wave layout it passes on the whole suite.
  - `replay` mode drops that row's core; `mask` keeps it, as proved. Hence
    the one metadata difference in gate 2.
- **Bilinear operands.** `MUL`, `MATMUL`, `ATT_SCORES` and `ATT_MIX` read
  their operands' phase-hardened activation boxes, so a split phase can
  tighten the bound at zero multiplier cost, which the ν/η mask cannot
  see. A net with any of these kinds keeps `replay` whatever
  `climb_core_source` says (self-test above). The plan's zero-cost
  argument covers networks whose split phases act only through the ReLU
  relaxation and η.
- `mask+check` admits the same cores as `mask`, so its search equals
  `mask`'s; its extra replay counts are diagnostics.
- No GPU run in this step.

## Step 4 — Relations from the weights (cache 1)

`climb_relations` (`off` default, `cores`, `cores+bound`) and
`climb_relation_pairs_cap` (default 64) are new `BaBConfig` fields; both
require CLIMB with `root_bounds_reuse='plain'` (`validate_climb_config`).
`climb_tensor` now sets `climb_relations: "cores+bound"`; no other preset
changed.

- `climb_relations.py` (new): `find_root_relations` runs once on the final
  root bounds (after `intermediate_refine`). Per ReLU layer whose whole
  ancestor cone is piecewise linear (L2 holds), the candidates are
  ordered pairs `(i, j)` of root-unstable neurons with `z_i > z_j` on all of
  2,049 root samples (box center plus 2,048 uniform inputs; a 128-sample
  probe screens first). Pairs that the interval of the difference row already
  proves rank first; the rest rank by smallest sample gap; the cap is applied
  per layer. Unproved candidates get `lb(z_i - z_j)` from one
  `_certify_refine_rows` call on rows `e_i - e_j` (20 iterations, as the root
  refinement uses). A pair is kept when its bound exceeds
  `certification_tolerance`. A layer is skipped and logged when it has
  several predecessors, multi-row root bounds, or a non-piecewise-linear
  ancestor (products, smooth activations). An interval-proved pair that a
  root sample contradicts trips a `CLIMB invariant violated` assert.
- `climb.py`: `ClimbSession.seed_relations` inserts every `{z_j+, z_i-}` with
  `_insert_cores` before the loop and counts them as `climb_relation_cores`;
  the search counts are reported as `climb_relation_*` metadata only when the
  flag is on. `certificate_replay` and the recheck replay take the relation
  term, so `replay` and `mask+check` evaluate the same certificate as the
  solve.
- `solver_dual.py`: the λ term. `RelationTerm.apply` runs in
  `compute_certified_bound`'s backward loop at the pair's activation layer,
  before its handler and before the ν snapshot: `nu[..., i] -= λ`,
  `nu[..., j] += λ`. The plumbing that carries λ: `_optimize_alpha_eta`
  optimizes λ `[B, M or 1, |R|]` (per row, per spec row when
  `per_class_alpha`) in η's Adam group (same learning rate, clamped at 0),
  keeps the best λ per row like η, and returns it as `lambda_state`.
  `solve_spec_batch` passes it to the ν pass, whose margins and ν feed the
  core mask. No other solver behavior changed.
- `node.py`, `frontier.py`, `bab.py`: `SubproblemBatch.incremental_lambda` is
  gathered, concatenated (zero fill, a valid start), inherited at Branch and
  dropped with warm state. The slab stores `lam [cap, M_a, |R|]`;
  `FrontierShape.row_bytes` counts it. `verify_bab_batched` seeds relations
  before the root presolve and passes the term to every dual solve.
- `climb_running.py`: the running example adds R, the t=0 cores, a 1e5-sample
  relation check and the root lb with λ, for all three modes.

### CPU float64 gate

```bash
root=/home/guanqin/Downloads/ACT
tmp=/tmp/ulw-climb-run.uDU8GZ
py=/home/guanqin/envs/act-py312/bin/python
ab="$root/.omo/climb-bench/ab"
cpu() {
  env CUDA_VISIBLE_DEVICES= PYTHONPATH="$root" TMPDIR="$tmp" PYTHONDONTWRITEBYTECODE=1 \
    taskset -c 0-3 "$py" "$@"
}
run() { cpu -m act.back_end.bab.climb_ab run --device cpu --dtype float64 "$@"; }
run --out "$ab/step4_off" --config climb_tensor --set climb_relations=off
run --out "$ab/step4_cores" --config climb_tensor --set climb_relations=cores
run --out "$ab/step4_bound" --config climb_tensor
run --out "$ab/step4_bound_check" --config climb_tensor --set climb_core_source=mask+check
run --out "$ab/step4_plain_bound" --config climb_plain --set climb_relations=cores+bound
run --out "$ab/step4_default"
cpu "$tmp/step4_relcheck.py" "$root"
cpu -m act.back_end.bab.climb_running
IGN="--ignore climb_replay_rows --ignore climb_recheck_row_passes --ignore climb_recheck_calls --ignore climb_mandatory_admissions"
cpu -m act.back_end.bab.climb_ab compare "$ab/step0_ref2" "$ab/step4_default"
cpu -m act.back_end.bab.climb_ab compare "$ab/step4_bound" "$ab/step4_bound_check" $IGN
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 bash "$tmp/ci_climb.sh" "$root" "$tmp/ci_step4"
```

1. **Relations, sampled (8.3).** `step4_relcheck.py` finds every relation on
   the nine A/B nets with the `climb_tensor` settings, then evaluates 100,001
   root inputs (center plus 1e5 uniform) through the concrete net: 79
   relations, 79 checked, 0 violations. Smallest sampled gaps: Random 71
   0.0857, CI MLP 0.24, CI conv 0.00835, running example 2 and 1.
2. **Relations, exact.** gurobipy's licence on this machine expired
   (2024-10-13), so the check uses SciPy's HiGHS MILP (big-M ReLU encoding,
   same model) on every dense net: 15 relations (Random 71: 1, CI MLP: 12,
   running example: 2), each with a positive exact minimum of `z_i - z_j`
   (smallest 0.00239 on CI MLP). The conv net has no exact check.
3. **Running example (8.1).**

   | Check | Section 8.1 | ACT |
   |---|---|---|
   | R | {(6, 5), (4, 3)} | {(6, 5), (4, 3)}, both interval-proved |
   | t=0 cores | {z5+, z6-}, {z3+, z4-} | the same (`(5, -6)`, `(3, -4)`) |
   | sampled `z_i - z_j` | z4 − z3 = 2, z6 − z5 = 1 | min 2 and 1 over 100,001 samples |
   | root lb with λ | −1 at λ = 1 | −1.00048, λ(6, 5) = 1.00048, λ(4, 3) = 0 (Adam, 12 iterations) |
   | bound rows, z6 first | plain 7, relations in the bound 5 | off 7, `cores` 5, `cores+bound` 5 |
   | bound rows, z5 first | 3 | 3 in all three modes |

   With `cores` alone, the t=0 core `{z5+, z6-}` already restricts `z6-` to
   `z5- z6-` with no pass, so ACT reaches 5 rows without λ. The self-test
   asserts R, the cores, zero sampled violations and these row counts.
4. **A/B, verdicts.** Base `climb_tensor` (climb_plain + frontier + Lift +
   `mask`), relations off vs on, 27 runs each:
   off 15 CERTIFIED / 5 FALSIFIED / 7 UNKNOWN; `cores` and `cores+bound`
   17 / 5 / 5. The only changes are running-example variants 0 and 2,
   UNKNOWN at the node cap → CERTIFIED. No run changed between FALSIFIED and
   CERTIFIED. `climb_plain` with `cores+bound` (replay core source): the
   same 17 / 5 / 5, with the same two changes.
5. **`mask+check` with λ:** exited 0 on all 27 runs; against `cores+bound`
   with `mask`: **IDENTICAL**. The mask read from the λ-carrying ν pass
   equals replay with λ.
6. **Default suite vs `step0_ref2`:** **IDENTICAL** (81 runs).
7. **CLIMB CI**, all `rc=0`:

```text
CI parity rc=0 3.5s
CI climb_selftest rc=0 8.1s
CI climb_mlp rc=0 55.2s
CI climb_mlp_nocoarsen rc=0 7.1s
CI reuse_climb rc=0 3.8s
CI reuse_climb_refined rc=0 3.8s
CI reuse_climb_split rc=0 3.7s
CI reuse_climb_split_lin rc=0 3.9s
CI_CLIMB_DONE
```

### CPU measurements (`climb_tensor`, relations off → `cores` → `cores+bound`)

Relation search per fixture (one root call; the cap is 64 per layer):

| Fixture | Unstable | Sample-ordered | Interval-proved | Bounded rows | Kept | Skipped layers |
|---|---:|---:|---:|---:|---:|---:|
| Random 11 | 4 | 0 | 0 | 0 | 0 | 0 |
| Random 29 | 10 | 4 | 0 | 4 | 0 | 0 |
| Random 47 | 18 | 4 | 0 | 4 | 0 | 0 |
| Random 71 | 15 | 1 | 1 | 0 | 1 | 0 |
| Random 113 | 19 | 0 | 0 | 0 | 0 | 0 |
| CI MLP | 126 | 1,297 | 0 | 128 | 12 (layer 4) | 0 |
| CI reuse | 2 | 0 | 0 | 0 | 0 | 0 |
| CI conv | 936 | 54,197 | 0 | 256 | 64 (layer 3) | 0 |
| Running example | 6 | 2 | 2 | 0 | 2 | 0 |

Sample ordering is a weak filter on wide layers: on CI MLP layer 6 and the
deeper conv layers, all 64 bounded rows failed the backward bound. No
layer of the suite was skipped (no products or smooth activations).

Bound rows by kind and cores by source, summed over the three thresholds:

| Fixture | Main rows off / cores / bound | ν rows | Relation cores | Bound sources | Insertions | Unit writes |
|---|---:|---:|---:|---:|---:|---:|
| Random 71 | 44 / 44 / 44 | 47 / 47 / 47 | 3 | 21 / 21 / 21 | 21 / 24 / 24 | 0 / 1 / 0 |
| CI MLP | 72 / 72 / 72 | 75 / 75 / 75 | 36 | 0 / 0 / 0 | 0 / 36 / 36 | 0 / 0 / 0 |
| CI conv | 33 / 33 / 33 | 36 / 36 / 36 | 192 | 7 / 7 / 7 | 7 / 199 / 199 | 0 / 0 / 0 |
| Running example | 49 / 11 / 15 | 52 / 14 / 18 | 6 | 12 / 6 / 8 | 10 / 12 / 14 | 4 / 4 / 4 |
| Other five | unchanged | unchanged | 0 | unchanged | unchanged | 0 |
| **Total** | **267 / 229 / 233** | **294 / 256 / 260** | **237** | **78 / 72 / 74** | **76 / 309 / 311** | **4 / 5 / 4** |

Waves 104 / 94 / 95; Adam iterations 1,572 / 1,452 / 1,464; replay,
recheck and complement rows 0; Lift discharges 0 at both hooks; CPU
host syncs 0. The whole gain is on the running example, where the
relation cores restrict rows without a pass. On the A/B suite the λ term
does not lower the row count further: the `cores+bound` run of variants 0
and 2 bounds 4 more rows than `cores`; λ changes the ν that orders
branching, which is the likely cause (not traced row by row). CI MLP and CI conv carry 12 and 64 relations, but no row there
ever met one of those cores (no unit writes).

Peak resident bytes per row by field: unchanged except `lam`, 0 → 512
(CI conv: 64 relations × 1 spec row × 8 bytes). The `FrontierShape` budget
adds `8 · M_a · |R|` bytes per slot. The input box remains shared.

Phase CPU time, thread time over the `climb::` ranges, separate runs
(`step4_timed_{off,cores,cores_bound}`, logs
`$tmp/measure_step4_{off,cores,cores_bound}.log`), milliseconds summed over
the suite:

| Range | off | cores | cores+bound |
|---|---:|---:|---:|
| relations (root, once) | 0 | 14,906 | 15,605 |
| Bound | 6,841 | 5,703 | 6,115 |
| ν | 238 | 200 | 202 |
| Core | 318 | 263 | 261 |
| Lift | 74 | 155 | 151 |
| Branch | 70 | 57 | 55 |
| Pool | 113 | 90 | 92 |

Relation search per run (median of three thresholds, `cores+bound`):
Random 11 2.7 ms, 29 33 ms, 47 50 ms, 71 6.1 ms, 113 5.2 ms, CI MLP 123 ms,
CI reuse 3.5 ms, running example 6.2 ms, **CI conv 4,745 ms**. A profile of
the conv net (4.25 s): 3.2 s goes to candidate screening, the pairwise
sample gaps of 680 unstable neurons (54k sample-ordered pairs gathered
over 2,049 samples), 0.9 s to the difference-row pass, and the rest to sampling.
That is about ten times the conv net's Bound time per run (about 1.2 s
over its three runs in Step 2). Lift
time doubles with the larger core library (237 relation cores). Bound and
ν drop by the running example's saved rows. The other ranges moved within
run-to-run variation on shared cores. These are CPU phase times, not GPU or
wall-clock results.

### Deviations and coverage

- **Exact check without Gurobi.** The plan asks for `solve_milp`; the
  gurobipy licence here expired, so the exact check is SciPy/HiGHS on the
  same big-M model, dense nets only (15 of 79 relations).
- **Source tag.** `CoreLibrary` keeps no per-core tag (subsumption and
  resolution would need to carry it). Relation cores are counted at
  insertion (`climb_relation_cores`), next to the existing per-source
  counters. A relation core that a learned core later subsumes is no longer
  identifiable in the library.
- **Pair selection (Q2 default).** Interval-proved pairs first, then
  sample-ordered pairs by smallest gap, capped at 64 per layer. The screen
  is not cheap on wide conv layers (above); ranking by the probe gap
  alone and checking all samples only until the cap fills would bound the
  cost, but it selects different pairs, so it is left as a follow-up.
- **λ per row (Q1 default).** `[N, M_a, |R|]`, M_a = M with
  `per_class_alpha`, else 1; zero when absent or of another shape.
- **Where λ appears beyond the backward loop.** The term is one call in
  `compute_certified_bound`; carrying λ needs the optimizer variable and
  its best-iterate copy in `_optimize_alpha_eta`, and passing
  `lambda_state` through `solve_spec_batch` to the ν pass. Without the ν pass
  receiving λ, the mask would read ν from a different bound than the one
  that certified the row (gate 5 checks this).
- **Coverage.** The λ path runs end to end on four fixtures (Random 71,
  CI MLP, CI conv, running example); the slab carries `lam` there. The
  `climb_plain` arm (legacy pool, replay with λ) also ran. No layer of
  the suite was skipped; the skip rule for products and smooth activations
  is not exercised end to end.
- `python -m act.back_end.bab.bab` fails at its terminal-trace width
  assertion (`len(row) == 10`) at `062ee25` as well (checked in a clean
  worktree of HEAD); it is not in the CLIMB CI list and is unrelated to this
  step.
- No GPU run in this step.

## Step 5 — Merge on the slab

`climb_tensor_merge` (off by default, requires `climb_tensor_frontier`) runs the
existing merge directly on slab rows; whether to merge at all stays with
`climb_merge_enabled`. `climb_merge_guard` selects the guard: `undo` (default,
ACT's guard) or `revision` (the deck's P1 guard, requires `climb_tensor_merge`).
`climb_tensor` now sets `climb_tensor_merge: true` (merge itself stays off there,
as in `climb_plain`); no other preset changed.

- `frontier_merge.py` (new): `SlabMerge.apply` reads pending rows from `S`
  (plus this wave's active rows), keeps only the columns some row assigns, in
  literal order, and runs the shared `_merge_frontier` on them. The hash, the
  candidate order, the exact comparison and the greedy choice are the legacy
  code, so the pairs are the same. A union whose surviving row is pending is
  written in place into its slot (`S`, `eta` masked to the union's signs,
  `rev = -1`, depth, rank fields, shared decisions, revived node id); the other
  row's slot is released. A union whose surviving row is active is staged into a
  free slot through `push`. The pool keeps its slab; before this step the first
  merge converted it to the legacy pool (`replace_all`).
- `literal_rowset.py` (new): `LiteralRowSet`, an exact set of canonical signed
  literal rows held as tensors (an order-independent row hash proposes members,
  exact row comparison decides). It replaces the three host-side byte-key sets
  `_seen_cores`, `_bounded_unresolved` and `_fresh_rows` on both the legacy and
  the slab path, and the wave journal now stores row tensors.
- `climb.py`: `_complementary_pairs` / `_merge_frontier` take dense rows and a
  guard object (`_UndoGuard`, `_RevisionGuard`) instead of byte keys;
  `_merge` tries the slab merge first; `_drop_released_eta` and `_commit_merge`
  are shared by both paths; `validate_climb_config` checks the two new fields;
  the bounded/restricted contents are tracked only for the undo guard.
- `frontier_pool.py`: the transaction undo log is generic (`SlotUndo`: prior
  values of the fields written at some slots, and the released slots), so a
  failed wave also restores merged rows; `journal`, `stamp`, the `revision`
  source and `popped` (the last pop's slots) are new.
- `frontier.py`: `FrontierShape.stamps` and `TensorFrontier.stamp [cap] int32`,
  allocated only for the revision guard (+4 bytes per row).
- `frontier_lift.py`: restricted rows reach the undo guard as tensors; the
  literal codes no longer travel in the host receipt.
- `bab.py`: the slab shape gets stamps under the revision guard; the pool gets
  the core revision.

Guards. ACT's guard refuses a pair whose union rebuilds a literal set that was
bounded and stayed unresolved, unless propagation restricted either side since.
It is keyed by row *contents* over the whole run, so per-row stamps cannot
reproduce it bitwise: a restricted row that is merged away and later reappears
(its union bounded again and split on the same column) is still "fresh" to the
content guard but would be a new row to a stamp. The undo guard therefore uses
the content sets above (device tensors, no byte keys). The P1 guard uses per-row
stamps: a row's stamp is the core revision at which its signs last changed
(stage, Lift write, merge); a pair may merge only if the current revision is
greater than both stamps (plan version is 0 until Fold). An active row takes the
stamp of the slot it was popped from (matched by node id; asserted), or the
current revision if Lift wrote it at this hook. A union is itself a change, so
P1 never chains merges within one fixed point. Outside the slab (after an
overflow conversion) P1 has no stamps and does not merge.

### CPU float64 gate

```bash
root=/home/guanqin/Downloads/ACT
tmp=/tmp/ulw-climb-run.uDU8GZ
py=/home/guanqin/envs/act-py312/bin/python
ab="$root/.omo/climb-bench/ab"
cpu() {
  env CUDA_VISIBLE_DEVICES= PYTHONPATH="$root" TMPDIR="$tmp" PYTHONDONTWRITEBYTECODE=1 \
    taskset -c 0-3 "$py" "$@"
}
run() { cpu -m act.back_end.bab.climb_ab run --device cpu --dtype float64 "$@"; }
IGN="--ignore climb_replay_rows --ignore climb_recheck_row_passes --ignore climb_recheck_calls --ignore climb_mandatory_admissions"
run --out "$ab/step5_off" --config climb_tensor --set climb_merge_enabled=true --set climb_tensor_merge=false
run --out "$ab/step5_on" --config climb_tensor --set climb_merge_enabled=true
cpu -m act.back_end.bab.climb_ab compare "$ab/step5_off" "$ab/step5_on"
cpu -m act.back_end.bab.climb_ab compare "$ab/step5_pre_tensor_merge" "$ab/step5_off"
run --out "$ab/step5_plain_merge" --config climb_plain --set climb_merge_enabled=true
cpu -m act.back_end.bab.climb_ab compare "$ab/step5_pre_plain_merge" "$ab/step5_plain_merge"
run --out "$ab/step5_plain_slab" --config climb_plain --set climb_merge_enabled=true \
  --set climb_tensor_frontier=true --set climb_tensor_lift=true --set climb_core_source=mask \
  --set climb_tensor_merge=true
cpu -m act.back_end.bab.climb_ab compare "$ab/step5_plain_merge" "$ab/step5_plain_slab" $IGN
run --out "$ab/step5_revision" --config climb_tensor --set climb_merge_enabled=true --set climb_merge_guard=revision
run --out "$ab/step5_tensor_nomerge" --config climb_tensor
cpu -m act.back_end.bab.climb_ab compare "$ab/step4_bound" "$ab/step5_tensor_nomerge"
run --out "$ab/step5_default"
cpu -m act.back_end.bab.climb_ab compare "$ab/step0_ref2" "$ab/step5_default"
cpu -m act.back_end.bab.climb
cpu -m act.back_end.bab.bab
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 bash "$tmp/ci_climb.sh" "$root" "$tmp/ci_step5"
```

`step5_pre_*` are the same runs at `4863ec8` (before this step).

1. **Slab merge vs legacy merge, `climb_tensor` + merge** (`step5_off` →
   `step5_on`, 27 runs): **IDENTICAL**, including hex bounds, metadata and
   wave traces. Merge fires in two runs: CI conv variant 1 (13 pairs, 5 unions,
   one call) and Random 71 variant 1 (6 pairs, 4 unions, two calls).
2. **Row sets replace the byte-key sets exactly:** `step5_pre_tensor_merge` vs
   `step5_off` **IDENTICAL**; `step5_pre_plain_merge` vs `step5_plain_merge`
   (legacy pool, no slab) **IDENTICAL**. Merge fires there in running example
   variants 0 and 2 (5 pairs each) and Random 71 variant 1 (4 pairs).
3. **Against `climb_plain` + merge** (`step5_plain_merge` vs
   `step5_plain_slab`, slab + Lift + mask + slab merge, relations off):
   26 of 27 runs bitwise equal; all 27 verdicts equal. The one difference is CI
   conv variant 1 (`best_lower_bound` 0x1.531ae9d538c40p-7 vs
   0x1.0a507d00f30c0p-7, both UNKNOWN at 24 nodes). It is not the merge: the
   same slab base with the legacy merge (`step5_plain_slab_legacymerge`) gives
   the slab merge's result bitwise (only byte counters differ), and a bisection
   on that net (`step5_bisect_{frontier,frontier_lift,mask}`) shows the slab and
   Lift match `climb_plain`, while `climb_core_source=mask` alone changes it.
   This is the row Step 3 documented: the optimizer certifies it, the replay
   does not, so `mask` admits its full conditions as a second core (2 cores vs
   1, also with merge off in `step3_mask`/`step3_replay`). With merge off the
   extra core changes nothing; with merge on, an unseen core arms a merge
   (13 pairs) that `replay` never triggers. Per section 11 this comparison is
   reported as verdict equality; the gate that isolates this step (1) is bitwise.
4. **`climb_tensor` without merge** vs `step4_bound`: **IDENTICAL**
   (`climb_tensor_merge: true` in the preset changes nothing while merge is off).
5. **Default suite** vs `step0_ref2`: **IDENTICAL** (81 runs; the `B only`
   trace counters are the ones added after that reference, as in Step 4).
6. **Self-tests.** `python -m act.back_end.bab.climb` exits 0. The new
   `_check_slab_merge` runs five scenarios (the paper's four-row frontier, a
   pending+active pair, two active rows, the undo guard refusing and lifted) on
   a legacy pool and on a slab pool and asserts equal row sets, pairs, literal
   counts, node/parent ids, depths, shared decisions and guard set sizes, and
   that the slab survives; P1 cases (rows older than the newest core merge,
   rows changed after it do not, a popped active row, and a bounded unresolved
   union that P1 merges and the undo guard refuses); config validation; and a
   transaction rollback that restores `S`, depth, node ids, slot order and the
   free stack. With the slab path's undo guard patched to admit every pair the
   test fails (`AssertionError: undo_refused`). `python -m act.back_end.bab.bab`
   exits 0.
7. **CLIMB CI**, all `rc=0` (climb_mlp's wall time reflects shared cores):

```text
CI parity rc=0 5.5s
CI climb_selftest rc=0 18.2s
CI climb_mlp rc=0 424.7s
CI climb_mlp_nocoarsen rc=0 41.1s
CI reuse_climb rc=0 6.5s
CI reuse_climb_refined rc=0 6.8s
CI reuse_climb_split rc=0 8.8s
CI reuse_climb_split_lin rc=0 8.0s
CI_CLIMB_DONE
```

### Coverage

Counted by wrapping the slab merge during a `climb_tensor` + merge suite run
(`$tmp/step5_coverage.py`):

| Guard | Merging calls | With active rows | Pending unions rewritten | Active unions staged | Slots released | Slab kept | In a transaction |
|---|---:|---:|---:|---:|---:|---:|---:|
| undo | 3 | 3 | 7 | 2 | 17 | 3 | 0 |
| revision | 3 | 3 | 15 | 0 | 8 | 3 | 0 |

On CPU the planner is inactive, so no merge ran inside a wave transaction end
to end; rollback is covered by the self-test only. No run overflowed the slab,
so the P1 "no stamps outside the slab" branch is also self-test only.

### Undo guard vs P1 guard (`step5_on` vs `step5_revision`)

Verdicts, node counts and bound rows are equal on all 27 runs (17 CERTIFIED /
5 FALSIFIED / 5 UNKNOWN, 234 nodes, 233 main bound rows). Only the two merging
runs differ in the merge itself:

| Run | undo: pairs / unions / literals | revision: pairs / unions / literals |
|---|---:|---:|
| CI conv variant 1 | 13 / 5 / 15 | 9 / 9 / 33 |
| Random 71 variant 1 | 6 / 4 / 7 | 6 / 6 / 12 |

P1 never chains merges inside one fixed point (a union has just changed), so it
leaves more, longer unions. In the other direction, P1 admits a union that
rebuilds a bounded unresolved row when a core arrived after both rows changed
(self-test). `climb_merge_memo_rows` drops (497 → 331 over the suite) because P1
keeps no content sets. No merged row was proved in either mode
(`climb_merge_proved_rows` 0; the open rows were bounded again and split).

### CPU measurements (`climb_tensor` + merge, legacy merge → slab merge)

Bound rows by kind are unchanged (main 233, ν 260, replay/recheck/complement 0;
95 waves; 71 bound core sources); discharges and unit writes unchanged; CPU host
syncs 0 in every wave.

Peak resident bytes per row: with the legacy merge, the first merge converts the
pool, and the peaks include the legacy fields (`split_signs` 16,896,
`incremental_alpha` 18,432, `lb`/`ub` 512 each, `incremental_eta` 512). With the
slab merge only slab fields remain (S 960, alpha 7,680, eta 7,680, lam 512,
decisions 36, ids 8 each, scalars as in Step 4); the revision guard adds
`stamp` 4. Pool bytes copied, summed over the suite: 4,088,053 → 3,297,575
(CI conv 3,239,918 → 2,446,151; Random 71 77,543 → 80,832, where the slab
counts a full row per rewritten union).

Phase CPU time, thread time over the `climb::` ranges, separate runs
(`step5_timed_{false,true}`, both IDENTICAL to their untimed twins; logs
`$tmp/measure_step5_{false,true}.log`), milliseconds summed over the suite:

| Range | legacy merge | slab merge |
|---|---:|---:|
| Merge | 66.8 | 51.3 |
| Pool | 129.9 | 100.8 |
| Lift | 184.9 | 164.3 |
| Branch | 65.3 | 57.7 |
| Core | 338 | 329 |
| Bound | 6,873 | 6,361 |
| ν | 239 | 215 |

Per merging run: Random 71 variant 1 merge 25.3 → 17.3 ms, pool 26.8 → 9.5 ms;
CI conv variant 1 merge 12.7 → 12.0 ms, pool 16.2 → 12.5 ms. The merge range
also runs on armed calls that find no pair (eight more runs). The pool and Lift
gains come from keeping the slab after a merge (no conversion, compact pops and
in-place Lift afterwards); Bound and ν moved within run-to-run variation on
shared cores and are not attributed to this step. CPU phase times only; no GPU
run in this step.

### Deviations

- **Content sets, not per-row stamps, for ACT's guard** (plan: "replace the
  byte-key sets by per-row stamps"). The undo guard is keyed by contents across
  the whole run, so stamps would change which pairs merge (example above) and
  break the bitwise gate. The sets are now tensors with exact comparison; their
  membership queries still read counts on the host at merge, Lift and wave
  boundaries (one read per call). Stamps back the P1 guard.
- **P1 reading.** "the revision grew since either row last changed" is read as
  "current revision > both rows' stamps"; merged rows are stamped, so P1 does
  not chain merges within one call. Plan version is 0 (no Fold yet).
- **Cross-base gate** (gate 3) is verdict equality for CI conv variant 1, for
  the Step 3 reason above.
- `frontier_pool.py` is 315 non-blank, non-comment lines (about 290 before this
  step); splitting it is left for a separate change.

## Step 6 — Fold (plan columns, v1)

`climb_fold` (`off` default, `columns`) is a new `BaBConfig` field; it requires
`climb_tensor_frontier` and no `climb_complement_bounding` (complement probes are
rows outside the frontier and need not contain the plan row). `climb_tensor` now
sets `climb_fold: "columns"`; no other preset changed. `weights` (v2) is not
implemented: the measurement below shows its precondition met only on the running
example.

- `frontier_fold.py` (new): `ColumnFold` holds the plan row `m` (int8 over the
  slab columns, 0 = not folded), `version` (the plan version) and the folded
  literals. `apply` runs one reduction over the pending slab rows at wave start:
  it asserts I3 (every live row agrees with `m` on its columns) and folds the
  columns where min S = max S != 0. `clamp_root` clamps the newly folded neurons
  once in the shared root bounds (+1: l = max(l, 0); -1: u = min(u, 0)) on a copy.
  `extend` turns a signed literal row c into c ∪ m and asserts it does not oppose m.
- `climb.py`: `ClimbSession.fold(pool, root_bounds)` (profiler range
  `climb::fold`) returns the root bounds every later solve reads. `_insert_cores`
  stores every core inserted after a fold as c ∪ m (section 10 Q3 default), for
  each source (mask, replay, forward-only, terminal). `validate_climb_config`
  checks the new field. Fold counters (`climb_fold_events`, `climb_fold_columns`,
  `climb_fold_core_rows`, `climb_fold_core_literals`, `climb_fold_legacy_waves`)
  appear in metadata only when the flag is on. The new self-test `_check_fold`
  covers the paths below.
- `frontier_lift.py`: plan columns leave the matching. `CoreTensor.build` drops
  cores that oppose `m` (they meet a conflict in every row) and zeroes the plan
  columns of the others; Lift matches on rows with the plan columns masked and
  restores them. Under I3 this gives the same discharges and writes as unmasked
  matching. The layer-usage receipt keeps the unmasked core columns (`used`), so
  the legacy adapter schema does not change. The snapshot is rebuilt when the plan
  version changes.
- `bab.py`: one line. After `before_pop` (Lift, merge), `node_root_fwd =
  climb.fold(pool, node_root_fwd)`; the wave's solves read the returned bounds.
- `climb_running.py`: the running example also runs `climb_tensor` (fold on),
  branching z6 first, and asserts the plan row.
- `config.py`, `backend.yaml`: the field, `VALID_CLIMB_FOLDS`, the YAML default
  and the preset entry.

Effects on the bound. Every row already clamps its split neurons
(`_clamp_phases`), so for live rows (all of which contain m) the clamped root
gives bitwise the same per-row bounds. η of folded columns is kept, as the plan
asks. What changes is the core mask. In plain mode the mask prices literals
against the shared root intervals, so after the clamp a folded neuron is
root-stable and its literal often costs nothing. The mask drops it, which is sound
only on R(m), so the core is stored as c ∪ m. Without the extension such a core
would be stored too general.

Merge cannot reopen a plan column: every live row agrees with m there, so no two
rows are opposed on it. Branch copies m, Lift only fills zeros, and I3 is
asserted at every wave start.

### CPU float64 gate

Artifacts are under `/home/guanqin/data/climb-bench/` (`ab/step6_*`, `logs/`,
`ci_step6/`, `defpath_step6_*`); the gate script is
`/tmp/ulw-climb-run.uDU8GZ/gate6.sh`.

```bash
root=/home/guanqin/Downloads/ACT
tmp=/tmp/ulw-climb-run.uDU8GZ
data=/home/guanqin/data/climb-bench; ab=$data/ab
py=/home/guanqin/envs/act-py312/bin/python
cpu() {
  env CUDA_VISIBLE_DEVICES= PYTHONPATH="$root" TMPDIR="$tmp" PYTHONDONTWRITEBYTECODE=1 \
    taskset -c 0-3 "$py" "$@"
}
run() { cpu -m act.back_end.bab.climb_ab run --device cpu --dtype float64 "$@"; }
run --out $ab/step6_off --config climb_tensor --set climb_fold=off
run --out $ab/step6_on --config climb_tensor
run --out $ab/step6_merge_off --config climb_tensor --set climb_merge_enabled=true --set climb_fold=off
run --out $ab/step6_merge_on --config climb_tensor --set climb_merge_enabled=true
run --out $ab/step6_default
IG="--ignore climb_core_literals_retained --ignore climb_cost_deleted_literals --ignore climb_cores_resolved --ignore climb_cores_covering_resolved"
cpu -m act.back_end.bab.climb_ab compare $root/.omo/climb-bench/ab/step5_tensor_nomerge $ab/step6_off
cpu -m act.back_end.bab.climb_ab compare $root/.omo/climb-bench/ab/step5_on $ab/step6_merge_off
cpu -m act.back_end.bab.climb_ab compare $ab/step6_off $ab/step6_on $IG
cpu -m act.back_end.bab.climb_ab compare $ab/step6_merge_off $ab/step6_merge_on $IG
cpu -m act.back_end.bab.climb_ab compare $ab/step0_ref2 $ab/step6_default
cpu $tmp/step6_corecheck.py $root            # 8.3, every core read after a fold
cpu -m act.back_end.bab.climb_running
cpu -m act.back_end.bab.climb
cpu -m act.back_end.bab.bab
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 bash $tmp/ci_climb.sh $root $data/ci_step6
# default paths, aa1c0a7 (clean worktree) vs this tree, frozen nets
$py -I $tmp/defpath.py run --act-root /home/guanqin/Downloads/ACT-bisect --nets-dir $tmp/nets_fixed --out $data/defpath_step6_prev
$py -I $tmp/defpath.py run --act-root $root --nets-dir $tmp/nets_fixed --out $data/defpath_step6_mine
$py -I $tmp/defpath.py compare $data/defpath_step6_prev $data/defpath_step6_mine
```

1. **Sampled check (8.3) of every core read after a fold.** The
   `climb_tensor` A/B suite (27 runs) records every core stored as c ∪ m. Each net
   gets 100,001 root inputs (box centre plus 1e5 uniform), concrete
   pre-activations and the property. Result: 18 cores read after a fold in 7 runs,
   316,940 samples inside them (at least 3,107 per core on the running example),
   **0 violations**. As information, the samples in R(c) outside R(m) (434,743)
   contain no unsafe input either. On this suite m was not needed by any sampled
   counterexample, but it is required by the argument above.
   Log: `logs/step6_corecheck.log`.
2. **Verdict equality, fold off vs on** (`step6_off` → `step6_on`): 27/27
   verdicts equal (17 CERTIFIED / 5 FALSIFIED / 5 UNKNOWN), and bounds and wave
   traces are bitwise equal on all 27 runs. With the four core-literal counters
   ignored, compare prints **IDENTICAL**. In 7 runs the mask retains fewer literals
   (189 → 161 over the suite) and resolution counts change, because cores now
   carry m. With merge on (`step6_merge_off` → `step6_merge_on`) the result is the
   same: 27/27 verdicts and traces equal, **IDENTICAL** with the same four counters
   ignored.
3. **Flag off equals the previous step:** `step5_tensor_nomerge` vs `step6_off`
   **IDENTICAL**; `step5_on` (merge) vs `step6_merge_off` **IDENTICAL**.
4. **Default suite** vs `step0_ref2` (the e5a2c18 reference): **IDENTICAL**
   (81 runs; the `B only` trace counters are the ones added after that reference).
5. **Running example (8.1).** Branching z6 first, `climb_tensor` folds once with
   2 live rows: plan row **[z5+, z6+]**, root z5 ∈ [0, 2], z6 ∈ [0, 3]
   (from [−2, 2] and [−1, 3]); CERTIFIED, 5 main bound rows, 2 cores read after
   the fold. The deck's f = 4 − r3 − r4 and its fourth pass come from the v2
   weight fold, which is not implemented. The other 8.1 checks are unchanged.
6. **Self-tests.** `python -m act.back_end.bab.climb` exits 0 with `_check_fold`:
   - config validation;
   - two uniform columns folded once, the root clamped on a copy, a second call a
     no-op;
   - cores stored with m, and a core opposing m rejected;
   - masked and unmasked Lift equal on 64 rows that contain m: 18 discharges and
     40 writes, two opposing cores dropped;
   - an I3 violation asserts.

   `python -m act.back_end.bab.bab` exits 0.
7. **CLIMB CI**, all `rc=0`:

```text
CI parity rc=0 4.7s
CI climb_selftest rc=0 13.9s
CI climb_mlp rc=0 192.4s
CI climb_mlp_nocoarsen rc=0 18.1s
CI reuse_climb rc=0 4.7s
CI reuse_climb_refined rc=0 4.3s
CI reuse_climb_split rc=0 4.4s
CI reuse_climb_split_lin rc=0 4.6s
CI_CLIMB_DONE
```

8. **Default paths** (25 cases, `aa1c0a7` clean worktree vs this tree, frozen
   nets): **IDENTICAL**.

### How often columns become uniform

Folded columns per run on the A/B suite (`climb_tensor`, 27 runs), from
`logs/step6_foldlayers.log`:

| Run | Verdict | Folded / unstable per layer | Fold events | Live rows at the fold |
|---|---|---|---:|---|
| Random 47 v0 | CERTIFIED | L7 1/6 | 1 | 4 |
| Random 71 v0 | CERTIFIED | L3 1/8, L5 3/7 | 2 | 2, 2 |
| Random 71 v1 | UNKNOWN | L5 1/7 | 1 | 6 |
| Random 71 v2 | CERTIFIED | L5 1/7 | 1 | 2 |
| CI conv v0 | CERTIFIED | L13 2/64 (of 936) | 1 | 2 |
| Running example v0 | CERTIFIED | L7 2/2 | 1 | 2 |
| Running example v2 | CERTIFIED | L7 2/2 | 1 | 2 |
| Other 20 runs | | 0 | 0 | |

7 of 27 runs fold; 13 columns in total, at most 4 per run; median 0. Folds happen
when the frontier has narrowed to two to six rows. The last activation layer folds
completely, which is v2's precondition, only on the running example (2 runs).
v2 is therefore not built; it needs runs where the frontier stays narrow over a
whole last layer, for example the FSE suites on GPU.

### CPU measurements (`climb_tensor`, fold off → on)

Rows bounded by kind are unchanged: main 233, ν 260, replay/recheck/complement 0;
95 waves; 1,464 Adam iterations; Lift discharges 0 at both hooks, 4 unit writes.
Cores by source are unchanged (74 bound sources, 237 relation cores, 311
insertions). Literals: mask-retained 189 → 161, plus 34 plan literals added to 18
cores. CPU host syncs per wave are 0 by the counter. The fold itself reads one
two-element receipt per wave on the host, which the counter does not cover.
Peak slab bytes per row are unchanged (16,906 on CI conv): `m` is one int8 row
of `padded_width` bytes per run plus 8 bytes per folded literal, with no per-row
field.

Phase CPU time, thread time over the `climb::` ranges, separate runs
(`step6_timed_{off,columns}`, both IDENTICAL to their untimed twins; logs
`logs/measure_step6_{off,columns}.log`), milliseconds summed over the suite:

| Range | fold off | fold on |
|---|---:|---:|
| Fold | 0.2 | 19.3 |
| Lift | 139.0 | 135.3 |
| Bound | 5,599 | 5,514 |
| ν | 196 | 189 |
| Core | 255 | 254 |
| Branch | 52.1 | 51.7 |
| Pool | 91.7 | 86.2 |
| Merge | 1.4 | 1.4 |

The fold reduction costs about 0.2 ms per wave on CPU. The other ranges moved
within run-to-run variation on shared cores. Fold removes no pass and no row
here, so v1 has no gain on this suite; its use is the c ∪ m soundness bookkeeping
that v2 and a narrower Lift need. CPU phase times only; no GPU run in this step.

### Deviations and coverage

- **v2 (`weights`) not implemented**: measured first, as the plan asks. Its
  precondition holds only on the running example.
- **Plan version and the P1 merge guard.** Stamps still carry the core revision
  only. A fold changes no row's signs and no row's bound, so it opens no new merge;
  adding the plan version to P1 is left until a fold changes bounds (v2).
- **Coverage.** No run both folded and merged (the merging runs, CI conv v1 and
  Random 71 v1, do not fold with merge on). The "merge never reopens a plan column"
  property is covered by the I3 assert at every wave start and by construction,
  not exercised end to end. No run hit the legacy-pool path
  (`climb_fold_legacy_waves` 0, no slab overflow on CPU) or a terminal-LP core
  after a fold.
- **Exact check.** The sampled check covers every core read after a fold.
  There is no MILP check, because the Gurobi licence here has expired; the HiGHS
  big-M model of Step 4 is for relation pairs, not core regions.
- The `climb::fold` range is entered with the flag off as well (0.2 ms over the
  suite, an early return).

## Step 7 — One wave in blocks (7a), then overlap (7b)

`climb_wave_blocks` (int, default 1) and `climb_wave_overlap` (bool, default off)
are new `BaBConfig` fields. `climb_tensor` lists both at their defaults
(`climb_wave_blocks: 1`, `climb_wave_overlap: false`), so the preset's behaviour is
unchanged; how many blocks to use is section 10 Q4. No other preset changed.

- `frontier_wave.py` (new): `WaveBlocks` splits a popped wave into B contiguous
  blocks in pop order and holds blocks 1..B-1 outside the pool (their slots were
  released by the pop). When block b starts, it launches the Lift of block b + 1
  against the cores as they stand then (after block b - 1), and collects block b's
  own Lift, launched one block earlier against the cores after block b - 2. That
  is the plan's fixed lag 2. Blocks 0 and 1 meet the wave-start cores, which the
  pre-pop Lift already applied. The collect does one host read per block
  (survivors, writes, and the layers the closed signs touch). It removes
  discharged rows, so they are never bounded, and writes restricted signs. It
  publishes restricted rows to the undo guard and sets the lifted rows'
  `propagation_revision` to the snapshot's revision. `drain` hands held rows back.
  With `climb_wave_overlap`, the launch runs on a second CUDA stream: the stream
  first waits for the compute stream (the rows and the core snapshot were written
  there), records an event after the Lift, and the compute stream waits for that
  event at collect, which `record_stream`s the results. The schedule is the same
  with and without overlap, so 7b computes exactly 7a's rows. On CPU the flag
  runs the same code on the current stream.
- `frontier_lift.py`: `SlabLift.snapshot` (the core snapshot cache of the pre-pop
  and pre-split Lift, now shared) and `CoreTensor.close_folded` (Lift with plan
  columns left out, previously inline in `SlabLift.apply`). `apply` uses both; its
  results are unchanged (gate 3).
- `climb.py`: `ClimbSession.block_cores` (the snapshot a held block is lifted
  against, or None when propagation is off or no core exists), `lift_chunk`,
  `note_block_restricted`. The counters `climb_wave_block_lifts`, `_rows_lifted`,
  `_discharged` and `_unit_writes` appear in the metadata only when B > 1.
  `validate_climb_config` requires `climb_tensor_lift` for B > 1 and B > 1 for
  overlap. The new self-test is `_check_wave_blocks`.
- `bab.py`: while blocks are held, a loop iteration takes the next block instead
  of running `before_pop`, Fold and the pop. Fold and the pre-pop Merge therefore
  run only at wave start. Lift, Bound, Learn, the pre-split Lift/Merge and Branch
  run per block, as in the wave body today. Each block's children go into free
  slots and wait for the next wave. Held rows count as remaining for the
  CERTIFIED test and the UNKNOWN metadata. On an out-of-memory rollback they are
  requeued with the failed block. The loop runs while the pool or the held queue
  is non-empty. With B = 1 no `WaveBlocks` exists and the loop is the previous one
  (gate 3).
- `config.py`, `backend.yaml`: the two fields (validated positive integer), YAML
  defaults and preset entries.
- `climb_ab.py`: random MLP weights are drawn on the CPU generator's device and
  then moved to the managed device and dtype. Before this, the A/B script could not
  run its random nets on CUDA ("Expected a 'cuda' device type for generator") or
  in float32. On CPU float64 the move is a no-op (gate 4 is IDENTICAL).

### CPU float64 gate

Artifacts are under `/home/guanqin/data/climb-bench/`: `ab/step7_*`, `logs/step7/`,
`ci_step7/` and `defpath_step7_*`. The gate script is
`/tmp/ulw-climb-run.uDU8GZ/gate7a.sh`; the sampled check is `step7_corecheck.py`.

```bash
root=/home/guanqin/Downloads/ACT; prev=/home/guanqin/Downloads/ACT-bisect   # 43f5fad, nets cmp-identical (87/87)
tmp=/tmp/ulw-climb-run.uDU8GZ; data=/home/guanqin/data/climb-bench; ab=$data/ab
py=/home/guanqin/envs/act-py312/bin/python
cpu() { cd $root && env CUDA_VISIBLE_DEVICES= PYTHONPATH=$root TMPDIR=$tmp PYTHONDONTWRITEBYTECODE=1 taskset -c 0-3 $py "$@"; }
run() { cpu -m act.back_end.bab.climb_ab run --device cpu --dtype float64 "$@"; }
run --out $ab/step7_b1 --config climb_tensor
run --out $ab/step7_b2 --config climb_tensor --set climb_wave_blocks=2
run --out $ab/step7_b4 --config climb_tensor --set climb_wave_blocks=4
run --out $ab/step7_plain --config climb_plain
run --out $ab/step7_b{1,2,4}_merge --config climb_tensor --set climb_merge_enabled=true [--set climb_wave_blocks=2|4]
run --out $ab/step7_k16_{b1,b2,b4,plain} --batch-size 16 ...            # same configs at K = 16
run --out $ab/step7_norel_b{1,2,4} --config climb_tensor --set climb_relations=off [--set climb_wave_blocks=2|4]
run --out $ab/step7_default
cpu -m act.back_end.bab.climb_ab compare $ab/step6_on $ab/step7_b1
cpu -m act.back_end.bab.climb_ab compare $ab/step6_merge_on $ab/step7_b1_merge
cpu -m act.back_end.bab.climb_ab compare $ab/step0_ref2 $ab/step7_default
cpu $tmp/step7_corecheck.py $root 2,4 4; cpu $tmp/step7_corecheck.py $root 2,4 16
cpu -m act.back_end.bab.climb_running; cpu -m act.back_end.bab.bab; cpu -m act.back_end.bab.climb
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 bash $tmp/ci_climb.sh $root $data/ci_step7
$py -I $tmp/defpath.py run --act-root $prev --nets-dir $tmp/nets_fixed --out $data/defpath_step7_prev
$py -I $tmp/defpath.py run --act-root $root --nets-dir $tmp/nets_fixed --out $data/defpath_step7_mine
$py -I $tmp/defpath.py compare $data/defpath_step7_prev $data/defpath_step7_mine
```

1. **Verdict equality, blocks off vs on** (`climb_tensor`, 27 runs each): B = 1, 2
   and 4 give the same verdicts on every run at K = 4 (`step7_b*`), K = 16
   (`step7_k16_b*`) and with merge on (`step7_b*_merge`, also equal to
   `step6_merge_on`): 17 CERTIFIED / 5 FALSIFIED / 5 UNKNOWN. Bounds and traces
   differ, as the plan expects (the search changes). The first difference
   `compare` reports is the CI conv net's `best_lower_bound`.
2. **Verdict equality with `climb_plain`.** `climb_tensor` (B = 1, 2, 4) differs from
   `climb_plain` on 2/27 runs, at both K. These are the running example, variants
   0 and 2, where `climb_plain` gives UNKNOWN and `climb_tensor` CERTIFIED. B = 1
   (the previous step) differs there too. With `climb_relations=off`
   (`step7_norel_b{1,2,4}`), all 27 verdicts equal `climb_plain` for B = 1, 2 and
   4 (15 CERTIFIED / 5 FALSIFIED / 7 UNKNOWN). The two extra proofs therefore come
   from Step 4's relations, not from blocks. No run returned CERTIFIED where a
   reference returned FALSIFIED.
3. **Flag at default equals the previous step:** `step6_on` vs `step7_b1`
   **IDENTICAL**; `step6_merge_on` vs `step7_b1_merge` **IDENTICAL**.
4. **Default suite** vs `step0_ref2` (the e5a2c18 reference): **IDENTICAL** (81 runs;
   the `B only` trace counters are the ones added after that reference).
5. **Sampled check (8.3) of every admitted core.** Each run records every row
   passed to `CoreLibrary.insert`, after the fold extension and including relation
   cores. Each core region is sampled with 100,001 root inputs per net.
   - K = 4, B = 2 and 4: 54 runs, 610 distinct cores, 3,247,593 samples inside them,
     **0 violations**.
   - K = 16, B = 2 and 4: 54 runs, 608 distinct cores, 3,269,842 samples,
     **0 violations**.

   Relation cores have empty regions by construction (0 samples). Logs:
   `logs/step7/step7_corecheck_k{4,16}.log`.
6. **Self-tests.** `python -m act.back_end.bab.climb` exits 0 with
   `_check_wave_blocks`:
   - config validation;
   - split order;
   - block 2 discharged (emptied) by a core inserted after block 0;
   - block 3 restricted by a core inserted after block 1, and **not** discharged by
     a core inserted after its Lift was launched (the lag);
   - the lifted row's revision;
   - the counters;
   - `drain`.

   With the lag removed (block b re-lifted against the current cores at collect)
   the test fails at the lag assertion. `python -m act.back_end.bab.bab` and
   `python -m act.back_end.bab.climb_running` exit 0.
7. **CLIMB CI**, all `rc=0`:

```text
CI parity rc=0 3.5s
CI climb_selftest rc=0 10.4s
CI climb_mlp rc=0 117.1s
CI climb_mlp_nocoarsen rc=0 20.2s
CI reuse_climb rc=0 4.0s
CI reuse_climb_refined rc=0 3.9s
CI reuse_climb_split rc=0 3.8s
CI reuse_climb_split_lin rc=0 3.8s
CI_CLIMB_DONE
```

8. **Default paths** (25 cases, `43f5fad` clean worktree vs this tree, frozen nets):
   **IDENTICAL**.

### GPU 0 gate (7b), float32, TF32 off

GPU 0 was shared with another job during every run here (its memory and
utilisation appear in the telemetry). The CPU cores were also shared. All GPU
timings and utilisation numbers below are from that shared GPU. **All CUDA runs use
`climb_relations=off`**: the committed step-4 relation search draws on a CPU
generator without a device argument and fails under the CUDA default device. That
fix is a separate commit. Script: `/tmp/ulw-climb-run.uDU8GZ/gpu7b.sh`.

```bash
gpu() { cd $root && env CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$root TMPDIR=$tmp PYTHONDONTWRITEBYTECODE=1 taskset -c 0-3 $py "$@"; }
gpu -m act.back_end.bab.climb_ab run --device cuda --dtype float32 --config climb_tensor --batch-size 16 \
  --set climb_relations=off [--set climb_wave_blocks=2|4] [--set climb_wave_overlap=true] --out $ab/step7_gpu_...
cpu -m act.back_end.bab.climb_ab compare $ab/step7_gpu_b2_off $ab/step7_gpu_b2_off_rep   # determinism control
cpu -m act.back_end.bab.climb_ab compare $ab/step7_gpu_b2_off $ab/step7_gpu_b2_on
cpu -m act.back_end.bab.climb_ab compare $ab/step7_gpu_b4_off $ab/step7_gpu_b4_on
gpu $tmp/gpu7b_resnet.py $ab/step7_gpu_resnet 64 128 1:off 2:off 2:on 4:off 4:on   # cifar100 prop 8420, node cap 128
gpu $tmp/gpu7b_resnet.py $ab/step7_gpu_resnet_timed 64 128 1:off 2:off 4:off --timed
```

1. **Determinism control:** two runs of B = 2 without overlap are **IDENTICAL**, so a
   bitwise gate is meaningful on this GPU.
2. **7b bitwise equal to 7a** (A/B suite, 27 runs, K = 16): B = 2 overlap off vs on
   **IDENTICAL**; B = 4 overlap off vs on **IDENTICAL**. Verdicts are 15 CERTIFIED /
   5 FALSIFIED / 7 UNKNOWN for every B, the same as CPU `climb_plain` (relations off).
3. **Larger instance:** `CIFAR100_resnet_medium` `prop_idx_8420`, `climb_tensor`, K = 64,
   128 nodes. Overlap off vs on gives the same verdict, metadata and every trace row
   for B = 2 and B = 4, with wall time and the CUDA sync count excluded. The only
   difference is in host syncs: at B = 4 one wave counts one fewer
   (66,061 vs 66,059 in total).

### Measurements

**Blocks drop no rows inside the wave on any instance run here.**

| Suite | B | Rows lifted inside waves | Discharged | Restricted |
|---|---:|---:|---:|---:|
| CPU A/B suite, K = 4 | 4 | 70 | 0 | 0 |
| CPU A/B suite, K = 16 | 4 | 70 | 0 | 0 |
| GPU A/B suite, K = 16 | 4 | 36 | 0 | 0 |
| ResNet | 4 | 12 lifts | 0 | 0 |

With B = 2 the lag reaches no block at all (block 1 meets the wave-start cores).
With blocks, the pre-pop Lift discharged 2 rows on the CPU suite (0 at B = 1):
earlier blocks' cores reach the next wave's pending rows sooner. Main bound rows
drop 233 → 229 and ν rows 260 → 256, the only work saved.

The cost is the plan's open trade-off: every block runs its own n_iters Adam
passes.

CPU float64, K = 16, `climb_tensor`, thread time over the `climb::` ranges, separate
timed runs (`step7_timed_k16_b{1,2,4}`, each **IDENTICAL** to its untimed twin; logs
`logs/step7/measure_step7_k16_b*.log`). Milliseconds summed over the suite:

| Range | B = 1 | B = 2 | B = 4 |
|---|---:|---:|---:|
| Bound | 5,584 | 8,268 | 11,136 |
| ν | 194 | 281 | 379 |
| Core | 238 | 391 | 495 |
| Lift (pre-pop/pre-split) | 123 | 164 | 204 |
| Block Lift | 0 | 0 | 55 |
| Branch | 51 | 72 | 100 |
| Pool | 82 | 96 | 108 |
| Fold | 18.7 | 18.4 | 18.2 |
| Merge | 1.3 | 1.9 | 2.9 |

| Count (K = 16) | B = 1 | B = 2 | B = 4 |
|---|---:|---:|---:|
| Bound calls | 79 | 130 | 180 |
| Adam iterations | 1,272 | 1,884 | 2,484 |
| Main bound rows | 233 | 229 | 229 |
| Bound time per row (ms) | 24.0 | 36.1 | 48.6 |
| Bound time per Adam iteration (ms) | 4.39 | 4.39 | 4.48 |

Bound time per Adam iteration does not depend on the number of rows in the call.
On these nets one iteration costs the same at K/B rows as at K rows, so the GEMM
work is far from width-bound, and time per row grows almost linearly with B.

The same holds on GPU 0. On the ResNet instance, timed with a CUDA sync around each
bound call:

| B | Bound calls | Mean rows per call | Bound time | Time per row | Adam iterations |
|---:|---:|---:|---:|---:|---:|
| 1 | 11 | 11.7 | 51.0 s | 395 ms | 1,100 |
| 2 | 20 | 6.5 | 95.8 s | 743 ms | 2,000 |
| 4 | 32 | 4.0 | 156.1 s | 1,210 ms | 3,200 |

The rows bound are the same (129) in all three. A call costs 4.6–4.9 s whatever its
width. Rows per bound-second at K/B rows relative to K rows (the GEMM efficiency
the plan asks for) is 0.53 at B = 2 and 0.33 at B = 4.

Other counts:
- **Bytes per row by field:** unchanged for every B (S 960, alpha 7,680, eta 7,680,
  lam 512, decisions 36, scalars as in Step 6). Held blocks are the rows the pop
  already gathered; no per-row field was added.
- **Bound rows by kind:** replay, recheck and complement are 0 for every B.
- **Cores by source:** 70 / 67 / 67 bound sources at K = 16 (B = 1 / 2 / 4); relation
  cores as in Step 4.
- **Host syncs:** the CPU counter reads 0 per wave. On GPU the counter sees about
  183–185 syncs per bound call on the A/B suite and about 2,100 on the ResNet
  instance, almost all in the solver and status path. The block Lift adds one read
  per block.

**GPU 0 telemetry** (1 s samples from `telemetry/gpu.csv`, shared GPU; the other
job's memory and utilisation are included):

| Run | Window s | util mean % | util p10 % | peak mem MiB | mean power W |
|---|---:|---:|---:|---:|---:|
| A/B suite B = 1 | 21 | 5.7 | 0 | 608 | 74.3 |
| A/B suite B = 2 off | 31 | 53.7 | 0 | 6,380 | 117.0 |
| A/B suite B = 2 on | 30 | 59.4 | 5 | 6,412 | 121.0 |
| A/B suite B = 4 off | 43 | 85.9 | 51 | 6,626 | 188.4 |
| A/B suite B = 4 on | 39 | 71.9 | 7 | 6,666 | 136.0 |
| ResNet B = 1 | 65 | 76.7 | 15 | 14,902 | 184.6 |
| ResNet B = 2 off | 106 | 85.6 | 18 | 23,236 | 181.0 |
| ResNet B = 2 on | 87 | 89.3 | 90 | 17,776 | 174.9 |
| ResNet B = 4 off | 151 | 92.8 | 94 | 23,640 | 179.3 |
| ResNet B = 4 on | 145 | 85.5 | 15 | 23,642 | 181.6 |

These numbers do not isolate CLIMB. This process allocated at most 4.9 GiB
(`max_memory_allocated`) on the ResNet instance, against 15–23 GiB used on the
device. The A/B suite nets are tiny, and the jump from 608 MiB to over 6 GiB
between the first two windows is the other job starting. Power is listed only as a
saturation signal. No saturation claim follows from these windows. In particular,
the p10 changes between overlap off and on track the other job, not idle gaps
between our waves.

### Deviations and coverage

- **No host read inside a wave is not reached (7b).** The plan asks for the row
  mask and core count on the device, no `.item()` inside a wave, and one host read
  at the wave end. The block Lift keeps its mask on the device until the block
  starts and reads it once there, because compacting the block needs its size on
  the host. The bound itself does about 183 (A/B suite) to about 2,100 (ResNet)
  host syncs per call, in the existing solver, the status list and branching.
  Removing those needs `DualSolver` changes beyond the ones the plan names, which
  is a section 11 stop condition, so they are not attempted. Branch also stays on
  the compute stream (split selection reads decisions on the host); only Lift moves
  to the schedule stream.
- **Optional CUDA graph capture** of one Adam iteration: not done. Its precondition
  (a sync-free iteration) is the item above.
- **Rows dropped inside the wave are zero** on every instance run here. 7a's gain
  needs cores that arrive within a wave and apply to rows still waiting. With
  K = 4 to 64 and lag 2, only blocks 2 and later can gain, and the cores read on
  these instances never matched a waiting row. Meanwhile the extra Adam passes cost
  1.5–3× bound time per row (tables above). On this evidence B = 1 stays the right
  setting (section 10 Q4). Blocks need larger waves, where later blocks are many
  and cores arrive often, before they can pay off.
- **Coverage.** Discharge, restrict, the lag and `drain` inside a wave are covered
  by `_check_wave_blocks` only; no suite run discharged or restricted a held row.
  The out-of-memory requeue of held rows did not run (the planner is inactive on
  CPU, and no GPU run hit OOM). Overlap's stream ordering is exercised end to end on
  GPU 0: A/B suite B = 4 (26 block Lifts) and ResNet B = 4 (12 block Lifts). B = 2
  launches no block Lift by construction.
- **CUDA runs use `climb_relations=off`** (reason above). The CPU gates use the
  preset as committed.
- `climb_ab.py` changed (random MLP device and dtype), so its random nets run on
  CUDA and in float32. CPU dumps are unchanged (gate 4).

## Fixes after the step gates

### Step 0 fix — bab self-test trace schema (`4863ec8`)

Step 0 adds `climb_*` pass counters to every wave-trace row of a CLIMB run.
Three `python -m act.back_end.bab.bab` self-tests (terminal LP, OOM recovery,
pre-pop pool) asserted exactly ten fields per row, so the BaB CI workflow
step `coverage run -p -m act.back_end.bab.bab` failed from `8a7cc9c` on; the
CLIMB CI subset used by the step gates does not run it. The three checks now
share `_assert_trace_schema`: the ten base fields are always present, runs
without CLIMB have no other field, CLIMB runs add only `climb_*` counters.

- `python -m act.back_end.bab.bab` (CPU float64): fails at `062ee25`, passes
  at `e5a2c18` and after the fix.
- From step 5 on, every step gate also runs `python -m act.back_end.bab.bab`.

### Step 4 fix — relation samples on a CUDA default device (`a0465fb`)

`climb_relations.root_inputs` drew `torch.rand` with a CPU `torch.Generator`
but no `device`, so with CUDA as the default device `seed_relations` raised
`Expected a 'cuda' device type for generator but found 'cpu'` and the
`climb_tensor` preset could not run on a GPU. All step gates run on CPU, so
none reached it; a GPU run of the preset on a VNN-COMP 2026 CIFAR100 ResNet
did. The draw now names the CPU; samples move to the bounds' device as before.

- CPU float64: the `climb_tensor` A/B suite is IDENTICAL to `43f5fad`; the
  climb self-test passes.
- GPU float32, CIFAR100_resnet_medium prop_idx_5316: `climb_plain` and
  `climb_tensor` (relations on) both certify at the root (1 node, 4.8 GiB
  peak), where `climb_tensor` raised before.
- On the merged tree (`45f80c8` + fix): climb and bab self-tests pass.

### Regression checks beyond the CLIMB CI subset

- Non-CLIMB default paths: 25 cases (plain `--bab` default with
  TorchLPSolver, `dual`, the VNN-COMP gain runner profile, `climb_split`,
  `climb_split_lin` on five CI nets; fixed node cap, no time limit, one
  frozen copy of the net files) are IDENTICAL between `e5a2c18`, `4863ec8`,
  `aa1c0a7`, `43f5fad` and `45f80c8`.
- `python -m act.back_end --generate` draws a fresh random base seed, so the
  CI net files differ between checkouts; every cross-checkout A/B above was
  run on byte-identical net files.
- The four CI workflows `act-bab.yml`, `act-backend-float32.yml`,
  `act-backend-float64.yml` and `act.config.yml` were replayed step by step
  (CPU) on `e5a2c18`, on `4863ec8` (steps 0-4 and the step 0 fix) and on
  `a0465fb` (steps 0-7 and both fixes): all 52 steps return 0 on each.

## Root: one input box for neuron-split rows

A neuron split changes a row's activation literals, never its input box
X = [lb, ub]. Before this change the legacy pool of `climb_plain` stored one
lb/ub row per subproblem: `_child_lanes` gathered lb and ub for every child
with `index_select`, and every push concatenated the whole resident pool, X
included. The slab (`climb_tensor`) already stored X once and expanded it on
pop, but `split_neurons` still gathered a temporary X per child through
`_child_lanes`.

- `node.py`: `_shared_box(row, rows)` is `rows` views (row stride 0) of one
  stored row. `_gather_box`, `_concat_box` and `_move_box` keep such a box as
  that one row in `select`, `concat`, `to` and `_child_lanes`; a materialized
  box takes the old `index_select`, `cat` and `to`. Two shared boxes
  concatenate without a copy only when they view the same storage.
  `split_input` and `split_input_nary` write their children's box, so they
  make it contiguous first: input-split children own their rows and the shared
  row is never written.
- `bab.py`: `verify_bab_batched` stores the root box as one shared row when
  the run branches on neurons (`_neuron_branching_supported`) and starts from
  one root lane; input-domain runs keep per-row boxes.
  `SubproblemBatch.from_bounds` is unchanged.
- `multi_split.py`: the FSB/gain probe batch gathers its box with
  `_gather_box`.
- No `BaBConfig` field: the layout change leaves every result identical (gate
  below) and applies to every neuron-branching run, so no preset changes.

### CPU float64 gate (and one GPU run)

- One X: a probe wraps `push` and `pop` of both pools (legacy and slab) and
  `_child_lanes` (node and frontier) and checks that every batch holds lb and
  ub as row-stride-0 views of the root's stored row. `climb_plain` and
  `climb_tensor` on `mlp_plain_3x8_64x64`, `cnn2d_plain_4x1x8x8`,
  `layer_testing_bab_deep` and `layer_testing_climb_reuse`: 214 batches,
  0 violations, no input split. GPU float32, the VNN-COMP runner on
  `TinyImageNet_resnet_medium` `prop_idx_4409` (30 s): 14 batches,
  0 violations.
- `climb_ab --config climb_plain` and `--config climb_tensor` with merge on,
  against `5b1df57`: IDENTICAL. The default A/B suite against `step0_ref2`
  (`e5a2c18`): IDENTICAL. The 25 non-CLIMB default paths against `5b1df57`:
  IDENTICAL. The comparisons ignore `climb_pool_bytes_copied` and
  `climb_bytes_per_row_by_field`, the counters this change moves.
- bab, climb and climb_running self-tests, `check_parity` and the eight CLIMB
  CI commands: rc 0.
- Input splits: children of a shared-box parent through `split_input` and
  `split_input_nary` are contiguous and cut at the expected coordinates, and
  the shared row is unchanged (scratch check). The four input-split steps of
  `act-bab.yml` ("BaB on VNNLIB — acasxu input splitting", "… safenlp
  LP_EMBEDDING input splitting", "BaB split — input split (ACT nets)", "BaB
  split + bounding — N-ary split + SA order"), run with the workflow's
  environment, return 0 on this change and on `5b1df57`, with the same
  verdict lines (1, 13, 2 and 2).

### Measurement

- `climb_pool_bytes_copied` over the CPU A/B suite (27 cases): `climb_plain`
  5,469,938 → 5,084,114 bytes (−7.1%; MLP −13.8%, conv −3.2%, the lb/ub
  share of a row there); `climb_tensor` with merge 3,297,575 unchanged (the
  slab already stored X once; the removed copy is the per-child gather, which
  this counter does not count).
- On the VNN-COMP ResNets X is 2 × 12 KiB per row (CIFAR100, float32) or
  2 × 48 KiB (TinyImageNet). On `prop_idx_4409` the `climb_plain` pool held
  460 to 670 rows, so each push re-copied 43 to 63 MiB of X before this
  change.

## Root: kernel policy, CUDA graph replay and root iterations

After the 400-instance comparison, a phase timing of the root on the
VNN-COMP ResNets (`profile/root_phases`) showed where ACT spends its fixed
cost: on CIFAR100 large `prop_idx_6591`, 12.9 of 14.5 s go to the root
refinement of intermediate bounds (20 Adam iterations per chunk of up to 3,234
one-hot rows), and an alpha/eta iteration launches about 1,300 kernels. The
DualSolver restriction of plan section 11 was lifted for this work. Every
change is off by default.

- `dual_tf/kernels.py` (new) owns how bound passes map onto kernels; its
  policy is `DualConfig.fast_kernels`, set for each `verify_bab_batched` call.
  Under it, `dual_conv2d_backward` makes one `conv_transpose2d` call per layer
  and splits by output channels only above a 1 GiB result (the reference
  always uses 32-channel calls), and `dual_relu_backward` on CUDA runs the ReLU
  relaxation as one Triton kernel for values and one for gradients
  (`dual_tf/triton_relu.py`), after the stable-layer alpha rule, so both paths
  treat `[0, 0]` intervals alike.
- `DualConfig.cuda_graph`: an alpha/eta iteration with fixed intermediate
  bounds (bound pass, backward, capturable Adam step, learning-rate decay,
  projection) is recorded once and replayed, with best alpha, eta and lambda
  tracked on the device and at most one host read per iteration
  (`solver/dual_iterations.py`). Iterations that refresh intermediate bounds,
  CPU tensors and runs already under capture stay eager, with a debug log line
  naming the reason.
- `DualConfig.interval_conv`: on CUDA, the forward interval Conv2D (and the
  radius term of the linear-bound composition) runs as one Triton pass
  (`dual_tf/triton_interval_conv.py`) that accumulates only nonnegative
  products for the radius, so the radius is nonnegative by construction; the
  reference disables cuDNN for that convolution because Winograd returns
  negative values for a nonnegative pair. The layer shape is a runtime
  argument, so one compiled kernel serves every layer.
  `DualConfig.rigorous_rounding` (requires `interval_conv`) widens the result
  by a bound on the float rounding of each dot product so it contains the exact
  result; on linear bounds it applies only when the input coordinates are
  nonnegative and otherwise falls back to the box.
- `BaBConfig.intermediate_refine_iters` (default 20, the previous fixed value)
  sets the Adam iterations of the root refinement chunks.
- VNN-COMP runner: `--fast-kernels`, `--cuda-graph`, `--interval-conv`,
  `--rigorous-rounding`, `--root-refine-iters` and `--presolve-n-iters`.

### CPU float64 gate

- With every option off, against `fda7907`: `climb_ab --config climb_plain`
  and `--config climb_tensor` with merge on IDENTICAL, the default A/B suite
  against `step0_ref2` IDENTICAL, the 25 non-CLIMB default paths IDENTICAL;
  bab, climb, climb_running and tf_smooth self-tests, `check_parity` and the
  eight CLIMB CI commands rc 0 (rerun on `00a1b8f`, all seven commits).
- Fused ReLU against the reference on GPU float32 (refinement, presolve,
  wave, shared-alpha and no-alpha shapes): values, row sums and gradients
  within 2.6e-7 relative, 0 mismatching elements. An earlier version passed an
  intercept gradient at `nu` exactly 0, where the reference's `clamp(max=0)`
  passes none (11 of 2.1e8 elements on random input); the kernel now matches.
- CUDA graph on CIFAR100 `prop_idx_431`: the replayed margins exceed an eager
  evaluation of the same saved alpha/eta/lambda state by at most 9.5e-7.
- Interval Conv2D (`profile/interval_conv/REPORT.md`): a forced FP32 Winograd
  convolution of a nonnegative radius and `|W|` returns 665 negative values
  (minimum -0.5), the Triton kernel and the cuDNN-disabled reference none. Over
  39 conv layers of the CIFAR100 large and TinyImageNet ResNets, 390,000
  inputs sampled from random boxes and evaluated in float64 all lie inside the
  rigorous intervals; the non-rigorous kernel agrees with the reference to
  1.2e-6 relative. On the root of `prop_idx_6591`, `fast_kernels` alone gives
  forward bounds equal to the reference bit for bit and never calls the Triton
  kernel; with `interval_conv` the bounds agree to 2.5e-6.

### Measurement

Root verification time on an idle RTX A5000, float32, TF32 off,
`verify_bab_batched` stopped after the root (root lower bound in
parentheses; 0 failed graph captures):

| Instance | Options off | `cuda_graph` | `fast_kernels` + `cuda_graph` | same + refine 5, presolve 20 |
|---|---:|---:|---:|---:|
| CIFAR100 large `prop_idx_6591` | 14.56 s (0.0326) | 14.05 s (0.0326) | 9.04 s (0.0326) | 4.53 s (0.0306) |
| CIFAR100 medium `prop_idx_431` | 8.46 s (-0.2140) | 3.51 s (-0.2140) | 3.64 s (-0.2140) | 2.85 s (-0.2162) |
| TinyImageNet `prop_idx_4409` | 18.45 s (-1.0124) | 13.06 s (-1.0124) | 8.35 s (-1.0124) | 4.01 s (-1.0150) |

- The kernel options keep the root bound and cut root time 1.6x to 2.3x;
  fewer root iterations reach 3.0x to 4.6x and loosen the bound by at most
  0.0026 (6591 stays proved at the root).
- The root of 431 is launch-bound, so the graph alone gives 2.4x; 6591 is
  dominated by refinement chunks of 1,260 to 3,234 rows, which are
  compute-bound, so the graph gives almost nothing there and the fused
  kernels and fewer refinement iterations carry the gain; 4409 gains from
  both.
- Conv2D backward on the 20 conv layers of CIFAR100 large: 22.5 → 8.2 ms at
  128 rows, 191 → 111 ms at 1,024 rows, 1,595 → 959 ms at 8,192 rows (peak
  memory 6.1 → 9.8 GiB there, hence the 1 GiB split). Fused ReLU, forward plus
  backward: 1.3x to 3.1x across the shapes above.
- End to end on the 30 development rows (`speed/dev30.csv`, 100 s timeout,
  GPU 0), the VNN-COMP runner with the `f_final` arguments plus
  `--fast-kernels --cuda-graph` (h1) against `f_final`: 20 solved against 19
  (CIFAR100 large `prop_idx_415` gained, nothing lost, no `sat`/`unsat`
  disagreement); on the 13 rows both prove `unsat`, median 23.8 s against
  35.9 s (1.51x) and total 295 s against 431 s. Mean GPU-0 utilization over the
  instance windows fell from 40.0% to 30.2% (same averaging for both): the
  bound passes take less GPU time, so host-side work (BaB bookkeeping, attack,
  model load) is a larger share of each instance.
- A phase timing of the runner (`profile/scripts/runner_phases.py`) on
  CIFAR100 large `prop_idx_9084` (proved at the root): process start and
  imports 2.8 s, model load 1.5 s, attack 2.0 s, conversion 0.3 s,
  verification 4.8 s (forward bounds 1.3 s, refinement 3.3 s, presolve 0.2 s),
  result written at 11.8 s; the process then exited at 22.3 s. The 10.5 s are
  interpreter and CUDA teardown, not Python cleanup (`gc.collect` 0.15 s, CUDA
  cache release 0.03 s). The runner now leaves with `os._exit` after flushing
  (`0a10dff`): 9084 `unsat` in 11.8 s instead of 22.1 s end to end.
- h1 plus `--root-refine-iters 5 --presolve-n-iters 20` (h3), same rows and
  GPU: 20 solved (the same rows as h1), no disagreement; on the 14 rows both
  prove `unsat`, 327 s against h1's 354 s, faster on 11 of them.
- h1 plus `--interval-conv` (h4, GPU 1): 20 solved (the same rows), 354 s on
  the 14 rows both prove `unsat`, equal to h1. The warmed forward pass is
  faster (CIFAR100 large root, 1.30 to 0.74 s), but a fresh process spends
  about 0.5 s more on its first forward pass, and the first run of each
  network on a machine compiles the kernel (1.7 to 3.5 s measured). The option stays
  separate from `fast_kernels` for that reason.

## BaB: kFSB branching, per-lane reads and wave sizing

With the root options above, a per-wave profile of TinyImageNet
`prop_idx_4409` (`profile/scripts/wave_profile_nogui.py`,
`sync_callers_nogui.py`, `trace_busy.py`; 60 s, GPU 1) ran 39 waves and
6,748 nodes, with about 940 host synchronizations per wave. Over three
sampled waves the GPU was busy 51% of the time (kernel and copy intervals
merged); the three longest idle stretches (74 to 98 ms, one per wave, 11% of
the window) are CUDA graph capture plus the release of the previous graph's
memory pool, and most of the rest are short gaps between small kernels. An
earlier profile had passed `on_progress`, which turns on the progress
emitter: it adds about 9,200 synchronizations per wave and cut that run to 14
waves. The runner never enables it. Every change below is off by default.

- kFSB (`a635bb0`): `branching_method` `"kfsb"` (runner `--branching kfsb`,
  7 candidates, reduce `max`, the alpha-beta-CROWN setting) shortlists the
  top BaBSR and intercept scores of every lane and bounds both children of
  every shortlisted neuron in one batched dual pass per wave, with the
  parent's alpha and eta, sized by the frontier memory budget; the probe
  bounds only rank candidates. The same commit fixes FSB, which replayed only
  the active phase of each candidate against an all-zero objective, so every
  candidate tied and the choice fell back to the heuristic (on 4409 no child
  was proved in 1,517 nodes). The `fsb` method therefore ranks differently
  now; the FSB workflow check passes.
- Per-lane reads (`59701e5`): the dual batch statuses and the counterexample
  check read the whole flag tensor with one `tolist()` instead of
  `bool(t.item())` per lane.
- Wave sizing (`4655fcc`): with the CUDA memory planner on, K is the free
  budget divided by the planner's bytes per lane, the maximum over every wave
  of the run. The root wave carries every spec row on one lane and set that
  maximum for the whole run (37.7 MiB per lane on 4409, against 17 to 23 MiB
  for child waves). `BaBConfig.frontier_lane_window` (runner
  `--frontier-lane-window`, default 0 keeps the run maximum) takes the
  maximum over the last N waves.
- Not adopted: a patches-mode backward pass for the root refinement (branch
  `perf/patches`, `8bb3470`, report `profile/patches/REPORT.md`). It agrees
  with the dense path to 2e-14 in float64 on a CPU conv net and to float32
  summation order on the ResNets (coefficients within 2.4e-7, root lower
  bounds within 4.8e-6), but root verification is 1.40x faster only on
  CIFAR100 large `prop_idx_6591` at 20 refinement iterations and 0.93x to
  1.05x elsewhere, with no gain at 5 iterations: the feature maps are 32x32 to
  8x8, so receptive fields cover the map after a few layers. Also not
  adopted: one CUDA graph memory pool shared across waves, 23% faster in a
  capture-and-replay microbenchmark (`profile/scripts/graph_pool_bench.py`)
  but 11x the peak reserved memory (6.6 against 0.6 GiB), because blocks of
  destroyed graphs were not reused.

### CPU float64 gate

- With every option off, on `4655fcc` against the `fda7907` baselines:
  `climb_ab --config climb_plain` and `--config climb_tensor` with merge on
  IDENTICAL, the default A/B suite against `step0_ref2` IDENTICAL, the 25
  non-CLIMB default paths IDENTICAL; bab, climb, climb_running and tf_smooth
  self-tests, `check_parity` and the eight CLIMB CI commands rc 0.

### Measurement

RTX A5000, float32, TF32 off, the VNN-COMP runner options of h3 above.

- 4409, worst lower bound after 30 waves: kFSB -0.122, BaBSR -0.406, fixed
  FSB -0.263, at 40, 73 and 67 nodes/s (`profile/kfsb/4409_waves.csv`).
- 30 development rows, h3 plus `--branching kfsb` against h3: 21 solved
  against 20 (TinyImageNet `prop_idx_736` gained, nothing lost, no
  `sat`/`unsat` disagreement), 41,220 against 51,578 nodes on the 24 paired
  BaB rows (`profile/kfsb/REPORT.md`).
- Per-lane reads on 4409 for 60 s: host synchronizations 940 to 425 per wave,
  with the same 39 waves and 6,751 against 6,748 nodes: those reads overlapped
  GPU work rather than stalling it.
- Wave sizing on 4409 for 60 s (`profile/scripts/mem_safety.py`), no OOM in
  any run:

  | `--frontier-mem-safety` | Window | Nodes | Largest wave | Peak memory |
  |---|---:|---:|---:|---:|
  | 0.6 | 0 | 6,500 | 281 | 5.4 GiB |
  | 0.8 | 0 | 7,540 | 369 | 7.8 GiB |
  | 0.9 | 0 | 7,923 | 415 | 8.2 GiB |
  | 0.8 | 8 | 8,556 | 525 | 9.6 GiB |
  | 0.9 | 8 | 8,354 | 595 | 11.1 GiB |

  Above about 500 lanes the wave time grows with the lane count, so 0.8 with
  a window of 8 is the setting used below.
- 30 development rows on the merged code, h3 plus `--branching kfsb
  --frontier-mem-safety 0.8 --frontier-lane-window 8` (h5): 22 solved against
  20 for h3 and 19 for `f_final` (TinyImageNet `prop_idx_736` and
  `prop_idx_4409` gained over h3, nothing lost, no `sat`/`unsat`
  disagreement). On the 14 rows h5 and h3 both prove `unsat`, 207 s against
  327 s; h3 predates the runner exit fix, which is worth about 10 s per
  CIFAR100 large row. Against alpha-beta-CROWN on the same rows (its
  400-instance run): 22 solved against 23 (TinyImageNet `prop_idx_2448` only
  alpha-beta-CROWN), and on the 16 rows both prove `unsat`, median 12.7 s
  against 23.3 s and total 266 s against 396 s. GPU 0 over the 23 instance
  windows with telemetry: mean utilization 32.3% and mean power 121 W (h3:
  22.6% and 105 W), median peak memory 13.9 GiB (h3: 9.4 GiB).

## BaB: one lane per spec row, and a batched PGD pre-search

In the second 400-instance run, 40 instances were solved by alpha-beta-CROWN
only, 35 of them `unsat`. Three of those, TinyImageNet `prop_idx_1637`, `9827`
and `3306`, were traced with `profile/scripts/refresh_cmp.py` (one BaB run of
60 s, worst lower bound after 50, 100, 250 and 1,000 bounded subproblems):

- The root bounds agree with alpha-beta-CROWN's (-0.860, -0.692, -0.720
  against -0.856, -0.691, -0.717), and so do the unstable neurons per ReLU
  layer on 9827. Twenty root refinement iterations instead of five,
  alpha-beta-CROWN's learning rates, and 50 child iterations instead of 20
  leave the worst bound after 1,000 subproblems unchanged on all three;
  `split_refresh_linear` tightens it only on 1637 (-0.452 to -0.185).
- alpha-beta-CROWN's interval clipping is not the difference: without
  `clip_interm_domain` it still proves 9827 with 262 domains (246 with it)
  and 2448 with 1,202 (1,132).
- After its root, alpha-beta-CROWN reports 195 of 199 rows of 9827 verified
  and opens one BaB domain per remaining row. ACT kept the remaining rows
  together in one root lane, so every split served all of them. Bounding one
  remaining row per run (`profile/scripts/row_probe.py`) proves all 14 rows
  of the three instances, 4 to 10 s each except row 124 of 3306 (30.6 s);
  9827's four rows need 662 nodes together, against more than 3,000 without
  a proof in 60 s with the rows in one lane.

Changes, both off by default:

- Row lanes (`af637a4`): `BaBConfig.spec_row_lanes` (runner
  `--spec-row-lanes`) gives each row left unproven by the root presolve its own
  lane. `SubproblemBatch.spec_rows` records a lane's rows, the root lane's
  dual state moves its spec axis onto the lane axis, and `solve_spec_batch`
  takes each lane's rows of the spec matrix and thresholds. A property whose
  rows must all hold is proved exactly when every row is proved over the whole
  box; `UNSAFE_LINEAR` has no presolve and keeps one lane. CLIMB must be off
  (`ConfigError`), because a core proved for one row does not hold for
  another; on the three instances, `babsr` with kFSB bounds as tightly as
  `climb_plain` with kFSB and is faster.
- PGD pre-search (`6355627`): runner `--attack pgd` runs projected
  sign-gradient ascent with momentum on the GPU, the centre plus 10 uniform
  restarts for 100 steps in one batch, restarts aimed at different runner-up
  classes, every candidate checked by the existing counterexample validation.
  It replaces a pre-search that reached about five fuzzer iterations in 2 s.

Not adopted, measured on the same instances: joint splits while the frontier
is narrow (`ramp_split_levels` 2 below 32 lanes, which use BaBSR's neuron
choice) made all three slower (9827 24.1 s and 4,968 nodes against 7.4 s and
256); `auto_batch_cap` 4096 instead of 1024 left CIFAR100 medium
`prop_idx_8502` at 24,031 nodes in 60 s against 23,728; kFSB reduce `min` was
mixed (9827 tighter and faster, 1637 slower).

### GPU float64 gate

From this change on, the regression gate runs on GPU 0 in float64, against
baselines of the previous commit computed the same way; a repeated baseline
was bitwise identical. With every option off, on `perf/row-lanes`
(`c0bf030`, code identical to `af637a4`): `climb_plain`, `climb_tensor` with
merge and the default A/B suite IDENTICAL, the 25 default paths IDENTICAL,
`check_parity` and the eight CLIMB CI commands rc 0. The module self-tests
pin the CPU device and are not part of this gate. In a process where CUDA is
initialized, the bab self-test's simulated memory planner reached
`torch.cuda.max_memory_reserved` on a CPU device; the self-test now stubs it
like `max_memory_allocated`.

### Measurement

RTX A5000, float32, TF32 off; `--config babsr --branching kfsb` with the root
and budget options of h5 above.

| Instance (rows after the root) | All rows in one lane, 60 s | Row lanes | alpha-beta-CROWN |
|---|---|---|---|
| TinyImageNet 9827 (4) | `UNKNOWN` | 7.4 s, 256 nodes | 32.2 s, 246 domains (33.5 s in a rerun) |
| TinyImageNet 1637 (7) | `UNKNOWN` | 9.9 s, 865 nodes | 30.9 s, 244 domains |
| TinyImageNet 3306 (3) | `UNKNOWN` | 36.0 s, 8,013 nodes | 34.2 s, 470 domains |

- 30 development rows with row lanes (h6): 22 solved, as for h5, with no
  `sat`/`unsat` disagreement and six valid witnesses; on the 16 rows both
  prove `unsat`, 224 s against 266 s.
- PGD on the five instances alpha-beta-CROWN proves `sat` and ACT had missed:
  all five found in 0.5 to 0.7 s (4.9 to 5.6 s end to end), witnesses valid;
  30 development rows: 22 solved, six valid witnesses.
- CIFAR100 medium `prop_idx_4164` and `8502` stay `UNKNOWN` in 60 s with row
  lanes, at 11,559 and 23,728 nodes against about 3,190 in one lane. On 4164
  the frontier stays at 4 to 10 lanes for most waves (each wave about 0.14 s);
  on 8502 every wave is at the 1,024-lane cap with 10.9 GiB in use.
- 400 instances on `af637a4` with `--config babsr --branching kfsb
  --spec-row-lanes --attack pgd` and the h5 root and budget options (two
  GPUs, 100 s timeout): 302 solved (71 `sat`, 231 `unsat`) against 286 on
  `7968078` and 325 for alpha-beta-CROWN; 16 gained and none lost against
  `7968078`, no `sat`/`unsat` disagreement, 71 valid witnesses. On the 231
  rows both prove `unsat`, median 10.8 s against 22.8 s for
  alpha-beta-CROWN; PAR2 23,074 against 22,786. The 24 rows only
  alpha-beta-CROWN solves are all `unsat`.
- Not adopted: joint splits of kFSB's 2 or 3 best distinct probed neurons
  below 32 branching lanes (9827 6.7 s, 1637 7.6 to 8.1 s, 3306 34.1 to
  35.2 s; 4164 and 2448 still open after 60 s) and kFSB reduce `min` with row
  lanes (2448 still open).

## BaB: kFSB probes every candidate on a wide frontier

With row lanes, 24 instances were still solved by alpha-beta-CROWN alone, all
`unsat`; on six of them ACT bounded 4 to 26 times as many subproblems as
alpha-beta-CROWN visits domains. On TinyImageNet `prop_idx_2448` the worst
bound of row 162 stayed at -0.33213 from depth 6 to depth 9, and at exactly
the same values with reduce `max` or `min`, joint splits of 2 or 3 neurons,
alpha-beta-CROWN's learning rates, `lr_beta` 0.5, and without CUDA graphs or
fast kernels; one child iteration instead of 20 gave -0.74, so the
optimization itself was effective and the flat bound came from the split
choice.

Per-lane traces (`profile/scripts/lane_trace.py`) and a log of the probe
showed the cause: `filtered_choices` probed `min(candidates, row_cap // (4 *
lanes))` neurons per lane, and `row_cap` is the effective batch capped by the
memory planner's free rows (30 to 460 here). On 2448, 26 of 36 waves probed
no candidate at all and fell back to the BaBSR choice; only the root probed
all seven. Every kFSB figure above, and the third 400-instance run, was
therefore mostly BaBSR after the root. Forcing the full shortlist proved 2448
in 15.8 s with 1,136 subproblems (alpha-beta-CROWN: 43.6 s, 1,132 domains).

Change (`2c4879d`): every lane probes its full shortlist; lanes are probed in
passes of at most `row_cap` rows, so one pass needs no more memory than
before. Only `fsb` and `kfsb` use this path, and no preset or CI command
selects them.

Also found and left as is: `TopKBounding.push` fills a missing lower bound
with 0, and the parent-bound clamp in `bab.py` then carries 0 to every
unproved node, so `depth_bound_blend` orders by depth only. Pushing the root
with its real bound made the search slower on all four instances measured
(2448 7,795 subproblems in 60 s against about 14,000; 4164 9,000 against
11,559; 3306 36.6 s against 36.0 s), and the order does not change which
nodes must be proved.

### GPU float64 gate

With every option off, on GPU 1 in float64 against `01aa601` (baselines
recomputed on that GPU; a repeated baseline was bitwise identical):
`climb_plain`, `climb_tensor` with merge and the default A/B suite
IDENTICAL, the 25 default paths IDENTICAL, `check_parity` and the eight CLIMB
CI commands rc 0.

### Measurement

RTX A5000, float32, TF32 off; `--config babsr --branching kfsb
--spec-row-lanes` with the root and budget options of h5, 60 s per instance.

| Instance | Before (100 s) | After | alpha-beta-CROWN |
|---|---|---|---|
| TinyImageNet 2448 | `UNKNOWN`, 24,632 subproblems | 15.2 s, 1,136 | 43.6 s, 1,132 domains |
| TinyImageNet 5773 | `UNKNOWN` | 16.4 s, 1,132 | 43.9 s, 1,112 |
| TinyImageNet 2936 | `UNKNOWN` | 19.1 s, 1,928 | 50.1 s, 1,762 |
| TinyImageNet 1238 | `UNKNOWN` | 28.5 s, 3,198 | 57.1 s, 3,114 |
| CIFAR100 large 8155 | `UNKNOWN`, 15,736 | 15.1 s, 498 | 35.2 s, 562 |
| TinyImageNet 3306 | 36.0 s, 8,013 | 10.0 s, 489 | 34.2 s, 470 |
| CIFAR100 medium 8502 | `UNKNOWN` | open at 60 s, worst bound -0.181 (-0.240 before) | 63.9 s |
| CIFAR100 medium 4164 | `UNKNOWN` | open at 60 s, worst bound -0.105 (-0.120 before) | 95.7 s |

- 30 development rows with the third run's options: 23 solved, as many as
  alpha-beta-CROWN (22 before; TinyImageNet 2448 gained, nothing lost), no
  `sat`/`unsat` disagreement, six valid witnesses; on the 17 rows both prove
  `unsat`, median 11.9 s against 26.8 s and total 232 s against 440 s.
- 400 instances on `2c4879d` with the third run's options (two GPUs, 100 s
  timeout): 323 solved (71 `sat`, 252 `unsat`) against 302 on `af637a4` and
  325 for alpha-beta-CROWN; 21 `unsat` gained and none lost against
  `af637a4`, no `sat`/`unsat` disagreement, 71 valid witnesses. PAR2 19,321
  against 22,786 for alpha-beta-CROWN. On the 252 rows both prove `unsat`,
  median 11.0 s against 25.7 s. The three rows only alpha-beta-CROWN solves
  are CIFAR100 medium `unsat` it proves in 88 to 96 s; on the 355 held-out
  rows never used in a diagnosis, 286 against 287. Mean GPU utilization over
  the instance windows 31.8% (alpha-beta-CROWN 24.7%).
- Child iterations. On the three rows left (CIFAR100 medium 1755, 5123,
  4164) ACT bounded 22,548 to 23,755 subproblems in 100 s against 26,642 to
  37,398 domains for alpha-beta-CROWN, which optimizes each BaB round for 8
  iterations. With `--child-n-iters 8` instead of 20, 1755 and 5123 are
  proved in 81.4 and 92.0 s (27,919 and 31,131 subproblems) and 4164 stays
  open at 33,710; 10 iterations proved only 1755. On the 30 development rows,
  8 iterations solve 24 (TinyImageNet 4435 gained, which alpha-beta-CROWN
  does not solve), nothing lost, no disagreement.
- 400 instances on `0e61dfb` with `--child-n-iters 8` and otherwise the
  fourth run's options: 326 solved (71 `sat`, 255 `unsat`) against 323 with
  20 iterations and 325 for alpha-beta-CROWN; 1755, 5123 and 4435 gained,
  none lost, no `sat`/`unsat` disagreement, 71 valid witnesses. PAR2 18,809
  against 22,786. On the 254 rows both prove `unsat`, ACT is faster on 242,
  median 11.0 s against 25.8 s. alpha-beta-CROWN alone solves CIFAR100 medium
  4164; ACT alone solves TinyImageNet 1831 (`sat`) and 4435 (`unsat`).

## Counterexamples from verification only

In the fifth run 70 of the 71 `sat` answers came from the PGD pre-pass and one
(TinyImageNet 1831) from branch and bound; all 70 alpha-beta-CROWN `sat`
answers are `unsafe-pgd` in its logs. Counterexamples now count only when
verification finds them. The sixth run keeps every option of the fifth run on
`7a23f88` and drops the falsification pre-pass (`--fuzzing-seconds 0`: neither
PGD nor random fuzzing runs), so every `sat` comes from branch and bound.

Without the pre-pass only two kinds of row can change: the 70 attack-found
`sat` and the 74 unsolved rows. The run was stopped after 129 rows and the
remaining 90 rows of those kinds were rerun; the other 181 rows keep the fifth
run's result, which branch and bound reached after a failed PGD pass.

- 400 instances: 322 decided by verification (255 `unsat`, 67 `sat` from branch
  and bound) against 256 in the fifth run (255 and 1) and 255 for
  alpha-beta-CROWN, whose `sat` answers all come from its attack; 78 unsolved.
  All 67 witnesses valid; no `sat`/`unsat` disagreement.
- Branch and bound finds 67 of the 71 counterexamples of the fifth run (median
  9.0 s against 5.2 s with PGD, slowest 19.1 s). TinyImageNet 1513, 3243, 4713
  and CIFAR100 large 1515, which PGD found in about 5 s, stay open. No `unsat`
  answer changed.
- On the 254 rows both verifiers prove `unsat`, ACT is faster on 244 (median
  10.9 s against 25.8 s).
- On a frozen evaluation set of 317 held-out instances never used in a
  diagnosis or option choice (fixed before any further tuning, together with
  a work half and a locked half of the 73 rows neither verifier solves): 284
  solved by both, TinyImageNet 1831 by ACT only (branch and bound), TinyImageNet
  4713 by alpha-beta-CROWN only (its attack), 31 by neither.
- The fifth run's 326 against 325 therefore came from attack-found `sat`
  answers, and its option choice used CIFAR100 medium 1755 and 5123, which it
  then gained; it is not an independent verification lead.
- alpha-beta-CROWN rerun without its attack (`--pgd_order skip`) on its 145
  `sat` and timeout rows: none of its 70 counterexamples is found within 100 s
  (ACT's branch and bound finds 67 of the same 71), and CIFAR100 medium 9585
  becomes `unsat` (100.7 s): 256 decided by verification. Both verifiers prove
  255 `unsat` on the other rows, 254 of them on the same instances (ACT alone
  TinyImageNet 4435, alpha-beta-CROWN alone CIFAR100 medium 4164).

## Frontier planner: host budget and a GPU-resident frontier

On 64 of the 78 rows the sixth run left unsolved, the frontier planner
retried after out-of-memory failures that no CUDA allocation raised: once the
frontier had moved to host memory, every push failed the host budget (half of
the free pages, 9 GiB on a host with 488 GiB available) and each failure
halved the wave and lowered the batch cap for the rest of the run (CIFAR100
medium 2267: 9 retries, the last 30 s at one lane).

- `1d9da0a`: the host budget is half of `MemAvailable`, and the planner's own
  budget checks no longer lower the batch cap. 2267 reaches 27,817 nodes in
  95 s (14,989 before) with no retry. On the 78 unsolved rows, rows that had
  retries reach about twice the nodes and TinyImageNet 4713 becomes `sat` by
  branch and bound in 19 s (valid witness); the other 77 stay unknown (work
  half 0/37, locked half 0/36). With the kFSB row cap of `03a81b8` alone,
  4713 stays unknown with 8 retries.
- `4114e73`: runner `--no-frontier-offload` keeps the frontier on the GPU: the
  planner moved it to host memory before shrinking the wave, and later waves
  ran at 60-70% of the GPU rate. Rows that had moved reach 9-55% more nodes
  (2267 32,557; CIFAR100 large 9214 10,657 against 6,875), the others are
  unchanged, and none of the 37 work-half rows is decided, so the option
  stays opt-in.
- The remaining unsolved rows are open for alpha-beta-CROWN too (72 of 77);
  at the GPU rate they now reach (about 31-34k nodes on CIFAR100 medium,
  13-19k on TinyImageNet, 9-12k on CIFAR100 large) they need a stronger search
  or tighter bounds, not more throughput.

## Second review: soundness fixes

A second review of this branch found false properties certified, frontier
rows lost and a change of `fsb`. Each case is now in
`act/back_end/bab/soundness_regressions.py` (CUDA when available, float32 and
float64, run in the ACT BaB workflow) and fails on `4114e73`.

- Narrow ReLU intervals (C6): the upper slope `u / max(u - l, 1e-12)` (dual
  reference, Triton kernel, forward LeakyReLU) fell below `u / (u - l)` on
  intervals narrower than `1e-12`, and the scored `babsr` options certified
  `10^13 ReLU(10^-13 x) <= 0.5` on `[-1, 1]`. Ambiguous lanes divide by the
  exact width.
- Conv2D geometry (C7, second part): `_conv_args` reduced pairs to their first
  value and the backward pass dropped dilation and groups and took the output
  padding from the height only; stride `(1, 2)` with padding `(0, 1)`
  certified a false property. Pairs are kept per axis, dilation and groups
  reach the backward pass, and other parameter forms raise. The VNN-COMP
  ResNets use symmetric geometry only.
- Backward Conv2D memory (H4): splitting output channels does not shrink the
  `[rows, in_channels, H, W]` result of each call; the fast policy splits rows
  into a preallocated result. The claim that channel chunks sum bit for bit
  like one call is removed.
- MaxPool cache (C8): a cached dominant input was checked against the pooled
  box only, which two parent boxes with different dominant inputs can share
  (lower bound -1 for an objective of -2). A dominance is used only where it
  holds under the parent bounds of the pass (clamped at 0 for a ReLU parent).
- Wave blocks (C2): a block left the held queue before its Lift was
  collected, so an out-of-memory failure in the collect lost its rows; it now
  leaves after the collect, and recovery drops the pending Lifts.
- Merge rollback (C3): a slot released by a merge could be reused by a child
  of the same wave and then marked live again by a rollback. Released slots
  reach the free stack when the wave commits.
- Configuration (C5): `BaBConfig.validate()` runs again when
  `verify_bab_batched` starts, so CLIMB with `spec_row_lanes` set after
  construction is refused.
- Input-split rows (H1): the tensor frontier stores the root box only; rows
  with their own box use the compatibility pool instead of coming back
  widened to the root.
- `fsb` (H2): `a635bb0` mapped `fsb` to the batched filtered probe, which
  turned `climb_refined` on random MLPs 47 and 113 from certified to unknown
  within 24 nodes. `fsb` is the original FSB again (traces equal to
  `4bab424`) and keeps the weakness `a635bb0` found (tied probes fall back to
  BaBSR); the batched probe is `kfsb`, and `kfsb_candidates=3`,
  `kfsb_reduceop="min"` reproduce what `fsb` had become.
- SAT witnesses (H3): before publishing `sat`, the runner reads the witness
  back, parses the original VNNLIB 2.0 property with its own reader
  (`vnncomp/witness_check.py`) and runs the model converted from the original
  ONNX file on that input; otherwise it writes `unknown`.
- Architecture and tooling items of the same review:
  - Column kinds (M1): `ColumnKind` names what `ColumnPlan.col_kind` holds
    (only two-phase ReLU columns, split at `col_break`); Fold clamps at the
    column breakpoint instead of a literal 0, and `TensorFrontier` refuses any
    other column kind.
  - Merge (M2): both stores already share the pairing (`_merge_frontier`);
    the slab path's assumption that every pending row is on the root domain is
    now enforced by `TensorFrontier.can_store` and stated where it is used.
  - Core provenance (M3): every learned core enters through
    `ClimbSession.learn_cores(CoreProof(rows, source))`, with `CoreSource`
    relation, forward, dual (mask or checked replay) or terminal LP, all on the
    root input box.
  - A/B trace (M4): `verify_bab_batched(bound_observer=...)` reports the root
    bounds and each wave's popped, evaluated and effective bounds, proved
    lanes and frontier bound; `climb_ab` uses it instead of reading the
    function's locals. Its `global_lower_bound` is now the lowest bound over
    every bounded row still open or proved by its bound (it was the root bound,
    and `max(root, 0)` once certified).
  - Sync counting (M5): `climb_profile_syncs` (default off) turns on the
    CUDA sync debug counter behind `climb_host_syncs`; with it off the counter
    reads 0. On the two CI nets end-to-end times were within run-to-run noise
    either way (about +-4 s on a shared GPU).
  - Generated nets (M7): weights come from the CPU generator seeded per net, so
    `--generate` reproduces each file; the manifest records each net's seed and
    SHA256 and the generator version and torch version, and stays beside the
    nets when `--output` is given (relative config paths resolve against the
    project root).
  - The planner's host budget is also capped by the cgroup v2 memory headroom
    of the process and falls back to free pages without `/proc/meminfo` (L1);
    the runner and `climb_ab` report progress through `logging` with the same
    lines (L2).
  - GPU float64 gate against `51b6819` (`climb_host_syncs` and
    `global_lower_bound` ignored): `climb_plain` and `climb_tensor` with merge
    identical, the 25 default paths identical, parity and the CLIMB CI
    commands pass. In the default A/B suite one conv run drifted by 2-4 ulps
    while GPU 1 was shared with another job; on an idle GPU both `51b6819`
    and this change reproduce the stored baseline bit for bit.
- Not adopted: strict rounding-error bounds for certificates (C1 relations,
  C4 fast-kernel accumulation, the unrounded `--interval-conv` fallback of
  C7). A version that subtracted a float32 error budget before every
  certificate refused the review's cases, but on three scored ResNet rows it
  reached 3,336 nodes instead of 39,523 at equal budgets and turned two proofs
  of 10-12 s into timeouts. Formal floating-point rigor is not a requirement
  here, so a float32 certificate can still rest on rounding that cancels a
  small margin, as the review's constructed cases show (float64 does not
  certify them); every `sat` is still checked on the original model.
- Rerun of the 400 VNN-COMP 2026 ResNet instances on `c45bc67` with the
  attack-free runner options (2026-12-12, both GPUs): 323 decided by
  verification (255 `unsat`, 68 `sat` from branch and bound, all 68 witnesses
  valid), the `7a23f88` verdict on every other row and TinyImageNet 4713
  `sat`, none lost, median time 1.02x. alpha-beta-CROWN with its attack off
  decides 256, all `unsat`; no disagreement.

With every option off, on GPU 1 in float64 against `4114e73`: `climb_plain`,
`climb_tensor` with merge and the default A/B suite identical, the 25 default
paths identical (including the conv net whose extra mask core comes from the
MaxPool dominance, Step 3 below), `check_parity` and the eight CLIMB CI
commands pass.

## Wave width on the VNN-COMP ResNets

The frontier planner sizes a wave as its available memory over the measured
bytes per lane (the largest `(wave peak - start) / lanes` of the last 8
waves). A per-phase record of CIFAR100 medium 4164 (`c45bc67`, 2026-12-13)
puts the wave peak at child creation: on a 1,008-lane wave the bound solve
peaks at 5.9 GiB, the kFSB scores add 0.3 GiB, building the children adds
2.7 GiB, and the push adds nothing. About 0.6 GiB of a wave's children is
their own state (alpha, eta and split signs, all float32, measured on a push
of about 1,200 rows); the rest of that peak was not attributed tensor by
tensor (`split_neurons` also clones the gathered split signs once more). Waves sized without that transient (measured bytes per lane scaled by
0.65, `auto_batch_cap` 2048, `frontier_mem_safety` 0.95; the runner with the
scored attack-free options, 100 s, no out-of-memory) are 50-60% wider but
reach no more nodes:

| Instance | default: nodes, widest wave | wider: nodes, widest wave |
|---|---|---|
| CIFAR100 medium 4164 | 32.4k-33.8k, 1,024 | 33,942, 1,526 |
| CIFAR100 medium 9585 | 31.8k-34.1k, 1,024 | 34,519, 1,557 |
| TinyImageNet medium 8444 | 12,603, 373 | 12,643, 589 |
| CIFAR100 large 9214 | 6,658, 213 | 7,594, 350 |

The default ranges are the runs of 2026-12-12; 9214 ranges from about 5k to
10.6k nodes across runs, depending on the frontier offload. All four stay
unknown. At these widths the wave time grows with its lanes, so the planner is
left as it is: 4164 and 9585 are proved at about 36k nodes with more time, and
the missing 10-12% has to come from the time per lane, not from wider waves.

## Plan section 11 stops and accepted deviations

- Step 7b, "no host read inside a wave": not reached. The existing solver,
  status and branching code issues about 183 to 2,100 host syncs per bound
  call; removing them needs DualSolver changes the plan does not name, so
  only the block Lift moves to the second stream and CUDA graph capture is
  not attempted (Step 7, Deviations and coverage). With that restriction
  lifted later, `DualConfig.cuda_graph` replays the alpha/eta iteration
  (Root: kernel policy, CUDA graph replay and root iterations).
- Step 6 v2 (weight fold): measured, not built; its precondition holds only
  on the running example (Step 6).
- Step 3: on the CI conv net at one threshold, mask cores admit one more core
  than replay, because the MaxPool backward handler reuses its forward cache
  only for a matching batch shape (`tf_cnn.py`); verdicts and wave traces are
  equal, and later comparisons against replay-based bases inherit this
  difference (Step 3, Step 5).
- Step 3: nets with products (MUL, MATMUL, ATT_SCORES, ATT_MIX) keep replay,
  since the zero-cost mask could admit an empty core there (Step 3).
- Step 4: the exact relation check uses HiGHS MILP on the dense nets; the
  bundled gurobipy licence has expired, and conv relations are checked by
  sampling only (Step 4).
