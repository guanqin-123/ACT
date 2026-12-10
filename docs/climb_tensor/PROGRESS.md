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
