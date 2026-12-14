# VNN-COMP support

This directory contains ACT's competition entry points:
[install_tool.sh](install_tool.sh), [prepare_instance.sh](prepare_instance.sh),
[run_instance.sh](run_instance.sh), and [act_run_instance.py](act_run_instance.py).

The tables below record the current implementation and its evidence. **Loading a
model, bounding its operators, proving its property, and emitting a competition
witness are different capabilities.** An implemented operator does not imply
that every model containing it is supported or that verification will finish
within a competition timeout.

Last reviewed: **2026-11-16**, against `b0afdc1` (PR #139 and PR #140 merged)
plus the dynamic-batch conversion change for issue #141 and branch
`feat/vnncomp2026-instance-queries` (2026-11-14): every query of a property in
one model, integer-cast input cases, interval `ArgMax` and act2torch lane
alignment. Later changes must update this record in the same PR; see
[Maintenance](#maintenance).

## Operator support

These are ONNX-to-ACT conversion paths, including ONNX operators converted to
native PyTorch modules. "Implemented" means that a lowering exists under the
listed conditions, not unrestricted ONNX opset or abstract-domain coverage.

A dynamic leading (batch) input dimension is fixed to 1 before simplification
only when no node reads a tensor shape (`Shape`/`Size`). Otherwise it stays
symbolic, onnxruntime's symbolic shape inference annotates the graph, and the
converted PyTorch module accepts any batch size.

Implementation owners:

- [ONNX module handlers](../act/pipeline/verification/utils.py):
  `ONNX_HANDLERS` and `_convert_Onnx*`.
- [Native module and FX lowering](../act/pipeline/verification/torch2act.py).
- [ACT layer definitions](../act/back_end/layer_schema.py) and
  [concrete reconstruction](../act/pipeline/verification/act2torch.py).
- Abstract domains: [interval](../act/back_end/interval_tf/interval_tf.py),
  [HybridZ](../act/back_end/hybridz_tf/hybridz_tf.py), and
  [dual](../act/back_end/dual_tf/dual_tf.py).

| ONNX operator / family | Conversion status | Current scope and restrictions |
| --- | --- | --- |
| `Gemm`, constant-weight `MatMul` | Implemented | Native linear layers or `DENSE`; the dedicated `MatMul` path accepts 1-D and 2-D constant weights. Batched matrix multiplication preserves the last-dimension contract. Interval `DENSE` flattens a multi-dimensional input such as `[B, T, D]` token embeddings per batch row. |
| Variable-variable `MatMul` | Implemented | Lowered to bilinear `MATMUL`; input shapes must be resolved and compatible. Bounds depend on the selected domain. |
| `Add`, `Sub`, `Mul`, `Div`, `Neg` | Implemented | Shape-aware elementwise lowering; constants can become `BIAS`/`SCALE`. A zero-crossing divisor can prevent useful finite bounds. |
| `Conv` | Implemented | Native `Conv1d`, `Conv2d`, and `Conv3d` paths with resolved channel-first shapes and parameters. The interval `Conv1d` matrix accepts the 1-tuple stride, padding and dilation that `nn.Conv1d` stores. In the dual domain, `Conv2d` keeps separate height and width stride, padding and dilation and passes dilation and groups to the backward pass; a parameter that is not one or two integers (e.g. four-sided asymmetric padding) raises instead of being reduced to its first value (since 2026-12-12; before, stride `(1, 2)` with padding `(0, 1)` was analysed as stride 1, padding 0 and a false property was certified, `act/back_end/bab/soundness_regressions.py`). The three VNN-COMP 2026 ResNets use only symmetric stride and padding, dilation 1 and groups 1. |
| `ConvTranspose` | Implemented, 2-D | `ConvTranspose2d`; channel counts, kernel size, and output padding are retained through the ACT round trip. Other ranks are not covered by this path. The dual registry provides forward and backward `CONVTRANSPOSE2D` for resolved per-sample NCHW layouts. The CPU and CUDA regression covers a one-cell kernel with a narrow negative input endpoint in FP32 and FP64. It does not establish coverage of arbitrary export layouts or whole cGAN graphs. |
| `Relu`, `LeakyRelu`, `PRelu`, `Sigmoid`, `Tanh` | Implemented | Recognized native activation modules; sigmoid/tanh also have ONNX-function dispatch. Exported graphs must lower to recognized modules/functions. The dual upper line of an ambiguous `Relu` (reference and Triton kernels) and `LeakyRelu` divides by the exact width `u - l` (since 2026-12-12; a `1e-12` floor on the width put the line below the ReLU on intervals narrower than `1e-12`, and `10^13 ReLU(10^-13 x) <= 0.5` on `[-1, 1]` was certified with the scored `babsr` options). |
| `Abs`, `Sign`, `Erf`, `Sqrt`, `Sin`, `Cos` | Implemented | Dedicated handlers or the explicit `OnnxFunction` allowlist. Check domain restrictions and numerical behavior for the actual input range. |
| `Floor`, `Ceil`, `Round` | Implemented | `OnnxRound` lowers to `ROUND(mode)`. Concrete execution and interval/HybridZ/dual use the same step function; `round` uses ties-to-even. |
| `Pow` | Restricted | The ONNX handler requires one static scalar integer exponent of at least 2 and lowers it through `SQUARE`/`MUL`. This differs from polynomial expressions in a VNNLIB property. |
| `Min`, `Max` | Restricted | Elementwise two-input lowering; this is not support for arbitrary reduction operators or all variadic forms. |
| `MaxPool`, `AveragePool`, `GlobalAveragePool` | Implemented | Native pooling modules; global average pooling lowers to spatial means. Parameters and shapes must be representable by the selected backend. The dual backward `MaxPool` uses a window's cached dominant input only where it still dominates under the parent bounds of that pass, otherwise the constant relaxation (since 2026-12-12; the cache was checked against the pooled box alone, which two parent boxes with different dominant inputs can share). |
| `ReduceMean`, `ReduceSum` | Implemented, static axes | Mean and sum have explicit lowerings. The generic static-reduction handler rejects other reductions such as `ReduceMax`, `ReduceMin`, and `ReduceL2`. |
| `BatchNormalization`, `Softmax` | Implemented paths | Native batch-normalization and softmax modules are recognized. This does not establish coverage for every exporter representation or every Transformer graph. |
| `Reshape`, `Flatten`, `Transpose` | Implemented, resolved shapes | Reshape resolves ONNX `0`/`-1` dimensions and checks element counts. Fixed model dimensions are kept separate from verifier lanes. Transpose permits valid per-model permutations. |
| `Squeeze`, `Unsqueeze` | Restricted | Resolved axes/shape transformations; squeeze preserves the live verifier-lane axis. Arbitrary input-dependent shape changes are not supported. |
| `Concat`, `Expand` | Implemented, resolved shapes | Concat inputs and expand targets must be resolvable; constants can be materialized. Backend handling of the requested layout must also be available. HybridZ concatenates lane by lane (2026-11-14: before, two or more lanes stopped with "HZ and interval bounds have a non-numerical conflict" on ml4acopf and ACC). |
| `Slice` | Restricted | Starts, ends, axes, and steps must resolve during conversion and pass the supported slice-shape checks. Not a general dynamic-index operator. |
| `Split` | Restricted | The `OnnxSplit13` path requires explicit, positive, resolvable split sizes covering the axis. Equal splitting without a sizes input is rejected by this handler. |
| `Gather` | Restricted | Integer indices must be constant-resolvable, in range, and associated with a valid axis. Negative indices are normalized. |
| `ScatterND` | Partial | Fixed-shape lowering exists. Interval bounds conservatively enclose data and updates; this does not provide input-dependent tensor shapes or universal solver support. |
| `ArgMax`, `ArgMin` | Partial | Lowered to `ARG_EXTREMUM`. Interval (and HybridZ, which delegates to it) bounds the index by the first and last element that can still be the extremum, so a point box without ties gives the exact index. Other domains are not established. |
| `Equal`, `Less`, `Greater`, `LessOrEqual`, `GreaterOrEqual`, `Where` | Implemented paths | Comparison and conditional-selection layers over compatible resolved shapes. Domain-specific precision and availability still apply. |
| `QuantizeLinear`, `DequantizeLinear` | Restricted | Real-valued QDQ representation with supported scale/zero-point broadcasting. Dequantization folds constants, recognizes matching QDQ pairs, or emits scale/bias. Not a claim of arbitrary integer-kernel equivalence. |
| `Constant`, `Shape` | Implemented | Constants retain integer shape metadata; `Shape` is evaluated from the verified lane's shape at conversion time. Nodes computed only from such values (e.g. `Gather`/`Unsqueeze`/`Concat` building a `Reshape` target from a symbolic batch dimension) are folded during conversion and emit no layer. |
| `Dropout` | Inference only | Evaluation-mode passthrough. Training-time stochastic dropout is not the verified behavior. |
| `Cast` | Partial | Inside the network the lowering is a value passthrough; it does not model float-to-integer truncation of intermediate values. Input coordinates read only through `Gather` + `Cast` to an integer type are enumerated instead (integer-cast inputs, property table). |
| Value-dependent `Range`/shape/index construction, `If`/`Loop`/`Scan`, unregistered ONNX modules | Not covered | No general lowering is claimed. Exception: a subgraph computed only from integer-cast input coordinates is evaluated per case and cut off, provided the tensors it hands to the rest of the network have static shapes and the input's element type. |

Native PyTorch modules such as recurrent or attention layers have additional ACT
paths. Their presence in the layer registry alone is not evidence that an ONNX
export using them passes the complete conversion and verification pipeline.

## Model and benchmark evidence

"Checked" below means the named instances and execution paths were exercised.
`UNKNOWN` is a normal verifier result, not an unsupported model; it is also not
a proof. No row claims every instance in a benchmark is solved.

Three evidence scopes must remain distinct:

- **Branch checks:** after rebasing PR #139 onto `65952d7`, native category runs
  used CPU/float64, interval/torchlp, `--validate-soundness`, and
  `--max-instances 5`. The six named category runs below passed.
- **Deployment checks:** the 2026-11-13 workbench ran the combined integration
  engine with PR #139 changes and pre-existing integration fixes. These results
  are useful instance evidence, but do not certify the standalone branch, every
  backend, or the competition shell runner.
- **Integration checks (2026-11-16):** the workbench's `act-gui-integration`
  engine (`b0afdc1` with PRs #142 and #143 plus the rank-1 input, token-shaped
  `DENSE`, `Conv1d` and HybridZ numerical/device fixes recorded here) passed
  CPU/float64 `--validate-soundness` runs for ViT (interval, HybridZ TF and
  solver, dual), ACAS Xu, distribution shift, SafeNLP (interval, HybridZ,
  dual), Collins RUL (dual), monotonic/isomorphic ACAS Xu, nonlinear ACC and
  the NetFactory interval sweep. Its pipeline fuzz runs passed except the
  `test` category, whose column-vector `test_small` the rank-1 check then
  rejected; that model now keeps its unbatched input, and
  `--fuzz --category test` passes (2026-12-03, CPU).

| Model / benchmark | Status | Evidence and remaining limits |
| --- | --- | --- |
| ACAS Xu MLPs (`acasxu_2023`) | Checked | Branch category soundness run passed. Per-property verdict and completion still depend on the query and budget. |
| Distribution-shift models (`dist_shift_2023`) | Checked | Branch category soundness run passed; do not extrapolate it to all model/property combinations. |
| SafeNLP embedding MLPs (`safenlp_2024`) | Checked | Branch category soundness run passed. The verified model consumes a 30-D embedding, not raw text or a Transformer encoder. Text provenance is a separate GUI capability. |
| Conditional GANs (`cgan2026`) | Deployment checked | One instance for each of 8 ONNX models loaded, ran interval verification (`UNKNOWN`), and completed fuzzing. Four models produced counterexamples. Conversion fixes include ConvTranspose, Resize, and shape operations. Each property has 2 queries (one per output side); 2026-11-14 branch category run passed with both as lanes of one model. |
| Power-grid networks (`ml4acopf_2024`) | Deployment checked | One instance for each of 9 ONNX models loaded and completed interval/fuzz runs. Residual variants require rounding support. The 2026-11-13 deployment `CERTIFIED` on three 300-bus instances covered only the first of their 276 queries; shape grouping now stacks all queries (1 to 600 per property) in one model. The category soundness run fails identically on PR #139 and this branch: the bounds validator reports `Hookable count mismatch` for these graphs. |
| Coupled monotonic ACAS Xu (`monotonic_acasxu_2026`) | API/category checked | Branch category soundness and direct build/interval/fuzz checks passed. Example combined model: 6 inputs, 10 outputs; shared coordinates plus a retained `LIN_POLY` relation. The competition shell entry still accepts one ONNX path. |
| Isomorphic ACAS Xu (`isomorphic_acasxu_2026`) | API/category checked | Branch category soundness and direct build/interval/fuzz checks passed. Example combined model: 5 inputs, 10 outputs. Each property has 10 queries, stacked in one model by shape grouping. Witness export depends on the caller; see the property table. |
| Nonlinear ACC (`adaptive_cruise_control_non_linear_2026`) | Checked | Branch category soundness run passed. Polynomial terms become extra model outputs. Properties have 38 or 62 queries with 2/4/5/7 output rows, padded into one model (2026-11-14). Interval with the concrete center check: instances 1 and 17 certify all 38 queries (VNN-COMP 2026: unsat); instance 2 (sat) and instance 32 (unsat) stay `UNKNOWN`. The 2026-11-13 deployment verdicts covered query 1 only. |
| Vision Transformers (`vit_2023`) | Checked | 2026-11-16 on `b0afdc1` plus the issue #141 change, CPU/float64. `pgd_2_3_16` and `ibp_3_3_8` keep their symbolic batch: the converted modules match ONNX Runtime at batch 1 and 3 (max abs difference ≤ 1.5e-6), and `--fuzz --max-instances 4` fuzzes four instances in one batch. `--verify vnnlib --max-instances 1` passed `--validate-soundness` for interval/torchlp, HybridZ TF/torchlp, the HybridZ solver, and dual; Level-2 bound alignment is skipped for this transformer lowering, as before. The ACT net keeps the Q/K/V projections as three `DENSE` layers (previously one `DENSE` and three `SLICE`s); interval output bounds and verdicts equal those of the batch-1 conversion. |
| Patch-based YOLO (`cctsdb_yolo_2023`) | Checked | The input is rank-1 `[12296]`: an image, the patch position `X[12288]`, `X[12289]` (read only through `Cast` to int64) and the reference box. The 63 x 63 positions give 190 distinct patch masks, one lane each of the static remainder model (input row: 12296 declared values, then 12288 mask values). 2026-11-14, CPU: patch-1 `idx_00559_0` certifies all 190 lanes (unsat); patch-3 `idx_05840_0` falsifies lane 88 (sat, position 1/25), and onnxruntime on the original ONNX gives `Y[0] = 0 <= 0.5` at the written witness inside the box. Both match VNN-COMP 2026 (alpha-beta-CROWN, PyRAT, NNV); the competition runner returns the same. Category run with `--validate-soundness`: counterexample validation passes; bounds validation errors (`Hookable count mismatch`) because the remainder runs one lane per call. |
| VNN-COMP 2026 ResNets (`cifar100_2024`, `tinyimagenet_2024`, VNNLIB 2.0) | Historical runner results | 2026-12-11, GPU (RTX A5000), float32, TF32 off, through `act_run_instance.py`. `--config climb_tensor` and `--config climb_plain` apply those BaB presets over `babsr` on the `dual_alpha_eta` tier; both return `unsat` for `CIFAR100_resnet_medium` `prop_idx_5316` within its 100 s timeout (31 s and 24 s end to end on a shared GPU). The budget options `--frontier-mem-safety`, `--child-n-iters`, `--root-warm-n-iters` and `--stop-when-verified` are off by default; with them off the default `gain` profile is unchanged (CPU float64 A/B suite and 25 default-path cases identical). `--climb-relations off|cores|cores+bound` sets the CLIMB relation cache (root-proved orderings between unstable ReLUs of one layer) for a CLIMB `--config`; without it each configuration keeps its own setting (`climb_plain` off, `climb_tensor` `cores+bound`). Checked 2026-12-11 on the same GPU with `--config climb_plain` and the budget options above, relations off vs `cores+bound`, on `TinyImageNet_resnet_medium` `prop_idx` 4409, 2448, 736, `CIFAR100_resnet_large` 415 and `CIFAR100_resnet_medium` 431: 56 to 89 pairs per instance (913 to 2408 unstable neurons, 64 pairs per layer at most), 1.9 to 2.8 s of search at the root; the root lower bound and the worst subproblem lower bound after 50, 100, 250 and 1000 subproblems are unchanged to 0.002; verdicts unchanged (431 `unsat` in 15.2 s off, 17.5 s on; the others `unknown` at 100 s). On 4409 and 431, 20,010 sampled inputs each confirm every pair (2.98 million pair checks, no violation). `--fast-kernels` turns on the kernel policy of `act/back_end/dual_tf/kernels.py` (the Conv2D backward pass makes one `conv_transpose2d` call per layer, split only above a 1 GiB result, instead of 32-channel calls); `--root-refine-iters` sets the Adam iterations per root refinement chunk of intermediate bounds (default 20) and `--presolve-n-iters` the root presolve iterations (default 100). Checked 2026-12-11 on an idle RTX A5000 with `--config climb_plain`, root only: `--fast-kernels` keeps the root lower bound and cuts root verification from 14.4 s to 10.9 s on `CIFAR100_resnet_large` `prop_idx_6591`, 7.9 to 5.9 s on `CIFAR100_resnet_medium` 431 and 18.5 to 13.1 s on `TinyImageNet_resnet_medium` 4409; adding `--root-refine-iters 5` gives 4.0 s (6591 still `unsat`, root bound 0.0306 instead of 0.0326), 4.4 s and 9.1 s (root bounds within 0.003). On all 400 instances (2026-12-11, 100 s timeout), commit `fda7907` with the CLIMB budget profile above solves 265 (66 `sat`, 199 `unsat`) against alpha-beta-CROWN's 325, with no `sat`/`unsat` disagreement and every `sat` witness of ACT and alpha-beta-CROWN valid in onnxruntime. The runner leaves with `os._exit` right after the result file is written and the logs are flushed: interpreter and CUDA teardown took 10.5 s after the result on `CIFAR100_resnet_large` `prop_idx_9084` and 1.3 s on a medium net. Checked 2026-12-11 through `run_act.py` with the options above plus `--fast-kernels --cuda-graph --root-refine-iters 5 --presolve-n-iters 20`: 9084 `unsat` in 11.8 s end to end (22.1 s before), `CIFAR100_resnet_medium` `prop_idx_4855` `sat` in 5.2 s (5.5 s before) with a witness that onnxruntime confirms. `--interval-conv` runs the forward interval Conv2D (ungrouped, float32 or float64, CUDA) as one Triton pass that takes the input endpoints and widens the result outward by a bound on the float rounding, so it contains the exact result. Until 2026-12-12 that widening was a separate `--rigorous-rounding` option, and `--interval-conv` alone stored centre ± spread computed in float32 without outward rounding, which can exclude a valid endpoint (a 1×1 identity convolution maps the input [1, 1+2⁻²³] to an interval whose upper end rounds to 1); the option and the unrounded pass are removed. Checked 2026-12-12 (RTX A5000): the 1×1 identity convolution of [1, 1+2⁻²³] gives [0.99999994, 1.0] with the removed pass and [0.99999964, 1.00000036] now, and all 2,621,440 sampled outputs of random 3×3 convolutions (inputs near 10³, relative widths below 2⁻²¹, endpoints included) lie inside the new intervals. The following timings were measured with the unrounded pass. Checked 2026-12-11 (RTX A5000, float32, TF32 off): the warmed root forward pass falls from 1.30 to 0.51 s on `prop_idx_6591` and from 0.84 to 0.46 s on 4409, but a fresh process spends about 0.5 s more on its first forward pass, and on the 30 development rows with `--fast-kernels --cuda-graph` it is neutral (20 solved either way, 354 s on the 14 rows both prove `unsat`), so `--fast-kernels` does not include it. On 2026-12-11, the opt-in `--branching kfsb` reached a worst bound of −0.122 at wave 30 on TinyImageNet `prop_idx_4409` (BaBSR −0.406 and fixed FSB −0.263 at the same wave; 88 s, RTX A5000, float32, single-neuron splits); all three remained `UNKNOWN`. With `--config climb_plain --branching kfsb`, Dev-30 solved 21/30 versus 20/30 for the prior `climb_plain` run, gaining TinyImageNet `prop_idx_736` with no sat/unsat disagreements. Until 2026-12-11 the number of candidates kFSB probed per lane shrank with the number of lanes in a wave, under the memory planner's row budget, and was zero on most waves of a wide frontier, where the BaBSR choice was used instead; the figures above were measured that way. Every lane now probes its full shortlist, in several passes when one pass would exceed the row budget; since 2026-12-12 that budget is a hard bound, so with fewer than four rows per candidate the shortlist shrinks, with fewer than four rows every lane takes the BaBSR choice, and probing stops at the BaB time budget. Checked 2026-12-11 (RTX A5000, float32, TF32 off) with `--config babsr --branching kfsb --spec-row-lanes` and the root and budget options above, 60 s per instance: TinyImageNet `prop_idx_2448`, `5773`, `2936`, `1238` and CIFAR100 large `prop_idx_8155`, all `UNKNOWN` before within 100 s, are proved in 15.2, 16.4, 19.1, 28.5 and 15.1 s, and TinyImageNet `prop_idx_3306` in 10.0 s instead of 36.0 s; the subproblems bounded (1,136, 1,132, 1,928, 3,198, 498, 489) are close to the domains alpha-beta-CROWN visits on the same instances (1,132, 1,112, 1,762, 3,114, 562, 470). Under `--frontier-mem-safety` the planner budgets host memory as half of `MemAvailable` (since 2026-12-12; before, half of the free pages, 9 GiB on a 503 GiB host, which made a frontier moved to host memory fail every later push), and its own budget checks no longer lower the batch cap for the rest of the run; on the 78 instances the attack-free options above left unsolved this doubles the nodes of the affected runs and decides TinyImageNet `prop_idx_4713` (`sat` by branch and bound in 19 s, valid witness), the other 77 stay unknown (checked 2026-12-12, RTX A5000, 100 s). `--no-frontier-offload` keeps the frontier on the GPU (under memory pressure the planner drops warm optimizer state instead of moving the frontier to host memory, which it otherwise does before shrinking the wave); on the 37-instance work half of those unsolved instances it raises the nodes of runs that had offloaded by 9-55% (CIFAR100 large `prop_idx_9214` 6,875 to 10,657, CIFAR100 medium `prop_idx_2267` 25,812 to 31,002), leaves the others unchanged and decides none of the 37 (checked 2026-12-12, same setup). `--frontier-lane-window N` (default 0, the previous rule) sizes the BaB wave under `--frontier-mem-safety` from the bytes per lane of the last N waves instead of the run maximum, which the root wave (every spec row on one lane) otherwise fixes for the whole run: on TinyImageNet `prop_idx_4409` the root measured 37.7 MiB per lane against 17 to 23 MiB for child waves. Checked 2026-12-11 on 4409 for 60 s with the options above plus `--root-refine-iters 5 --presolve-n-iters 20` (RTX A5000, float32): `--frontier-mem-safety 0.8 --frontier-lane-window 8` processed 8,556 nodes with up to 525 lanes per wave against 6,500 nodes and 281 lanes at 0.6 without a window, peak 9.6 GiB, no OOM. Checked 2026-12-11 (CUDA, float32, TF32 off): the opt-in `--attack pgd` found counterexamples on all five previously missed CIFAR100 and TinyImageNet ResNet cases; all five exported VNNLIB 2.0 witnesses passed an independent check against the original ONNX networks and properties (attack 0.5 to 0.7 s, 4.9 to 5.6 s end to end). With the same options the 30 development rows still solve 22 with no `sat`/`unsat` disagreement, and their 6 witnesses are valid. `--spec-row-lanes` (default off; needs a configuration without CLIMB, e.g. `--config babsr`) gives every spec row left unproven by the root presolve its own BaB lane, so each row gets its own split tree instead of one tree shared by all rows. Checked 2026-12-11 (RTX A5000, float32, TF32 off) with `--config babsr --branching kfsb` and the root and budget options above: TinyImageNet `prop_idx_9827`, `prop_idx_1637` and `prop_idx_3306` (4, 7 and 3 rows left after the root, `UNKNOWN` after 60 s with all rows in one lane) are proved in 7.4, 9.9 and 36.0 s; the 30 development rows still solve 22, with no `sat`/`unsat` disagreement and six valid witnesses. On 2026-12-12 (commit `7a23f88`, two RTX A5000s, float32, TF32 off, 100 s per instance) the options `--config babsr --solver-tier dual_alpha_eta --root-warm-n-iters 10 --child-n-iters 8 --stop-when-verified --fuzzing-seconds 0 --fast-kernels --cuda-graph --root-refine-iters 5 --presolve-n-iters 20 --branching kfsb --frontier-mem-safety 0.8 --frontier-lane-window 8 --spec-row-lanes` decide 322 of the 400 CIFAR100 and TinyImageNet ResNet instances by verification alone: 255 `unsat` and 67 `sat` whose counterexamples come from branch and bound, all valid in onnxruntime, with no `sat`/`unsat` disagreement with alpha-beta-CROWN (which also proves 255 `unsat`, 254 of them on the same instances: ACT alone proves TinyImageNet `prop_idx_4435`, alpha-beta-CROWN alone CIFAR100 medium `prop_idx_4164`; it finds all 70 of its `sat` answers with its PGD attack). `--fuzzing-seconds 0` turns off the falsification pre-pass (PGD with `--attack pgd`, random fuzzing otherwise). With the PGD pre-pass (`--fuzzing-seconds 5 --attack pgd --attack-steps 100 --attack-restarts 10`) the same options solved 326, but 70 of the 71 `sat` answers came from the attack; without it branch and bound finds 67 of those 71 (TinyImageNet `prop_idx_1513`, `3243`, `4713` and CIFAR100 large `prop_idx_1515` stay open) and no `unsat` answer changes. 181 of the 400 rows were not rerun without the pre-pass: branch and bound had decided them after a failed PGD pass, which does not influence the search. `--child-n-iters 8` instead of 20 added three `unsat` instances and lost none. Rerun of all 400 with the same options on commit `c45bc67` (2026-12-12, the soundness fixes of the second review and the frontier planner's host budget): 323 decided by verification, 255 `unsat` and 68 `sat` from branch and bound, all 68 witnesses valid; every row keeps its `7a23f88` verdict and TinyImageNet `prop_idx_4713` becomes `sat` (21.3 s); median time 1.02x. alpha-beta-CROWN with its attack off on its 145 `sat` and timeout rows decides 256 (all `unsat`, no `sat`); no disagreement. |
| Other registered categories, CNN/ViT/recurrent exports | Not established by this record | [The category catalogue](../act/front_end/vnnlib_loader/category_mapping.py) controls discovery, not verified coverage. Add a dated model/property result here before claiming support. |

The current single-network runner reads each proposed witness back from disk
and checks the original input bounds and unsafe assertions. The serialized
input and its model-precision representation must both be valid. The runner
evaluates the original ONNX graph and checks the published outputs against
that evaluation. A relaxed output or a rejected proposal provides no proof
of either verdict.

On GB10 the runner automatically limits the PyTorch allocator to half of
shared memory. Use `--cuda-memory-mib` for an explicit ceiling. With a
ceiling, zero frontier memory safety selects 0.8 and the minimum automatic
batch size is one. A positive safety fraction is preserved.

The runner's `--cuda-graph` option is off by default. It replays fixed-bound
dual optimization on CUDA; solves that refresh their intermediate bounds stay
eager. On December 11, 2026, `climb_plain` with `dual_alpha_eta` (RTX A5000,
float32, TF32 off) reduced one-node verification for CIFAR100 property 431
from 7.29 s to 3.52 s, with the full-spec presolve bound agreeing within
`1e-5`. CPU float64 comparisons with the option off were bitwise identical.

The deployment investigation also compared 17 cgan/ml4acopf converted models
with ONNX Runtime at 16 input-box points per model and rechecked 8 generated
counterexamples on their original ONNX models. Sampling of certified instances
found no violation; sampling is supplementary evidence, not a certification
proof or exhaustive operator validation.

For the issue #141 change, the 71 local VNN-COMP models with a dynamic batch
dimension and a listed instance (14 benchmarks) were rebuilt from their first
instance on `b0afdc1` and on the branch. Only the two `vit_2023` models changed
their ACT layers; interval verdicts and output bounds were unchanged for all 71.
`smart_turn_multimodal_2026`, the other instance-backed model that reads tensor
shapes, now also keeps its batch symbolic; its ACT net matched ONNX Runtime at
the instance centre.

## Property and entry-point support

Owners: [parser](../act/front_end/vnnlib_loader/vnnlib_parser.py),
[loaders](../act/front_end/vnnlib_loader/data_model_loader.py),
[spec creation](../act/front_end/vnnlib_loader/create_specs.py),
[model synthesis](../act/front_end/model_synthesis.py), and
[counterexample validation](../act/util/counterexample.py).

| Format / property / path | Status | Current scope and limits |
| --- | --- | --- |
| VNNLIB 2.0 tensor declarations and bracket indexing | Implemented | Declared tensor coordinates are mapped to flat ACT variables with shape checks. |
| Legacy VNNLIB 1.0 flat declarations | Unsupported | Rejected with `UnsupportedSpecError`; the shell protocol's `v1` argument is not a VNNLIB-version selector. |
| Box input bounds and linear output comparisons | Implemented | BOX inputs and `UNSAFE_LINEAR` output rows; recognizable classification properties can be promoted to `TOP1_ROBUST`. |
| Rank-1 network inputs | Implemented, batch-polymorphic models | A rank-1 ONNX input (no batch dimension) gets ACT's leading lane when the converted model maps `x[None]` to `f(x)[None]`. Other models, such as column-vector networks (`W @ x`, e.g. `test_small`), keep the unbatched input; integer-cast input cases keep their `[1, n]` rows. |
| Conjunction, disjunction, equality, `!=` / `distinct` | Implemented for supported expressions | Assertions are combined into queries; equality expands to two inequalities and disequality to strict alternatives. Unencodable branches raise rather than being silently dropped. |
| Linear relations between inputs | Implemented, closed constraints | Relations remain `LIN_POLY` rows with an enclosing BOX. Synthesis, fuzz mutation projection, and concrete counterexample checks retain them. |
| Strict inequalities | Partial | Output rows retain strictness. Input-box/polytope construction uses closed bounds and does not retain an exact open-domain flag; do not claim exact strict-input witness semantics. |
| Polynomial and mixed input/output assertions | Implemented for expandable polynomials | Sums/products, constant division, and nonnegative integer powers are expanded; terms other than a single output become extra model outputs. Variable division and other unencodable expressions are rejected. |
| Several `declare-network` blocks | API/category support | `create_specs_from_paths` accepts one ONNX path per network in declaration order. Each network must declare one input tensor. Top-level equal input coordinates share positions; other input relations remain constraints. |
| Several queries in one property | Implemented | `synthesize_models_and_seeds_from_specs(cd_group="shape")` stacks every BOX query of a property in one model, one lane per query; an `UNSAFE_LINEAR` lane with fewer rows repeats its own first row, which leaves its unsafe set unchanged. `LIN_POLY` and fixed-shape inputs keep one lane per model. The property is unsat only when every lane is certified. The competition runner aggregates its models; `verify_bab_batched` takes one root lane, so a multi-lane model gets `verify_once` with the concrete center check on every lane. |
| Integer-cast inputs | Implemented for BOX queries | Input coordinates read only through `Gather` + `Cast` to an integer type take `trunc(lb) .. trunc(ub)` (at most 65536 combinations per query). Each combination fixes them to a representative; tensors computed only from them become fixed extra inputs of the remainder model, and combinations with equal values share one lane. A lane's leading values are an input of the original ONNX model. The remainder module runs one lane per call in eager mode; traced conversion is unchanged. |
| Competition shell invocation | Single ONNX path | `run_instance.sh v1 BENCH ONNX VNNLIB RESULTS TIMEOUT` forwards one path. Python multi-network loading is not yet a multi-network shell protocol. |
| VNN-COMP `sat` assignment output | Single-network/single-input header path | The writer emits shaped input/output assignments, the declared input prefix of a longer integer-case row, and omits lifted terms from declared outputs. `extract_vnnlib_2_io_decls` returns no header for multiple networks/inputs; multi-network witness export is not established. |
| Empty or unsupported queries | Restricted | Empty input boxes can be discarded by the parser; a runner with no synthesized model raises. Unsupported conversion/specification errors are not certification results. |

## Reproducing checks

Run from the ACT repository root in the documented environment:

```bash
python -m act.back_end --generate --device cpu --dtype float32
python -m act.pipeline --verify act2torch --device cpu --dtype float32
python -m act.pipeline --verify netfactory --validate-soundness \
  --device cpu --dtype float32 --tf-modes interval hybridz --solvers torchlp
python -m act.pipeline --verify netfactory --validate-soundness \
  --device cpu --dtype float32 --solvers dual
python -m act.pipeline --verify vnnlib --category monotonic_acasxu_2026 \
  --max-instances 5 --validate-soundness --device cpu --dtype float64 \
  --tf-modes interval --solvers torchlp
```

Repeat the category command with the other checked categories and installed
benchmark data (`cctsdb_yolo_2023` with `--max-instances 3`). Integer-cast
inputs through the competition runner:

```bash
python vnncomp/act_run_instance.py <cctsdb>/onnx/patch-3.onnx \
  <cctsdb>/vnnlib/spec_onnx_patch-3_idx_05840_0.vnnlib out.txt 100 --device cpu
```

A competition process has at most 100 seconds. Supply the official timeout
if shorter. The generic BaB API accepts finite nonnegative budgets. The runner
initializes a fresh output to `unknown` before loading the model. Check both
the process exit status and elapsed time before accepting a result. Set
`--fuzzing-seconds 0` for verification-only runs. A SAT assignment must pass
the original property and original ONNX replay within budget. A failed
search or a finite set of successful evaluations cannot certify robustness.

For neuron search, leave `--input-split-dims` unset or set it to zero.
`--solver-tier auto` selects `dual_alpha_eta` directly for options requiring
an optimized root. `--column-cuts` requires `--substitute`, `--pattern-pivot`
requires `--phase-lp`, and `--climb-lift-rows` needs both `--climb-by-row`
and `--column-cuts`. See [the configuration dependencies](../act/config/config.py)
for the complete list. TOP1 substitution independently replays all original
rivals with FP64 bounds before dropping any rows, including early screening
decisions. An unavailable replay leaves the property unresolved.

A VNN-COMP 2026 ResNet instance with the CLIMB configuration on a GPU:

```bash
python vnncomp/act_run_instance.py <cifar100_2024>/2.0/onnx/CIFAR100_resnet_medium.onnx \
  <cifar100_2024>/2.0/vnnlib/CIFAR100_resnet_medium_prop_idx_5316_sidx_6884_eps_0.0039.vnnlib \
  out.txt 100 --config climb_tensor --device cuda --dtype float32
```

[NetFactory](../act/back_end/net_factory.py) contains the
`layer_testing_*` examples, including `layer_testing_round`; these exercise
conversion and abstract-domain behavior without requiring competition downloads.
For an actual competition result, separately exercise
`python vnncomp/act_run_instance.py --help` and the chosen model/property through
the runner, including witness validation when the result is `sat`.

## Maintenance

This is the maintained support record, not a one-time PR report.

1. Any change to ONNX lowering, ACT layer semantics, transfer functions,
   VNNLIB parsing/synthesis, counterexample handling, or the competition runner
   must update the affected table rows in the **same PR**.
2. State the supported parameter/shape range, input format, caller, backend,
   and known restrictions. Keep conversion, verification, and witness export
   separate; list unsupported cases explicitly.
3. Record the date and tested revision, model/property scope, command, device,
   precision, and result. Mark untested paths as untested. Catalogue membership,
   a handler registration, or a successful sample is not whole-benchmark coverage.
4. Add or extend the owning native checks when behavior changes. Keep runtime
   checks in their existing modules; do not make prose-string tests for this table.
5. When upstream fixes remove a limitation, update its row and evidence rather
   than leaving contradictory status notes. Preserve evidence scope when a test
   used an integration engine containing additional patches.

## Optional vision root verification

Pass `--vision-root` to use interval replay for the two supported ViT layouts.
The model reader accepts each original digest and checks a structural signature
for other exports of the same layout. It loads the submitted weights, tracks
every parameter use and checks the output shape. The property reader requires
one complete 32×32 RGB box with nine logit rivals.
The flag is off by default. An unrecognized graph still uses the general
pipeline. An unsupported property of a recognized graph fails closed.

The replay works with binary64 interval enclosures under IEEE arithmetic,
gradual underflow and conventional dot-product rounding bounds. It targets
the real-valued mathematical graph with fixed ONNX constants. Each margin
must have a checked lower bound strictly greater than 1e-5 within the deadline.
If a ViT margin remains open, the verifier can refine its quadratic bounds
and split unresolved ReLUs. Every resulting subdomain needs a checked
positive margin. Expiration or incomplete coverage yields UNKNOWN.

VGG-16 requires the exact operator graph and all original weights. Producer
information and descriptive names of nodes or the graph may change. Sparse
boxes can use checked convolutions and backsubstitution through the dense head.
Leading convolution products are exact on a common binary lattice. Interval
remainders cover the other products, every omitted input symbol, and ambiguous
pooling choices.
Each requested margin must be strictly positive. The ordinary DeepZ
diagnostic cannot certify a property. Dense boxes can return UNKNOWN.

Set `VIT_DIR` to the local `vit_2023` benchmark directory, then run this example from the verifier root.

```bash
python -m vnncomp.act_run_instance \
  "$VIT_DIR/onnx/pgd_2_3_16.onnx" \
  "$VIT_DIR/vnnlib/pgd_2_3_16_6910.vnnlib" \
  /tmp/vit-6910.result 100 --vision-root --device cuda --dtype float64 \
  --cuda-memory-mib 24576 --fuzzing-seconds 0
```

## Optional structured checks and witness recovery

All of these flags default to off. A successful proof must cover the complete
original box and the entire unsafe formula. An unsupported graph or a failed
structured check gives no pruning information to the general verifier.

| Option | Applicability | Required evidence |
|---|---|---|
| `--binary-root` | Two affine layers with a checked binary ReLU encoding | Exhaust every Boolean branch after deriving integrality from the output constraint. Feasible inputs still require ONNX replay. |
| `--normalized-root` | Parallel normalized scores and masked means | Enclose both score groups with positive denominators. For masked means check every input mask and every clause through the end of the property. |
| `--scalar-root` | Real-valued scalar hinge heads | Bound the full output range with rational arithmetic. The braking polynomial and its exact phase partition have additional guards. The original braking model requires rational witness evaluation as well as ONNX replay. |
| `--linear-root` | A ReLU controller with a signed linear shortcut or a clipped lane-keeping certificate | Bound both signed errors on each subbox. The clipped case requires a nonnegative combination that excludes simultaneous violations. |
| `--power-root` | Small static arithmetic graphs with output thresholds, or supported AC flow models | Enclose every requested output on the full box. The specialized AC checks cover voltage ranges, splines and phase-dependent balance residuals. |
| `--lyapunov-root` | Six-state ReLU controller and supported closed-loop invariants | Check the entire phase cover and the model-specific transition equations. |
| `--hinge-root` | One hidden ReLU layer and two output scores | Exclude the complete competing-score inequality. |
| `--dense-cover` | Dense ReLU classifiers and unions of input boxes with one output threshold per box | Check every rival or every complete disjunct. A tie remains unsafe. |
| `--generator-cover` | Scalar attention generator | Enclose both tails over a complete grid. |
| `--coordinate-root` | One threshold or several pairwise comparisons | Exclude the assertion on a full input cover. |
| `--paired-root` | Two shape-compatible networks with shared inputs | Joint affine propagation must exclude both directions for every requested output. |
| `--lattice-root` | Supported min/max networks | Use exact rational comparisons and replay every proposed input. |
| `--affine-boxes` | Sequential scalar CNNs | Enclose every closed input box. |
| `--vision-root` | The supported ViT layouts and the fixed-weight VGG graph | Require independent certificate replay. A recognized graph with no complete proof remains unknown. |
| `--joint-lp` | Conjunctive linear output constraints on a vector input | Optional SciPy LPs use coordinate secants in float32 mode and recent affine regions in float64 mode. Each candidate must pass all original assertions and independent replay. |

The option order and adapter return contracts live in `root_dispatch.py`.
All attempts share the process deadline. A candidate must pass the original
model and property checks. Only a complete proof can publish UNSAT.

The dense reader follows tensor edges across Gemm and MatMul/Add chains.
For TOP1 classifiers, fixed activation patterns propose input vertices
before the phase cover starts. A proposal cannot discard a region or prove
safety. The runner requires the original ONNX model and complete property
to accept a witness. The cover always uses outward-rounded input bounds.
A signed-pair reduction requires opposite rows, opposite biases and the exact
signed mixing matrix. Otherwise the full chain remains in the proof. For
box unions the verifier propagates shared input symbols and independent ReLU
remainders. It retries unresolved objectives with backward interval bounds
and closed bisections. The affine error budget covers ordinary IEEE binary32
sums of products with gradual underflow, including fused multiply-add.
Reduced-precision kernels and arbitrary deployment arithmetic are outside
this guarantee.

Under `--power-root`, [arithmetic propagation](../act/back_end/solver/affine_graph.py)
can certify any [supported operator graph](../act/front_end/vnnlib_loader/arithmetic_graph.py)
independently of its name and layout digest. Shared symbols preserve signed
input contributions through branching and recombination. Interval remainders
cover products of variations, ReLU relaxations, floor discontinuities and
rounding. Each promoted remainder gets its own symbol across the whole graph.
The proof covers real operators and ordinary IEEE binary32 operations with
gradual underflow, including sums of products. It requires a strict bound
excluding each unsafe tail. The AC-specific checks remain available if the
general enclosure is unavailable or inconclusive.

For graph-specific reductions, [model identification](graph_contract.py) first checks the original
file digest. The [structural signature](../act/front_end/vnnlib_loader/graph_contract.py) can admit descriptive edits to an otherwise
identical ONNX program. It preserves edges, attributes, opsets, shapes and
constants. Except for ViT, it also preserves tensor names. The normalized
and masked-mean towers may change their learned coefficients. Only the first
four Gemm layers may change parameters in the specialized AC reductions. The
solver always reads the submitted weights. The clipped invariant, generator
and closed-loop reductions keep all parameter values fixed.
ViT accepts new learned parameters with fixed operator
attributes, constant nodes, edges and tensor shapes. Tensor names may change
consistently if the order of inputs, initializers and operations is unchanged.
The VGG reader requires the original SHA-256 or a fixed-parameter graph
signature that permits only descriptive edits such as producer and node
names. It retains every tensor name, weight, edge and operator attribute.

For integer-cast models with many enumerated lanes, use `--dtype float64`
when single precision produces inconclusive division bounds. Every lane
must be accounted for. A single UNKNOWN lane prevents certification.


### Spatial proofs and BatchNorm

The spatial path under `--substitute` first refines the preactivation
intervals in the receptive field of the requested outputs. When a single
inequality cannot exclude a conjunction, it can use a nonnegative combination
of rows with identical thresholds. For a close bound it can subdivide on
ambiguous ReLU phases. A child receives all ancestor phases. A strict lower
bound is required on every leaf. Budget exhaustion does not discharge an open
node.

For BatchNorm the converter preserves the original normalization constants.
Both directions of the proof recomputation account for the difference between
those constants and the rounded affine coefficients. Unsupported residual paths
remain unresolved if this independent check fails. These proofs concern the
real-valued graph with the stored ONNX constants. They do not bound the
roundoff of arbitrary deployment kernels.

## Root relations and verification evidence

CLIMB samples rank candidate ReLU pairs. Both relation modes use the same
[admission check](../act/back_end/bab/climb_relations.py). The
[replay](../act/back_end/bab/relation_replay.py) starts at an explicit input
box and reconstructs a plain Dense/ReLU chain. The verifier accepts float32
and float64 sources on CPU and CUDA SM 12.1 after checking gradual underflow.
It copies the stored values to the host without floating-point conversion
and checks the inequalities independently. Unsupported devices and layouts
continue without these relations. The proof concerns real-valued operators
with the stored parameters.
Each accepted pair supplies a root core. Only the cores+bound mode also uses
nonnegative multipliers.

For a per-process JSON Lines record, set `ACT_RUN_ID` to the receipt identifier
and `ACT_EVIDENCE_FILE` to a fresh path distinct from every input and output.
The [recorder](run_evidence.py) tags actual adapter calls, effective solver
settings, bound results, candidate checks and publication.
`witness_replay_status` tracks the last proposed witness. For UNSAT,
`certificate_replays` records only the participating proof methods.
`certificate_replay_status` reports their common outcome or `mixed`.
`not_observed` means no independent replay event was recorded. The combined
`replay_status` field remains available to older consumers.

An unrecognized
vision graph can continue through the general pipeline. A recognized graph
without a complete proof stays unresolved. The competition answer retains its
usual format. A missing final event, mismatched run ID, or failed external
witness replay precludes credit from the record alone.

The [phase search](../act/back_end/bab/phase_cover.py) tracks both children of
each unresolved branch. Numerical replay supplies one bound per path. It uses
[FP64 arithmetic helpers](../act/back_end/replay_arithmetic.py) with reduction
lengths and error budgets supplied by the caller. Unfinished covers return no
certificate.
