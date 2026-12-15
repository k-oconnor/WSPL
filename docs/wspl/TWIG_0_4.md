# Twig 0.4 · Selective projection edits

Twig 0.4 is an experimental extension of the [0.3 editor](IMPLEMENTED_SYNTAX.md).
A host supplies a weight bank and a small set of activation snapshots. A Twig
program constructs an ordinary weight change from them. A separate
assessment checks observed behavior. There is no training or inference-time
dispatch in the language.

## Run the examples

Use Python 3.11 or 3.12 from the repository root. The first example needs
only the editor dependency. Give it a new output directory.

```sh
python -m pip install -e ".[editor]"
python examples/twig04/demo.py work/twig04
```

[The program](../../examples/twig04/selective.wspl) starts from a zero linear
classifier. It learns a readout by solving two sets of linear constraints.
For the input `[1,0,1]`, the two logits go from a tie to `[-0.5, 0.5]`.
For `[0,0,1]`, they remain tied. The fixture resolves ties to class zero.

```wspl
wspl 0.4;
target base = dense(widths=[3,2], activations=[linear], layout=in_out);
site head = linear(W1, layout=in_out);

let on = observe(head.input, "on");
let off = observe(head.input, "off");
let detector = solve_readout(on, off);

edit base as revised mode=fixed {
    write head {
        read = detector;
        emit = [-1, 1];
        strength = 1/2;
    }
}

contract revised against base {
    improve accuracy(target) >= 0.5;
    preserve accuracy(protected) within 0;
    require paired_accuracy(swaps) >= 1;
}
```

To reproduce the steps individually after running the example, use fresh
output names. The demo produced the two input JSON files.

```sh
python -m skillforge.wsp_editor plan examples/twig04/selective.wspl --captures work/twig04/captures.json --output work/twig04/edit.json
python -m skillforge.wsp_editor apply work/twig04/edit.json --output work/twig04/replayed.json
python -m skillforge.wsp_editor assess work/twig04/edit.json work/twig04/evidence.json --output work/twig04/check.json
```

With PyTorch installed, run the [causal attention example](../../examples/twig04/attention.py).

```sh
python examples/twig04/attention.py
```

The example compares an additive output intervention with a weight edit on a
tiny frozen attention layer. The intervention changes every token prediction.
The edit changes the four last-token predictions from `[0,0,0,0]` to `[1,1,0,0]`.
It checks preservation of both protected outputs and restores the original
weights. These deterministic fixtures test the implementation only.

## Precision and functions

For a local Qwen projection, this program computes an update in FP32, solves
the readout in FP64, and stores the result in BF16. The host supplies the four
capture records and fills in the actual SHA-256 for the parent bank.

```wspl
wspl 0.4;
precision compute=f32 storage=bf16;
target base=artifact("projection",sha256="PARENT_SHA256");
site h=linear(W,layout=out_in);
fn detector(on,off) precision=f64 { return solve_readout(on,off); }
fn direction(a,b) { return normalize(contrast(a,b)); }
let u=detector(observe(h.input,"on"),observe(h.input,"off"));
let v=direction(observe(h.output,"yes"),observe(h.output,"no"));
edit base as revised mode=fixed {
    write h { read=u; emit=v; strength=1/64; }
}
```

The optional `precision` declaration immediately follows the 0.4 header.
Give either field or both, once each.

| Setting | Accepted formats | Default |
|---|---|---|
| `compute` | `f16`, `bf16`, `f32`, `f64` | Exact rational construction and FP64 geometry |
| `storage` | `f16`, `bf16`, `f32` | FP32 for new targets or the pinned parent's format |
| `fn name(args) precision=...` | Any compute format | Program compute precision |
| `circuit ... -> (...) precision=...` | Any compute format | Program precision for coefficient construction |

Each `fn` is a single build-time return expression. Use up to 16 distinct
positional parameters and a maximum of 16 nested calls. Recursive functions
are rejected. A function can work on numeric expressions inside an edit,
or on typed representations in a top-level binding. For example,
`fn shrink(x) precision=f64 { return x / 3; }` can supply
`W1[:,0]=shrink(parent.W1[:,0]);`. Precision overrides end at return.
An unannotated nested function inherits the program setting. A function
cannot change a target's physical format. A mismatched storage declaration
on an existing artifact is an error.

**Rounding rules.** Precision specifies operator boundaries, independently
of the CPU or GPU that will eventually execute the model. Conversions use
round-to-nearest, ties-to-even. Nonfinite results and overflow are rejected.
The arithmetic evaluator rounds decimal literals, arithmetic results, function
arguments and results at the selected precision. Matrix products round at the
product boundary. Indices use exact arithmetic. Circuit overrides control
coefficient generation and storage still rounds to the target format. All
weights round on each write, so two small additions can both disappear.

Geometry computes a primitive such as SVD or whitening internally in FP64,
then rounds its output to the selected compute format. The rank-one operator
rounds the factors, outer product, scaling and sum, followed by the storage
conversion. Receipts report both numerical solver residuals and residuals for
the rounded readout. These are reproducible construction rules, independent
of the host's matrix multiplication kernels. Use the actual model to check
inference. The `numpy_f32` trace continues to execute FP32 arithmetic.

## What the compiler accepts

The header is `wspl 0.4;`. All 0.3 statement forms remain available. Sites and
top-level representation bindings require a fixed transaction with the default
profile. Declare them before the transaction. One optional empirical contract
follows the transaction, before any `describe` blocks.

| Form | Meaning |
|---|---|
| `site h = linear(W, layout=out_in);` | Name an existing rank-two tensor. Each tensor has one site. In `out_in`, row i feeds output i. In `in_out`, column i feeds output i. |
| `let v = operation(...);` | At file scope, bind an immutable representation. Inside an edit, `let` retains its 0.3 arithmetic meaning. |
| `observe(h.input, "key")` | Read an input activation matrix from the host. Use `h.output` for projection outputs. Rows correspond to observations. |
| `mean(X)`, `contrast(X,Y)` | Compute a mean or the difference between two means. |
| `normalize(v)` | Divide by Euclidean length. A zero direction is an error. |
| `subspace(X)` | Form an orthonormal basis of the uncentered row span by thin SVD. |
| `project(v,B)`, `reject(v,B)` | Extract the component inside or outside basis B. |
| `whiten(v,X,ridge)` | Apply the inverse square root of centered population covariance plus a positive ridge times identity to v. |
| `solve_readout(T,P)` | Find the minimum-norm input vector responding with one on every target and zero on every protected row. |
| `write h { read=u; emit=v; strength=s; }` | Add one outer product. Use a named input vector for u, a named output vector for v, or raw arithmetic vectors of the required widths. s is a finite scalar. |

Geometry calls nest. A derived vector retains its site and input/output port,
even if two sites share a width. For example, a more exploratory detector is
`let u = normalize(reject(contrast(on, off), subspace(off)));`. A zero result
here means the contrast supplied no direction outside the protected span.
A site name records a location. A variable name like `conduction` is a human
interpretation of the measured feature.

### How to read a plan

For column vectors and an `out_in` matrix, the proposed write is
`W' = W + s * outer(v,u)`. Its ideal local contribution on x is
`s * v * dot(u,x)`. The other layout transposes the update. Multiple writes
execute in source order. Raw tensor arithmetic keeps its existing semantics.

The solver removes the protected span from T and solves the remaining system
by thin SVD. A singular value must exceed machine epsilon times the larger
matrix dimension times a scale. The scale is the largest singular value for
the protected basis and the original target Frobenius norm for the residual
system. Each target error and protected response must be at most 1e-8 in
absolute value. A conflict stops planning with `INFEASIBLE`, a source location,
ranks and residuals. This is a numerical conclusion about these local constraints.

Use `skillforge.wsp_geometry.feasibility({"layer18": (T18, P18), "layer21": (T21, P21)})`
to compare several sites without constructing a candidate. A low free energy
fraction or a large readout norm warrants checking sensitivity on new examples.

The plan's `geometry` record separates three quantities.

- `solves` reports the detector response before multiplying by the emission.
- `writes` records the vectors, strength, compute and storage formats and the
  norm of the difference between proposed and stored changes. `rounded` counts
  sums altered at storage. `lost_updates` counts nonzero computed deltas that
  left the stored weight unchanged. Compare `pre_storage_changed` and
  `pre_storage_relative_error` with `changed` and `relative_error` to
  distinguish addition losses from storage losses. The relative error is the
  Frobenius norm of the difference between realized and intended deltas
  divided by the intended norm. `delta_cosine` measures directional agreement.
  Undefined ratios are null. Storage can change the effective rank.
- `parent_input_effects` measures the final stored weight difference on every
  supplied input panel in FP64, including later raw edits to that matrix.
  It excludes bias changes, upstream activation changes and downstream behavior.

The solver uses supervised activation groups. Even perfect fit says nothing
about unobserved inputs. The plan is content-addressed and replay must match
the complete receipt. NumPy and linear algebra runtime differences can change
the numerical plan. Keep the original environment for byte-level replay.

### Binding a model

The [optional bridge](../../src/skillforge/wsp_torch.py) accepts an exclusively
owned stateless PyTorch module with one tensor argument. Wrap a language model
to disable its cache and return a tensor of logits. The host maps a Twig tensor
name to the actual dotted module path, for example
`{"Wout": "model.layers.18.self_attn.o_proj"}`. Only plain
`torch.nn.Linear` modules are eligible. The selected weights must share one
format. Pass `storage="bf16"` or `storage="f16"` to match a low-precision
model. The bridge defaults to `"f32"`. Other model weights stay
outside the bank. Tied or shared selected storage is rejected.

1. Construct `ProjectionHost(model, sites, runtime_id=..., declared_stateless=True)`.
   Pin `host.parent.sha256` in the source's `artifact` target. This identity
   covers the registered model state, available module metadata, host runtime
   ID and path mapping. The caller must identify external code and configuration.
2. Use `host.capture("Wout", tokens, position=-1)["input"]` for the last
   position. Use `"all"` for flattened batch and sequence rows. The caller
   handles padding. The selected module must run once. Capture both groups
   against the same parent. The token selector controls observation only.
3. Use `host.probe("Wout", tokens, shift)` to add a vector to every position of
   the first call temporarily. The [intervention logger](INTERVENTION_EVIDENCE.md)
   measures baseline, no-op, intervention and repeat under matched RNG.
4. Pass the capture dictionary to `plan(source, parent=host.parent, captures=..., limits=host.limits)`.
   Use `apply` for verified replay and `host.forward(candidate, tokens)` for a
   temporary functional substitution. The weight change applies at **every**
   use of the projection. No hooks or example lookup are needed for the edit.

For offline arrays, `skillforge.wsp_representation.capture(parent, tensor, port,
rows, layout=..., context=...)` produces a JSON record. Context identifies the
source batch and position selection. The compiler checks parent, tensor, port,
layout, width and finite FP32 values. The host is responsible for authenticity.
Plans contain the actual activation rows and should be handled as sensitive
inputs. Do not supply reserved evaluation data as captures.

### Large banks and local checks

The ordinary editor retains the one-million-element budget. The projection
host provides `host.limits` for up to 16,777,216 selected weights and two
billion construction units. Use `plan --projection` for that budget on the CLI.
Each rank-one write runs in tiles. Packed weight files use little-endian native
words in base64. `arrays()` exposes their exact values in FP32 carriers.
Inspection shows the actual storage bits.

For packed banks above one million weights the plan references the original
bank by hash, dimensions and format. Save the original separately with
`host.parent.save(path)`. Supply it with `--parent` to `apply`, `compose`
and `assess`, or pass `parent=host.parent` in Python. Replay rebuilds the
candidate and verifies its digest. A plan can be small even for a large bank.

The following checks require local Qwen2.5-Coder-1.5B-Instruct files, PyTorch
and safetensors. The second also requires Transformers. Both use synthetic
data only. Neither writes the checkpoint, downloads a model or decodes text.

```sh
python examples/twig04/qwen_projection.py PATH_TO_MODEL/model.safetensors
python examples/twig04/qwen_model_check.py PATH_TO_MODEL
```

The [projection check](../../examples/twig04/qwen_projection.py) compares
the stored matrix with a PyTorch reference. The [model check](../../examples/twig04/qwen_model_check.py)
tests unchanged substitution, an edit on the first MLP down projection and
exact restoration of the original last-token logits. A protected row at one
projection can still show a downstream change after rounding or interaction
with other token positions.

In the [December 13 synthetic checks](twig04_qwen_precision_checks.json),
the full model used four sequences of four synthetic token IDs. A single
rank-one write of strength 1/64 targeted the first 1,536 × 8,960 MLP down
projection. The FP64 readout met its two target and two protection constraints.

| Stage of the same write | Weights differing from parent | Relative error in the update |
|---|---:|---:|
| After FP32 addition | 13,068,187 | 0.141% |
| After BF16 storage | 12,215 | 91.346% |

The two protected sequences had maximum final logit changes of 0.15625 and
0.1875. The no-op and restored model matched the original exactly. This checks
one small edit at one strength. There was no evaluation of an FP32 model or
ARC accuracy. The separate isolated projection fixtures used coordinate
vectors and matched their PyTorch storage references exactly.

Construction uses the existing `Limits` budget. The default four million
operation units include matrix sizes times the smaller dimension for SVD,
three units per weight for a rank-one write, and one matrix size per input row
for the final effects check. Larger approved host budgets can be supplied in
Python. The bridge is intentionally bounded to individual projection banks.
There is no generic checkpoint loader, KV-cache adapter or permanent deployment.

## Assess and compose

`assess(plan, evidence)` in [wsp_contracts.py](../../src/skillforge/wsp_contracts.py)
replays the plan and checks empirical rules. The external scorer supplies
`parent_id`, `candidate_id` and `panels[panel][metric][case_id]`.
Each case maps to a two-element array in parent, candidate order.

- `accuracy` uses 0 or 1. For example, `[0,1]` is a correction.
- `paired_accuracy` needs two binary scores per side. For example,
  `[[1,0],[1,1]]` changes a failed pair into a fully correct pair.
- `nll` takes a nonnegative loss per case. The mean weights cases equally.

`improve` bounds the gain from below. `preserve ... within` limits degradation.
`require` sets an absolute lower bound for accuracy or upper bound for NLL.
The report counts regressions and improvements separately. Thresholds are
inclusive. A failed rule returns CLI exit 2, malformed evidence returns 1,
and a pass returns 0. The outcomes are supplied by the host. Neither the
authenticity of labels nor data separation is established by a passing contract.

To combine two independently authored 0.4 plans, use
`python -m skillforge.wsp_editor compose left.json right.json --output sum.json`.
Both must use rank-one writes only, a common parent, matching layouts and equal
limits. The editor replays each plan, copies disjoint changes and combines
overlaps as `left + right - parent` in FP64 with one store at the parent precision. The new plan
records shared changed coefficients, weight-delta cosine and how far its
local effects deviate from each component on that component's parent inputs.
Both sets of rules require fresh assessment against the combined candidate.
Panel names share one namespace. Agreement on stored rows cannot rule out
interference through other layers.
