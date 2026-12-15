# Editing weights with Twig

[Quickstart](../../README.md) · [Grid weights](#write-and-run-a-first-edit) · [Saved weights](#revise-an-existing-candidate) · [Circuits](#place-a-computation-that-runs-on-each-input) · [Troubleshooting](#common-authoring-mistakes)

Run the examples from the repository root with Python 3.11 or 3.12. Install the editor once with `python -m pip install -e ".[editor]"`. Choose fresh filenames for generated JSON files.

## Write and run a first edit

On a two-row, three-column board, make each output equal the sum of its diagonal neighbors. Save this program as `diagonal.wspl`.

```wspl
wspl 0.4;
target base=dense(widths=[6,6], activations=[linear], layout=in_out);
const diagonal=[[-1,-1],[-1,1],[1,-1],[1,1]];

edit base as candidate mode=fixed {
  for r,c,rr,cc in grid_neighbors(2,3,diagonal) {
    let center=3*r+c;
    let neighbor=3*rr+cc;
    W1[neighbor,center]=1;
  }
}
```

- **Shape and direction.** `widths=[6,6]` creates one linear layer with six inputs and six outputs. In `in_out` layout, `W1[i,j]` connects input `i` to output `j`. Tensor indices start at zero. Layer names start at one.
- **Geometry.** Each row of `diagonal` is a signed offset. `grid_neighbors` visits each center `(r,c)` in row-major order and each in-bounds neighbor `(rr,cc)` in offset order. Here it checks 24 offsets and writes eight weights. Repeated offsets execute the body again.
- **Storage.** `dense` starts with zero weights and biases. `mode=fixed` keeps that architecture. Under the default `exact_to_storage` profile, each assignment rounds its result to FP32.
- **Scope.** `const` names a value for the whole program. `let` binds a snapshot in the current block. End bindings and writes with a semicolon. Braces delimit blocks.

In the directory containing `diagonal.wspl`, save `[[1,0,0,0,0,0]]` as `inputs.json`. Run these commands with fresh output filenames.

```sh
twig plan diagonal.wspl --output diagonal.plan.json
twig apply diagonal.plan.json --output diagonal.weights.json
twig inspect diagonal.weights.json --tensor W1 --limit 36
twig probe diagonal.weights.json inputs.json --semantics numpy_f32 --output diagonal.probe.json
```

`plan` prints the candidate ID and the diff. `apply` replays the plan and saves the weights. Open `diagonal.probe.json` and check `taps[0].y`. A single active top-left input reaches the bottom-middle output.

```text
Input board       Expected output
1  0  0           0  0  0
0  0  0           0  1  0
```

## Revise an existing candidate

To halve the weights feeding output 4 and add a bias at the left and right edges, start from the saved artifact. Save this as `revise.wspl`. The digest is the **candidate ID** from the first example.

```wspl
wspl 0.4;
target base=artifact("diagonal",sha256="3787a519d902cd3c99b919b88a0210f65f0a4a36be8d3cf37a08616d8cfb2ebc");
const columns=3;

edit base as revised mode=fixed {
  let incoming=parent.W1[:,4];
  W1[:,4]=incoming/2;
  for p in range(6) {
    let col=p%columns;
    if col==0 or col==columns-1 { b1[p]+=1/4; }
  }
}
```

```sh
twig plan revise.wspl --parent diagonal.weights.json --output revise.plan.json
twig apply revise.plan.json --parent diagonal.weights.json --output revised.weights.json
twig diff diagonal.weights.json revised.weights.json
twig probe revised.weights.json inputs.json --semantics numpy_f32 --output revised.probe.json
```

The same input now yields **[0.25, 0, 0.25, 0.25, 0.5, 0.25]**. Each statement reads the candidate as it stood when that statement began. Later statements see its writes. Use `parent.W1` to read the original tensor, or `let` to capture an intermediate value.

You can use `twig inspect revised.weights.json --tensor W1` to confirm the stored values. The edit reads the original values through `parent` even if earlier statements have already written to the candidate. When you edit a different network, use its candidate ID in the `artifact` declaration and pass its file to both commands with `--parent`.

## Place a computation that runs on each input

An edit-time `if` can select a board coordinate. To branch on a value supplied **at inference**, build that behavior into the network. This circuit returns the positive part of the difference between two inputs.

```wspl
wspl 0.4;
target base=dense(widths=[2,1,1], activations=[relu,linear]);
circuit Excess(a:Real,b:Real) -> (score:Real) {
  positive=relu(a-b);
  score=positive;
}
edit base as candidate mode=fixed {
  place Excess(a=x[0],b=x[1]) at auto { score=y[0]; } writes=replace_producers;
}
```

`at auto` allocates the hidden unit. `score=y[0]` pins the result to the first output. `writes=replace_producers` replaces incoming weights and bias at mapped destinations. For inputs `[[3,1],[1,3]]`, expect **[2]** and **[0]**. For topology changes, including splitting a shared weight or inserting a residual branch, see the [graph surgery guide](WSP_GRAPH_SURGERY.md).

Save the circuit as `excess.wspl` and `[[3,1],[1,3]]` as `pairs.json`. Compare the outputs with the single-neuron [gap example](../../examples/twig04/gap.wspl). Here the compiler chooses where to put the hidden ReLU.

```sh
twig plan excess.wspl --output excess.plan.json
twig apply excess.plan.json --output excess.weights.json
twig probe excess.weights.json pairs.json --semantics numpy_f32 --output excess.probe.json
```

## Common authoring mistakes

| When you see | What to check |
| --- | --- |
| `constructor arity differs` | Give `zeros` one shape argument, as in `zeros([3,4])`. Use `W1=0;` to clear an existing tensor. |
| `explicit tensor rank required` | Specify both axes. `W1[i,:]` selects a row, `W1[:,j]` a column, and `W1[i,j]` one coefficient. |
| `integer required` in an index | Use `floordiv(p,width)` for the row and `p%width` for the column. The editor treats `//` as a line comment. |
| An edit changes the wrong output | Check the target’s layout. With `in_out`, an output’s incoming weights occupy a column. With `out_in`, they occupy a row. |
| A loop exceeds its budget | Each grid invocation charges `height × width × number of offsets`, including probes beyond an edge. |
| Automatic placement fails | Check input bindings, output pins, layer activations and free hidden units. Routing a signal across layers can require relay units. |

## Choose a source format

| If you want to… | Start with | Reference |
| --- | --- | --- |
| Build a selective weight edit from activation rows | `wspl 0.4;` followed by `target` and `site` | [Twig 0.4 guide](TWIG_0_4.md) |
| Edit a supplied network, construct weights or place a circuit | `wspl 0.4;` followed by `target` | [Editor syntax](IMPLEMENTED_SYNTAX.md) |
| Compile a typed scalar function into a fresh ReLU network | `module Name { ... }` | [Core PWA parser](PARSER.md) |
| Sequence frozen neural skills in the simulated workcell | An action such as `transfer object to point` | [Executive action language](NEURAL_CONTROL_DSL_V1.md) |

The tensor editor also reads 0.2 and 0.3 source. Keep the original header when replaying a program. For a summary of the changes, see [migration notes](TWIG_0_4_RELEASE.md#moving-from-03).

## Statement grammar

The following excerpts describe the shared editor statements and the separate scalar module grammar. See [the language reference](IMPLEMENTED_SYNTAX.md) for the complete constraints and [the 0.4 guide](TWIG_0_4.md) for precision, activation captures, writes and contracts.

In the grammar below, quoted terms are literal, `|` means an alternative, braces mean repetition, and brackets mark optional terms.

**Tensor editor**

```ebnf
statement = tensor_selection ("=" | "+=" | "-=" | "*=" | "/=" | "@=") construction_expr ";"
          | "let" name "=" construction_expr ";"
          | "if" condition "{" { statement } "}" [ "else" "{" { statement } "}" ]
          | "for" name "in" "range" "(" arguments ")" "{" { statement } "}"
          | "for" name "," name "," name "," name "in" "grid_neighbors"
            "(" height "," width "," offsets ")" "{" { statement } "}"  (* 0.3 and later *)
          | "place" name "(" bindings ")" "at" [ "auto" ] "{" placements "}"
            "writes" "=" "replace_producers" ";"
          | "replace" name "with" artifact_expr "as" name "{" graph_fields "}" [ ";" ]
          | "transplant" artifact_expr "as" name "{" graph_fields "}" [ ";" ]
          | "add_residual" artifact_expr "as" name "{" graph_fields "}" [ ";" ]
          | "redirect" edge_expr "=" signal_expr ";"
          | "untie" parameter_expr "as" name ";" ;
```

The exact profile supports `+ - * / @` and their augmented assignments. Construction calls are `copy`, `transpose`, `reshape`, `zeros`, `full`, `eye`, `f32bits`, `tensor`, `mod` and `floordiv`. Graph edits require a named host budget and explicit boundary mappings.

**Core PWA module**

```ebnf
module     = "module" name "{" { statement } "}" ;
statement  = "input" port ":" port_type ";"
           | "output" port ":" port_type ";"
           | "let" port ":" let_type "=" expr ";"
           | port "=" expr ";"
           | ("ensures" | "preserves") name ":" "forall" "inputs" ":" formula ";" ;
port_type  = "Real" "[" constant "," constant "]" unit
           | "Truth" [ "[" constant "," constant "]" ] ;
let_type   = "Real" "[" constant "," constant "]" [ unit ]
           | "Truth" [ "[" constant "," constant "]" ] ;
```

| Function | Allowed arguments |
|---|---|
| `relu(x)` | One scalar |
| `clip(x, lo, hi)` | Scalar and constant bounds, `lo <= hi` |
| `margin(x, lo, hi)` | Scalar and constant bounds, `lo < hi`; produces graded truth |
| `min(a, b)`, `max(a, b)` | Two compatible scalar values |
| `not(p)` | One `Truth` value |
| `and(p, q)`, `or(p, q)`, `implies(p, q)` | Two `Truth` values; graded Lukasiewicz logic |

Executable scalar expressions can reference earlier inputs and locals. Multiplication requires a constant operand and division a nonzero constant denominator. Real ports declare bounds and units. Contracts use affine comparisons of input and output ports with Boolean connectives. The checker binds the contract to the compiled artifact. [Types, units and contract rules](IMPLEMENTED_SYNTAX.md#1-core-pwa-modules)

## Try the exact scalar reference

The supplied BrakePatch controller has three inputs and one output. Evaluate its source using rational values.

```python
from pathlib import Path

from skillforge.wspl_core import ScalarProgram
from skillforge.wspl_parse import parse_module

source = Path("examples/wspl/brake_patch.wspl").read_text(encoding="utf-8")
program = ScalarProgram(parse_module(source).program)
output = program.evaluate({"d": "1/5", "v": "2/5", "a_base": "1"})
assert str(output["a"]) == "-1"
```

To compile the supplied IR, choose a fresh output name and run the compiler.

```sh
python -m skillforge.wspl_compile examples/wspl/brake_patch.core.json --output brake_weights.json
```

BrakePatch compiles to a 3 → 4 → 2 → 1 ReLU network with 29 parameters. The verifier checks supported input/output contracts over rational real-graph semantics. Use FP32 probes to inspect numerical execution on individual inputs. [Compiler](COMPILER.md) · [Verification](VERIFICATION.md)

For more on the scalar language, see [the interpreter](SCALAR_CORE.md). For checking a model with probes and targeted runtime interventions, see [intervention evidence](INTERVENTION_EVIDENCE.md).
