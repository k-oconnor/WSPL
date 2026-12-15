# Implemented WSPL syntax

The [Twig 0.4 extension](TWIG_0_4.md) documents the `wspl 0.4;` header,
[precision and functions](TWIG_0_4.md#precision-and-functions), linear sites,
top-level representation bindings, rank-one writes and empirical
contracts. The 0.2 and 0.3 reference below still applies to their original headers.

This reference describes the parsers and interpreters shipped with this repository.
It separates syntactic acceptance from semantic validation and verification.
An accepted source file can still fail shape, type, placement, resource-budget or
proof checks. The [README](../../README.md#what-the-implementation-actually-accepts)
contains the core statement grammars and function whitelists.

## 1. Core PWA modules

Authority: [wspl_parse.py](../../src/skillforge/wspl_parse.py) and
[wspl_core.py](../../src/skillforge/wspl_core.py).

A file contains one `module Name { ... }`, with no trailing program. Statements
end in semicolons. Whitespace and `//` line comments are accepted; `#` comments
are not. Module/contract identifiers match `[A-Za-z_][A-Za-z0-9_]*` and must not
be reserved words. Ports, lets and unit labels match `[a-z][a-z0-9_]*`.

Numbers are integers or decimals such as `12`, `0.25`, `.25`; signs are unary
operators. Scientific notation and trailing-dot literals such as `1.` are not
accepted. Fractions use division, e.g. `1/4`. Constant expressions support
parentheses and `+ - * /`. Arithmetic precedence is unary signs, multiplication/
division, then addition/subtraction.

```wspl
module Rectifier {
  input x: Real[-1,1] normalized_value;
  output y: Real[0,1] normalized_value;
  let positive: Real[0,1] = relu(x);
  y = positive;
  ensures Nonnegative: forall inputs: y >= 0;
}
```

Inputs and lets must exist before executable references to them. Outputs cannot
be read by executable expressions. Duplicate declarations, undeclared assignment
targets, repeated output assignments and unassigned outputs are rejected.
Let units may be inferred; input/output Real units are mandatory. Labels starting
with `normalized_` all denote dimensionless values. Other labels denote their
named units. Addition/min/max require compatible units. Multiplication requires
a constant operand; division requires a nonzero constant denominator.

The executable functions are exactly `relu`, `clip`, `margin`, `min`, `max`,
`not`, `and`, `or`, `implies`, with the arities in the README. In particular,
`abs`, trigonometric functions, indexing, tensors, function definitions and
control-flow statements are not module expressions. Absolute value can be
expressed as `max(x,-x)`. Graded truth is numerical: `not(p)=1-p`,
`and(p,q)=max(0,p+q-1)`, `or(p,q)=min(1,p+q)`, and
`implies(p,q)=min(1,1-p+q)`. `margin(x,lo,hi)` clips `(x-lo)/(hi-lo)` into `[0,1]`.

Contracts have exactly the prefix `ensures NAME: forall inputs:` or
`preserves NAME: forall inputs:`. Their expressions are affine in input/output
ports, with constant multiplication/division. They cannot reference lets or call
functions. Boolean precedence is `not`, `and`, `or`, then right-associative
`implies`. Comparisons are `< <= > >= ==`; there is no `!=` in this frontend.
`forall inputs` is a fixed form, not a general quantifier language. Both contract
keywords describe the current module's I/O behavior. Verification is separate
and must bind the contract to the compiled artifact.

Default limits include 1 MB source, nesting depth 64 and 1,024 scalar IR nodes;
the parser API permits an explicitly chosen node budget. Interval checks are
conservative, so a mathematically valid function can need a different expression
or stronger proof support.

## 2. Tensor and graph editor, versions 0.2 and 0.3

Authority: [wsp_syntax.py](../../src/skillforge/wsp_syntax.py),
[wsp_editor.py](../../src/skillforge/wsp_editor.py),
[wsp_values.py](../../src/skillforge/wsp_values.py) and
[wsp_circuit.py](../../src/skillforge/wsp_circuit.py).

### File structure and declarations

Use `wspl 0.3;` to enable grid-neighbor loops. Both headers accept the 0.2 statement forms.

```text
wspl 0.2;
target NAME = TARGET_CONSTRUCTOR;
const NAME = CONSTRUCTION_EXPRESSION;
circuit NAME (PORTS) -> (PORTS) { ASSIGNMENTS }
region NAME in TARGET { GRAPH_FIELDS }
edit TARGET as CANDIDATE mode=fixed numeric=exact_to_storage { STATEMENTS }
describe CANDIDATE { EVIDENCE }
```

This is a structural template: replace uppercase placeholders; omit unused
declarations. Target/constant/circuit/region declarations precede the edit; their
kinds may be interleaved. Exactly one target is required. At most one edit is
allowed, and zero or more descriptions follow it. Declaration names must be
unique and cannot be `parent`, `x`, `y`, or `W`/`b`/`h` followed by digits.
Additional evaluator checks prevent collisions with built-ins and tensor names.

Names use `[A-Za-z_][A-Za-z0-9_]*`. Both `//` and `#` line comments are accepted.
Strings use double quotes. Decimal/scientific numeric literals are supported in
exact construction arithmetic. `f32bits(0x3f800000)` supplies an explicit finite
FP32 bit pattern. Python-looking expression syntax is interpreted through an AST
whitelist; it does not authorize arbitrary Python execution.

Target constructors:

```wspl
target base = dense(widths=[2,3,1], activations=[relu,linear],
                    layout=in_out, storage=f32, init=zeros);
```

Or `target base = artifact("name", sha256="FULL_64_HEX_DIGEST");`, with the actual
parent supplied by the host. Dense targets require `widths` and `activations`;
optional defaults are `layout=in_out`, `storage=f32`, `init=zeros`. Layout can
also be `out_in`; storage and initialization currently have only those single
values. Activations are `linear`, `relu` or `tanh`, one per affine layer.

Fixed edits use `mode=fixed`. Graph edits use
`mode=graph budget="HOST_BUDGET_NAME"`. Optional `numeric=...` and `budget=...`
can appear in either order after the mode. Graph mode requires a host-provided
budget and the exact profile; fixed mode forbids a graph budget. The parent must
be the declared target and the candidate name must be fresh.

### Construction expressions and writes

| Form | Constraint |
|---|---|
| Numbers, rectangular lists/tuples | Finite values; bounded size |
| `+a`, `-a`, `a+b`, `a-b`, `a*b`, `a/b` | Exact rational arithmetic with compatible broadcasting |
| `a @ b` | Compatible rank-two matrices |
| `W1`, `parent.W1`, `W1[i,j]`, `W1[:,0:4]` | Candidate or immutable-parent reads; basic indexing/slices |
| `floordiv(a,b)`, `mod(a,b)`, `a % b` | Scalar integers, nonzero divisor. The quotient rounds down and a nonzero remainder takes the sign of the divisor. |
| `copy(a)` | Snapshot copy |
| `transpose(a)` | Rank-two transpose |
| `reshape(a, shape)` | Same element count |
| `zeros(shape)`, `full(shape, value)`, `eye(n)` | Explicit bounded construction |
| `f32bits(integer_literal)` | Finite FP32 storage word |
| `tensor("binding", sha256="DIGEST")` | Host-supplied, identity-checked tensor binding |

These are the complete construction calls. There are no imports, arbitrary
attributes/methods, comprehensions, conditional expressions, random-number calls, `while`,
exponentiation or general function definitions. `relu` is a circuit operation,
not a construction-array function.

Writes use `=`, `+=`, `-=`, `*=`, `/=`, `@=` on declared tensor selections. Under the exact
profile, `W1 = value;` is full-tensor slice sugar. Explicit indexing must name
every axis: use `W1[0,:]`, not `W1[0]`, for a matrix row. Integer indices and
`start:stop:step` slices are supported, with negative indices and nonzero strides;
out-of-range integers fail and slice clipping is recorded. No advanced indexing
or ellipses. Right-hand sides are read before the statement writes. Subsequent
statements see updated candidate storage, while `parent` remains unchanged.

Each of `+ - * / @` has an augmented
assignment form. `/=` divides by the exact right-hand side and rounds only the
result; it does not first round a reciprocal. `@=` performs an exact rank-two
matrix product on statement-start values, then rounds the final entries. Its
result must have exactly the selected shape; it cannot resize or broadcast a
matrix product into a different shape. Both forms support whole-tensor sugar:

```wspl
W1 /= 1.3;
W1 @= eye(4); // For a W1 with four columns.
```

Division by zero, incompatible shapes, overflow and exceeded resource budgets
reject the transaction without changing its parent. Receipts retain the submitted
augmented operator, selected entries and rounding diagnostics. These additions
ship in current source; archived experiment checkouts keep their original parser.

`for i in range(stop)`, `range(start,stop)` and `range(start,stop,step)` expand
construction statements within braces. Bounds must evaluate to integers and fit
the host limits. Nested loops finish before neural inference begins. Loop
variables and block-local `let` names must be fresh. The editor reserves
`x`, `y`, `parent`, and names formed by `h` followed by digits (such as
`h1`). Tensor names, builtins and names already bound in scope are also
unavailable. For grid coordinates, use names such as `row` and `col`.

The default `numeric=exact_to_storage` rounds exact arithmetic to FP32 at each
write. `numeric=native_numpy_v1` is a narrower compatibility profile: literal
slice assignments and `+=`, `-=`, `*=`, plain decimal literals,
historical NumPy arithmetic and value limits. It rejects construction loops and
circuit placement. Selecting this profile does not enable NumPy source code.
`/=` and `@=` explicitly require the exact profile.

### Construction blocks

`let name=expression;` takes an immutable snapshot at that statement. Its scope
ends at the closing brace and starts fresh in each loop iteration. Binding names
must be fresh. Live local values share the element limit, and snapshots and reads
charge the operation budget. A slice read charges only the selected elements.

`if CONDITION { ... } else { ... }` executes the selected block at construction
time. The else block is optional. Conditions use scalar comparisons
`< <= == != >= >` and short-circuit `and`, `or`, `not`. Use one comparison per
operand of a Boolean expression. An unselected block consumes no execution budget.
For integer indices, `floordiv(-7,3)` is -3 and `-7 % 3` is 2. The spelling
`//` continues to introduce a line comment.

### Grid neighbors in WSPL 0.3

This complete program wires each diagonal neighbor into the center output on a two-row, three-column grid.

```wspl
wspl 0.3;
target base=dense(widths=[6,6], activations=[linear]);
const diagonal=[[-1,-1],[-1,1],[1,-1],[1,1]];
edit base as candidate mode=fixed {
  for r,c,rr,cc in grid_neighbors(2,3,diagonal) {
    W1[3*rr+cc,3*r+c]=-1;
  }
}
```

`grid_neighbors(height,width,offsets)` visits centers `(r,c)` in row-major order. For each center it adds each offset in table order and binds `(rr,cc)` to the resulting neighbor. It skips coordinates outside the grid. Repeated offsets visit the same neighbor again, and `[0,0]` visits the center itself. Each visit executes the body in order, so repeated writes follow ordinary assignment or accumulation semantics.

The three arguments are construction expressions evaluated once on entry. Dimensions must be positive integers and offsets must form a nonempty K-by-2 table of integer pairs. The four coordinate names must be distinct and follow the existing loop binding and scope rules. The iterator requires `exact_to_storage`. It charges `height * width * K` against the shared loop budget before visiting any center, including probes that fall outside the grid. The example charges 24 probes and performs eight weight writes. Inference uses the resulting tensor.

### Circuits and graph operations

A circuit declares nonempty named input/output ports with `Real`, `Real[lo,hi]`
or `Truth` types, then single-assignment signals. Each signal is an affine
expression or one outer `relu(affine_expression)`. Products of varying signals,
nested ReLUs and direct `clip`/`min`/`max` calls are rejected by placement; expand
them into explicit affine/ReLU signals. Intermediate annotations support only
plain `Real`. Port refinements are recorded as **unverified obligations**, not
used as established bounds during lowering.

`place C(input=signal, ...) at { local=h1[0]; output=y[0]; }
writes=replace_producers;` explicitly locates every assigned signal. Destinations
must have matching activations and available edges from the preceding layer.
Explicit placement requires the author to supply any relay neurons.

`place C(input=x[0]) at auto { output=y[0]; } writes=replace_producers;`
pins every output and optionally any circuit locals. In declaration order the
allocator takes the lowest available indices in the earliest compatible hidden
layer after the inputs to each assignment. A borrowed slot must have zero
incoming weights, bias and outgoing weights and must be clear of reservations,
input bindings and pins. Pinned producers may already be active. Their incoming
weights and biases are replaced and their outgoing connections are retained.

The allocator routes signals one layer at a time and shares relays for the same
source within a placement. A nonnegative ReLU output takes one relay. A signed
value needs positive and negative parts to cross a ReLU layer. Linear layers
can relay either sign directly. The compiler records the pins and each allocated
unit, including relays. A failed greedy placement leaves the parent intact. A
different manual layout can sometimes fit. Width and depth are fixed.

Shaped circuit ports and reusable vector placement maps remain design proposals.
Direct lowering of `clip`, `min` and `max` is also proposed. Authors can currently
expand these into scalar affine and ReLU assignments and request automatic placement.

The graph operation forms are `replace`, `transplant`, `add_residual`, `redirect`
and `untie` as listed in the README. Their field schemas, region declarations,
boundary aliases, sharing rules and runnable examples are in the
[graph surgery reference](WSP_GRAPH_SURGERY.md). Fields are not arbitrary options:
the surgery evaluator checks them and the host budget. Supported graph operators
are affine, ReLU, tanh, identity, add, scale, concat and slice. This graph adapter
does not provide recurrent, convolutional or attention graph imports.

### Descriptions and claims

```text
describe CANDIDATE {
  view NAME = EXPRESSION;
  hypothesis "Human interpretation, not a proved fact";
  claim NAME semantics=real_graph {
    assume EXPRESSION;
    ensure EXPRESSION;
  }
}
```

Views and claims have unique names within a description. Claims need at least
one `ensure`; assumptions are optional. Evidence expressions are a separate
whitelist supporting affine arithmetic, comparisons, Boolean combinations,
`relu`, `min`, `max`, `clip`, and graph observations such as `pre`, `post`, `tap`.
See [wsp_evidence.py](../../src/skillforge/wsp_evidence.py) for observation binding
and interval-membership rules. The checker supports `semantics=real_graph` for
its supported operators; other requested semantics yield `UNSUPPORTED`.
Parsing, placing or describing a circuit does not certify FP32 execution or its
task performance. Host budgets and the checker's supported operator set still
apply.

## 3. Robot executive action language

Authority: [control_dsl.py](../../src/skillforge/control_dsl.py). This is separate
from both weight-construction frontends. It accepts exactly these instructions,
one per line, with optional `#` comments and blank lines:

```text
move_to OBJECT_OR_POINT
grasp OBJECT
release OBJECT
transfer OBJECT to POINT
```

Names must exist in the supplied, disjoint object/point namespaces and match
`[A-Za-z_]\w*`. No semicolons, loops, branches or embedded WSPL. `transfer`
expands to move-to-object, grasp, move-to-point, release-object. The default
expanded instruction budget is 128; empty programs fail. Runtime completion,
safety monitoring and bounded failure are interpreter behavior, not extra
source-language statements.
