# Twig 0.4 for coding agents

Use this guide to write a `.wspl` program that constructs or edits neural weights. Twig executes the program once at build time. At inference, the saved network must implement the behavior itself.

## Start from the task

1. **Identify the target.** For a new network, record widths, activations and layout. For an existing network, inspect the parent, tensor names, shapes, storage format and allowed writes. Preserve any version, budget or target declaration supplied by the host.
2. **Define a check.** Pick an input whose output should change and one whose output should stay fixed. Predict both outputs before writing weights. Use only examples the task makes available.
3. **Choose the smallest edit that implements the rule.** Use a slice for a known coefficient pattern, a circuit for a calculation on live inputs, or a selective write for a response learned from captured activations.

**If you can only return source**, follow the host’s output format exactly. If it asks for a single fenced program, return one `wspl` block and stop at its closing fence. Leave host-supplied placeholders intact when the host fills them. Never invent a parent digest, capture key or test result.

**If you can run commands**, use the steps below from the repository root in a Python 3.11 or 3.12 environment. Use a fresh output directory for each attempt. These examples use synthetic inputs. For new training or scientific benchmark runs in this repository, follow [source approval](AGENTS.md#source-approval).

## Build and inspect a network

[`gap.wspl`](examples/twig04/gap.wspl) computes `max(0, a − b)`. The first input contributes `+1` and the second contributes `−1`. ReLU clips negative differences to zero.

```wspl
wspl 0.4;
target base = dense(widths=[2,1], activations=[relu], layout=in_out);

edit base as gap mode=fixed {
    W1[:,0] = [1,-1];
}
```

```sh
python -m pip install -e ".[editor]"
twig --version
python -c "from pathlib import Path; Path('work/agent').mkdir(parents=True)"
twig plan examples/twig04/gap.wspl --output work/agent/base.plan.json
twig apply work/agent/base.plan.json --output work/agent/base.json
twig inspect work/agent/base.json --tensor W1
twig probe work/agent/base.json examples/twig04/gap.inputs.json --semantics numpy_f32 --output work/agent/base.probe.json
```

Check that `plan` reports two changed elements. Its `candidate_id` should equal the saved network’s `artifact_id` from `inspect`. The three `taps[].y` values in the probe should be `[3]`, `[0]` and `[0]`.

## Revise a saved parent

Halve the positive response while keeping the other two outputs at zero. Save this as `work/agent/revise.wspl`. The digest belongs to the exact gap network above. For another parent, use its `artifact_id` from `twig inspect`. Hashing the JSON file itself gives a different identifier.

```wspl
wspl 0.4;
precision compute=f32 storage=f32;
target base = artifact("gap", sha256="7ccbac17eb2e0365da794c416f2a41cf1628346b46178a7671b7c9d3529c932c");
fn halve(v) precision=f64 { return v / 2; }

edit base as revised mode=fixed {
    W1[:,0] = halve(parent.W1[:,0]);
}
```

```sh
twig plan work/agent/revise.wspl --parent work/agent/base.json --output work/agent/revise.plan.json
twig apply work/agent/revise.plan.json --parent work/agent/base.json --output work/agent/revised.json
twig diff work/agent/base.json work/agent/revised.json
twig probe work/agent/revised.json examples/twig04/gap.inputs.json --semantics numpy_f32 --output work/agent/revised.probe.json
```

Expect only `W1` to change, from `[1, −1]` to `[0.5, −0.5]` down column zero. The first response should now be `[1.5]`. If the diff touches unrelated parameters, inspect your indices and layout before continuing.

## Write a selective edit

For a trained projection, the host must supply the parent bank and matching activation captures. [`selective.wspl`](examples/twig04/selective.wspl) shows the full program. Follow these steps with the capture names and dimensions supplied by your host.

1. Bind the weight with `site head = linear(W1, layout=in_out);`. Read capture groups with `observe(head.input, "on")` and `observe(head.input, "off")`.
2. Use `solve_readout(on, off)` to find a vector that responds with 1 on the target rows and 0 on the protected rows. If the constraints conflict, inspect the rows or choose another permitted site. Keep the protection requirement explicit.
3. Use `write head { read=detector; emit=[-1,1]; strength=1/2; }` inside the edit. For a two-output layer, a unit detector response should change the scores by `[-0.5, 0.5]` before rounding.
4. Measure the stored change on the captured rows. Score the full parent and candidate separately, then assess the contract with those paired scores.

The [demo host](examples/twig04/demo.py) creates a synthetic parent, captures and scores. Use its files to replay the same edit and check the evidence.

```sh
python examples/twig04/demo.py work/agent/demo
twig plan examples/twig04/selective.wspl --captures work/agent/demo/captures.json --output work/agent/selective.plan.json
twig apply work/agent/selective.plan.json --output work/agent/selective.json
twig assess work/agent/selective.plan.json work/agent/demo/evidence.json --output work/agent/assessment.json
```

Expect `PASS` on three rules. The evidence is valid only for the recorded parent and candidate. After changing or [composing](docs/wspl/TWIG_0_4.md#assess-and-compose) edits, collect fresh outcomes. For PyTorch, see [binding a projection](docs/wspl/TWIG_0_4.md#binding-a-model).

## Rules that prevent common failures

| Situation | What to do |
| --- | --- |
| Selecting weights | Tensor indices start at 0. Dense layers start at 1. In `in_out`, `W1[:,j]` feeds output `j`. In `out_in` use `W1[j,:]`. Name both axes. |
| Reading after a write | `W1` reads the current candidate. `parent.W1` reads the original. A local `let` takes a snapshot. |
| Generating patterns | Use `for i in range(n)` or [`grid_neighbors`](docs/wspl/EDITING_GUIDE.md#write-and-run-a-first-edit). Use fresh names such as `row` and `col`. The editor reserves `x`, `y`, `parent` and names like `h1`. |
| Writing arithmetic | Pass shapes as lists, e.g. `zeros([2,3])`. Use `floordiv(i,width)` and `i%width` for indices. `//` starts a comment. Terminate statements with `;`. |
| Depending on a live input | Edit-time `if` only sees construction data. Use [`circuit` and `place`](docs/wspl/EDITING_GUIDE.md#place-a-computation-that-runs-on-each-input) for inference. Changing graph topology needs a [graph budget](docs/wspl/WSP_GRAPH_SURGERY.md#host-budget-and-transaction). |
| Losing small updates | Match the parent’s storage format. Check `geometry.writes` for `lost_updates` and `relative_error`. A function’s precision override ends at return. [Precision rules](docs/wspl/TWIG_0_4.md#precision-and-functions) |
| Replaying a plan | Keep the original parent and editor version. Supply `--parent` for external banks. Regenerate from source if implementation or parent identity changes. |

## Report what you verified

When the task allows a report, include the source and artifact paths, parent and candidate IDs, changed tensors, measured outputs, and any failed or unrun checks. Read the JSON status as well as the process exit code.

- `STAGED` means the candidate was constructed. Use `twig diff` to see which stored weights changed.
- `twig probe` measures individual inputs. `twig assess` checks supplied outcomes. With valid arguments, assessment exits 0 on pass, 2 on a failed rule and 1 on malformed evidence.
- `twig check` can prove or refute [supported real-graph claims](docs/wspl/IMPLEMENTED_SYNTAX.md#descriptions-and-claims). A proof under real arithmetic leaves floating-point execution and task performance untested.

[Syntax reference](docs/wspl/IMPLEMENTED_SYNTAX.md) · [0.4 operations](docs/wspl/TWIG_0_4.md#what-the-compiler-accepts) · [Worked examples](docs/wspl/EDITING_GUIDE.md) · [Migration](docs/wspl/TWIG_0_4_RELEASE.md#moving-from-03)

## Citation

If you use Twig in your research, please cite our paper. The same reference is available in [CITATION.cff](CITATION.cff).

```bibtex
@unpublished{oconnor2026twig,
  title  = {{twig}: A Weight Space Programming Language},
  author = {O'Connor, Kevin and Askari, Mohammad and Song, Daniel and Cheng, Guang},
  year   = {2026},
  note   = {Manuscript in preparation},
  url    = {https://github.com/k-oconnor/WSPL}
}
```
