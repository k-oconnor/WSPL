# Twig

Twig is a weight space programming language. Use a `.wspl` program to build neural networks from scratch or edit trained weights. Loops, functions and linear solves run at build time. The resulting network needs no Twig runtime for inference.

[Quickstart](#run-your-first-program) · [Agent README](AGENT_README.md) · [Language reference](docs/wspl/IMPLEMENTED_SYNTAX.md) · [Twig 0.4 guide](docs/wspl/TWIG_0_4.md) · [Examples](docs/wspl/EDITING_GUIDE.md) · [Experiments](experiments/README.md)

## What you can do with Twig

| Feature | Example |
| --- | --- |
| [Construct weights](docs/wspl/EDITING_GUIDE.md#write-and-run-a-first-edit) | Use loops, slices and `grid_neighbors` to connect each cell of a board to its diagonal neighbors. |
| [Revise a saved network](docs/wspl/EDITING_GUIDE.md#revise-an-existing-candidate) | Halve the weights feeding one output while reading the original values from `parent.W1`. Inspect exactly what changed with `twig diff`. |
| [Place a computation](docs/wspl/EDITING_GUIDE.md#place-a-computation-that-runs-on-each-input) | Write a `circuit` for a function such as `relu(a - b)`. Use `place` to assign it to specific neurons or let Twig find compatible ones. |
| [Change the wiring](examples/wsp_graph/README.md) | Replace a branch, add a residual path or split a shared weight so you can edit one branch independently. These operations work on explicit, stateless graphs. |
| [Edit a trained projection](docs/wspl/TWIG_0_4.md#binding-a-model) | Use captured inputs to a PyTorch `nn.Linear` layer to change its response on one group of examples while protecting another. |
| [Control precision](docs/wspl/TWIG_0_4.md#precision-and-functions) | Compute in FP32, run one function in FP64 and store weights in BF16. Inspect how much of the update survives rounding. |
| [Combine and test edits](docs/wspl/TWIG_0_4.md#assess-and-compose) | Compose compatible rank-one edits from the same parent, then measure accuracy or loss on target and protected examples. |
| [Verify a property](docs/wspl/IMPLEMENTED_SYNTAX.md#descriptions-and-claims) | Prove the ReLU formula below for every input pair in a range under real arithmetic, or find a counterexample. |

## Run your first program

Use Python 3.11 or 3.12 in a virtual environment. The examples below ship on `main`.

```sh
git clone https://github.com/k-oconnor/WSPL.git
cd WSPL
python -m pip install -e ".[editor]"
twig --version
```

[`gap.wspl`](examples/twig04/gap.wspl) builds a neuron that reports how much the first input exceeds the second.

```wspl
wspl 0.4;
target base = dense(widths=[2,1], activations=[relu], layout=in_out);

edit base as gap mode=fixed {
    W1[:,0] = [1,-1];
}
```

`dense` starts with zero weights and biases. With `layout=in_out`, rows are inputs and columns are outputs. `W1[:,0]` selects both weights feeding output `0`. For inputs `a` and `b`, the neuron now computes `max(0, a − b)`.

```sh
twig plan examples/twig04/gap.wspl --output gap.plan.json
twig apply gap.plan.json --output gap.weights.json
twig probe gap.weights.json examples/twig04/gap.inputs.json --semantics numpy_f32 --output gap.probe.json
```

1. `plan` reports two changed weights and saves a replayable edit.
2. `apply` writes the network to `gap.weights.json`.
3. `probe` runs the [three input pairs](examples/twig04/gap.inputs.json). Look at `taps` in `gap.probe.json`.

| Input | Before ReLU | Output |
| --- | ---: | ---: |
| `[5, 2]` | 3 | 3 |
| `[2, 5]` | −3 | 0 |
| `[4, 4]` | 0 | 0 |

Try changing the weights in `gap.wspl` to `[-1,1]`. Run the commands again with fresh output filenames. The second pair now produces 3.

<details>
<summary><strong>Can we prove the formula for every input in a range?</strong></summary>

The probe checked three pairs. For the original weights `[1,-1]`, [`gap.claim.wspl`](examples/twig04/gap.claim.wspl) asks whether the same formula holds whenever both inputs lie between −10 and 10.

```wspl
describe gap {
    claim positive_difference semantics=real_graph {
        assume x[0] in [-10,10] and x[1] in [-10,10];
        ensure y[0] == relu(x[0] - x[1]);
    }
}
```

Install the optional solver, bind the claim to the saved weights and check it.

```sh
python -m pip install -e ".[editor,verify]"
twig describe gap.weights.json --source examples/twig04/gap.claim.wspl --output gap.description.json
twig check gap.weights.json gap.description.json --output gap.check.json
```

The result is `PROVED`. The checker treats the stored FP32 weights as exact numbers and evaluates the graph using real arithmetic. Floating-point rounding during inference is outside the proof. Run `describe` and `check` again with the reversed weights and fresh filenames. The result changes to `REFUTED`. The report includes a counterexample. For instance, at `[0, 0.5]` the reversed neuron returns `0.5` where the formula predicts `0`.

</details>

## Edit a layer using examples

Suppose you want a classifier to change its prediction for one input and keep its answer for another. In [`selective.wspl`](examples/twig04/selective.wspl), `head` names the layer. The host supplies target inputs (`on`) and protected inputs (`off`).

```wspl
wspl 0.4;
target base = dense(widths=[3,2], activations=[linear], layout=in_out);
site head = linear(W1, layout=in_out);

// These input states are supplied by the host at construction time.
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

`solve_readout` looks for a vector whose dot product is 1 on the target rows and 0 on the protected rows. The `write` block uses that vector to make a rank-one update. The `contract` requires a gain in target accuracy, no drop in protected accuracy and both predictions correct on each test pair.

Run the demo with a fresh output directory. The host supplies the observations and scores both networks.

```sh
python examples/twig04/demo.py work/first-edit
```

The target scores go from `[0, 0]` to `[-0.5, 0.5]`. The protected scores stay at `[0, 0]`. Open `work/first-edit/assessment.json` to see which [contract rules](docs/wspl/TWIG_0_4.md#assess-and-compose) passed on these examples.

## Reference

For CLI options, run `twig --help` or `twig plan --help`. For existing 0.2 and 0.3 programs, see the [migration notes](docs/wspl/TWIG_0_4_RELEASE.md#moving-from-03).

[Release](https://github.com/k-oconnor/WSPL/releases/tag/v0.4.0) · [PolyForm Noncommercial 1.0.0](LICENSE.md) · [Required notice](NOTICE) · [Third-party sources](provenance/README.md)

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
