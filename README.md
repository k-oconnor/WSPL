# Twig

Twig is a weight space programming language. Use a `.wspl` program to build neural networks from scratch or edit trained weights. Loops, functions and linear solves run at build time. The resulting network needs no Twig runtime for inference.

[Language reference](docs/wspl/IMPLEMENTED_SYNTAX.md) · [Twig 0.4 guide](docs/wspl/TWIG_0_4.md) · [Examples](docs/wspl/EDITING_GUIDE.md) · [Experiments](experiments/README.md)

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

## Edit a layer using examples

Suppose you want a classifier to change its prediction for one input and keep its answer for another. In this excerpt from [the complete program](examples/twig04/selective.wspl), `head` names the layer. The host supplies target inputs (`on`) and protected inputs (`off`).

```wspl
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
```

`solve_readout` looks for a vector whose dot product is 1 on the target rows and 0 on the protected rows. The write uses that vector to change both output scores. Run the program and its checks with a fresh output directory.

```sh
python examples/twig04/demo.py work/first-edit
```

The target scores go from `[0, 0]` to `[-0.5, 0.5]`. The protected scores stay at `[0, 0]`. Open `work/first-edit/assessment.json` to see which [contract rules](docs/wspl/TWIG_0_4.md#assess-and-compose) passed on these examples.

## Choose what to write

| Goal | Twig feature | Guide |
| --- | --- | --- |
| Repeat a pattern across a grid | `for`, `grid_neighbors` and slices | [Connect diagonal neighbors](docs/wspl/EDITING_GUIDE.md#write-and-run-a-first-edit) |
| Revise saved weights | `artifact`, `parent.W1` and `let` | [Edit a saved network](docs/wspl/EDITING_GUIDE.md#revise-an-existing-candidate) |
| Put a computation in the network | `circuit` and `place` | [Place a ReLU circuit](docs/wspl/EDITING_GUIDE.md#place-a-computation-that-runs-on-each-input) |
| Solve in FP64 and store in BF16 | Program and function `precision` | [Control rounding](docs/wspl/TWIG_0_4.md#precision-and-functions) |
| Edit an existing PyTorch projection | `site`, `observe` and `write` | [Bind a model](docs/wspl/TWIG_0_4.md#binding-a-model) |
| Combine edits and check their effects | `twig compose` and `twig assess` | [Compose and evaluate](docs/wspl/TWIG_0_4.md#assess-and-compose) |

For CLI options, run `twig --help` or `twig plan --help`. For existing 0.2 and 0.3 programs, see the [migration notes](docs/wspl/TWIG_0_4_RELEASE.md#moving-from-03).

[Release](https://github.com/k-oconnor/WSPL/releases/tag/v0.4.0) · [Citation](CITATION.cff) · [PolyForm Noncommercial 1.0.0](LICENSE.md) · [Required notice](NOTICE) · [Third-party sources](provenance/README.md)
