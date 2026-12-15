# Twig 0.4.0

Twig 0.4 lets a program describe which inputs should trigger a weight change, what the change should produce and which examples should stay stable. The compiler records the update on the stored weights. A separate check compares the observed outcomes with the program's contract.

## Try a first edit

Use Python 3.11 or 3.12. Extract the source archive and run these commands from its root in a fresh environment.

```sh
python -m pip install ".[editor]"
twig --version
python examples/twig04/demo.py work/first-edit
```

The example changes a tied prediction to logits of `[-0.5, 0.5]` and keeps a second prediction tied. Use a new output directory each time. The demo saves the inputs, plan, weights and scored outcomes so you can inspect and replay the edit.

For the prebuilt wheel, download it from the same release and run `python -m pip install "./skillforge_research-0.4.0-py3-none-any.whl[editor]"`. The source archive contains the examples. The distribution retains the `skillforge-research` name and `skillforge` imports. The editor extra installs NumPy 1.26.4. PyTorch is optional.

## What changed

- Declare a linear site, bind captured activations with `observe`, solve for a readout, and apply a rank-one write. The host supplies the model and examples.
- Choose construction and storage precision independently. A function may override the compute precision for its expression. Check the realized update after rounding, especially when changing a BF16 projection.
- Use `twig compose` to combine supported plans and `twig assess` to check accuracy, paired accuracy or negative log likelihood. Scoring remains the host's responsibility.
- Use the optional PyTorch bridge to capture inputs and outputs, compare an additive intervention with a stored weight change and restore the original projection.

## Moving from 0.3

Keep existing source headers to retain their language rules. Opt into new declarations with `wspl 0.4;`. The default for new targets is FP32 storage, exact arithmetic for ordinary construction and FP64 geometry. An existing parent fixes its storage format. Use fresh local names and avoid reserved names such as `x`, `y`, `parent` and `h1`.

Plans carry an implementation identifier. Keep the original editor for replay of an old plan. To migrate, regenerate from source and the original parent, then compare weights and rerun the checks. Empirical contracts cover the supplied examples only. A small algebraic residual can coexist with a large storage error.

The [language guide](TWIG_0_4.md) includes the full example, precision rules, composition limits and two optional local Qwen checks. See the [syntax reference](IMPLEMENTED_SYNTAX.md) for earlier forms.
