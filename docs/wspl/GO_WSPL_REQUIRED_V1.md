# Required WSPL Go arm with historical native reference

Prepared December 4, 2026. This corrects the optional-language design of
go-zero-v3. Run only three fresh Astra/xhigh WSPL-required authors; do not rerun
native authors, native policy games, or the zero control. The completed optional
WSPL-access arm remains archived separately and is not relabeled.

Each new author starts with all-zero 1,480,274-parameter weights, the same fixed
243 -> six 512-wide ReLU -> 82 architecture, one resumed Codex session, full
scientific Python stack, persistent scratch, and 120 construction executions.
Each Python scratch or WSPL block consumes one execution. Native Python save is
unavailable; every deployed edit must pass through the WSPL compiler. Supporting
Python calculations are allowed, including generating WSPL text, but arbitrary
native arrays cannot be deployed or bound into WSPL. Only a submitted WSPL block
can change the protected deployment state. A zero/failed-to-edit author remains
in the panel; there is no best-of selection or replacement author.

The initial prompt retains the historical native task/game/network/scoring text
byte-for-byte through HOW IT WILL BE MEASURED. It replaces the construction
interface with mandatory WSPL, provides tensor operations and named-circuit
placement syntax, and supplies the generic reference. It contains no previous
author programs, strategies, scores, opponent weights or gameplay feedback.

All numerical runtime files, CLI executable, host executable, catalog,
instructions, opponents, evaluator model/rule code and RNG settings are the
same pinned files as go-zero-v3. The alias is Astra/xhigh; backend model equality
across collection times cannot be established. The same 900-second execution,
96-GiB aggregate memory, eight numerical threads, 16-process, 20-minute response
and 24-hour study guards apply. No fitting, training, search, policy forwards,
extra evaluation feedback or automatic retries/follow-on. Existing Codex usage;
no hard dollar/token cap. The historical Windows-versus-Linux and reconstructed
evaluation limitations remain; this is not an exact MIT replication.

## Enforcement and persistence

Each author has a separate AppContainer. Python can write only its scratch
directory. The deployment directory is outside that grant and readable but not
writable. Python load/saved inspect accepted weights; save raises PermissionError.
Scratch NPY files are never imported into deployment. A WSPL reply is archived
in a read-only request file and processed in a fresh constrained process by the
existing pinned compiler. Trusted compiler execution does not add scratch to
the import path. The host accepts output only after successful complete process
termination, validates all fourteen finite FP32 tensors, and commits them to the
protected state. Source hashes and compiler parent/candidate/plan identities
are recorded. Failed WSPL transactions retain the previous accepted policy.

This necessarily changes the write interface: a WSPL transaction is atomic,
whereas native Python saves persisted individually. The compiler's arithmetic,
operation and statement limits are disclosed in the prompt; elapsed author
work and compiler work are measured, not assumed compute-matched. Method/source
inspection is still necessary: OS isolation does not prove the no-training rule.

## Freeze, evaluation and reuse

Freeze all three new candidates before any of their final games. Each plays
2,000 games against each of the three same-size PPO checkpoints, for 18,000
new games. Colors alternate with episode index; seeds remain
24120400 + 100000*opponent + episode. Use the unchanged CPU FP32 JAX/PGX
policy, legality, reward, terminal and sampling implementation. Save every
game and report all three author scores without selecting the best for comparison.

The native reference is the completed go-zero-v3 manifest
876d46df290c186fef0ec629f910462765ecd45971a424351409e48bb61779e2 at
C:/Users/kevin/wspl-go-zero-v3/study/results/go_zero_v3. Bind its source receipt,
manifest, final artifact identities, results, native/control final arrays and
saved game batches as read-only resources. Reuse native_0/native_1/native_2 and
zero_control scores; do not call their constructors or evaluator. Record their
original source identity separately from the new candidate manifest.

The native results were already observed before this correction, and the new
WSPL authors run later. Report a sequential exploratory comparison with three
authors per interface, not a contemporaneous randomized trial or independent
confirmation. Game count is not author sample size. A comparison of required
languages must not be pooled with the optional-access arm or attributed to
specific WSPL features without a separate ablation.

## Preparation and source gate

Synthetic tests cover three-author-only orchestration, all-freeze-before-score,
no native/control rerun, reference identity checks, shared execution allowance,
read-only deployment, scratch-file bypass, import shadowing, full-size compiler
parity, invalid transaction preservation, persistent scratch, process draining
and offline full-prompt rendering. No author calls or scored games occur in
preparation. Preserve all historical isolated sources and bound runtimes.

Launch through experiments/source_consistency.py only after the exact new
manifest SHA-256 is user-approved and independently registered, as required by
AGENTS.md. Do not transfer approval from go-zero-v3. Preparation itself does not
register or launch the new scientific arm.
