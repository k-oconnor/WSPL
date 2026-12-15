# Twig experiments

[Using Twig](../README.md) · [Game policies](#game-policies) · [Weight repair](#weight-repair) · [Prediction](#prediction) · [Learned controllers](#learned-controllers) · [Reproducibility](#reproducibility)

These studies ask what a language model can build or repair by writing neural weights. Earlier reports call the language **WSPL**. Each report gives the interface and version used for that study.

Count independent authoring sessions when comparing interfaces. Playing 1,000 episodes with one policy tells us how well that policy plays. It still represents one attempt to write the weights.

## Game policies

### MinAtar

Each author received a zero-initialized 600 → 32 → 32 → 6 network and one reply to write the weights, without training or gameplay feedback. Each score averages the returns of three independently written policies. All policies for a game used the same 1,000 episode seeds.

| Game | Literal edits | Twig 0.3 | Twig 0.4 |
| --- | ---: | ---: | ---: |
| Breakout | 370.516 | 489.350 | 729.404 |
| Asterix | 42.182 | 48.494 | 121.155 |
| Seaquest | 3.407 | 40.901 | 112.804 |

All nine Twig 0.4 policies exceeded the best earlier author draw in their game. The 0.4 sessions used Astra 6.3 with revised instructions and collection procedures. The earlier groups used GPT-6 Astra. We cannot isolate the effect of the language change from this comparison.

<details>
<summary>Individual policy returns and evaluation details</summary>

| Game | Literal edits | Twig 0.3 | Twig 0.4 |
| --- | --- | --- | --- |
| Breakout | 498.366, 260.406, 352.777 | 504.408, 475.758, 487.884 | 784.909, 647.889, 755.415 |
| Asterix | 23.092, 20.668, 82.786 | 46.602, 41.084, 57.795 | 119.424, 150.194, 93.847 |
| Seaquest | 6.930, 1.941, 1.350 | 41.235, 30.915, 50.553 | 135.220, 110.357, 92.834 |

For episode `i` from 0 to 999, environment and action seeds were `1110000 + i` and `1210000 + i`. The sticky-action probability was 0.1 and the episode cap was 10,000 steps. The three original Breakout literal means come from the archived audit. The other 24 means were checked against episode records.

The released Asterix and Seaquest checkpoints averaged 52.075 and 54.661 on these seeds. Before the reserved-name rule was clarified for 0.3, an Asterix submission failed to compile and a Seaquest request timed out. The separately corrected Asterix program averaged 61.585. The table excludes those attempts.

</details>

The [original Breakout study](../docs/wspl/BREAKOUT_REWORKED_V1_RESULTS.md) used Twig **0.2**. Its three policies averaged 391.685 and used 19.5% fewer output tokens than literal edits. The 0.3 column above comes from a later set of authors. See the [archived programs](../artifacts/wsp_breakout_v1/README.md), [literal-edit pilot](../docs/wspl/ASTRA_BREAKOUT_NATIVE_RESULTS.md) and [checkpoint replay](../docs/wspl/BREAKOUT_REPLAY_RESULTS.md).

### 9×9 Go

Each final policy played 6,000 games against three released opponents, with equal numbers as Black and White.

| Study | Python | Twig | Sessions per interface |
| --- | ---: | ---: | ---: |
| [Without gameplay feedback](../docs/wspl/GO_AUTHORING_V1_RESULTS.md) | 32.17% | 40.45% | 3 |
| [First pair with 50 feedback passes](../docs/wspl/GO_WSPL_CONFIRM03_V1_RESULTS.md) | 36.32% | 51.70% | 1, Twig 0.2 |
| Expanded comparison with 50 passes | 51.01% | 48.16% | 5, Twig 0.3 |

A [single 0.3 author](../docs/wspl/GO_WSPL_CONFIRM03_V1_RESULTS.md) won 67.63%. Adding four fresh authors per interface changed the picture. Across all five sessions per interface, win rates ranged from 32.18% to 80.38% for Python and 28.02% to 67.63% for Twig. The expanded comparison reuses the first Python session. The Twig 0.4 follow-up stopped before final scoring.

**Repairing one policy.** We selected the checkpoint with the lowest Black win rate from those ten sessions. On 3,000 fresh games as Black, it won 329 games (10.97%) before editing, 383 (12.77%) after one edit and 1,301 (43.37%) after practice feedback. All three checkpoints played identical moves on every one of the 3,000 matched White games. This measures one selected checkpoint and repair author.

[Game replay](../docs/wspl/GO_REPLAY_V1_RESULTS.md) · [Policy analysis](../docs/wspl/GO_WINNER_INVESTIGATION.md) · [Edit history](../docs/wspl/GO_EDIT_SEQUENCE_V1.md)

## Weight repair

| Question | Result | Evidence |
| --- | --- | --- |
| Can an author repair a Kinetix controller? | The original scored 0/1,024 on the supplied scene. All six repairs scored 1,024/1,024. | [Results](../docs/wspl/KINETIX_REPAIR_V1_RESULTS.md) · [Programs](../artifacts/wsp_kinetix_v1/README.md) |
| Can an author repair a circuit while preserving other behavior? | Both interfaces passed all six repairs, including the specified preservation checks. | [Results](../docs/wspl/REPAIR_SCREEN_V1_RESULTS.md) · [Programs](../artifacts/wsp_repair_v1/README.md) |
| Can one program shift the coordinates of three denoisers? | Python and Twig each passed 9/9 applications and 9/9 real-graph permutation certificates. | [Replay](../docs/wspl/DIFFUSION_REPLAY_V1_RESULTS.md) · [Results](../docs/wspl/DIFFUSION_EDIT_V1_RESULTS.md) |

Both interfaces reached the ceiling on these tasks. That leaves little evidence about which interface helps more on harder repairs.

## Prediction

On the [24-problem panel](../docs/wspl/PANEL_STAGE1_RESULTS.md), Twig had lower factual prediction RMSE than fixed AdamW on all 24 problems. In a [six-task follow-up](../docs/wspl/PYTHON_ADDITION_RESULTS.md), ordinary Python predictors beat both neural authoring interfaces on five tasks. The choice of baseline changes the conclusion for standalone prediction.

## Learned controllers

- **Construct and sequence skills.** A trained author produced 96/96 correct blocks for new specifications from six familiar families. A separate executive completed 210/224 simulated missions, including 88/96 with six to eight objects after training on two to five. [Controller results](../docs/wspl/NEURAL_CONTROLLERS_RESULTS.md) · [Training setup](../docs/wspl/CONTROLLER_AUTHOR_V1.md) · [Curriculum](../docs/wspl/EXECUTIVE_CURRICULUM_V2.md)
- **Adapt to a calibration change.** On a 64-mission simulation, three Python authors completed 34, 60 and 52 missions. Python with WSPL completed 43, 51 and 53. The gradient control completed 53 under a different feedback budget. [Adapter study](../docs/wspl/ROBOT_ACCESS_V1_RESULTS.md) · [Construction analysis](../docs/wspl/ROBOT_AUTHORING_V2_RESULTS.md)
- **Check retention.** Enabling specialized movement adapters improved some spatial tasks and degraded prose prediction and science question answering. [SmolLM studies](../docs/wspl/SMOLLM_EXPERIMENTS_2026-11-09.md)

## Reproducibility

Historical runs used pinned source and resources. [Source manifests](source_pins/README.md) explain how to identify a run. The [provenance record](../provenance/README.md) covers external code and reference material. Large datasets, model checkpoints and machine-specific paths stay outside Git.

The [original research overview](https://github.com/k-oconnor/WSPL/blob/v0.4.0/README.md#experiments) preserves the earlier tables, training diagrams and research proposals. For the wider project, see [engineering evidence](../docs/EVIDENCE.md), [the robotics testbed](../docs/ROBOT_TASK_SUITE.md) and [the research roadmap](../docs/ROADMAP.md).
