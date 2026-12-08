# Fresh twig 0.3 Go confirmation

A fresh Astra/xhigh author using twig 0.3 won **4,058 of 6,000 games (67.63%)** against three released, size-matched PPOs. On the same opponents, seeds and colors, the archived Takehi conventions (TC) Python policy won 2,179 games and the earlier twig policy won 3,102. The fresh policy exceeded TC by 1,879 wins (31.32 percentage points) and earlier twig by 956 wins (15.93 points). Both twig sessions beat the same TC session. The fresh author and language version changed together, so the difference between twig sessions cannot be attributed to version 0.3 alone. [Prespecified comparison](GO_WSPL_CONFIRM03_V1.md)

| Panel | Games per policy | TC wins | Earlier twig wins | Fresh twig wins |
| --- | ---: | ---: | ---: | ---: |
| PPO seed 0 | 2,000 | 761 | 974 | 1,445 |
| PPO seed 1 | 2,000 | 670 | 1,075 | 1,187 |
| PPO seed 2 | 2,000 | 748 | 1,053 | 1,426 |
| Black across opponents | 3,000 | 509 | 1,433 | 1,780 |
| White across opponents | 3,000 | 1,670 | 1,669 | 2,278 |

Of the matched games, fresh twig won 2,491 that TC lost, and TC won 612 that fresh twig lost. Against earlier twig, those counts were 1,891 and 935. The earlier comparison gained almost entirely as Black. The fresh policy gained as both colors. [All 6,000 matched game records](../../artifacts/go_wspl_confirm03_v1/paired-games.csv)

## Feedback and final checkpoint

The author started from zero weights and used all 50 feedback passes in one continuous context. The hidden monitor played 128 games against PPO seed 0 after each pass. It recorded 46 wins on pass 1, 93 on pass 5, 16 on pass 25, a peak of 96 on passes 39 and 40, and 91 on every pass from 41 through 50. Final scoring used the last accepted checkpoint. Each saved tensor matched the pass-50 tensor exactly. [Complete monitor curve](../../artifacts/go_wspl_confirm03_v1/hidden-monitor.csv) · [Final checkpoint](../../artifacts/go_wspl_confirm03_v1/final.npz) · [Run summary and checkpoint hashes](../../artifacts/go_wspl_confirm03_v1/summary.json)

## Author budget and usage

The fresh run used 100 author turns and 49 of 120 allowed construction executions, with 37 accepted twig constructions. It took 45.1 active minutes. Reasoning tokens are included in output tokens, and cached input is included in total input.

| Tokens | TC | Earlier twig | Fresh twig |
| --- | ---: | ---: | ---: |
| Input | 5,420,242 | 5,244,219 | 6,291,456 |
| Cached input | 5,362,176 | 5,187,200 | 6,211,328 |
| Output | 48,804 | 43,041 | 51,923 |
| Reasoning | 36,383 | 30,213 | 38,160 |

The fresh policy used 3,119 more output tokens than TC. The earlier twig policy used 5,763 fewer. Only one TC author is available for these comparisons. [Fresh author's cumulative token counts by turn](../../artifacts/go_wspl_confirm03_v1/author-usage.csv)
