A data point for this issue, from a steeper case: the 51° ridge of #5507, run with immersed forcing (details and decks in [this comment on #5507](https://github.com/erf-model/ERF/issues/5507#issuecomment-7432727294)). The flow is neutral, so θ should stay at 300 K.

| Run | `erf.if_implicit_projection` | Largest θ change |
|---|---|---|
| 40 m hill (this issue, quoted in #5420) | false / true | 9.0 K / 2e-7 K in the fluid |
| 51° ridge, inviscid, 60 s | false | 18 K in fluid cells 4–8 m above the ground; up to 84 K in cut cells |
| 51° ridge, inviscid, 60 s | true | 0 (300 K to all printed digits) |
| 51° ridge, k-equation RANS with form 7, 150 s | false | 263–350 K over all cells |
| 51° ridge, k-equation RANS with form 7, 150 s | true | 0 |

The velocity barely changes with the option: the lowest reversed u is −5.6 against −5.8 m/s inviscid, and −3.3 m/s in both RANS runs. The step counts are close: 621 against 626 steps to 60 s inviscid, and 1225 against 1245 steps to 150 s RANS.

So the error grows with the slope, and the docs' recommendation from #5420 matters more on steep terrain. The default stays as decided here. This comment only records the numbers.
