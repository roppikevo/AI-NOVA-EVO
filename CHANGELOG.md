# NOVA-EVO – what happened, November 2026

A dated record of the changes to the mechanism, the runs and the measurements of the last weeks, including what failed. Every number below comes from the logs in `evo/director/` (`log.jsonl`, `classes.jsonl`, `commit.jsonl`, `zaznamnik.jsonl`); nothing here is a release claim beyond what the judge accepted.

## State on 28 November 2026

- **Champion: `NOVA8-88M-v3-v61`** (88 M parameters, accepted by the judge on 20.11). It is unchanged since. No later attempt was released.
- The runs of depths on v61 are **closed**. The commitment of the pair (patch 229) is **closed**. Both ended by their own sealed rules, not by a choice made after the results.
- Every checkpoint of these runs is kept in `evo/director/kept/`; nothing was deleted.
- The director runs and is idle; the judge has not been changed.

## Releases

`NOVA8-88M-v3-v50` … `NOVA8-88M-v3-v61` (5.11 – 20.11), each accepted by the judge and frozen with its checksum in `evo/releases/`. The steps were the director's own: package training (low-rank packages merged into the weights), the core's own practice, thinking replay in every training.

## Mechanism, 1 – 24 November

- **Package training** (6.11): only low-rank packages learn on the practice material and are merged into the weights; the text no longer drifts with every update.
- **The judge measures thinking** (12.–14.11): conflict, deduction and chains of syllogisms after the core's own thinking; an ability may not slide below the best champion (McNemar, Holm).
- **Hypotheses** (18.–21.11): a buffer of hypotheses from free remote teachers; every hypothesis states its cause, a kind of cause and a refutation a machine can check; one that only nudges the numbers of a queued or failed one is refused.
- **Curriculum of the contradiction** (21.–24.11): from the shallow to the deep, a gate of its own, a deep-only control, the thinking cap reported by depth (how often the cap of 80 tokens stopped the core).
- **The foundation reported beside every judged attempt** (23.11): binding in a new form, negation along a chain, transfer of thinking.

## Runs of classes of errors, 25 – 26 November (patches 224–227)

The unit of learning became a *class of errors*, not a metric. A policy is sealed with a fingerprint before a run starts; a probe of the class, its lighter neighbour and the anchors runs before the judge; two registers keep the core's errors and the fate of each recipe.

| Run | Recipe | Depth 1 (155 items) | Depth 0 (200) | End |
|---|---|---|---|---|
| entrance, v61 | – | 0.555 | 0.675 | depth 1 open (one change of state) |
| 224-1 | whole core, lr 1e-4 and 5e-5 | 0.639 | **0.585** | anchor fell |
| 224-2 | mix: 4/5 depth 1 + 1/5 depth 0 | 0.587 | **0.630** | anchor fell |
| 224-4 | A-GEM projection on a depth-0 memory | 0.574 | **0.635** | anchor fell |
| 224-3 / 224-5 | trunk frozen, package on the last block, rank 4 / 16 | 0.581 (n. s.) | 0.665 / 0.660 | anchors held, depth 1 did not move |

What it showed: training depth 1 through the whole core erases depth 0; the projection trims the steps and depth 0 still falls; a frozen trunk keeps depth 0 and moves nothing on the probe. **Six sealed recipes are a result, not a series to continue.**

## What the thinking writes and what the answer reads, 27 November (patch 228)

Beside every conflict probe two columns are reported, deciding nothing:

- **explicit conclusion** – the observation numbers the thinking itself names;
- **derived pair** – the observations matched by the *facts* it states (built by the meter, not a conclusion).

On v61, depth 0: the probe is right on 135 of 200; the explicit numbers are right on **80**; the derived pair is right on **175**. The answer agrees with the thinking's own numbers on 63 of 198 items and with the stated facts on 131 of 176. The answer follows what the thinking says about the lamps, not the numbers it writes.

## The commitment of the pair, 28 November (patch 229, closed)

One sealed run on frozen v61: a zero-start package on the last block, plain depth-0 material, v61's own stored thinking, and after it the solver's pair as a sentence ("rozpor: x a y." / "contradiction: x and y."). Five checks before any step (whole rows, the loss only where it should be, the extractor, three CPU steps change only the package, no generation while learning).

| | v61 | 229-2 (200 steps) | 229-3 (200 steps) |
|---|---|---|---|
| depth-0 probe | 0.675 | 0.405 | 0.645 |
| deduction | 0.935 | 0.900 | 0.925 |
| explicitly right pair (last named) | 80 | 70 | 74 |
| thinking cut by the cap | 0 % | 91 % | **12 %** |

- **229-2 was an invalid test**: the loss was only on the seven tokens of the sentence, `</think>` was never learnt and the thinking did not close.
- **229-3 was the one corrected run** (the sentence and the one `</think>` after it): the core learnt the form of the sentence and to close, not the right indices. It fell on two conditions at once (cut thinking over 5 %, no paired rise of the indices: 22 won, 28 lost).
- Closed paths, written in the notebook: another repair of the commitment, another rank, reading the first named pair instead of the last, a larger core after it.

### Measurement after the end, without learning

On the 200 depth-0 gate items, three pairs per item (the solver's, the numbers the thinking closes with, the numbers of the commitment) and the lamps the thinking names:

| | v61 | 229-3 |
|---|---|---|
| no commitment written | 200 | 40 |
| commitment = solver | – | 56 |
| commitment = the thinking's numbers, not the solver | – | 57 |
| commitment wrong, the lamps right | – | 40 |
| nothing right | – | 7 |
| lamps match the solver (all items) | **175** | 170 |
| lamps right where the thinking's numbers are wrong | **100** | 93 |

Most commitments repeat the numbers already in the thinking (99 of 160). The lamps the thinking names are right far more often than its numbers. The open question this leaves – not started – is to compute the indices from the lamp names with code, from the task, instead of teaching the core to write them.

## Memory and housekeeping

- **The notebook of self-improvement** (patch 230, `evo/engine/zaznamnik.py`): every change of the mechanism under its problem, with the reason, the expectation written before it ran, the outcome after (also when it made things worse) and the paths it closed. Append-only; a change that is a closed path is refused. Filled with the steps since 25.11; not yet read by the director.
- The package trainer has one place for the rows and their loss mask (`encode_rows`, `targets`); a material row may say where its loss begins (`loss_from`).
- Two committed `.pyc` files were removed from tracking; bytecode is ignored.
- A code review of the month's changes found no real defect among the 53 reported high and medium findings (names defined, keys always written by the same code); three small ones remain (two tracked bytecode files – fixed; four unused imports; a rest that never ends if a date cannot be read).
- Known: two tests in `tests/test_carry_training.py` fail on the server (a device mismatch) with or without the patches above.
