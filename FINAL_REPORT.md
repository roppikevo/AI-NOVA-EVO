# NOVA-EVO – final report (December 2026)

**Status: the project is closed.** The last self-improvement cycle was stopped on 23 December 2026 after its running round had finished. Nothing was deleted: every accepted core, every checkpoint, the full history of rounds and the code stay preserved. This report says what was built, what was shown, what was not, and what we would do differently. Every number comes from a run whose record is kept; results that went against us are listed as plainly as the others.

NOVA-EVO is an independent research project by **roppik**.

---

## 1. Verdict in short

- **The learning loop works.** A core that diagnoses its own weak class, picks a hypothesis, makes its own material, trains a copy and lets an independent judge accept or reject it on fresh tasks ran for eleven days on its own (99 rounds) and moved one reasoning skill to roughly nine in ten right at every level of difficulty – at depth 3 from 46 % to 89 %. It never accepted a copy that a second, independent set did not confirm.
- **The core itself is not usable.** All of that progress is on one family of logic tasks that the project generates itself. The 170 M-parameter core, trained from zero on one consumer GPU, cannot do arithmetic or read a program beyond chance, and its "thinking" is one learned template that it also writes in front of a sum. A model of this size trained from zero does not become a general assistant, and fine-tuning does not change that.
- **The single most effective step was learning with a reward measured against chance** (section 5). Three of its seven rounds were accepted and confirmed, including the three largest gains of the whole cycle.
- **What we would carry forward is the loop, not the weights:** the same diagnose → hypothesis → train → independent-judge cycle, applied to an existing open model and one useful skill that can be checked automatically.

---

## 2. What came before (September – November 2026)

The earlier stages are described in the main README of this repository: a recurrent core with a fixed-size state (constant speed and memory per written token on a CPU), released at 10 M, 24 M and 53 M parameters; a collective of six models that elected a leader and beat a single model under the same training; a tournament of core designs (generation 8) that closed most of the gap to a transformer of the same size; and a self-improvement director with an independent judge.

What followed, in one paragraph each:

- **88 M line (October–November).** The 88 M core became the champion (`v61`) after a long series of judged steps. Thinking before answering was added and judged as its own ability. Then the work turned to classes of errors instead of single metrics. The decisive negative result (28 November): on `v61`, depth 1 of the logic tasks could not be raised without erasing depth 0 – six sealed recipes (free gradient, A-GEM, a frozen trunk with an add-on, …) all failed the same way. The project was closed and then reopened for the learning mechanism only.
- **170 M core from zero (1–8 December).** A new 170 M core was trained from zero (1 415 000 steps; 40 % English text, 30 % logic and mathematics, 30 % code), so that it would not inherit `v61`'s habits. On the depth tasks it was level with `v61`; on the judge's full battery of other abilities it was far behind (26 metrics significantly worse), because it had never practised them. It was frozen behind a gate.
- **The renewal cycle (12–23 December)** – the rest of this report.

---

## 3. The renewal cycle

### Roles
- **The core** answers by itself ("thinks", then answers); it is never told the answer during measurement.
- **The cycle** (director's role) diagnoses the current base on fresh tasks, takes the weakest class, takes the next untried hypothesis, builds the material, trains a copy (rank-16 add-on, 2.6 M trained parameters, merged back into the weights), and records everything.
- **The judge** decides on rules sealed before the round, with fingerprints; a rule or threshold is never changed after a result.

### The task family
Lamp puzzles: a set of lamps, rules of the form "if lamp A is on, lamp B is off", and observations; the core must find which two statements contradict each other. *Depth* is the number of rule steps between the observation and the contradiction (0–3); *form* 0 and 1 are two different wordings. Every task is generated fresh; a register of more than 780 000 used tasks guarantees that no measured task was ever seen before. An external checker verifies the core's reasoning chains; it never writes the answer.

### The acceptance rule (unchanged for the whole cycle)
1. Main class: 600 new tasks, at least 20 changed answers, more gains than losses, paired one-sided test p < 0.05.
2. Depth 0 (300 new tasks) may lose at most 9.
3. The judge's battery of other abilities: no metric significantly worse (paired, Holm correction).
4. The level below is guarded (depth 1 when training depth 2, depth 2 when training depth 3): no significant drop.
5. **Confirmation**: the same comparison on a second, independent set of 600. Only then is the copy the new base.

### Hypotheses tried

| Hypothesis | What changes | Rounds | Passed the first measurement | Confirmed |
|---|---|---|---|---|
| H1 replay | the core's own verified chains + replay of all abilities | 7 | 0 | 0 |
| H2 learning rate | as H1 with lr 5e-5 | 7 | 1 | **1** |
| H3 steps | as H1 with 6 000 steps | 6 | 0 | 0 |
| H4 rank | as H1 with rank 8 | 6 | 0 | 0 |
| H5 own errors | tasks the base got wrong, with the first line corrected by the checker | 14 | 4 | **3** |
| H6 error pattern | new tasks with the feature the base gets wrong most often | 11 | 3 | **2** |
| **H8 reward** | learning with a reward measured against chance (section 5) | 7 | 3 | **3** |
| Teacher (logic) | solutions written by a 35 B local teacher model, filtered by the checker | 36 | 1 | 0 |
| Teacher (mathematics) | the same for arithmetic | 5 | 0 | 0 |

99 rounds in total (85 rejected, 2 invalid after two technical failures, 12 passed the first measurement, 9 confirmed). Six training runs crashed for technical reasons (card memory) and were repeated or skipped by rule.

---

## 4. Results

### The chain of accepted bases
| Base | Accepted | Hypothesis | Class trained | Confirmation on the second set (of 300 or 600) |
|---|---|---|---|---|
| 170 M starting core | 2 Dec | – | – | – |
| 9a71a8a9 | 13 Dec | H2 learning rate | depth 1, form 1 | 223 → 258 of 300 (+49/−14) |
| dd918ec7 | 13 Dec | H5 own errors | depth 1, form 0 | 265 → 282 of 300 (+27/−10) |
| 35f6d93e | 13 Dec | H6 error pattern | depth 1, form 1 | 269 → 281 of 300 (+16/−4) |
| cb5d914b | 16 Dec | H5 own errors | depth 2, form 0 | 442 → 490 of 600 (+79/−31) |
| *2de2abc8* | 17 Dec | H5 own errors | depth 2, form 1 | 495 → 514 of 600 – *lost on 19 Dec, see section 6, point 5; rebuilt copy not confirmed* |
| ff8b123d | 19 Dec | H6 error pattern | depth 2, form 1 | 483 → 498 of 600 (+43/−28) |
| 633aef01 | 20 Dec | **H8 reward** | depth 2, form 0 | 479 → **552** of 600 (+81/−8) |
| ece9553e | 21 Dec | **H8 reward** | depth 3, form 0 | 412 → **521** of 600 (+131/−22) |
| **bb2a40e5** | 21 Dec | **H8 reward** | depth 3, form 1 | 527 → **548** of 600 (+32/−11) |

The main class was measured on 300 tasks until 13 December and on 600 afterwards (a sealed change made before the depth-1 classes passed about 90 %, so that the threshold of 20 changes would never have to be lowered).

### Final measurement: the starting 170 M core against the last accepted base
Same new tasks for both (never seen by either, 300 per class), the core alone, no checker:

| Class | Starting core | Final base | Gains / losses |
|---|---|---|---|
| depth 0, form 0 | 300 / 300 (100 %) | 300 (100 %) | +0 / −0 |
| depth 0, form 1 | 299 (99.7 %) | 298 (99.3 %) | +0 / −1 |
| depth 1, form 0 | 260 (86.7 %) | 259 (86.3 %) | +23 / −24 |
| depth 1, form 1 | 230 (76.7 %) | 268 (89.3 %) | +48 / −10 |
| depth 2, form 0 | 246 (82.0 %) | 271 (90.3 %) | +43 / −18 |
| depth 2, form 1 | 187 (62.3 %) | 281 (93.7 %) | +102 / −8 |
| depth 3, form 0 | 140 (46.7 %) | 268 (89.3 %) | +131 / −3 |
| depth 3, form 1 | 135 (45.0 %) | 265 (88.3 %) | +138 / −8 |

Six of eight classes clearly improved, depth 3 most of all (from below half to almost nine in ten). Depth 1, form 0 ends where it started: it was raised to about 94 % on 13 December and then drifted back during the depth-2 and depth-3 rounds (section 6, point 5).

The judge's battery of other abilities (accuracy, 200 tasks each):

| Ability (new wording / changed wording) | Starting core | Final base |
|---|---|---|
| conflict after thinking | 0.390 | **0.558** |
| arithmetic, new / form | 0.545 / 0.295 | 0.610 / 0.245 |
| code, new / form | 0.240 / 0.295 | 0.270 / 0.205 |
| sequence, new / form | 0.440 / 0.265 | 0.430 / 0.200 |
| deduction, new / form / after thinking | 0.655 / 0.575 / 0.828 | 0.690 / 0.610 / 0.834 |
| compare, new / form | 0.755 / 0.670 | 0.800 / 0.665 |
| ordering, new / form | 0.600 / 0.325 | 0.580 / 0.305 |
| logic "if", new / form | 0.625 / 0.350 | 0.625 / 0.350 |
| recall, new / form | 0.265 / 0.250 | 0.240 / 0.245 |
| writing its own tasks (chain) | 0.144 | 0.114 |

(30 metrics in all; the remaining 11 moved by at most 5 points.) The one large change is conflict after thinking (+17 points), which is the same lamp-puzzle family in another wording. Everything else moved by at most 9 points either way on 200 tasks – no general improvement, and several "changed wording" metrics slightly lower. Arithmetic in a changed wording (0.245) and code in a changed wording (0.205) are at or below chance (0.25).

---

## 5. Learning with a reward against chance (H8)

For every task the core writes eight attempts of its own thinking (the first greedy, as at measurement; the others sampled). The same measurement the judge uses scores each attempt from outside the core. The value is relative to chance, c = 1 / number of options:

- right answer that follows from the core's own thinking: **+1**
- right answer without support in its thinking (a guess): **0**
- wrong answer: **−c / (1 − c)** (−1/3 with four options)

So a core that only guesses gets exactly 0 on average, and only what is above chance is rewarded. Inside each group of eight attempts the better ones are strengthened and the worse ones weakened (advantage relative to the group mean); the core's own verified chains and plain text are mixed in so that nothing else is forgotten.

| Accepted | Class | Reward during training (0 = chance, 1 = all right from own thinking) | First measurement | Confirmation |
|---|---|---|---|---|
| 20 Dec | depth 2, form 0 | +0.77 → +0.84 | 497 → **545** of 600 (+59/−11) | 479 → **552** (+81/−8) |
| 21 Dec | depth 3, form 0 | +0.36 → +0.78 | 433 → **518** (+107/−22) | 412 → **521** (+131/−22) |
| 21 Dec | depth 3, form 1 | +0.74 → +0.81 | 523 → **533** (+19/−9) | 527 → **548** (+32/−11) |

The four rejected H8 rounds were all on classes already at about 90 %: there most groups of eight attempts were all right, so there was little to learn from (only 15–30 % of groups carried a signal). The reward helped most where the core was in the middle – right often enough to have good attempts, wrong often enough to have bad ones.

---

## 6. What did not work, and why

1. **No evidence of transfer.** All gains are on lamp puzzles. The other abilities did not improve (section 4) apart from the same puzzles in another wording.
2. **Arithmetic and programming stayed at chance.** A probe without thinking: repeating a three- or four-digit number 97 %, the larger of two numbers 62 % (chance 50 %), "what comes after 17" 0 % (systematically wrong), adding two single digits 18 % (below chance). With its own thinking the core does worse on sums than without, because it writes the logic template ("every kelin is a kopin; Adam is a kelin; …") in front of "17 − 16". The tokenizer also splits larger numbers irregularly ("4|87", "12|3"). A difficulty ladder for mathematics and programming was built, but the core never passed its first step, and by the end the generator of first-step tasks had run out of unused tasks.
3. **A large teacher did not help.** 41 rounds with solutions written by a 35 B local model, filtered by the checker: one passed the first measurement and was not confirmed; on mathematics its longer sentences made the core's simple arithmetic worse. Solutions written in a different style than the core's own thinking were not absorbed. The core's own corrected errors (H5) and its own attempts under a reward (H8) worked; someone else's correct answers did not.
4. **Learning is slow.** A round takes about 1.5 hours on an RTX 4060; nine of ten are rejected; an accepted round adds 2 to 18 points on one class. The last 25 rounds on the final base added nothing.
5. **Errors on our side.**
   - On 19 December a restart of the old director deleted every accepted base of the cycle (its recovery routine removed all checkpoint files in a shared folder). The chain was rebuilt step by step from the recorded materials; four of five steps were verified again against their predecessors, and the cycle continued from the last verified one. The routine was fixed so that it never touches the cycle's files.
   - When depth 3 was added, only depth 2 was guarded. Depth 1, form 0 drifted back from about 94 % to where the starting core was (86 %) without a rule to stop it. The guard should cover every lower level.
   - The first tasks for mathematics and programming were harder than anything the core could nearly do; a ladder from the easiest step should have come first.

---

## 7. For anyone who continues

- **Apply the loop to a model that already knows the basics.** The cycle (fresh tasks, sealed rules, confirmation on a second set, guards on the level below, an append-only history) is independent of the core. On a small pretrained open model and one skill that can be checked automatically (code that must pass tests, calculations, spelling and grammar), it would produce something usable.
- **Reward against chance, not raw accuracy.** It removes the reward for guessing and is easy to compute wherever an answer can be checked. Focus it on tasks the model gets right about half the time.
- **Prefer the model's own corrected attempts to a teacher's polished answers.**
- **Guard every lower level**, not just the one directly below.
- **Size the task generator** so that it cannot run out within the project.

---

## 8. What is kept and where

- The 170 M starting core, all ten accepted bases and every rejected copy are kept on the project server, together with the full round history, the sealed rules and their fingerprints. Weights are not published in this repository.
- The code of the renewal cycle is in the private working repository; the public code in this repository is the state of the earlier releases.
- The licence of this repository is unchanged (see `LICENSE`): free for research and other noncommercial use; commercial use requires the creator's written permission.

*roppik, 23 December 2026*
