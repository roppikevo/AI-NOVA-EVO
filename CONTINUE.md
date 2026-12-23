# Continuing NOVA-EVO

The project was closed on 23 December 2026 (see [FINAL_REPORT.md](FINAL_REPORT.md)). This file is for anyone who wants to pick it up: what is here, how to get it running, the rules the work followed, what is known to be broken, and where we would go next.

Everything needed to continue is in this repository: the full code of the self-improvement ("renewal") cycle up to patch 287, its complete history of rounds and decisions, the last accepted 170 M core, and the working notes (in Slovak) in [`docs/notes/`](docs/notes/).

---

## 1. What is in the repository

| Path | What it is |
|---|---|
| `nova/` | The NOVA core (recurrent, fixed-size state; generation 8 = `core8.py`), tokenizer, stepper, low-rank add-ons (`adapters.py`), weight files in parts (`parts.py`) |
| `evo/engine/obnova.py` | **The renewal cycle**: diagnose the base → weakest class → next hypothesis → build material → train a copy → measure against the base on fresh tasks → verdict → confirmation on a second fresh set → new base. One round per process (`--slucka`). |
| `evo/engine/historia.py` | History and guards: pre-commits, runs, decisions (closed questions), prescriptions (`predpis`), the register of every task ever measured (no task is used twice) |
| `evo/engine/certifikacia.py` | Certification: probes S1–S47 run the cycle in a fake world and must all pass before the cycle may train the 170 M core (`brana_170m.py`) |
| `evo/engine/noc.py`, `classes.py`, `samooprava.py` | The lamp task family (generator, depth/form classes), the external checker (`fits`) and the "lamps" reading of the core's own thinking |
| `evo/engine/oblasti.py` | Arithmetic and program-reading classes with the same judge (levels 1–4) |
| `evo/learning/package_train.py` | Rank-16 add-on training of a copy (hypotheses H1–H7) |
| `evo/learning/odmena.py` | **H8 – learning with a reward measured against chance** (the most effective step of the cycle) |
| `evo/engine/director.py` | The older 88 M director (stopped since 19 December 2026) |
| `tests/` | 992 tests; `test_obnova_*` cover the cycle |
| `evo/director/historia/` | The append-only history: `precommity.jsonl`, `behy.jsonl`, `rozhodnutia.jsonl`, `predpisy.jsonl`, `merania.jsonl`, `certifikaty.jsonl`, `sady.jsonl` (hashes of all used tasks), … |
| `evo/director/obnova/` | The cycle's log of rounds (`kola.jsonl`), its state (`stav.json`), the judge's battery for every base (`bateria-*.json`) |
| `evo/releases/NOVA8-170M-obnova-bb2a40e5/` | The last accepted base of the cycle, in 90 MB parts |
| `docs/notes/` | Working notes (Slovak): rules, handover, design of the cycle, results of every round |
| `docs/MISSION.md` | The project owner's original brief (Slovak) |

Not included: the original 170 M trunk (2 GB, only needed to compare against or to start again from zero), the training corpora (38 GB), the teacher bank written by a local Qwen model, and rejected copies.

---

## 2. Getting it running

Python 3.10+ (developed on 3.14), PyTorch 2.x, an NVIDIA card with 8 GB for training (measuring also runs on a CPU, slowly).

```bash
git clone https://github.com/roppikevo/AI-NOVA-EVO.git && cd AI-NOVA-EVO
python install.py --gpu --no-demo          # .venv + requirements.txt (see INSTALL.md)
. .venv/bin/activate
python -m pytest -q tests                  # 992 passed
python -m evo.engine.certifikacia          # S1–S47 must all pass
```

### Restoring the last base

```bash
python -m nova.parts --join evo/releases/NOVA8-170M-obnova-bb2a40e5/nova_model.pt
(cd evo/releases/NOVA8-170M-obnova-bb2a40e5 && sha256sum -c SHA256SUMS)
mkdir -p evo/director/challengers
cp evo/releases/NOVA8-170M-obnova-bb2a40e5/nova_model.pt \
   "$(python -c "import json;print(json.load(open('evo/director/obnova/stav.json'))['zaklad'])")"
```

**Important:** the cycle names a base by a fingerprint of its *path* (`obnova.zid`). The file must sit exactly at the path written in `stav.json` (`evo/director/challengers/NOVA8-170M-obnova-ece9553e-H8-odmena-57b661ab576fb18a.pt`, id `bb2a40e5`), or the history (closed questions, which hypotheses were already tried on this base) will not match it.

### Status, start, stop

```bash
python -m evo.engine.obnova --stav         # state of the cycle
rm evo/director/STOP_OBNOVA                # the cycle was stopped with this file
# one round per call; on the server it ran from cron every 5 minutes:
# */5 * * * * cd <repo> && flock -n /tmp/nova-obnova.lock env PYTHONPATH=. .venv/bin/python -m evo.engine.obnova --slucka
touch evo/director/STOP_OBNOVA             # stop after the running round
```

A round takes 1–2.5 hours on an RTX 4060 (material, about an hour of training, measurement, confirmation). The card is shared through `/tmp/nova-karta.lock`.

---

## 3. The rules the work followed (keep them, or change them openly)

These are what made the results trustworthy. Each is enforced in code and covered by probes.

1. **One change per experiment**, named before the run (`historia` refuses a pre-commit with two differences).
2. **Acceptance rule sealed before the run, never changed after a result.** Main class: 600 fresh tasks, ≥ 20 changed answers, more gains than losses, paired one-sided p < 0.05; depth 0 (300 tasks) loses at most 9; the judge's battery: no metric significantly worse (McNemar, Holm); the level below is guarded (no significant drop); then **confirmation on a second independent set of 600**.
3. **No task is ever measured twice** (register of > 780 000 task hashes). Before every counted measurement the reading tool is validated: a correct chain built outside the core must be accepted ≥ 18/20 times, a broken one at most 2/20.
4. **A refuted hypothesis is closed** on that base and is not retried without a change; reopening, new thresholds, new classes or a new order of hypotheses require a written *prescription* (`historia.predpis`) carrying the owner's literal sentence.
5. **Nothing accepted is overwritten or deleted**: the trunk, bases and checkpoints stay; the cycle always trains a copy.
6. **Tests never write into the real `evo/director/obnova`** (fixtures redirect `O.DIR`/`O.STOP`; test 271 checks it).
7. The judge decides; the core never sees the answer during measurement.

---

## 4. Where it stopped

- Bases (each confirmed on two independent sets): trunk → `9a71a8a9` → `dd918ec7` → `35f6d93e` → `cb5d914b` → `ff8b123d` → `633aef01` → `ece9553e` → **`bb2a40e5`**.
- Final measurement (300 fresh tasks per class, the core alone), trunk → `bb2a40e5`: depth 1 forms 0/1 260 → 259, 230 → 268; depth 2: 246 → 271, 187 → 281; depth 3: 140 → 268, 135 → 265; depth 0 stays at 300/300.
- 99 rounds: 9 confirmed (H2 1, H5 3, H6 2, **H8 3**), teacher hypotheses (Qwen, 41 rounds) 0 confirmed.

### Known problems, not fixed

1. **Depth 1 is not guarded while training depth 3** (patch 287 guards only depth 2). Depth 1 form 0 drifted from ~94 % to ~88 % in guard sets.
2. **The task pool for arithmetic level 1 (both forms) and program reading level 1 form 1 is used up**: with the register of used tasks the generator finds no new task. The number range of level 1 has to be widened before these classes can be measured again.
3. **The core cannot calculate**: next number 0 %, single-digit addition below chance; its "thinking" is one learned template from the logic tasks. Fine-tuning with add-ons did not change that in any round.
4. **The teacher hypotheses (Q4-*) never helped** on logic and mostly lowered the score; they still sit in the order for depth 2 form 1.
5. Rounds are slow and mostly fail (≈ 9 of 10); at ~90 % most groups of 8 attempts in H8 score the same and give no learning signal.
6. The old 88 M director's `recover()` deletes `*.pt` in `evo/director/challengers` except files starting `NOVA8-170M-obnova-` (patch 284). Do not store anything else you care about there.

---

## 5. Where we would go next

Our advice, from the final report: **carry the loop forward, not the weights.**

- **Apply the same cycle to an existing open model** (1–4 B parameters fits an 8 GB card with low-rank add-ons) and to **one useful skill that a program can check automatically** (passing unit tests, exact arithmetic, a grammar/spelling checker, a format validator). The pieces that transfer directly: sealed acceptance rules, fresh-set register, tool validation, confirmation on a second set, the append-only history, and H8 (reward against chance).
- **Make H8 the default** and point it at the hardest tasks where attempts differ (for the lamps: 4–5 rules), so groups carry signal.
- **If you stay with the 170 M core:** guard every lower level, widen the arithmetic level-1 range, and teach the basics (successor, single-digit sums, comparison) with full fine-tuning rather than add-ons – it is a research question, not a path to a usable model.

---

## 6. The notes

[`docs/notes/`](docs/notes/) holds the working notes in Slovak, written during the work; lightly condensed for publication, server addresses removed:

| File | Content |
|---|---|
| `nova-novy-start-2026-12-16.md` | Handover for a new session: how the work was run, rules, the cycle, results up to 16 Dec |
| `nova-obnova-navrh-2026-12-12.md` | Design of the renewal cycle |
| `nova-vysledky-2026-12-12-obnova.md` | Every round 1–39 with numbers and decisions |
| `nova-vysledky-2026-12-16-hlbka2.md` | Rounds 39–105, the reward (H8), depth 3, the closure |
| `nova-vrstvy-validacia-historia.md` | Validation of the reading tool and the history layer |
| `nova-brana-170m.md` | The gate in front of training the 170 M core |
| `nova-sablona-predpovede.md` | The template every prediction (pre-commit) followed |
| `nova-dohlad-architektura.md` | Supervision architecture: core proposes, supervisor executes, judge measures |
| `nova-register-napadov.md` | Register of ideas and open problems |

"Tvorca" in the notes is the project owner (roppik); "kolo" = round, "základ" = base, "kmeň" = trunk, "predpis" = prescription, "trieda" = class, "hĺbka" = depth, "forma" = form, "batéria" = the judge's battery, "stráž" = guard.
