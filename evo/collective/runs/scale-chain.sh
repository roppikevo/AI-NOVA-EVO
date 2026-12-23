#!/usr/bin/env bash
cd /opt/ai/work/nova-evo || exit 1
export GIT_TERMINAL_PROMPT=0
R=evo/collective/runs
TEN=sk,cs,pl,en,code,py,rs,teach,web,data
say() { echo "$(date -u '+%F %T') $*"; }
stopped() { [ -f evo/collective/STOP_CHAIN ]; }

say "waiting for the running collective (coll-24m) to finish"
quiet=0
while :; do
  stopped && { say "STOP_CHAIN - ending"; exit 0; }
  if pgrep -f "evo.collective.collective_v2" >/dev/null; then quiet=0
  else
    grep -q RUNNER_FINISHED $R/coll-24m-runner.log 2>/dev/null && break
    quiet=$((quiet + 1)); [ "$quiet" -ge 5 ] && break      # no runner for 5 minutes: it ended some other way
  fi
  sleep 60
done
sleep 30
say "collective finished: $(tail -1 $R/coll-24m-runner.log 2>/dev/null | cut -c1-80)"
touch evo/engine/STOP_AUTOPILOT

for n in 50 51; do
  [ -f $R/nova-fix-$n.patch ] || continue
  git am -3 $R/nova-fix-$n.patch || { git am --abort; say "PATCH $n FAILED - chain ends"; exit 1; }
  rm -f $R/nova-fix-$n.patch
done
git log --oneline -1
CUDA_VISIBLE_DEVICES="" timeout 900 python -m pytest -q tests/test_collective.py tests/test_collective_stats.py 2>&1 | tail -1

stats() {  # run [more arguments]: statistics of a finished run; the files also go to the PC
  [ -f $R/$1/report.json ] || { say "no report of $1 - no statistics"; return; }
  say "=== statistics of $1 ==="
  timeout 7200 python -u -m evo.collective.stats --run "$@" 2>&1 | tail -70
  for e in txt csv; do [ -f $R/$1/stats.$e ] && cp $R/$1/stats.$e "$HOME/nova-agent/outbox/stats-$1.$e"; done
}
stats coll-24m

# starting point: the collective core of coll-24m if it is better than the release, else the release
BASE=$(python - <<'PY'
import json
from pathlib import Path
release = "evo/releases/NOVA-24M-v1/nova_model_fp32.pt"
pick, why = release, "no finished coll-24m report"
f = Path("evo/collective/runs/coll-24m/report.json")
if f.exists():
    r = json.loads(f.read_text())
    loss = r.get("measure", {}).get("loss", {})
    bases = [x.get("base") for x in r.get("node_reports", {}).values() if x.get("base")]
    core = max(set(bases), key=bases.count) if bases else None
    if core and Path(core).exists() and "collective_core" in loss and "release" in loss:
        if loss["collective_core"] < loss["release"]:
            pick, why = core, f"collective core {loss['collective_core']} is better than the release {loss['release']}"
        else:
            why = f"collective core {loss['collective_core']} is not better than the release {loss['release']}"
    else:
        why = "coll-24m has no measured collective core"
print(pick)
print(why, file=open("evo/collective/runs/scale-base.txt", "w"))
PY
)
say "base: $BASE ($(cat $R/scale-base.txt))"
[ -f "$BASE" ] || { say "base missing - chain ends"; exit 1; }
cp "$BASE" $R/scale-base.pt; BASE=$R/scale-base.pt

run() {  # name focuses steps rounds baseline_rounds max_hours
  stopped && { say "STOP_CHAIN - ending"; exit 0; }
  ( sleep 900; say "memory with $1 running: $(free -g | sed -n 2p | tr -s ' ')  agents RSS MB: $(ps -o rss= -p $(pgrep -d, -f evo.collective.agent) 2>/dev/null | awk '{s+=$1} END {print int(s/1024)}')" ) &
  python -u -m evo.collective.collective_v2 --name "$1" --base "$BASE" --focuses "$2" --steps "$3" --rounds "$4" \
    --core-candidates '[]' --baseline-rounds "$5" --max-hours "$6" 2>&1 | grep --line-buffered -vE '^step=' > $R/$1-runner.log
  pkill -f "evo.collective.agent" 2>/dev/null
  echo RUNNER_FINISHED >> $R/$1-runner.log
}

say "=== smoke test: ten clones, tiny ==="
rm -rf $R/scale-smoke
run scale-smoke "$TEN" 30 1 0 1.5
OK=$(python - <<'PY'
import json
from pathlib import Path
f = Path("evo/collective/runs/scale-smoke/report.json")
try:
    r = json.loads(f.read_text())
    rounds = r["nodes"]["rounds"]
    print("yes" if "measure" in r and rounds and len(rounds[0].get("trained", [])) == 10 else f"no: trained {rounds[0].get('trained') if rounds else None}")
except Exception as e:
    print("no:", e)
PY
)
say "smoke test: $OK"
if [ "$OK" != "yes" ]; then
  tail -5 $R/scale-smoke/*.err 2>/dev/null | cut -c1-400
  tail -12 $R/scale-smoke-runner.log | cut -c1-300
  rm -f $R/scale-smoke/*.pt; say "SMOKE TEST FAILED - chain ends"; exit 1
fi
rm -f $R/scale-smoke/*.pt

say "=== A: 10 clones x 1500 steps x 4 rounds (+ one model with the same 60 000 steps) ==="
run scale-10 "$TEN" 1500 4 4 9
stats scale-10
mkdir -p $R/scale-5; [ -f $R/scale-10/baseline.pt ] && cp $R/scale-10/baseline.pt $R/scale-5/baseline.pt
say "=== B: 5 clones x 3000 steps x 4 rounds (same total training) ==="
run scale-5 "sk,cs,pl,en,code" 3000 4 4 7
stats scale-5
stats scale-10 --reuse --compare scale-5

python - <<'PY' > $R/scale-summary.txt
import json
from pathlib import Path
R = Path("evo/collective/runs")
print("TEAM SIZE: 10 clones vs 5 clones vs one model - same start, same total training (4 rounds x 15 000 steps)")
print("start:", (R / "scale-base.txt").read_text().strip())
for name in ("scale-10", "scale-5"):
    f = R / name / "report.json"
    if not f.exists():
        print(name, ": no report"); continue
    r = json.loads(f.read_text()); m = r.get("measure", {})
    loss = m.get("loss", {})
    print(f"--- {name}: {len(r.get('focuses', []))} clones, {r.get('steps_per_round')} steps each, {r.get('hours')} h, "
          f"{r['nodes'].get('total_messages')} messages")
    print("  start (frozen base):          ", loss.get("release"))
    print("  one model, same training:     ", loss.get("baseline_single_4_rounds"))
    print("  collective core after 4 rounds:", loss.get("collective_core_after_4_rounds"), " (final:", loss.get("collective_core"), ")")
    print("  core round by round:          ", m.get("core_by_round"))
    a = m.get("collective_answer") or {}
    print("  nodes answering together:      equal votes", a.get("equal_votes"), " leader weights", a.get("leader_weights"))
    print("  code exam:                    ", m.get("code"))
    print("  clones alone:                 ", {k: v for k, v in loss.items() if k in r.get("focuses", [])})
    for row in r["nodes"]["rounds"]:
        c = row.get("core", {})
        print(f"  round {row['round']}: led by {row.get('led_by')}, trained {len(row.get('trained', []))}, core {c.get('yes')}/{c.get('of')} "
              f"{'adopted' if c.get('accepted') else 'rejected'}, next leader {row.get('next_leader')} (agree: {row.get('agreement')})")
    print("  know the Creator:", m.get("creator", {}).get("know_creator"))
PY
cat $R/scale-summary.txt
cp $R/scale-summary.txt "$HOME/nova-agent/outbox/scale-summary.txt"
# the clones' own weights go (they are measured); the collective cores of every round stay for later checks
find $R/scale-10 $R/scale-5 -name '*_round*.pt' ! -name 'core_round*.pt' -delete
git add -A; git commit -qm "Team size experiment: 10 vs 5 clones vs one model (NOVA-24M)"; git push -q origin master
say CHAIN_FINISHED
