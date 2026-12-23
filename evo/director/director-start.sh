#!/usr/bin/env bash
cd /opt/ai/work/nova-evo || exit 1
export GIT_TERMINAL_PROMPT=0
R=evo/collective/runs; C=evo/learning/arch_compare
say() { echo "$(date -u '+%F %T') $*"; }
stopped() { [ -f evo/collective/STOP_CHAIN ] || [ -f evo/director/STOP ]; }

say "waiting for the 10-clone run and its statistics"
quiet=0
while :; do
  [ -f evo/director/STOP ] && { say "STOP - ending"; exit 0; }
  if pgrep -f "scale-chain.sh|evo.collective.collective_v2|evo.collective.agent|evo.collective.stats" >/dev/null; then quiet=0
  else quiet=$((quiet + 1)); [ "$quiet" -ge 3 ] && break; fi
  sleep 60
done
rm -f evo/collective/STOP_CHAIN
git am --abort 2>/dev/null          # in case a crash left a half-applied patch behind
say "GPU is free: $(tail -1 $R/scale-chain.log 2>/dev/null | cut -c1-80)"
[ -f $R/scale-10/stats.txt ] && cp $R/scale-10/stats.txt "$HOME/nova-agent/outbox/stats-scale-10.txt"
find $R/scale-10 -name '*_round*.pt' ! -name 'core_round*.pt' -delete 2>/dev/null
git add -A; git commit -qm "Team size: 10 clones (statistics)"; git push -q origin master
touch evo/engine/STOP_AUTOPILOT

# ---------- NOVA vs transformer, 24 M only
python -c "import evo.collective.stats, nova.stepper" 2>/dev/null || { say "patches 50/51/53 are missing - chain ends"; exit 1; }
if [ -f evo/learning/nova-fix-52.patch ]; then
  git am -3 evo/learning/nova-fix-52.patch || { git am --abort; say "PATCH 52/54 FAILED - chain ends"; exit 1; }
  rm -f evo/learning/nova-fix-52.patch
fi
CUDA_VISIBLE_DEVICES="" timeout 900 python -m pytest -q tests/test_compare_arch.py tests/test_fast_core.py 2>&1 | tail -1
if [ -f $C/report.txt ]; then say "transformer comparison is already done"; OK=done
elif [ -f evo/learning/arch_compare_smoke_ok ]; then say "comparison continues after a restart"; OK=yes
else
say "=== transformer comparison: smoke test ==="
rm -rf $C
timeout 3600 python -u -m evo.engine.compare_arch --steps 40 --groups 10M --no-second-round --max-hours 0.3 2>&1 | grep -vE '^step=|UserWarning|detach\(\)' | tail -8 | cut -c1-500
OK=$(python - <<'PY'
import json
try:
    r = json.load(open("evo/learning/arch_compare/report.json"))
    bad = [n for n, v in r["results"].items() if not v.get("loss")]
    print("yes" if len(r["results"]) == 3 and not bad and r.get("verdicts", {}).get("10M") else f"no: failed {bad}")
except Exception as e:
    print("no:", e)
PY
)
say "comparison smoke test: $OK"
rm -rf $C
[ "$OK" = "yes" ] && touch evo/learning/arch_compare_smoke_ok
fi
if [ "$OK" = "done" ]; then :
elif [ "$OK" = "yes" ] && ! stopped; then
  say "=== NOVA vs transformer at 24 M: 4 runs of 18 000 steps ==="
  python -u -m evo.engine.compare_arch --steps 18000 --groups 24M --max-hours 2.5 2>&1 | grep --line-buffered -vE '^step=|UserWarning|detach\(\)' | cut -c1-900
  [ -f $C/report.txt ] && cp $C/report.txt "$HOME/nova-agent/outbox/arch-compare.txt"
  git add -A; git commit -qm "NOVA core vs transformer at 24 M parameters"; git push -q origin master
else
  say "comparison skipped (it can be run later); the director starts anyway"
fi
stopped && { say "STOP - ending before the director"; exit 0; }

# ---------- the director
if [ -f evo/director/nova-fix-55.patch ]; then
  git am -3 evo/director/nova-fix-55.patch || { git am --abort; say "PATCH 55-57 FAILED - director not started"; exit 1; }
  rm -f evo/director/nova-fix-55.patch
fi
if [ -f evo/director/state.json ]; then say "the director already has a state: starting it"; "$HOME/nova-agent/director-run.sh"; exit 0; fi
git log --oneline -1 | cut -c1-90
CUDA_VISIBLE_DEVICES="" timeout 900 python -m pytest -q tests/test_director.py tests/test_surgery.py tests/test_teacher_corpus.py 2>&1 | tail -1
CH=evo/releases/NOVA-24M-v1/nova_model_fp32.pt
[ -f "$CH" ] || { say "release NOVA-24M-v1 missing - director not started"; exit 1; }
# the constitution (judge's rules + held-out texts) is sealed once, on the Creator's behalf; from here on only he changes it
python -m evo.engine.constitution --seal 2>&1 | tail -1
python -m evo.engine.constitution --verify 2>&1 | tail -1 | cut -c1-300 | grep -q "constitution intact" || { say "constitution could not be sealed - director not started"; exit 1; }
say "=== director smoke test: one learning attempt and one change of structure, judged, nothing released ==="
timeout 3600 python -u -m evo.engine.director --smoke --champion "$CH" --name NOVA-24M-v1 2>&1 | grep -vE "^step=|UserWarning|detach\(\)" | tail -40 | cut -c1-700 > evo/director/smoke.txt
cat evo/director/smoke.txt
rm -f evo/director/challengers/*.pt evo/director/smoke_state.json evo/director/smoke_log.jsonl
grep -q "SMOKE OK" evo/director/smoke.txt || { say "SMOKE FAILED - director not started"; cp evo/director/smoke.txt "$HOME/nova-agent/outbox/director-smoke.txt"; tail -30 evo/director/last_run.out | cut -c1-400; exit 1; }
rm -f evo/director/STOP
CORE=$R/coll-24m/core_round1.pt
say "=== director starts (first champion NOVA-24M-v1; the collective core asks for the title first) ==="
setsid nohup python -u -m evo.engine.director --champion "$CH" --name NOVA-24M-v1 $([ -f "$CORE" ] && echo "--challenge $CORE") >> evo/director/director.log 2>&1 < /dev/null &
sleep 30
tail -3 evo/director/director.log
say DIRECTOR_STARTED
