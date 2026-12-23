#!/usr/bin/env bash
cd /opt/ai/work/nova-evo || exit 1
export GIT_TERMINAL_PROMPT=0
A=evo/learning/arch_compare
say() { echo "$(date -u '+%F %T') $*"; }
stopped() { [ -f evo/collective/STOP_CHAIN ]; }

say "waiting for the collective and the team-size experiment to finish"
quiet=0
while :; do
  stopped && { say "STOP_CHAIN - ending"; exit 0; }
  if pgrep -f "scale-chain.sh|evo.collective.collective_v2|evo.collective.agent" >/dev/null; then quiet=0
  else quiet=$((quiet + 1)); [ "$quiet" -ge 3 ] && break; fi
  sleep 60
done
say "GPU is free: $(tail -1 evo/collective/runs/scale-chain.log 2>/dev/null | cut -c1-80)"
touch evo/engine/STOP_AUTOPILOT
python -c "import evo.collective.stats" 2>/dev/null || { say "statistics module missing (patches 50/51 not applied) - chain ends"; exit 1; }
git am -3 evo/learning/nova-fix-52.patch || { git am --abort; say "PATCH 52 FAILED - chain ends"; exit 1; }
rm -f evo/learning/nova-fix-52.patch
git log --oneline -1
CUDA_VISIBLE_DEVICES="" timeout 900 python -m pytest -q tests/test_compare_arch.py 2>&1 | tail -1

say "=== smoke test: three tiny runs ==="
rm -rf $A
timeout 3600 python -u -m evo.engine.compare_arch --steps 40 --groups 10M --no-second-round --max-hours 0.3 2>&1 | grep -vE '^step=' | tail -12 | cut -c1-600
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
say "smoke test: $OK"
rm -rf $A
[ "$OK" = "yes" ] || { say "SMOKE TEST FAILED - chain ends"; exit 1; }
stopped && { say "STOP_CHAIN - ending"; exit 0; }

say "=== comparison: 8 runs of 18 000 steps (146 M tokens each) ==="
python -u -m evo.engine.compare_arch --steps 18000 --max-hours 2.5 2>&1 | grep --line-buffered -vE '^step=' | cut -c1-900
[ -f $A/report.txt ] && cp $A/report.txt "$HOME/nova-agent/outbox/arch-compare.txt"
git add -A; git commit -qm "NOVA core vs transformer: comparison at 10 M and 24 M parameters"; git push -q origin master
say ARCH_CHAIN_FINISHED
