#!/usr/bin/env bash
cd /opt/ai/work/nova-evo || exit 1
L=evo/collective/runs/scale-10-runner.log
for i in $(seq 1 1200); do
  pgrep -f "evo.collective.collective_v2 --name scale-10" >/dev/null || { echo "$(date -u '+%F %T') run is gone - nothing to do"; exit 0; }
  if grep -q "=== baseline" "$L" 2>/dev/null; then
    echo "$(date -u '+%F %T') rounds are done: ending the run before the single-model control"
    pkill -TERM -f "evo.collective.collective_v2 --name scale-10"; sleep 3
    pkill -TERM -f "evo.engine.long_train"; sleep 5
    pkill -KILL -f "evo.engine.long_train" 2>/dev/null
    exit 0
  fi
  sleep 30
done
