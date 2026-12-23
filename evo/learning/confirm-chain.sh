#!/usr/bin/env bash
cd /opt/ai/work/nova-evo || exit 1
export GIT_TERMINAL_PROMPT=0
say() { echo "$(date -u '+%F %T') $*"; }
say "waiting for the running experiment chains"
quiet=0
while :; do
  [ -f evo/collective/STOP_CHAIN ] && { say "STOP_CHAIN - ending"; exit 0; }
  if pgrep -f "scale-chain.sh|arch-chain.sh|evo.collective.collective_v2|evo.collective.agent|evo.engine.compare_arch" >/dev/null; then quiet=0
  else quiet=$((quiet + 1)); [ "$quiet" -ge 3 ] && break; fi
  sleep 60
done
touch evo/engine/STOP_AUTOPILOT
say "=== confirmation tournament: 5 variants x 18 000 steps ==="
python -u -m evo.engine.arch_tournament --steps 18000 --max-hours 1.5 --variants \
  '{"GEN7 k5 fb1.125": {}, "k3": {"conv_kernel": 3}, "k1": {"conv_kernel": 1}, "fb0.75": {"forget_bias": 0.75}, "k3 fb0.75": {"conv_kernel": 3, "forget_bias": 0.75}}' \
  2>&1 | grep --line-buffered -vE '^step=' | cut -c1-700 | tee evo/learning/confirm-core.txt
cp evo/learning/confirm-core.txt "$HOME/nova-agent/outbox/confirm-core.txt"
git add -A; git commit -qm "Confirmation of the core changes accepted by the collective (146 M tokens each)"; git push -q origin master
say CONFIRM_CHAIN_FINISHED
