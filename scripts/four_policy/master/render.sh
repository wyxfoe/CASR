#!/usr/bin/env bash
# Same protocol for both tasks. No fallback to a different worker after reset.
set -euo pipefail
[[ "$1" =~ ^[a-z0-9_]{1,16}$ && "$CASR_LEASE" = "$CASR_RUN/control/leases/$1" ]]
export CASR_SIM_PEER="$CASR_RUN/tmp/$1.sock"
queue="$CASR_RUN/control/queues/$1"
[[ -S "$CASR_SIM_PEER" && ! -e "$queue" ]]
mkdir -p "$queue"
exec bash scripts/four_policy/sim/run.sh "$2" --queue "$queue"
