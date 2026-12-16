#!/usr/bin/env bash
set -euo pipefail

# Exercise the login-node probe without contacting a scheduler.
scontrol() { printf 'PreemptType = preempt/qos\nPreemptMode = REQUEUE\n'; }
sacctmgr() {
    printf '%s\n' 'standard|cpu=64,gres/gpu=32|idle,low|cluster' 'idle|||cluster' 'low|||cancel' 'other|||requeue'
}
squeue() {
    printf '%s\n' \
        "standard |gpu |$(id -u) |cpu=64,node=2,gres/gpu=8,gres/gpu:h200=8 |" \
        "standard |elsewhere |$(id -u) |cpu=8,node=1,gres/gpu=2 |" \
        'other |gpu |345 |cpu=16,node=1,gres/gpu=4 |' \
        'idle |gpu |345 |cpu=8,node=1,gres/gpu=2 |' \
        'low |gpu |345 |cpu=8,node=1,gres/gpu=1 |'
}
export -f scontrol sacctmgr squeue
probe=rust/crates/core/src/slurm/qos.sh
[[ "$(bash "$probe" gpu standard)" == "12 3 10 32" ]]
[[ "$(bash "$probe" gpu idle)" == "15 0 0 -" ]]
if bash "$probe" gpu unknown; then exit 1; fi
squeue() { printf 'standard |gpu |345 |cpu=8,gres/gpu=? |\n'; }
if bash "$probe" gpu standard >/dev/null; then exit 1; fi
squeue() { return 1; }
if bash "$probe" gpu standard >/dev/null; then exit 1; fi
