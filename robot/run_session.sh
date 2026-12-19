#!/bin/sh
# Play the session's blocks back to back, each into its own log.
#
#   robot/run_session.sh ARM [--no-ft]      from the repository's top folder, on the arm's computer
#
# The blocks are listed in experiments/out/ARM/session.list (experiments/make_session.py). They are
# one run of wam_excitation: Shift-Activate, Enter to start, Shift-Idle after the last block. The
# logs go to arms/ARM/logs/ARM_<block>.dat, with the force/torque sensor unless --no-ft is given.
#
# A block whose log exists is skipped. If a block stops early the run ends there and that block's
# log is kept as ..._stopped.dat; run this again to repeat that block and carry on.
set -u
arm=${1:?usage: robot/run_session.sh ARM [--no-ft]}
ft=--ft
[ "${2:-}" = "--no-ft" ] && ft=
out=experiments/out/$arm
logs=arms/$arm/logs
prog=robot/build/wam_excitation
[ -x "$prog" ] || { echo "$prog: build it first (robot/README.md)"; exit 1; }
[ -f "$out/session.list" ] || { echo "$out/session.list: run python experiments/make_session.py --arm $arm first"; exit 1; }
mkdir -p "$logs"
files=
for block in $(cat "$out/session.list"); do
    log=$logs/${arm}_$block.dat
    if [ -e "$log" ]; then
        echo "$block: $log exists, skipped"
        continue
    fi
    files="$files $out/$block.txt $log"
done
[ -n "$files" ] || { echo "Every block has run. Logs in $logs."; exit 0; }
if ! "$prog" --trajectory $files $ft; then
    echo "Stopped early. Run this again to repeat the block that stopped and carry on."
    exit 1
fi
echo "Session done. Logs in $logs."
