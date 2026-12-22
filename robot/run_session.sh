#!/bin/sh
# Play the session's blocks back to back, each into its own log.
#
#   robot/run_session.sh ARM [--no-ft]      from the repository's top folder, on the arm's computer
#
# Needs only this repository, the program built (robot/README.md) and the two folders arms/ARM and
# experiments/out/ARM. No Python.
#
# The blocks are listed in experiments/out/ARM/session.list (experiments/make_session.py). They are
# one run of wam_excitation: Shift-Activate, Enter to start, Shift-Idle after the last block. The
# logs go to arms/ARM/logs/ARM_<block>.dat, with the force/torque sensor if the arm has one: without,
# make_session.py puts --no-ft in session.list, or give it here.
#
# A block that experiments/check.py has not called ok, or that changed since, is not played.
# A block whose log exists is skipped. If a block stops early the run ends there and that block's
# log is kept as ..._stopped.dat; run this again to repeat that block and carry on.
set -u
arm=${1:?usage: robot/run_session.sh ARM [--no-ft]}
ft=--ft
[ "${2:-}" = "--no-ft" ] && ft=
out=${WAM_SIM_OUT:-experiments/out}/$arm
home=${WAM_SIM_ARMS:-arms}/$arm
logs=$home/logs
prog=robot/build/wam_excitation
[ -x "$prog" ] || { echo "$prog: build it first (robot/README.md)"; exit 1; }
[ -f "$home/arm.json" ] || { echo "no $home here: run this from the repository's top folder, with $home copied to this computer"; exit 1; }
[ -f "$out/session.list" ] || { echo "$out/session.list: run python experiments/make_session.py --arm $arm first, then copy $out here"; exit 1; }
mkdir -p "$logs"

# check.py's verdict on a block, and the size of the file it looked at (out/ARM/check.json)
verdict() {
    awk -v name="\"$1.txt\":" -v key="\"$2\":" '$1 == name { on = 1 } on && $1 == key { sub(",", "", $2); print $2; exit } on && /}/ { exit }' "$out/check.json" 2>/dev/null
}
files=
unfit=
for block in $(cat "$out/session.list"); do
    [ "$block" = "--no-ft" ] && { ft=; continue; }
    log=$logs/${arm}_$block.dat
    if [ -e "$log" ]; then
        echo "$block: $log exists, skipped"
        continue
    fi
    size=$(wc -c < "$out/$block.txt" | tr -d ' ')
    if [ "$(verdict "$block" ok)" != true ] || [ "$(verdict "$block" size)" != "$size" ]; then
        unfit="$unfit $block"
    fi
    files="$files $out/$block.txt $log"
done
if [ -n "$unfit" ]; then
    echo "Not played, because these blocks have not passed the check in the simulator:$unfit"
    echo "On the computer with Python: python experiments/check.py --arm $arm$unfit"
    echo "If it calls them ok, copy $out here again, with its check.json."
    exit 1
fi
[ -n "$files" ] || { echo "Every block has run. Logs in $logs."; exit 0; }
if ! "$prog" --trajectory $files $ft; then
    echo "Stopped early. Run this again to repeat the block that stopped and carry on."
    exit 1
fi
echo "Session done. Logs in $logs."
