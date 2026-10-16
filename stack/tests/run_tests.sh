#!/usr/bin/env bash
# run_tests.sh -- run every offline unit/AST suite of the ROS 2 stack.
#
# The suites assume the flat /root layout the stack runs from (module next to its test). This
# script recreates that layout in a temp dir, so it works both from a repo checkout and inside
# the stack container:
#
#   bash stack/tests/run_tests.sh                                  # repo checkout
#   PYTHON=/root/nvblox_venv/bin/python bash /root/run_tests.sh    # inside the stack image
#
# Needs a python with numpy, scipy and torch (test_floor_band's numpy-vs-torch parity check
# fails without torch; in the image only the nvblox venv has it). No ROS needed: the node tests
# stub rclpy. Exit status is non-zero if any suite fails.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python3}"

FLAT="$(mktemp -d)"
trap 'rm -rf "$FLAT"' EXIT
if [ -d "$HERE/../mapper" ]; then
  cp "$HERE"/../{mapper,nav,explorer,config}/* "$HERE"/* "$FLAT"/    # repo layout
else
  cp "$HERE"/*.py "$HERE"/*.with-visitmark* "$FLAT"/                 # already flat (/root)
fi
cd "$FLAT"

fail=0
run(){
  local name="$1"; shift
  if out="$("$PY" -B "$@" 2>&1)"; then
    echo "PASS  $name"
  else
    echo "FAIL  $name"; echo "$out" | tail -20 | sed 's/^/      /'; fail=1
  fi
}
run test_floor_band            test_floor_band.py ./nvblox_live_v2.py
run test_cmspeckfix            test_cmspeckfix.py ./nvblox_live_v2.py
run test_endgame_latchfix      test_endgame_latchfix.py ./nvblox_explorer.py ./nvblox_explorer_latchfix.py
run test_nvblox_explorer_ast   test_nvblox_explorer_ast.py
run test_nvblox_explorer_ast_v2 test_nvblox_explorer_ast_v2.py
run test_nvblox_explorer_ast_v3 test_nvblox_explorer_ast_v3.py
run test_nav2x_stall_escape    test_nav2x_stall_escape.py
run test_nav2x_explore_gate    test_nav2x_explore_gate.py
exit $fail
