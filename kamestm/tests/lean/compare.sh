#!/bin/bash
# Counts the reachable states of the same configurations with Lean's own search and with TLC (on the
# TLA+ model in tla/, which was written separately), and prints the two side by side.  About half a minute.
# A configuration is the parents of each node, separated by commas (-,0,0,12 is a diamond), and then
# the transactions of each thread, as ExploreDag.lean explains.
cd "$(dirname "$0")" || exit 1
lake build exploreDag >/dev/null || exit 1
one() {
  l=$(.lake/build/bin/exploreDag "$@")
  t=$(tla/runDag.sh "$@" | tail -1)
  r=DIFFERENT; [ -n "$t" ] && [ "$l" = "${t/ no error/} violations 0" ] && r=same
  echo "$* | $l | $t | $r"
}
export -f one
P=$(( ($(getconf _NPROCESSORS_ONLN) + 1) / 2 ))
echo "configuration | Lean | TLC | "
printf '%s\n' "-,0,0,12 t3" "-,0,0,12 t1/t2" "-,0,0,12 t1 t3" "-,0,0,12 t0" "-,0,0,12 t1 t2" \
  "-,0,01 t0" "-,0,1,12 t0" "-,0,0,12,3 t0" "-,-,01 t0 t1" "-,-,01 t0/t1 s2" "-,-,01 t0.r2 t1" \
  "-,0,- t0.i12.i2" "-,0,- m0.i12.i2 t2" "-,0,0,1 m0.i23/t0" "-,0,0,12 m0.r13/t0" "-,0,0,12 m0.r13.i13/t0" \
  "-,0,0,12 t0.r13.r23" "-,0,1,12 m1/t0.r12" "-,0,1,12 m1/m0.r12/t0" "-,0,0,12 t1.r3 t2" \
  "-,0,0,12 t1.r3 t2.r3" \
| xargs -P "$P" -L 1 bash -c 'one "$@"' _ | sort -t'|' -k2.11,2n
