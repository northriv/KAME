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
printf '%s\n' "-,0,0,12 t3" "-,0,0,12 t1/t2" "-,0,0,12 t1 t3" "-,0,0,12 t0" "-,0,0,12 t1 t2" "-,0,01 t0" \
  "-,0,1,12 t0" "-,0,0,12,3 t0" "-,-,01 t0 t1" "-,-,01 t0/t1 s2" "-,-,01 t0.r2 t1" "-,0,- t0.i12.i2" \
  "-,0,- m0.i12.i2 t2" "-,0,0,1 m0.i23/t0" "-,0,0,12 m0.r13/t0" "-,0,0,12 m0.r13.i13/t0" "-,0,0,12 t0.r13.r23" \
  "-,0,1,12 m1/t0.r12" "-,0,1,12 m1/m0.r12/t0" "-,0,0,12 t1.r3 t2" "-,0,0,12 t1.r3 t2.r3" "-,0,- t1.o2.p2 t0/t0" \
  "-,0,- t0.o12.p2.r12 t2" "-,0,0,1 t2.o3.p3 t1.r3" "-,0,0,- t1.o3.p3 t2.o3.p3" "-,0,0,- t0.o13.p3 t0" \
  "-,0,0,1 t0.o23.p3 t1" "-,0,-,2 t0.o12.p23 t2.r3" "-,0,-,- t1.o2.o23.p3 t2" "-,-,1 t0.o1.p12 t1.r2" \
  "-,0,1,2 t1.r2.o2.p23 t3" "-,0,1 t0.r12.o12.p2 t1.r2" "-,- t0.o1.p1 t1.o0.p0" "-,0,- t0.o12.r12 t2" \
  "-,0,- m0.o12.r12/t0.o12 t2" "-,0,- m0.o12.r12.i12/t0 t2" "-,0,-,2 m0.o12.r12 t2.r3" "-,0,0,1 m0.o23.r23 t1" \
| xargs -P "$P" -L 1 bash -c 'one "$@"' _ | sort -t'|' -k2.11,2n
