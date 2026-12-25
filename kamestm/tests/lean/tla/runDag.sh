#!/bin/bash
# runDag.sh <parents, e.g. -,0,0,12> <t0.r12|m0.r1.i2|s2|t0/t1> ... : TLC on the configuration
# ../ExploreDag.lean takes with the same arguments.
here=$(cd "$(dirname "$0")" && pwd); d=$(mktemp -d); cp "$here/BUDag.tla" "$d"; cd "$d" || exit 1
tree=$1; shift; par=; prog=; T=; i=0; n=0
for c in ${tree//,/ }; do
  [ "$c" = - ] && c=; par="$par @@ $n :> {$(echo "$c" | sed 's/./&, /g; s/, $//')}"; n=$((n+1))
done
commas() { echo "$1" | sed 's/./&, /g; s/, $//'; }
for w in "$@"; do
  i=$((i+1)); T="$T,$i"; s=
  for tx in ${w//\// }; do
    ops=; head=${tx%%.*}; rest=; [ "$tx" != "$head" ] && rest=${tx#*.}
    for op in ${rest//./ }; do
      a=${op:1}
      case $op in
      w*) ops="$ops, <<\"w\", <<$(commas "$a")>>>>";;
      p*) ops="$ops, <<\"p\", {$(commas "$a")}>>";;
      *) ops="$ops, <<\"${op:0:1}\", <<$(commas "${a%?}")>>, ${a: -1}>>";;
      esac
    done
    s="$s, <<\"${head:0:1}\", ${head:1}, <<${ops#, }>>>>"
  done
  prog="$prog, <<${s#, }>>"
done
cat > MC.tla <<X
---- MODULE MC ----
EXTENDS BUDag
MCPar == ${par# @@ }
MCProg == <<${prog#, }>>
====
X
cat > MC.cfg <<X
SPECIFICATION Spec
VIEW View
INVARIANTS NoCrash Settled
PROPERTY Atomic
CHECK_DEADLOCK FALSE
CONSTANTS
  N = $n
  Par <- MCPar
  Threads = {${T#,}}
  Prog <- MCProg
X
java -XX:+UseParallelGC -Xmx8g -jar "${TLA2TOOLS:-$here/../../tlaplus/tla2tools.jar}" -workers 1 -metadir "$d/m" -config MC.cfg MC.tla > log 2>&1
s=$(grep -o '[0-9,]* distinct states found, 0 states' log | tail -1 | sed 's/ .*//; s/,//g')
t=$(grep -o 'state graph search is [0-9]*' log | grep -o '[0-9]*$')
if grep -q "No error has been found" log; then echo "distinct $s depth $t no error"; else tail -${LOG:-40} log; fi
rm -rf "$d"
