#!/bin/zsh
# All four sessions at the same time on invented images with a very small network, on the processor. Uses the files of
# the code zip, written into an empty folder first. Usage: rehearse.sh EMPTY_WORK_FOLDER PYTHON
W=$1; PY=(nice -n 10 $2 -B); HERE=${0:A:h}
export KB_WAIT_SECONDS=3 KB_PAUSE=0.05
$PY $HERE/../colab/build_code.py --stage $W/code || exit 1
T='{"tiny_net":true,"blocks":["gaussian_noise_s1","fog_s5"],"conditions":[0,8,20],"seeds":[0,1,3],"aetta_passes":2,"training":{"epochs":20,"checkpoint_every":1,"training_images":6000},"long_images":240,"long_streams":["fog_s5","clean_s0"]}'
L=($PY $W/code/launch_all.py)
opts() { OPT=(--session $1 --out $W/machine_$2 --drive $W/drive --data-root $W/data --device cpu --threads 2) }
steps() {                                     # what a notebook does, cell by cell: letter, machine
  opts $1 $2
  $L begin $OPT --benchmark invented100 --test $T || return 1
  for s in hardware prepare guard selftest timing; do $L $s $OPT || return 1; done
}
session() { steps $1 $1 && $L run $OPT; echo "== end of session $1, exit code $?" }
mkdir -p $W/drive $W/out
echo "== B, C and D start first and wait for A"
for x in B C; do session $x > $W/out/$x.txt 2>&1 & done
steps D D > $W/out/D.txt 2>&1 &
D=$!
sleep 12; grep -h Waiting $W/out/?.txt | sort | uniq -c | head -3
echo "== A: all steps, long run in the background, all its programs killed after the first block"
steps A A > $W/out/A.txt 2>&1 || { tail -20 $W/out/A.txt; exit 1 }
opts A A; $L start $OPT
until [[ $(cat $W/machine_A/records/resnet18_s201/seed0/blocks.jsonl 2>/dev/null | wc -l) -ge 1 ]]; do sleep 0.3; done
pkill -9 -f "launch_all.py run --out $W/machine_A"; sleep 6; echo "programs of A left: $(pgrep -f "$W/machine_A" | wc -l)"
echo "== FINISH while the sessions are working"
$PY $W/code/package_results.py --drive $W/drive --work $W/finish
echo "== A goes on (Run all again)"
session A >> $W/out/A.txt 2>&1 &
wait $D
echo "== D: its machine is lost after the first block; another machine with the letter D"
opts D D; $L start $OPT >> $W/out/D.txt 2>&1
until [[ $(cat $W/drive/results_D/records/vgg16bn_s202/seed1/blocks.jsonl 2>/dev/null | wc -l) -ge 1 ]]; do
  $2 -B -c "import sys; sys.path.insert(0, '$W/code'); import drive_store as D, kb100_common as K; D.sync('$W/machine_D', '$W/drive/results_D', K.session_label('$W/machine_D'))"; sleep 0.5; done
pkill -9 -f "launch_all.py run --out $W/machine_D"; sleep 6
opts D D2; $L begin $OPT --benchmark invented100 --test $T > $W/out/D2begin.txt 2>&1 &
D2=$!
sleep 6; head -1 $W/out/D2begin.txt
echo "   (15 minutes later)"
$2 -c "import json; p='$W/drive/results_D/session_lock.json'; x=json.load(open(p)); x['last_sign'] -= 1000; json.dump(x, open(p, 'w'))"
wait $D2; echo "   the second machine went on by itself, exit code $?"
steps D D2 > $W/out/D2.txt 2>&1 && $L run $OPT >> $W/out/D2.txt 2>&1
echo "== end of session D on the second machine, exit code $?"
wait
cat $W/out/?.txt | grep "end of session"
opts D D2; $L monitor $OPT
grep -h "computed again" $W/machine_*/logs/check_*.log
echo "== the last cell of notebook B: the list only"
opts B B; $L finish $OPT --work $W/look_B | tail -20; ls $W/drive | grep -c zip
echo "== FINISH"
$PY $W/code/package_results.py --drive $W/drive --work $W/finish
echo "== what lies in the Drive folder"; ls $W/drive $W/drive/models
echo "== END"
