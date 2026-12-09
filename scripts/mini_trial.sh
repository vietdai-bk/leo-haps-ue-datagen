#!/bin/bash
# Mini trial (docs/MINI_TRIAL_REPORT.md): 36 episodes x 300 slots, then train and test every method.
# Run from the repository root. Rerun the same command to resume: finished runs are skipped.
cd "$(dirname "$0")/.." || exit 1
export PYTHONPATH= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
P=${PYTHON:-.venv/bin/python}; R=runs/mini; W=${WORKERS:-11}
mkdir -p $R
$P -c "
from leo_haps_ue_datagen.v3.batches import run
run('data/STARLINK_20261206.txt','output/mini',profile='paper_ku',split='train=24,validation=6,test=6',slots=300,hours=3)" || exit 1
D=$(ls -d output/mini/v3_*)
[ -s $R/rules_validation.txt ] || $P -m drl.train eval --data $D --split validation --workers $W > $R/rules_validation.txt 2>&1
go() { n=$1; shift; [ -f $R/$n/done ] && return
  $P -m drl.train train --data $D --out $R/$n --workers $W --iterations 120 --eval-every 20 "$@" > $R/$n.log 2>&1 && touch $R/$n/done || echo "FAILED $n"; }
go am_ppo_init --algo am_ppo --init-rule
go am_ppo --algo am_ppo
go ppo_init --algo ppo --init-rule
go ppo_mask --algo ppo_mask
go ar_ppo --algo ar_ppo
go ppo --algo ppo
go ddpg --algo ddpg
go sac --algo sac
$P -m drl.train eval --data $D --models $R/*/best.pt --split test --workers $W --out $R/test.json > $R/test.txt 2>&1
echo DONE
