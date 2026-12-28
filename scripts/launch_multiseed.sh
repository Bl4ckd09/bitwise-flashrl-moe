#!/bin/zsh
# Launch 4 modes x 3 seeds of 40-step MATH-500 GRPO on cursorhackathon H200s.
cd /Users/sunhwang/bitwise-flashrl-moe
for seed in 42 43 44; do
  for mode in bitwise fp8_no_tis fp8_tis fp8_rr; do
    modal-pick run modal_app.py --train-grpo --grpo-mode $mode --seed $seed \
      --steps 40 --max-tokens 1024 --prompts-per-step 2 --group-size 4 --eval-samples 0 \
      > results/logs_multiseed/${mode}_s${seed}.log 2>&1 &
    sleep 3
  done
done
wait
echo "ALL DONE"
for f in results/logs_multiseed/*.log; do echo "$f: $(grep -c 'Saved summary' $f) saved, $(grep -c Traceback $f) tracebacks"; done
