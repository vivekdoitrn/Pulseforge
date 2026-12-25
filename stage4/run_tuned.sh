#!/bin/bash
# Re-run the three fast models' selected configs over the 15 DEV folds with inner OOF (needed for thresholds/calibration).
PY=$1
for m in rf if eif; do
  P=$($PY -c "import json;print(json.dumps(json.load(open('stage4/results/best_configs.json'))['$m']['params']))")
  $PY -W ignore -m stage4.run_cv --model $m --tag tuned --params "$P"
done
