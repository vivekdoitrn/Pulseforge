#!/bin/bash
# Baseline settings, 5 different model seeds, outer folds 0-4 (repeat 0), no inner CV. Shows how much results move from seed alone.
PY=$1
for s in 1 2 3 4 5; do
  $PY -W ignore -m stage4.run_cv --model if   --tag seed$s --folds 0-4 --no-inner --params "{\"n_estimators\":200,\"max_samples\":256,\"contamination\":\"auto\",\"random_state\":$s}"
  $PY -W ignore -m stage4.run_cv --model eif  --tag seed$s --folds 0-4 --no-inner --params "{\"ntrees\":200,\"sample_size\":256,\"ndim\":5,\"ntry\":1,\"coefs\":\"normal\",\"prob_pick_avg_gain\":0,\"prob_pick_pooled_gain\":0,\"random_seed\":$s}"
  $PY -W ignore -m stage4.run_cv --model rf   --tag seed$s --folds 0-4 --no-inner --params "{\"n_estimators\":200,\"class_weight\":\"balanced\",\"random_state\":$s}"
  $PY -W ignore -m stage4.run_cv --model rrcf --tag seed$s --folds 0-4 --no-inner --params "{\"num_trees\":50,\"tree_size\":128,\"random_state\":$((s*1000))}"
done
