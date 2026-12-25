#!/bin/bash
# Phase 2(b): retrain baseline configs under alternative label interpretations (L1-L4).
PY=$1
for L in L1 L2 L3 L4; do
  for m in rf if eif; do $PY -W ignore -m stage4.run_cv --model $m --tag lab$L --labels $L; done
  $PY -W ignore -m stage4.run_cv --model rrcf --tag lab$L --labels $L --folds 0-4
done
