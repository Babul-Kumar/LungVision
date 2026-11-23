LUNGVISION AI — PHASE 10A ARTIFACT PACKAGE
==========================================

CONTENTS
--------

1. phase10A_best.pth
   Best saved Phase 10A model checkpoint.

2. phase10A_latest.pth
   Latest training state, including model, optimizer,
   scheduler, AMP scaler and training history.
   Use this for resuming training.

3. phase10A_history.json
   Epoch-level metrics and validation results.

4. multiscale_densenet.py
   Model architecture source code.

5. phase10A_metadata.json
   Experiment configuration, source checkpoint hash,
   environment and model metadata.

6. checksums.json
   SHA-256 checksums for package files.

RESUMING TRAINING
-----------------

Restore phase10A_latest.pth and load its model,
optimizer, scheduler, scaler, epoch and history states.

MODEL INITIALIZATION
--------------------

The experiment started from the verified frozen
Phase 7 checkpoint.

IMPORTANT
---------

The original Phase 7 checkpoint was not overwritten.

The experiment is intended for research purposes only.
It is not a clinically validated diagnostic system.