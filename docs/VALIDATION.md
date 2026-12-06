# Release validation

Validated against the original implementation on 2026-12-06:

- Six CPU tests passed: causal/PAVR attention against explicitly retained keys,
  global/text cache retention, error classification, patient-cluster aggregation,
  volume preprocessing contract, and teacher-forced gradients/checkpoint completeness.
- An independent original CT-memory/readout implementation and the refactored modules
  produced bitwise-identical outputs with equal weights and deterministic patch inputs.
- Actual chest and AMOS PAVR checkpoints loaded without missing learned weights.
  One examination per cohort, 96-token greedy generation, matched the original decoder
  implementation with PAVR both enabled and disabled. Each smoke sample routed one
  anatomy block; multi-block eviction is covered by the attention/cache contract tests.
- The 5,358 positive chest existence questions were reclassified from saved evaluator
  answers and candidate text for SAIVR, SAIVR+PAVR and Reg2RG. All four category counts
  matched the stored final-paper analysis for each model.
- Preprocessing matched the original RadGenome, RAD-ChestCT and AMOS loaders
  bitwise on synthetic 300-slice volumes, including 256-slice sampling and RAS orientation.
- Both CLI help commands and the Python wheel build succeeded.

After naming the shared readout `Perceiver`, all nine CPU tests passed.
The three additional checkpoint cases verify identical outputs after loading
the current names and both earlier research/release prefixes. The independent
original CT-memory and readout comparison also remained bitwise identical.

This is a packaging/parity check, not a new full-cohort benchmark or retraining.
Tested software versions are pinned in requirements.txt and environment.yml.
Private case IDs, raw reports and checkpoint paths are deliberately absent here.
