# Jamaican Patois Qwen: R9 training methods (source evaluation)

This release preserves six exact original Python cells from a privately archived 2026 QLoRA experiment. It is a source-available evaluation subset, not a complete notebook or a retrained model. The original notebook and adaptation weights remain private.

## What is included
- Setup and completion-only masking/tokenization
- Four-bit NF4 configuration, rank-8 LoRA, and training loop
- Fixed held-out likelihood comparison
- An exact cell digest manifest and synthetic CPU contract tests

The dataset download and split-preparation cell is intentionally excluded because the historical source did not declare a data license. No corpus text, sample IDs, generated responses, tokenizer, model or adapter weights are included. The historical cells depend on caller-provided TRAIN, VAL and TEST records containing independently licensed text. Review the dependencies and rights before attempting any evaluation; no automated downloads or training occur when running the synthetic test. Historical setup requires a CUDA GPU.

## Verification
The six code cells are exact source extracts and parse as Python. Run the new isolated contract check with python tests/test_contract.py (Python standard library only). It tests original tokenization masking and padding helpers with synthetic records and mock dependencies; it does not load Qwen or reproduce the historical GPU benchmark.

The historical experiment's documented results remain in the separate [portfolio evidence page](https://github.com/Chrisbryan17/jamaican-patois-qwen-results). The source-only release makes no new model-quality or fluency claim.

## License
Evaluation-only source availability, not OSI open source. See LICENSE and NOTICE.
Model training or fine-tuning using this covered code requires separate written permission under the restrictive license; the synthetic test is noncommercial evaluation only.
