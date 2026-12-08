# Model artifacts and configurations

LinkLens keeps human-readable experiment configurations in `models/configs/` and writes
trained artifacts to `models/checkpoints/`. The application loads only entries declared in
`models/checkpoints/manifest.json`; it never invents a fallback predictor.

Manifest entries use one of two formats:

- `joblib` for the majority, lexical logistic-regression, and character TF-IDF strategies;
- `neural_checkpoint` for versioned PyTorch state dictionaries, accompanied by the exact
  training-fitted character tokenizer and (for the hybrid) lexical scaler.

Reproduce the reportable fast artifacts from the repository root:

```bash
python -m src.experiments --profile fast --device auto
```

Use `--device cpu` for the most portable deterministic fallback. Apple MPS accelerates
training but PyTorch currently warns that embedding backward is not fully deterministic on
MPS; the experiment metadata records the actual device. See `SETUP.md` and
`docs/EXPERIMENTS.md` for the complete protocol. Local execution is not claimed as public
hosted deployment.
