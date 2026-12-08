# Experiment configuration

`src/experiments/config.py` is the single runtime source for the `smoke`,
`fast`, and `full` profiles. Every experiment generation writes its fully
resolved settings to `run_config.json` beside the generated evidence, so a
published run does not depend on a second hand-maintained YAML configuration.

AI assistance attribution: this note was generated with OpenAI Codex
assistance and must be reviewed by the submitting student.
