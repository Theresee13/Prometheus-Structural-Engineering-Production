# Near-Fault Damper Retrofit

This Prometheus structural engineering task asks an agent to design a sparse
supplemental damping and bracing retrofit for an eight-story frame. The model
sees the model definition, design schema, cost rules, public response envelope,
and public synthetic motions. Hidden grading cases stay under `scorer/data/`.

The model-facing prompt is solver-agnostic and only asks for:

`/tmp/output/retrofit_design.json`

The oracle in `solution/solve.py` derives its design from public files by
running a deterministic search over the disclosed hazard envelope. The hidden
grader independently validates schema, cost, robustness, and response metrics.

