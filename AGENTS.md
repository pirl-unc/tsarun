# AGENTS.md — tsarun

Guide for coding agents working in `tsarun`.

- Never commit directly to `main` after initial bootstrap; use feature branches and PRs.
- Run `./lint.sh` and `./test.sh` before claiming any change is complete.
- Python 3.9+, ruff linting + ty type checking (`pyproject.toml`), pytest tests.
- Keep `tsarun` thin, declarative, and auditable:
  - Orchestrate existing Nextflow, Snakemake, WDL, Docker/Singularity, Python, and `runplz` pipelines rather than re-implementing bioinformatics algorithms.
  - Record pruned/incompatible pipeline-modality combinations explicitly in `ExecutionPlan.skipped`; never silently drop requested tracks.
  - Keep emitted `runs.json` / `runs.tsv` manifests 100% schema-compatible with `tsamerge.adapters.load_runs_manifest` and `tsamerge.runs.SourceRun`.
  - Default execution mode must be safe/non-destructive (`script` / dry-run bundle emission) unless the user explicitly asks to execute locally (`--backend local`) or dispatch remote compute (`--backend runplz`).
