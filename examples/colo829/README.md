# COLO829 Multi-Pipeline Benchmark Example

Structured superset of the original COLO829 multi-pipeline benchmark (`multi_pipeline_benchmark_20261203`), combining:

- **Fresh live tracks** (`varcode` alone, `varcode+oncoref` melanoma SKCM, `Isovar` on Illumina RNA, `Isovar` on SMaHT PacBio Kinnex long-read RNA, `samtools merge` hybrid `ILMN+PacBio` RNA → `Isovar`, standalone `Isovar`, `Vaxrank`, and `Topiary` rescoring of `LENS`)
- **Pre-materialized external COLO829 pipeline outputs** (`Exacto`, `LENS` native, `pVACseq`, `nextNEOpi`, `nf-core/epitopeprediction`, and all 5 `ScanNeo2` RNA tracks)
- **Unified Stage-4 `tsamerge`** with Ensembl `[87, 107, 110, 115]` I/L-indistinguishable WT subtraction, `COLO829BL` personalized germline marking, MHCflurry scoring, `compare-runs`, and PDF report.

## Commands

```bash
# 1. Check local tools, Docker daemon, and Python packages
tsarun doctor

# 2. Audit every input VCF/BAM/index and required binary before starting
tsarun preflight \
  --case examples/colo829/case_colo829_local.yaml \
  --experiment examples/colo829/experiment_colo829_local.yaml

# 3. Inspect wave schedule, critical path, and dollar budget
tsarun schedule \
  --case examples/colo829/case_colo829_local.yaml \
  --experiment examples/colo829/experiment_colo829_local.yaml

# 4. Run locally with parallel waves, live monitoring dashboard, and forensic QC report
tsarun run \
  --case examples/colo829/case_colo829_local.yaml \
  --experiment examples/colo829/experiment_colo829_local.yaml \
  -o ./colo829_run_out \
  --backend local \
  --max-parallel 3 \
  --allow-partial-merge

# 5. Open live web dashboard or print final forensic QC report
tsarun monitor ./colo829_run_out --serve --port 8765
tsarun report ./colo829_run_out
```
