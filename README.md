# tsarun

**Meta-orchestrator and upstream pipeline catalog for short-read, long-read, and hybrid cancer genomics and tumor-specific antigen (TSA) workflows feeding [`tsamerge`](https://github.com/pirl-unc/tsamerge).**

`tsarun` keeps `tsamerge` thin and pure-Python by handling all heavyweight upstream orchestration in one declarative, auditable layer:

```mermaid
flowchart LR
    A["Case YAML\n(T0, T1, T0+T1 × ILMN, PacBio, ONT)"] --> B["tsarun planner\n(dedup + modality checks + audit log)"]
    B --> S1["Stage 1: Cancer Genomics\nMagnetar · SMaHT-DAC (CWL) · immunoNX · Nexus · nf-core/sarek\nnf-core/pacsomatic · lrsomatic · EPI2ME · HiFi-WDL · varlociraptor"]
    B --> E2E["End-to-End Native TSA\nLENS (RAFT) · nextNEOpi · nf-core/oncoanalyser\nnf-neoant · NeoDisc · pTuneos · EGG · OpenVax"]
    S1 --> S2["Stage 2: ORF / Proteoforms\nvarcode · varcode+oncoref · Isovar · Exacto · moPepGen · iPepGen"]
    S2 --> S3["Stage 3: Epitope Selection\nTopiary · Vaxrank · pVACtools · nf-core/epitopeprediction · ScanNeo2 · SNAF · MuPeXI"]
    E2E --> M["Stage 4: tsamerge merge --runs runs.json --strict-provenance"]
    S2 -. "direct (no Topiary)" .-> M
    S3 --> M
    M --> S5["Stage 5: Immunopeptidomics\nnf-core/mhcquant · FragPipe · tsamerge verify-ms + run attribution"]
```

## Key Capabilities

1. **Curated Catalog of 52 Real Upstream & Immunopeptidomics Pipelines (`tsarun catalog`):**
   - **Nextflow:** `nf-core/sarek`, `nf-core/oncoanalyser` (Hartwig WiGiTS + NEO), `nf-core/pacsomatic` (PacBio HiFi), `IntGenomicsLab/lrsomatic` (PacBio & ONT), `epi2me-labs/wf-somatic-variation` (ONT), `epi2me-labs/wf-transcriptomes` (ONT cDNA/dRNA), `nf-core/rnaseq`, `nf-core/rnafusion`, `nf-core/rnasplice`, `nf-core/rnavar`, `nf-core/viralrecon`, `nf-core/epitopeprediction`, `nf-core/mhcquant` (MS immunopeptidomics), `icbi-lab/nextNEOpi`, `pirl-unc/nexus` (`nexus-sr`, `nexus-lr`, `nexus-exacto`), `bioinfo-pf-curie/nf-neoant`, `mskcc/NeoQual-nf`.
   - **CWL:** NIH **SMaHT DAC** (`smaht-dac` from `smaht-dac/main-pipelines` / `calling-pipelines` for ILMN, PacBio HiFi, ONT, and cross-technology hybrid consensus tiering; `smaht-dac-rna` from `smaht-dac/rnaseq-pipelines` for Sentieon STAR/RSEM and PacBio Kinnex `pbmm2`/Iso-Seq/Pigeon).
   - **RAFT / Nextflow:** `LENS` (defaults to `immunoNX` genomics and runs its own native ORF + epitope table without requiring Topiary).
   - **Snakemake:** `ScanNeo2`, `snakemake-workflows/dna-seq-varlociraptor` (native multi-timepoint tumor/normal/relapse), `snakemake-workflows/dna-seq-neoantigen-prediction`, `WestGermanGenomeCenter/pacbio_variants`, `pTuneos`, `EGG` (`epitope_generation_gateway`).
   - **WDL:** `immunoNX` (`griffithlab/ImmunoNX_protocol`), `gatk4-mutect2-wdl` (`broadinstitute/gatk`), `PacificBiosciences/HiFi-somatic-WDL`.
   - **Docker / Python / `runplz`:** `openvax/magnetar` (ILMN + PacBio + ONT + hybrid on `runplz`), `openvax/openvax`, `pirl-unc/exacto`, `uclahs-cds/package-moPepGen`, `varcode`, `varcode+oncoref`, `Isovar`, `Topiary`, `Vaxrank`, `pVACtools` (`pVACseq`/`pVACfuse`/`pVACsplice`), `SNAF`, `NeoFuse`, `INTEGRATE-Neo`, `Seq2Neo`, `ProGeo-neo`, `MuPeXI`, `NeoPredPipe`, `NeoDisc`, `NeoFox`, `iPepGen`, and `FragPipe/MSFragger` (headless MS immunopeptidomics feeding `tsamerge verify-ms`).
2. **Automatic Cross-Wiring & Stage Deduplication:**
   - Run Stage-1 genomics **once** (e.g., `Magnetar` or `nf-core/oncoanalyser` or `Nexus`), then fan out its materialized VCFs, RNA BAMs, fusions, and HLA calls into `varcode`, `varcode+oncoref`, `Isovar`, `Exacto`, `pVACtools`, and `Topiary`.
   - Let self-contained pipelines (`LENS`, `pVACtools`, `nextNEOpi`, `nf-core/oncoanalyser`, `ScanNeo2`) emit their own native epitope tracks **without** forcing them through Topiary — or optionally add Topiary `--external-input` rescoring as a distinct `run_id` (automatically sanitizing LENS v1.9+ reserved columns like `candidate_id` via `tsarun.prep sanitize-lens-for-topiary`).
   - Automatically stamps exact installed tool versions and provenance `#key=value` comment headers onto Topiary outputs (`tsarun.prep stamp-provenance-header`), enabling `tsarun sniff` exact version reporting and `tsamerge merge --strict-provenance` contradiction enforcement.
   - Wires Stage-5 immunopeptidomics MS search (`nf-core/mhcquant`, headless `FragPipe`) and post-MS mutant verification (`tsamerge verify-ms` + `compare-runs` run attribution) directly downstream of Stage-4 `tsamerge`.
3. **Short-Read, Long-Read, Hybrid & Multi-Timepoint Aware:**
   - First-class handling of `ILMN`, `PacBio`, `ONT`, `ILMN+PacBio`, `ILMN+ONT`, and longitudinal `T0`, `T1`, `T0+T1`.
   - Automatically inserts `samtools merge` for hybrid/joint RNA BAMs, `bcftools concat` for joint multi-timepoint VCFs, and companion RNA aligners (`nf-core/rnaseq`, `wf-transcriptomes`) when pairing DNA-only somatic pipelines with `Isovar` or `Exacto`.
   - Explicitly logs every pruned/incompatible combination in `plan.json` and `dag.md` — never silently dropping requested tracks.
4. **Native `tsamerge` Integration, `data_source` Provenance & Safe Execution Backends:**
   - Separates curated data/truthset/vendor origins (`data_source`: `SMaHT_DAC_truthset`, `SEQC2`, `CCLE_SRR8615617`, `SMaHT_UW_Kinnex`, `Tempus`, plus `source_kind`) from executable Stage-1 `genomics` pipelines (`SMaHT-DAC`, `Magnetar`, `immunoNX`, `Nexus`, `nextNEOpi`), and includes `PatientCase.from_pirl_benchmarks_sample()` for `gs://pirl-omics-benchmarks` `sample.json` catalogs.
   - Emits `<sample>_tsamerge_runs.json` and `<sample>_tsamerge_runs.tsv` directly consumable by `tsamerge merge --runs ...` (preserving `timepoints`, `sequencing`, `data_source`, `genomics`, `orf_method`, `epitope_method`, `cancer_type`, and `expression_source`).
   - Defaults to safe **script bundle emission** (`--backend script`): writes `plan.json`, `dag.md` (with Mermaid diagram), per-pipeline samplesheets/configs under `configs/`, executable per-step scripts under `scripts/`, `run_all.sh`, and a ready-to-dispatch `runplz_app.py` (for Slurm, GCP, AWS, Modal, Brev, Colab, SSH, or local Docker).
   - Supports `--backend local` (topological subprocess execution with output-materialization resume) and `--backend runplz` (cloud/HPC dispatch).
5. **Unified Site Profiles (`--site`) & Two-Tier Cloud Execution:**
   - One reusable site YAML (`examples/sites/gcp.yaml`, `examples/sites/longleaf.yaml`, `examples/sites/local.yaml`) configures GCP project/region/zone/network/buckets/spot/GPUs, shared reference caches, and engine executors across every pipeline in a plan.
   - Emits shared `configs/gcp_batch.nextflow.config` (`google-batch`) for `nf-core/*`, `Nexus`, `LENS/RAFT` (via `.raft.cfg` + `.nextflow.config`), and `nextNEOpi`, and `configs/cromwell_gcp_batch.conf` (`GCPBATCH`) for WDL pipelines (`immunoNX`, `gatk4-mutect2-wdl`, `hifi-somatic-wdl`).
   - Distinguishes **controller-dispatched** steps (`Magnetar`/`OpenVax`, Nextflow `google-batch`/`slurm`, Cromwell `GCPBATCH`, Snakemake `googlebatch`) from **worker-dispatched** steps (`Topiary`, `Isovar`, `Vaxrank`, `Exacto`, `pVACtools`, `SMaHT-DAC` CWL, `tsamerge`) in `runplz_app.py` so cloud-native engines are never double-wrapped inside containers.
   - Wraps cross-stage handoffs with auditable GCS (`gs://`) input localization (including `.bai`/`.crai`/`.tbi`/`.fai` index sidecars) and curated output publication to `results_bucket`.
6. **Decoupled Prioritization Sweeps, Harmonized RNA/OncoRef Gating & Greedy Panel Selection:**
   - Supports `benchmark.mode: decoupled` in `ExperimentSpec` (preserving unfiltered candidate unions with 15-aa protein flanks without baking RNA filters into upstream `tsamerge_runs.json`).
   - `tsarun rna-harmonize`: calibrates empirical `median(locus_depth / tpm)` across PCR-deduplicated libraries, computes multi-platform `alt_tpm` (rescuing subclonal and long-read/Exacto/fusion targets), attaches `oncoref` cohort quantiles (`p50`/`p60`/`p80`/`p90`), and extends `n_flank`/`c_flank` to 15 aa.
   - `tsarun prioritize`: two-tier per-predictor checkpointed `mhctools` scoring with empirical length/allele guards, flank-safe cleavage handling (`len(c_flank) < 3` → `NaN`/neutral), strict separation of physical HLA-I presentation from opt-in Stage-2 immunogenicity, and Part 1/Part 2 sweep reports.
   - `tsarun select`: deterministic fixed-budget panel selection across `global_topk`, `mut_cap`, `allele_round_robin`, `class_stratified`, and `submodular_coverage` (default) with diversity scorecards.

## Upgrading to 0.7

Use Python 3.11 or later and [tsamerge](https://github.com/pirl-unc/tsamerge) 0.6.17 or later. Regenerate harmonized and prioritized tables before resuming a 0.6 workflow. New predictor checkpoints live under `predictor_cache/v2/`. Older files remain untouched.

| 0.6 input or output | 0.7 equivalent |
| --- | --- |
| `mhcflurry_flank`, `mhcflurry_noflank` | `mhcflurry` (15 residues per side by default), `mhcflurry_no_flank` (opt-in) |
| `mf_flank_pres_pct`, `mf_noflank_pres_pct` | `mhcflurry_pres_pr`, `mhcflurry_pres_pr_no_flank` |
| `netmhcpan42_el`, `netmhcpan42_ba`, `netmhcpan42_wt` | `netmhcpan_el`, `netmhcpan_ba`, `netmhcpan_wt` |
| `nmp42_el_pct`, `nmp42_ba_nm` | `netmhcpan_el_pr`, `netmhcpan_ba` (nM) |
| `gene_tpm`, `any_alt_reads` | `tpm`, `n_alt_reads` (integer count) |
| `ilmn_alt_reads`, `lr_alt_reads`, `ilmn_tot_reads` | `n_ilmn_alt_reads`, `n_lr_alt_reads`, `n_tot_reads` |
| `patient_any_alt_gt1`, `gated_multi_el_rna` | `patient_n_alt_reads_gt1`, `rna_filtered_multi_el` |

For optional transcript-based expression estimates, see the [technical report](docs/technical-report.md). Ordinary planning and RNA harmonization do not require Topiary.

## Quickstart

```bash
pip install -e ".[dev]"

# Browse all registered pipelines (filter by engine, stage, or read modality)
tsarun catalog
tsarun catalog --long-read --stage genomics
tsarun catalog --engine nextflow
tsarun catalog --native-epitopes
tsarun describe magnetar
tsarun describe nf-core/pacsomatic

# Compile a reproducible cross-wired execution bundle + tsamerge runs manifest
tsarun plan \
  --case examples/patient_longitudinal_multimodal.yaml \
  --experiment examples/experiment_cross_wire.yaml \
  -o ./out_PT01

# Or plan inline without an experiment YAML:
tsarun plan \
  --case examples/patient_longitudinal_multimodal.yaml \
  --timepoints T0 --timepoints T0+T1 \
  --sequencing ILMN --sequencing PacBio --sequencing ILMN+PacBio \
  --genomics magnetar --genomics nf-core/pacsomatic \
  --orf varcode --orf varcode+oncoref --orf isovar --orf exacto \
  --epitope topiary \
  --native-tsa lens --native-tsa nextneopi \
  -o ./out_inline

# Sniff cached/pre-existing pipeline outputs & infer generating pipeline + version:
tsarun sniff /path/to/cached_pipelines --sample-id COLO829 --write-case case_discovered.yaml
tsarun plan --case case.yaml --experiment exp.yaml --reuse-cache /path/to/cached_pipelines -o ./out

# Execute locally with wave concurrency, live monitoring, and forensic QC report:
tsarun doctor
tsarun preflight --case examples/colo829/case_colo829_local.yaml --experiment examples/colo829/experiment_colo829_local.yaml
tsarun schedule --case examples/colo829/case_colo829_local.yaml --experiment examples/colo829/experiment_colo829_local.yaml
tsarun run --case examples/colo829/case_colo829_local.yaml --experiment examples/colo829/experiment_colo829_local.yaml -o ./runs/colo829 --backend local --max-parallel 3
tsarun preflight --case examples/hcc1395/case_hcc1395_local.yaml --experiment examples/hcc1395/experiment_hcc1395_local.yaml
tsarun monitor ./runs/colo829 --serve --port 8765
tsarun report ./runs/colo829
tsarun run --case case.yaml --experiment exp.yaml -o ./out --backend runplz --runplz-target slurm --budget-usd 45.0

# Unified GCP dry-run (Google Batch + Cromwell GCPBATCH + Magnetar + runplz GCE workers + GCS staging):
tsarun plan \
  --case examples/colo829/case_colo829_gcp.yaml \
  --experiment examples/colo829/experiment_colo829_cloud.yaml \
  --site examples/sites/gcp.yaml \
  -o ./out_colo829_gcp
tsarun run \
  --case examples/colo829/case_colo829_gcp.yaml \
  --experiment examples/colo829/experiment_colo829_cloud.yaml \
  --site examples/sites/gcp.yaml \
  --backend runplz \
  -o ./out_colo829_gcp
# Decoupled sequence-vs-prioritization sweep & greedy panel selection:
tsarun plan \
  --case examples/colo829/case_colo829_local.yaml \
  --experiment examples/colo829/experiment_colo829_decoupled.yaml \
  -o ./out_colo829_decoupled
tsarun rna-harmonize --candidates clean_peptides.tsv --proteins clean_proteins.tsv --cancer-type SKCM -o ./out_rna
tsarun prioritize --candidates ./out_rna/COLO829_rna_harmonized.tsv --alleles HLA-A*01:01,HLA-B*08:01 --preset practical_100pct -o ./out_prio
tsarun select --candidates ./out_prio/COLO829_prioritized.tsv --strategy submodular_coverage --budgets 20,50,100 -o ./out_panels
```

See the [pipeline catalog](docs/pipeline_catalog.md) and [tsamerge/docs/provenance_and_orchestration.md](https://github.com/pirl-unc/tsamerge/blob/main/docs/provenance_and_orchestration.md) for the 4-stage provenance architecture.

## Development

```bash
./lint.sh   # ruff check + ty check --error-on-warning
./test.sh   # pytest tests
```

## License

Apache License 2.0.
