# Upstream Pipeline Catalog

`tsarun` catalogs **52** cancer genomics, ORF/proteoform reconstruction, epitope selection, end-to-end TSA/neoantigen, and downstream MS immunopeptidomics pipelines across Nextflow, CWL, RAFT, Snakemake, WDL, Docker/Singularity, Python, and `runplz`.

Inspect or filter interactively via:

```bash
tsarun catalog
tsarun catalog --long-read --stage genomics
tsarun catalog --hybrid
tsarun catalog --engine snakemake
tsarun catalog --native-epitopes
tsarun describe <pipeline_id>
```

## Full Catalog Matrix

| Pipeline | Category | Stages | Engine | Sequencing | Hybrid | Multi-TP | Native Epitopes | `tsamerge` Format | Repo |
|---|---|---|---|---|---|---|---|---|---|
| `magnetar` | cancer_genomics | genomics | `runplz` | ILMN/PacBio/ONT | yes | yes | no | - | https://github.com/openvax/magnetar |
| `smaht-dac` | cancer_genomics | genomics | `cwl` | ILMN/PacBio/ONT | yes | yes | no | - | https://github.com/smaht-dac/main-pipelines |
| `smaht-dac-rna` | cancer_genomics | genomics | `cwl` | ILMN/PacBio | no | yes | no | - | https://github.com/smaht-dac/rnaseq-pipelines |
| `openvax` | tsa_end_to_end | genomics, orf, epitope | `runplz` | ILMN/PacBio/ONT | yes | yes | yes | `vaxrank_csv` | https://github.com/openvax/openvax |
| `nexus-sr` | cancer_genomics | genomics | `nextflow` | ILMN | no | no | no | - | https://github.com/pirl-unc/nexus |
| `nexus-lr` | cancer_genomics | genomics | `nextflow` | PacBio/ONT | no | no | no | - | https://github.com/pirl-unc/nexus |
| `nexus-exacto` | orf_proteoform | genomics, orf | `nextflow` | PacBio/ONT | no | no | no | `exacto_tsv` | https://github.com/pirl-unc/nexus |
| `immunonx` | cancer_genomics | genomics | `wdl` | ILMN | no | no | no | - | https://github.com/griffithlab/ImmunoNX_protocol |
| `nf-core/sarek` | cancer_genomics | genomics | `nextflow` | ILMN | no | yes | no | - | https://github.com/nf-core/sarek |
| `nf-core/rnaseq` | cancer_genomics | genomics | `nextflow` | ILMN | no | yes | no | - | https://github.com/nf-core/rnaseq |
| `nf-core/rnafusion` | cancer_genomics | genomics | `nextflow` | ILMN | no | yes | no | - | https://github.com/nf-core/rnafusion |
| `nf-core/rnasplice` | cancer_genomics | genomics | `nextflow` | ILMN | no | yes | no | - | https://github.com/nf-core/rnasplice |
| `nf-core/rnavar` | cancer_genomics | genomics | `nextflow` | ILMN | no | yes | no | - | https://github.com/nf-core/rnavar |
| `nf-core/viralrecon` | cancer_genomics | genomics | `nextflow` | ILMN/ONT | no | yes | no | - | https://github.com/nf-core/viralrecon |
| `gatk4-mutect2-wdl` | cancer_genomics | genomics | `wdl` | ILMN | no | yes | no | - | https://github.com/broadinstitute/gatk |
| `nf-core/pacsomatic` | cancer_genomics | genomics | `nextflow` | PacBio | no | no | no | - | https://github.com/nf-core/pacsomatic |
| `lrsomatic` | cancer_genomics | genomics | `nextflow` | PacBio/ONT | no | no | no | - | https://github.com/IntGenomicsLab/lrsomatic |
| `wf-somatic-variation` | cancer_genomics | genomics | `nextflow` | ONT | no | no | no | - | https://github.com/epi2me-labs/wf-somatic-variation |
| `wf-transcriptomes` | cancer_genomics | genomics | `nextflow` | ONT | no | yes | no | - | https://github.com/epi2me-labs/wf-transcriptomes |
| `hifi-somatic-wdl` | cancer_genomics | genomics | `wdl` | PacBio | no | no | no | - | https://github.com/PacificBiosciences/HiFi-somatic-WDL |
| `varlociraptor` | cancer_genomics | genomics | `snakemake` | ILMN | no | yes | no | - | https://github.com/snakemake-workflows/dna-seq-varlociraptor |
| `pacbio-variants` | cancer_genomics | genomics | `snakemake` | PacBio | no | no | no | - | https://github.com/WestGermanGenomeCenter/pacbio_variants |
| `varcode` | orf_proteoform | orf | `python` | ILMN/PacBio/ONT | yes | yes | no | `topiary_fragments` | https://github.com/openvax/varcode |
| `varcode+oncoref` | orf_proteoform | orf | `python` | ILMN/PacBio/ONT | yes | yes | no | `topiary_fragments` | https://github.com/pirl-unc/oncoref |
| `isovar` | orf_proteoform | orf | `python` | ILMN/PacBio/ONT | yes | yes | no | `isovar_fasta` | https://github.com/openvax/isovar |
| `exacto` | orf_proteoform | orf | `docker` | ILMN/PacBio/ONT | yes | yes | no | `exacto_tsv` | https://github.com/pirl-unc/exacto |
| `mopepgen` | orf_proteoform | orf | `docker` | ILMN/PacBio/ONT | yes | no | no | `generic_fasta` | https://github.com/uclahs-cds/package-moPepGen |
| `topiary` | epitope_selection | orf, epitope | `python` | ILMN/PacBio/ONT | yes | yes | yes | `topiary_fragments` | https://github.com/openvax/topiary |
| `vaxrank` | epitope_selection | orf, epitope | `python` | ILMN/PacBio/ONT | yes | yes | yes | `vaxrank_csv` | https://github.com/openvax/vaxrank |
| `pvactools` | epitope_selection | orf, epitope | `docker` | ILMN/PacBio/ONT | yes | no | yes | `pvacseq` | https://github.com/griffithlab/pVACtools |
| `nf-core/epitopeprediction` | epitope_selection | orf, epitope | `nextflow` | ILMN/PacBio/ONT | yes | yes | yes | `nfcore_epitopeprediction` | https://github.com/nf-core/epitopeprediction |
| `scanneo2` | epitope_selection | orf, epitope | `snakemake` | ILMN/PacBio/ONT | yes | no | yes | `scanneo2` | https://github.com/ylab-hi/ScanNeo2 |
| `snaf` | epitope_selection | orf, epitope | `docker` | ILMN | no | yes | yes | `snaf` | https://github.com/frankligy/SNAF |
| `neofuse` | epitope_selection | orf, epitope | `docker` | ILMN | no | no | yes | `nextneopi` | https://github.com/icbi-lab/NeoFuse |
| `integrate-neo` | epitope_selection | orf, epitope | `docker` | ILMN | no | no | yes | `generic_fasta` | https://github.com/ChrisMaherLab/INTEGRATE-Neo |
| `mupexi` | epitope_selection | orf, epitope | `docker` | ILMN/PacBio/ONT | yes | no | yes | `generic_fasta` | https://github.com/ambj/MuPeXI |
| `neopredpipe` | epitope_selection | orf, epitope | `docker` | ILMN/PacBio/ONT | yes | yes | yes | `generic_fasta` | https://github.com/MathOnco/NeoPredPipe |
| `ipepgen` | orf_proteoform | orf | `docker` | ILMN/PacBio/ONT | yes | no | no | `ipepgen` | https://training.galaxyproject.org |
| `neofox` | immunogenicity | epitope | `docker` | ILMN/PacBio/ONT | yes | yes | yes | - | https://github.com/TRON-Bioinformatics/neofox |
| `lens` | tsa_end_to_end | genomics, orf, epitope | `raft` | ILMN | no | no | yes | `lens_report` | https://gitlab.com/landscape-of-effective-neoantigens-software/nextflow/modules/lens |
| `nextneopi` | tsa_end_to_end | genomics, orf, epitope | `nextflow` | ILMN | no | no | yes | `nextneopi` | https://github.com/icbi-lab/nextNEOpi |
| `nf-core/oncoanalyser` | tsa_end_to_end | genomics, orf, epitope | `nextflow` | ILMN | no | no | yes | `oncoanalyser` | https://github.com/nf-core/oncoanalyser |
| `nf-neoant` | tsa_end_to_end | genomics, orf, epitope | `nextflow` | ILMN | no | no | yes | `pvacseq` | https://github.com/bioinfo-pf-curie/nf-neoant |
| `neoqual-nf` | tsa_end_to_end | genomics, orf, epitope | `nextflow` | ILMN | no | yes | yes | `generic_fasta` | https://github.com/mskcc/NeoQual-nf |
| `neodisc` | tsa_end_to_end | genomics, orf, epitope | `docker` | ILMN | no | no | yes | `generic_fasta` | https://github.com/bassanilab/NeoDisc |
| `ptuneos` | tsa_end_to_end | genomics, orf, epitope | `snakemake` | ILMN | no | no | yes | `generic_fasta` | https://github.com/bm2-lab/pTuneos |
| `egg` | tsa_end_to_end | genomics, orf, epitope | `snakemake` | ILMN | no | no | yes | `generic_fasta` | https://github.com/fhaive/epitope_generation_gateway |
| `dna-seq-neoantigen-prediction` | tsa_end_to_end | genomics, orf, epitope | `snakemake` | ILMN | no | yes | yes | `generic_fasta` | https://github.com/snakemake-workflows/dna-seq-neoantigen-prediction |
| `seq2neo` | tsa_end_to_end | genomics, orf, epitope | `docker` | ILMN | no | no | yes | `generic_fasta` | https://github.com/XSLiuLab/Seq2Neo |
| `progeo-neo` | tsa_end_to_end | genomics, orf, epitope, immunopeptidomics | `docker` | ILMN | no | no | yes | `generic_fasta` | https://github.com/kbvstmd/ProGeo-neo2.0 |
| `nf-core/mhcquant` | immunopeptidomics | immunopeptidomics | `nextflow` | ILMN/PacBio/ONT | yes | yes | no | - | https://github.com/nf-core/mhcquant |
| `fragpipe` | immunopeptidomics | immunopeptidomics | `docker` | ILMN/PacBio/ONT | yes | yes | no | - | https://github.com/Nesvilab/FragPipe |

## Cross-Wiring Rules

- **Stage-1 Deduplication:** Any genomics pipeline (`magnetar`, `smaht-dac`, `smaht-dac-rna`, `immunonx`, `nexus-sr`, `nexus-lr`, `nf-core/sarek`, `nf-core/pacsomatic`, `lrsomatic`, `wf-somatic-variation`, `hifi-somatic-wdl`, `nf-core/oncoanalyser`, `lens`) executes once per `(timepoints, sequencing)` slice and feeds all downstream Stage-2/3 consumers.
- **Data Sources vs Genomics Pipelines:** Tracks starting from a curated truthset or vendor VCF (`source_kind: truthset` / `vendor_calls`, e.g. `data_source: SMaHT_DAC_truthset`) can leave `genomics: ""` so `tsamerge` keeps benchmark truthsets distinct from executable Stage-1 pipelines like `SMaHT-DAC` (`cwltool`).
- **Topiary Modes:** Topiary natively orchestrates `varcode` (DNA-only), `varcode+oncoref` (representative cancer-type RNA via `--cancer-type`), and `isovar` (patient RNA via `--bam`) in a single step, and also accepts external proteoform/epitope reports from `Exacto`, `LENS`, and `pVACtools` via `--external-input`.
- **Native Epitope Bypass:** Self-contained pipelines (`lens`, `nextneopi`, `nf-core/oncoanalyser`, `pvactools`, `scanneo2`, `snaf`, `vaxrank`) run their own epitope tracks directly into `tsamerge` without forcing Topiary.
- **Hybrid & Longitudinal Prep:** When combining short-read and long-read RNA BAMs or merging per-timepoint outputs from non-longitudinal callers across `T0+T1`, `tsarun` inserts explicit `samtools merge` / `bcftools concat` prep steps and companion RNA aligners (`nf-core/rnaseq`, `wf-transcriptomes`).
