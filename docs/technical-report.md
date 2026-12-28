# tsarun technical report

**Version 0.7.0 · 2026-12-28**

## From source runs to candidate tables

The planner records upstream Topiary, Vaxrank and other outputs as source runs for [tsamerge](https://github.com/pirl-unc/tsamerge). The default backend writes scripts. In a decoupled experiment, the merge keeps all candidates. The RNA step adds sample and cohort expression, the prioritization step joins predictor scores, and the selection step consumes the ranked table. The JSON and TSV manifests keep the same source-run schema.

## Predictor outputs

[tsamerge 0.6.17](https://github.com/pirl-unc/tsamerge/pull/36) and tsarun extract up to 15 residues on each side of a peptide by default. Setting `tsamerge.flank_length` to zero selects the unflanked MHCflurry mode. Its columns end in `_no_flank`.

| Predictor | Values | Percentile ranks |
| --- | --- | --- |
| MHCflurry | `mhcflurry_pres`, `mhcflurry_ba` (nM), `mhcflurry_proc` | `mhcflurry_pres_pr`, `mhcflurry_ba_pr` |
| NetMHCpan 4.2 | `netmhcpan_el`, `netmhcpan_ba` (nM) | `netmhcpan_el_pr`, `netmhcpan_ba_pr` |
| MixMHCpred | `mixmhcpred_score` | `mixmhcpred_pr` |
| NetMHCstabpan | `netmhcstabpan_hl` (hours) | `netmhcstabpan_pr` |
| MHCPrime | `mhcprime_score` | `mhcprime_pr` |

Each [mhctools result](https://github.com/openvax/mhctools/blob/v4.52.14/mhctools/pred.py) groups predictions for a peptide. MHCflurry affinity comes from the allele associated with the best presentation rank. Pepsickle and NetCleave-I use the cleavage prediction. Missing cleavage scores stay missing and have neutral weight in filtering. Pre-0.7 checkpoints are excluded because they can contain missing values for successful predictions.

[Issue 10](https://github.com/pirl-unc/tsarun/issues/10) reports that flanked MHCflurry presentation rank with RNA and `alt_tpm >= 0.25` matched or exceeded the six-model comparison at 100% recall in that benchmark. The adapter tests check data integrity. They do not independently reproduce that benchmark or establish recall on another cohort.

## Expression and translation

Sample `tpm` measures bulk gene RNA. `n_alt_reads` sums available short-read, long-read and fusion evidence. The short-read fraction `rna_vaf` uses `n_ilmn_alt_reads / n_tot_reads`. Cohort RNA comes from [OncoRef](https://github.com/pirl-unc/oncoref/pull/975) in linear transcripts per million (TPM). Local tables can supply `gene_symbol` and `oncoref_p50`, `oncoref_p60`, `oncoref_p80`, `oncoref_p90`. A missing percentile stays missing.

For optional synthesis estimates, supply these fields under `prioritization` in the experiment YAML. Their CLI counterparts belong to `tsarun rna-harmonize`.

| Field | CLI option | Contents |
| --- | --- | --- |
| `peptide_transcripts_tsv` | `--peptide-transcripts` | `peptide`, `transcript_id` and optional coding status. Defaults to the candidate table. |
| `transcript_tpm_tsv` | `--transcript-tpm` | `transcript_id`, `transcript_tpm` and optional transcript-level `alt_tpm`. Omit for DNA-only input. |
| `transcript_translation_tsv` | `--transcript-translation` | Transcript IDs and translation estimates in one declared scale. |
| `translation_units` | `--translation-units` | Required with translation estimates. Stored in source-run metadata as `post_merge_translation_units`. |

The RNA step calls [Topiary 6.49.0 or later](https://github.com/openvax/topiary/pull/957) through `predict_protein_synthesis_rate`. It aggregates encoding transcripts by peptide and checks transcript identifiers and metadata. This calculation runs after merging, including for Vaxrank inputs. The original source commands and measured `protein_abundance` values are preserved.

| Scale | Input column | Output |
| --- | --- | --- |
| `ln_translation_efficiency` | `ln_translation_efficiency` | Natural exponential yields `translation_rate` |
| `log2_translation_efficiency` | `log2_translation_efficiency` | Base-two exponential yields `translation_rate` |
| `linear_translation_rate` | `translation_rate` | Direct linear rate |
| `ln_compositional_regression_residual` | `ln_translation_efficiency_residual` | Natural exponential yields `relative_translation_weight` |
| `relative_translation_weight` | `relative_translation_weight` | Direct relative weight |

`peptide_tpm` sums coding transcript TPM. Calibrated rates yield `protein_synthesis_rate` and, when transcript-level alternate RNA is available, `alt_protein_synthesis_rate`. Relative weights yield `relative_protein_synthesis_rate`. Topiary uses a neutral multiplier for missing translation estimates in RNA sums and reports missing transcript counts. Without RNA, peptide TPM and synthesis stay missing. Mean ribosome load is unsupported. Steady-state protein abundance requires a separate measurement.

## Validation

The [PRAD fixture](../tests/data/oncoref_prad.tsv) contains three rows from OncoRef data-v5.23.33. Direct and TSV lookups recover PRAME p80 of 0.870071 TPM and TP53 p80 of 49.692665 TPM. The [Pepsickle example](https://github.com/pirl-unc/tsarun/issues/16) returned 0.7066 with mhctools 4.52.14 and Pepsickle 0.1.3. Regression tests cover missing context, zero scores, allele pairing, checkpoint resume, the five translation scales and DNA-only input.
