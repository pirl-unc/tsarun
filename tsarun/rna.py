"""Library-size-harmonized patient RNA and reference OncoRef expression annotation.

Empirically calibrates locus-level sequencing depth (``median(locus_depth / tpm)``)
using PCR-deduplication-aware statistics so allele-specific expression thresholds remain
invariant across RNA-seq protocols with widely different PCR duplicate rates.
"""

from __future__ import annotations

import csv
import gzip
import importlib
import json
import logging
import math
import re
import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)

RNA_FILTER_PRESETS: tuple[str, ...] = (
    "none",
    "patient_alt_tpm_025",
    "patient_n_alt_reads_gt1",
    "patient_gene_tpm_5",
    "oncoref_p80_2",
)

VALID_ONCOREF_QUANTILES: tuple[str, ...] = ("p50", "p60", "p80", "p90")

TRANSLATION_UNITS = (
    "ln_compositional_regression_residual",
    "relative_translation_weight",
    "ln_translation_efficiency",
    "log2_translation_efficiency",
    "linear_translation_rate",
)

_FLAGSTAT_LINE_RE = re.compile(r"^\s*(\d+)\s*\+\s*(\d+)\s+(.+?)\s*$")


def _safe_float(value: Any, default: float = math.nan) -> float:
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text or text.lower() in {"na", "nan", "none", "."}:
        return default
    try:
        return float(text)
    except ValueError:
        return default


def _is_finite_number(val: float) -> bool:
    return not math.isnan(val) and not math.isinf(val)


@dataclass(frozen=True)
class FlagstatSummary:
    """Parsed ``samtools flagstat`` counts including PCR-deduplicated pair estimates."""

    total_reads: int = 0
    mapped_reads: int = 0
    duplicates: int = 0
    paired_reads: int = 0
    proper_pairs: int = 0
    mapped_pairs: int = 0
    dedup_pairs: int = 0
    duplicate_rate: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_reads": self.total_reads,
            "mapped_reads": self.mapped_reads,
            "duplicates": self.duplicates,
            "paired_reads": self.paired_reads,
            "proper_pairs": self.proper_pairs,
            "mapped_pairs": self.mapped_pairs,
            "dedup_pairs": self.dedup_pairs,
            "duplicate_rate": round(self.duplicate_rate, 6),
        }


def parse_samtools_flagstat(text: str) -> FlagstatSummary:
    """Parse ``samtools flagstat`` stdout into a :class:`FlagstatSummary`.

    Parameters
    ----------
    text : str
        Raw text produced by ``samtools flagstat``.

    Returns
    -------
    FlagstatSummary
        Parsed total, mapped, duplicate, and PCR-deduplicated pair metrics.
    """
    total = 0
    mapped = 0
    duplicates = 0
    paired = 0
    proper = 0
    primary_mapped = 0
    primary_dup = 0

    for line in text.splitlines():
        m = _FLAGSTAT_LINE_RE.match(line)
        if not m:
            continue
        passed = int(m.group(1))
        desc = m.group(3).strip().lower()
        if "in total" in desc:
            total = passed
        elif desc.startswith("primary duplicates"):
            primary_dup = passed
        elif desc.startswith("duplicates"):
            duplicates = passed
        elif desc.startswith("primary mapped"):
            primary_mapped = passed
        elif desc.startswith("mapped (") or desc == "mapped":
            mapped = passed
        elif "paired in sequencing" in desc:
            paired = passed
        elif "properly paired" in desc:
            proper = passed

    eff_mapped = primary_mapped or mapped
    eff_dup = primary_dup or duplicates
    dup_rate = (eff_dup / eff_mapped) if eff_mapped > 0 else 0.0
    if paired > 0:
        mapped_pairs = eff_mapped // 2
        dedup_pairs = max(0, (eff_mapped - eff_dup) // 2)
    else:
        mapped_pairs = eff_mapped
        dedup_pairs = max(0, eff_mapped - eff_dup)

    return FlagstatSummary(
        total_reads=total,
        mapped_reads=eff_mapped,
        duplicates=eff_dup,
        paired_reads=paired,
        proper_pairs=proper,
        mapped_pairs=mapped_pairs,
        dedup_pairs=dedup_pairs,
        duplicate_rate=min(1.0, max(0.0, dup_rate)),
    )


@dataclass(frozen=True)
class RnaLibraryCalibration:
    """Empirical locus-depth-to-TPM calibration written to ``rna_library_calibration.json``."""

    sample_id: str
    raw_read_pairs: int = 0
    dedup_read_pairs: int = 0
    duplicate_rate: float = 0.0
    n_calibrated_loci: int = 0
    median_reads_per_tpm: float = math.nan
    alt_reads_gt1_equiv_alt_tpm: float = math.nan
    het_gene_tpm_equiv: float = math.nan

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "tsarun.rna_library_calibration.v1",
            "sample_id": self.sample_id,
            "raw_read_pairs": self.raw_read_pairs,
            "dedup_read_pairs": self.dedup_read_pairs,
            "duplicate_rate": round(self.duplicate_rate, 6),
            "n_calibrated_loci": self.n_calibrated_loci,
            "median_reads_per_tpm": (
                round(self.median_reads_per_tpm, 4)
                if _is_finite_number(self.median_reads_per_tpm)
                else None
            ),
            "alt_reads_gt1_equiv_alt_tpm": (
                round(self.alt_reads_gt1_equiv_alt_tpm, 4)
                if _is_finite_number(self.alt_reads_gt1_equiv_alt_tpm)
                else None
            ),
            "het_gene_tpm_equiv": (
                round(self.het_gene_tpm_equiv, 4)
                if _is_finite_number(self.het_gene_tpm_equiv)
                else None
            ),
        }


def calibrate_rna_library(
    rows: Sequence[Mapping[str, Any]],
    *,
    sample_id: str = "",
    flagstat: FlagstatSummary | None = None,
    depth_column: str = "n_tot_reads",
    tpm_column: str = "tpm",
    locus_column: str = "mutation_id",
    min_tpm: float = 1.0,
    min_depth: float = 1.0,
) -> RnaLibraryCalibration:
    """Compute empirical ``median(locus_depth / tpm)`` calibration across expressed loci.

    Because PCR duplicate reads are collapsed by deduplicated depth/expression quantification
    or scale out in the per-locus ratio, ``median_reads_per_tpm`` provides a protocol-invariant
    mapping from allele-supporting read counts (e.g. ``alt_reads >= 2``) to ``alt_tpm``.

    Parameters
    ----------
    rows : Sequence[Mapping[str, Any]]
        Candidate peptide or variant records containing locus depth and gene TPM columns.
    sample_id : str, optional
        Sample identifier stamped into the calibration report.
    flagstat : FlagstatSummary or None, optional
        Optional alignment QC summary recording raw vs PCR-deduplicated pair counts.
    depth_column : str, optional
        Column containing total RNA read depth at the variant locus.
    tpm_column : str, optional
        Column containing bulk gene TPM.
    locus_column : str, optional
        Column identifying unique genomic loci so multi-peptide loci are counted once.
    min_tpm : float, optional
        Minimum gene TPM for inclusion in the empirical ratio (default ``1.0``).
    min_depth : float, optional
        Minimum locus depth for inclusion in the empirical ratio (default ``1.0``).

    Returns
    -------
    RnaLibraryCalibration
        Empirical reads-per-TPM calibration summary.
    """
    ratios: list[float] = []
    seen_loci: set[str] = set()
    for idx, row in enumerate(rows):
        locus_key = str(row.get(locus_column) or row.get("gene") or f"row_{idx}").strip()
        if locus_key in seen_loci:
            continue
        depth = _safe_float(row.get(depth_column))
        tpm = _safe_float(row.get(tpm_column))
        if _is_finite_number(depth) and _is_finite_number(tpm) and depth >= min_depth and tpm >= min_tpm:
            seen_loci.add(locus_key)
            ratios.append(depth / tpm)

    med_rpt = statistics.median(ratios) if ratios else math.nan
    alt_gt1_tpm = (2.0 / med_rpt) if (_is_finite_number(med_rpt) and med_rpt > 0) else math.nan
    het_gene_tpm = (4.0 / med_rpt) if (_is_finite_number(med_rpt) and med_rpt > 0) else math.nan
    return RnaLibraryCalibration(
        sample_id=sample_id,
        raw_read_pairs=flagstat.mapped_pairs if flagstat is not None else 0,
        dedup_read_pairs=flagstat.dedup_pairs if flagstat is not None else 0,
        duplicate_rate=flagstat.duplicate_rate if flagstat is not None else 0.0,
        n_calibrated_loci=len(ratios),
        median_reads_per_tpm=med_rpt,
        alt_reads_gt1_equiv_alt_tpm=alt_gt1_tpm,
        het_gene_tpm_equiv=het_gene_tpm,
    )


def load_tsv_records(path: str | Path) -> list[dict[str, Any]]:
    """Read a plain or gzipped TSV/CSV table into a list of dictionaries (skipping ``#`` comments)."""
    p = Path(path)
    opener = gzip.open if p.suffix.lower() == ".gz" else open
    delim = "," if p.name.lower().endswith((".csv", ".csv.gz")) else "\t"
    with opener(p, "rt", encoding="utf-8", errors="replace") as fh:
        lines = [ln for ln in fh if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        return []
    return [dict(r) for r in csv.DictReader(lines, delimiter=delim)]


def write_tsv_records(
    rows: Sequence[Mapping[str, Any]],
    path: str | Path,
    *,
    fieldnames: Sequence[str] | None = None,
) -> Path:
    """Write a sequence of dictionaries to a TSV file (plain or ``.gz``)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cols: list[str]
    if fieldnames is not None:
        cols = list(fieldnames)
    else:
        seen: list[str] = []
        seen_set: set[str] = set()
        for row in rows:
            for k in row.keys():
                if k not in seen_set:
                    seen_set.add(k)
                    seen.append(k)
        cols = seen

    opener = gzip.open if out.suffix.lower() == ".gz" else open
    with opener(out, "wt", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols, delimiter="\t", extrasaction="ignore", lineterminator="\n")
        if cols:
            writer.writeheader()
        for row in rows:
            clean_row: dict[str, Any] = {}
            for k in cols:
                v = row.get(k, "")
                if isinstance(v, float) and math.isnan(v):
                    clean_row[k] = ""
                elif v is None:
                    clean_row[k] = ""
                else:
                    clean_row[k] = v
            writer.writerow(clean_row)
    return out


def extend_peptide_flanks_from_proteins(
    rows: Sequence[Mapping[str, Any]],
    proteins_by_id: Mapping[str, str],
    *,
    flank_length: int = 15,
    peptide_column: str = "peptide",
    protein_id_column: str = "protein_id",
) -> list[dict[str, Any]]:
    """Extend ``n_flank`` and ``c_flank`` up to ``flank_length`` aa using full source proteins.

    Preserves existing flanks when a source protein sequence is unavailable or when existing
    flanks already meet or exceed ``flank_length``.

    Parameters
    ----------
    rows : Sequence[Mapping[str, Any]]
        Candidate peptide records.
    proteins_by_id : Mapping[str, str]
        Mapping of protein identifier (or gene/transcript key) -> full amino acid sequence.
    flank_length : int, optional
        Desired flanking context length in amino acids on each side (default ``15``).
    peptide_column : str, optional
        Column containing the candidate peptide sequence.
    protein_id_column : str, optional
        Column naming the source protein identifier.

    Returns
    -------
    list[dict[str, Any]]
        New list of records with extended ``n_flank`` and ``c_flank`` strings.
    """
    if flank_length < 0:
        raise ValueError(f"flank_length must be >= 0, got {flank_length}")
    out: list[dict[str, Any]] = []
    for row in rows:
        rec = dict(row)
        pep = str(rec.get(peptide_column) or "").strip().upper()
        cur_n = str(rec.get("n_flank") or "").strip().upper()
        cur_c = str(rec.get("c_flank") or "").strip().upper()
        if pep and (len(cur_n) < flank_length or len(cur_c) < flank_length):
            pid_raw = str(rec.get(protein_id_column) or rec.get("source_protein_ids") or "").strip()
            candidates_ids = [tok.strip() for tok in re.split(r"[;,]+", pid_raw) if tok.strip()]
            for pid in candidates_ids:
                seq = proteins_by_id.get(pid, "").strip().upper()
                if not seq:
                    continue
                pos = seq.find(pep)
                if pos >= 0:
                    new_n = seq[max(0, pos - flank_length) : pos]
                    new_c = seq[pos + len(pep) : pos + len(pep) + flank_length]
                    if len(new_n) > len(cur_n):
                        cur_n = new_n
                    if len(new_c) > len(cur_c):
                        cur_c = new_c
                    break
        rec["n_flank"] = cur_n[-flank_length:] if flank_length > 0 else ""
        rec["c_flank"] = cur_c[:flank_length] if flank_length > 0 else ""
        out.append(rec)
    return out


def load_oncoref_quantiles(
    cancer_type: str,
    genes: Iterable[str] | None = None,
    *,
    table_path: str | Path | None = None,
) -> dict[str, dict[str, float]]:
    """Load cancer-type reference RNA quantiles (``p50``, ``p60``, ``p80``, ``p90``) by gene symbol.

    Parameters
    ----------
    cancer_type : str
        OncoRef / TCGA cancer type code (e.g. ``SKCM``, ``BRCA``).
    genes : Iterable[str] or None, optional
        Optional gene symbol filter.
    table_path : str or Path or None, optional
        Local TSV/CSV with gene symbols and linear TPM quantiles. Both
        ``gene_symbol`` with ``oncoref_p80`` and ``gene`` with ``p80`` are accepted.

    Returns
    -------
    dict[str, dict[str, float]]
        Upper-cased gene symbol to finite TPM quantiles. Missing data are omitted.

    Raises
    ------
    ValueError
        If a populated table lacks recognizable columns or the cohort scale is incompatible.
    """
    gene_filter = {g.strip().upper() for g in genes if g.strip()} if genes is not None else None
    if gene_filter is not None and not gene_filter:
        return {}

    frame = None
    if table_path is not None:
        records = load_tsv_records(table_path)
        if not records:
            return {}
        columns = records[0].keys()
    else:
        cohort = cancer_type.strip()
        if not cohort:
            return {}
        try:
            oncoref = importlib.import_module("oncoref")
        except ModuleNotFoundError as exc:
            if exc.name != "oncoref":
                raise
            LOGGER.warning("OncoRef is unavailable for %s. Install oncoref or supply --oncoref-tsv.", cohort)
            return {}

        try:
            if hasattr(oncoref, "cohort_expression_proxy"):
                frame = oncoref.cohort_expression_proxy(cohort)
            elif hasattr(oncoref, "cohort_gene_percentiles"):
                # The public percentile reader in OncoRef 1.67 lacks the proxy's scale check.
                source = oncoref.cancer_reference_expression_source_metadata(cohort)
                if not source["linear_tpm_comparable"]:
                    raise ValueError(f"{cohort} lacks a comparable linear TPM source")
                frame = oncoref.cohort_gene_percentiles(cohort, as_tpm=True, on_missing="empty")
            else:
                raise RuntimeError("OncoRef lacks a cohort percentile reader. Upgrade oncoref or supply --oncoref-tsv.")
        except (FileNotFoundError, ValueError) as exc:
            # The proxy raises ValueError for an uncached matrix as well as for invalid scales.
            if isinstance(exc, ValueError) and "per-sample matrix isn't cached" not in str(exc):
                raise
            LOGGER.warning("No cached OncoRef data for %s: %s", cohort, exc)
            return {}
        if frame is None or frame.empty:
            LOGGER.warning("No OncoRef percentiles available for %s", cohort)
            return {}
        columns = frame.columns

    gene_col = next((c for c in ("gene_symbol", "gene", "symbol", "Symbol", "gene_name") if c in columns), None)
    quantiles = {
        q: col
        for q in VALID_ONCOREF_QUANTILES
        for col in (q, f"oncoref_{q}")
        if col in columns
    }
    if gene_col is None or not quantiles:
        raise ValueError(
            "Incompatible OncoRef schema. Expected a gene symbol and at least one "
            f"p50/p60/p80/p90 column (optionally prefixed oncoref_), got {list(columns)}"
        )
    if frame is not None:
        if gene_filter is not None:
            frame = frame.loc[frame[gene_col].str.strip().str.upper().isin(gene_filter)]
        records = frame[[gene_col, *quantiles.values()]].to_dict(orient="records")

    result: dict[str, dict[str, float]] = {}
    for row in records:
        symbol = row.get(gene_col)
        if not isinstance(symbol, str) or not symbol.strip():
            continue
        gene = symbol.strip().upper()
        if gene_filter is not None and gene not in gene_filter:
            continue
        values = {q: _safe_float(row.get(column)) for q, column in quantiles.items()}
        finite = {q: value for q, value in values.items() if math.isfinite(value)}
        if finite:
            result[gene] = finite
    return result


def _lookup_key(row: Mapping[str, Any], *keys: str) -> str:
    for k in keys:
        val = str(row.get(k) or "").strip()
        if val:
            return val
    return ""


def harmonize_rna_expression(
    candidates: Sequence[Mapping[str, Any]],
    *,
    sample_id: str = "",
    gene_tpm_by_gene: Mapping[str, float] | None = None,
    ilmn_support: Mapping[str, tuple[int, int]] | None = None,
    lr_support: Mapping[str, int] | None = None,
    exacto_cpm: Mapping[str, float] | None = None,
    fusion_support: Mapping[str, int] | None = None,
    oncoref_quantiles: Mapping[str, Mapping[str, float]] | None = None,
    flagstat: FlagstatSummary | None = None,
    proteins_by_id: Mapping[str, str] | None = None,
    flank_length: int = 15,
) -> tuple[list[dict[str, Any]], RnaLibraryCalibration]:
    """Annotate candidate peptides with library-harmonized patient RNA and OncoRef expression.

    Combines short-read (``n_ilmn_alt_reads``, ``n_tot_reads``) with long-read / Exacto /
    fusion read support (``n_lr_alt_reads``, ``n_alt_reads``), computes ``rna_vaf`` and
    unified ``alt_tpm = tpm * rna_vaf`` (with Exacto CPM / long-read fusion rescue when
    short-read coverage is absent), attaches ``oncoref_p50``..``p90``, and calibrates
    ``median_reads_per_tpm`` across expressed loci.

    Parameters
    ----------
    candidates : Sequence[Mapping[str, Any]]
        Unfiltered candidate peptide records.
    sample_id : str, optional
        Patient/sample identifier.
    gene_tpm_by_gene : Mapping[str, float] or None, optional
        Optional external bulk gene TPM map keyed by gene symbol.
    ilmn_support : Mapping[str, tuple[int, int]] or None, optional
        Optional map of locus/peptide/gene key -> ``(n_ilmn_alt_reads, n_tot_reads)``.
    lr_support : Mapping[str, int] or None, optional
        Optional map of locus/peptide/gene key -> long-read (PacBio/ONT) alt supporting reads.
    exacto_cpm : Mapping[str, float] or None, optional
        Optional map of locus/peptide/gene key -> Exacto RNA CPM / TPM abundance.
    fusion_support : Mapping[str, int] or None, optional
        Optional map of locus/peptide/gene key -> fusion junction supporting read count.
    oncoref_quantiles : Mapping[str, Mapping[str, float]] or None, optional
        Optional OncoRef cohort quantiles keyed by upper-cased gene symbol.
    flagstat : FlagstatSummary or None, optional
        Optional ``samtools flagstat`` summary recording raw vs PCR-deduplicated pair counts.
    proteins_by_id : Mapping[str, str] or None, optional
        Optional source protein sequences to extend ``n_flank``/``c_flank`` to ``flank_length``.
    flank_length : int, optional
        Target flank length in amino acids when ``proteins_by_id`` is provided (default ``15``).

    Returns
    -------
    tuple[list[dict[str, Any]], RnaLibraryCalibration]
        ``(annotated_rows, calibration)``.
    """
    base_rows = (
        extend_peptide_flanks_from_proteins(candidates, proteins_by_id, flank_length=flank_length)
        if proteins_by_id
        else [dict(r) for r in candidates]
    )

    tpm_map = {k.strip().upper(): float(v) for k, v in (gene_tpm_by_gene or {}).items()}
    oncoref_map = {k.strip().upper(): dict(v) for k, v in (oncoref_quantiles or {}).items()}
    ilmn_map = dict(ilmn_support or {})
    lr_map = dict(lr_support or {})
    exacto_map = dict(exacto_cpm or {})
    fusion_map = dict(fusion_support or {})

    # First pass: collect raw read counts and gene TPMs for empirical calibration
    staged: list[dict[str, Any]] = []
    for row in base_rows:
        rec = dict(row)
        gene = _lookup_key(rec, "gene", "gene_symbol", "gene_name").upper()
        mut_id = _lookup_key(rec, "mutation_id", "variant", "variant_id", "source_variant")
        pep = _lookup_key(rec, "peptide").upper()
        lookup_keys = [k for k in (mut_id, pep, gene) if k]

        obsolete = {"any_alt_reads", "ilmn_alt_reads", "ilmn_tot_reads", "lr_alt_reads"}.intersection(rec)
        if obsolete:
            raise ValueError(f"Rename 0.6 RNA columns {sorted(obsolete)} to the 0.7 read counts before harmonizing")
        gene_tpm = _safe_float(rec.get("tpm"))
        if not math.isfinite(gene_tpm):
            gene_tpm = _safe_float(rec.get("gene_tpm"))
        rec.pop("gene_tpm", None)
        if not _is_finite_number(gene_tpm) and gene in tpm_map:
            gene_tpm = tpm_map[gene]
        if not _is_finite_number(gene_tpm) and "--" in gene:
            partner_tpms = [tpm_map[p] for p in gene.split("--") if p in tpm_map]
            if partner_tpms:
                gene_tpm = max(partner_tpms)

        ilmn_pair = next((ilmn_map[k] for k in lookup_keys if k in ilmn_map), (None, None))
        long_count = next((lr_map[k] for k in lookup_keys if k in lr_map), None)
        fusion_count = next((fusion_map[k] for k in lookup_keys if k in fusion_map), None)
        for column, supplied in (
            ("n_ilmn_alt_reads", ilmn_pair[0]),
            ("n_tot_reads", ilmn_pair[1]),
            ("n_lr_alt_reads", long_count),
            ("fusion_reads", fusion_count),
            ("n_alt_reads", None),
        ):
            raw = rec.get(column)
            if raw is None or str(raw).strip().lower() in {"", ".", "na", "nan", "none"}:
                raw = supplied
            if raw is None:
                rec[column] = None
                continue
            value = _safe_float(raw)
            if isinstance(raw, bool) or not math.isfinite(value) or value < 0 or value != int(value):
                raise ValueError(f"{column} must be a non-negative integer, got {raw!r}")
            rec[column] = int(value)

        counts = [rec[k] for k in ("n_ilmn_alt_reads", "n_lr_alt_reads", "fusion_reads") if rec[k] is not None]
        if counts:
            total = sum(counts)
            if rec["n_alt_reads"] is not None and rec["n_alt_reads"] != total:
                raise ValueError("n_alt_reads does not match the supplied modality counts")
            rec["n_alt_reads"] = total
        if rec["n_tot_reads"] and rec["n_ilmn_alt_reads"] is not None:
            rec["rna_vaf"] = rec["n_ilmn_alt_reads"] / rec["n_tot_reads"]
        else:
            rec["rna_vaf"] = _safe_float(rec.get("rna_vaf"))

        ex_cpm = _safe_float(rec.get("exacto_cpm"))
        for lk in lookup_keys:
            if lk in exacto_map and not _is_finite_number(ex_cpm):
                ex_cpm = float(exacto_map[lk])
                break

        rec["tpm"] = gene_tpm
        rec["exacto_cpm"] = ex_cpm

        # Attach OncoRef quantiles (with max across fusion partners if gene is A--B)
        q_entry = oncoref_map.get(gene)
        if q_entry is None and "--" in gene:
            partners = [oncoref_map[p] for p in gene.split("--") if p in oncoref_map]
            if partners:
                q_entry = {
                    q: max(p[q] for p in partners if q in p)
                    for q in VALID_ONCOREF_QUANTILES
                    if any(q in p for p in partners)
                }
        for q in VALID_ONCOREF_QUANTILES:
            existing_q = _safe_float(rec.get(f"oncoref_{q}"))
            if not _is_finite_number(existing_q) and q_entry is not None and q in q_entry:
                existing_q = float(q_entry[q])
            rec[f"oncoref_{q}"] = existing_q

        staged.append(rec)

    calibration = calibrate_rna_library(staged, sample_id=sample_id, flagstat=flagstat)
    rpt = calibration.median_reads_per_tpm if (_is_finite_number(calibration.median_reads_per_tpm) and calibration.median_reads_per_tpm > 0) else 10.0

    # Second pass: compute unified alt_tpm with LR/Exacto/fusion rescue when short-read coverage is absent
    for rec in staged:
        existing_alt_tpm = _safe_float(rec.get("alt_tpm"))
        if _is_finite_number(existing_alt_tpm):
            rec["alt_tpm"] = existing_alt_tpm
            continue

        gene_tpm = _safe_float(rec.get("tpm"))
        ilmn_alt = _safe_float(rec.get("n_ilmn_alt_reads"), 0.0)
        ilmn_tot = _safe_float(rec.get("n_tot_reads"), 0.0)
        lr_alt = _safe_float(rec.get("n_lr_alt_reads"), 0.0)
        fus_reads = _safe_float(rec.get("fusion_reads"), 0.0)
        ex_cpm = _safe_float(rec.get("exacto_cpm"))
        rna_vaf = _safe_float(rec.get("rna_vaf"))

        alt_tpm = math.nan
        if ilmn_tot > 0 and _is_finite_number(gene_tpm) and _is_finite_number(rna_vaf):
            alt_tpm = gene_tpm * rna_vaf
        elif ilmn_alt > 0:
            alt_tpm = ilmn_alt / rpt

        # Rescue long-read / Exacto / fusion abundance whenever short-read alt_tpm is absent or zero
        lr_or_fus_alt_tpm = math.nan
        if _is_finite_number(ex_cpm) and ex_cpm > 0:
            lr_or_fus_alt_tpm = ex_cpm
        elif (lr_alt + fus_reads) > 0:
            lr_or_fus_alt_tpm = (lr_alt + fus_reads) / rpt

        if _is_finite_number(lr_or_fus_alt_tpm):
            if not _is_finite_number(alt_tpm) or lr_or_fus_alt_tpm > alt_tpm:
                alt_tpm = lr_or_fus_alt_tpm

        if not _is_finite_number(alt_tpm) and (ilmn_tot > 0 or _is_finite_number(gene_tpm)):
            alt_tpm = 0.0

        rec["alt_tpm"] = alt_tpm

    return staged, calibration


def evaluate_rna_gate(
    row: Mapping[str, Any],
    preset: str = "patient_alt_tpm_025",
    *,
    min_alt_tpm: float = 0.25,
    min_gene_tpm: float = 5.0,
    oncoref_quantile: str = "p80",
    oncoref_min_tpm: float = 2.0,
) -> bool:
    """Evaluate a named library-harmonized RNA or OncoRef gate on a single candidate row.

    Parameters
    ----------
    row : Mapping[str, Any]
        Candidate peptide dictionary annotated by :func:`harmonize_rna_expression`.
    preset : str, optional
        One of ``none``, ``patient_alt_tpm_025``, ``patient_n_alt_reads_gt1``,
        ``patient_gene_tpm_5``, or ``oncoref_p80_2``.
    min_alt_tpm : float, optional
        Minimum ``alt_tpm`` threshold for ``patient_alt_tpm_025`` (default ``0.25``).
    min_gene_tpm : float, optional
        Minimum bulk ``tpm`` threshold for ``patient_gene_tpm_5`` (default ``5.0``).
    oncoref_quantile : str, optional
        OncoRef quantile column (``p50``, ``p60``, ``p80``, ``p90``; default ``p80``).
    oncoref_min_tpm : float, optional
        Minimum OncoRef quantile TPM threshold (default ``2.0``).

    Returns
    -------
    bool
        ``True`` if the candidate passes the requested RNA gate.
    """
    p = preset.strip().lower()
    if p not in RNA_FILTER_PRESETS:
        raise ValueError(f"Unsupported RNA filter preset {preset!r}; expected one of {RNA_FILTER_PRESETS}")
    if p == "none":
        return True
    if p == "patient_alt_tpm_025":
        val = _safe_float(row.get("alt_tpm"))
        return _is_finite_number(val) and val >= min_alt_tpm
    if p == "patient_n_alt_reads_gt1":
        val = _safe_float(row.get("n_alt_reads"))
        return _is_finite_number(val) and val > 1.0
    if p == "patient_gene_tpm_5":
        val = _safe_float(row.get("tpm"))
        return _is_finite_number(val) and val >= min_gene_tpm
    if p == "oncoref_p80_2":
        q = oncoref_quantile.strip().lower()
        if q not in VALID_ONCOREF_QUANTILES:
            raise ValueError(
                f"Unsupported oncoref_quantile {oncoref_quantile!r}; expected one of {VALID_ONCOREF_QUANTILES}"
            )
        val = _safe_float(row.get(f"oncoref_{q}"))
        return _is_finite_number(val) and val >= oncoref_min_tpm
    return False


def annotate_protein_synthesis(
    candidates: Sequence[Mapping[str, Any]],
    *,
    peptide_transcripts: Any,
    transcript_translation: Any,
    translation_units: str,
    transcript_tpm: Any = None,
) -> list[dict[str, Any]]:
    """Join Topiary's transcript-based estimates to candidates by peptide.

    Parameters
    ----------
    candidates : sequence of mappings
        Candidate rows. Measured ``protein_abundance`` is preserved.
    peptide_transcripts : mapping or pandas.DataFrame
        Peptide to transcript IDs, or a peptide/transcript_id table.
    transcript_translation : mapping or pandas.DataFrame
        Transcript estimates in the specified units.
    translation_units : str
        Explicit Topiary scale from ``TRANSLATION_UNITS``.
    transcript_tpm : mapping or pandas.DataFrame, optional
        Linear transcript TPM. A table can also supply transcript-level
        ``alt_tpm``. Without RNA, peptide TPM and synthesis remain missing.

    Returns
    -------
    list of dict
        Candidate rows in input order with peptide TPM, translation estimates,
        their units and either a calibrated or relative synthesis rate.
    """
    if translation_units not in TRANSLATION_UNITS:
        raise ValueError(f"Unsupported translation_units {translation_units!r}. Expected {TRANSLATION_UNITS}")
    if transcript_translation is None:
        raise ValueError("transcript_translation is required for protein synthesis annotation")
    topiary = importlib.import_module("topiary")
    if not hasattr(topiary, "predict_protein_synthesis_rate"):
        raise RuntimeError("Transcript translation requires topiary>=6.49.0")

    columns = getattr(transcript_tpm, "columns", ())
    estimates = topiary.predict_protein_synthesis_rate(
        peptide_transcripts,
        transcript_tpm=transcript_tpm,
        transcript_translation=transcript_translation,
        translation_units=translation_units,
        tpm_column="transcript_tpm" if "transcript_tpm" in columns else None,
    ).set_index("peptide")
    if "alt_tpm" in columns and "protein_synthesis_rate" in estimates:
        # Allele-specific synthesis needs transcript-resolved RNA, not bulk gene TPM.
        alternate = topiary.predict_protein_synthesis_rate(
            peptide_transcripts,
            transcript_tpm=transcript_tpm,
            transcript_translation=transcript_translation,
            translation_units=translation_units,
            tpm_column="alt_tpm",
        ).set_index("peptide")
        if not alternate.index.equals(estimates.index):
            raise ValueError("Topiary returned inconsistent peptide keys for allele-specific synthesis")
        estimates["alt_protein_synthesis_rate"] = alternate["protein_synthesis_rate"]

    if not estimates.index.is_unique:
        raise ValueError("Topiary returned multiple estimates for the same peptide")
    by_peptide = estimates.to_dict(orient="index")
    annotated: list[dict[str, Any]] = []
    for row in candidates:
        peptide = str(row["peptide"]).strip()
        if peptide not in by_peptide:
            raise ValueError(f"No transcript mapping for candidate peptide {peptide!r}")
        est_row = {str(k): v for k, v in by_peptide[peptide].items()}
        annotated.append({**dict(row), **est_row, "translation_units": translation_units})
    return annotated


def run_rna_harmonization(
    candidates_tsv: str | Path,
    output_dir: str | Path,
    *,
    sample_id: str = "",
    cancer_type: str = "",
    gene_tpm_tsv: str | Path | None = None,
    oncoref_tsv: str | Path | None = None,
    peptide_transcripts_tsv: str | Path | None = None,
    transcript_tpm_tsv: str | Path | None = None,
    transcript_translation_tsv: str | Path | None = None,
    translation_units: str | None = None,
    flagstat_path: str | Path | None = None,
    proteins_tsv: str | Path | None = None,
    flank_length: int = 15,
) -> tuple[Path, Path, RnaLibraryCalibration]:
    """Run CLI/Stage-4a library-harmonized RNA annotation and write TSV + calibration JSON.

    Parameters
    ----------
    candidates_tsv : str or Path
        Input candidate peptide TSV (plain or ``.gz``).
    output_dir : str or Path
        Output directory for ``<sample>_rna_harmonized.tsv`` and ``rna_library_calibration.json``.
    sample_id : str, optional
        Sample name prefix (defaults to input filename stem).
    cancer_type : str, optional
        Cancer type code for OncoRef reference RNA quantile lookup.
    gene_tpm_tsv : str or Path or None, optional
        Optional two-column (``gene``, ``tpm``/``gene_tpm``) expression table.
    oncoref_tsv : str or Path or None, optional
        Optional local OncoRef quantile TSV.
    peptide_transcripts_tsv : str or Path or None, optional
        Peptide and transcript_id pairs. Defaults to the candidate table.
    transcript_tpm_tsv : str or Path or None, optional
        Transcript TPM and optional alternate-allele TPM.
    transcript_translation_tsv : str or Path or None, optional
        Transcript estimates to aggregate with Topiary.
    translation_units : str or None, optional
        Required scale when providing transcript translation estimates.
    flagstat_path : str or Path or None, optional
        Optional ``samtools flagstat`` text output file.
    proteins_tsv : str or Path or None, optional
        Optional ``*_clean_proteins.tsv`` to extend ``n_flank``/``c_flank`` to ``flank_length``.
    flank_length : int, optional
        Target N/C flank length in amino acids (default ``15``).

    Returns
    -------
    tuple[Path, Path, RnaLibraryCalibration]
        ``(harmonized_tsv_path, calibration_json_path, calibration)``.
    """
    cand_path = Path(candidates_tsv)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    eff_sample = sample_id.strip() or cand_path.name.split(".")[0]

    rows = load_tsv_records(cand_path)
    gene_tpm_map: dict[str, float] = {}
    if gene_tpm_tsv is not None and Path(gene_tpm_tsv).is_file():
        for rec in load_tsv_records(gene_tpm_tsv):
            g = str(rec.get("gene") or rec.get("gene_symbol") or rec.get("gene_name") or "").strip().upper()
            v = _safe_float(rec.get("tpm", rec.get("gene_tpm")))
            if g and _is_finite_number(v):
                gene_tpm_map[g] = v

    proteins_map: dict[str, str] = {}
    if proteins_tsv is not None and Path(proteins_tsv).is_file():
        for rec in load_tsv_records(proteins_tsv):
            pid = str(rec.get("protein_id") or rec.get("id") or "").strip()
            seq = str(rec.get("sequence") or rec.get("protein_sequence") or "").strip()
            if pid and seq:
                proteins_map[pid] = seq

    flagstat_obj: FlagstatSummary | None = None
    if flagstat_path is not None and Path(flagstat_path).is_file():
        flagstat_obj = parse_samtools_flagstat(Path(flagstat_path).read_text(encoding="utf-8", errors="replace"))

    genes_present: set[str] = set()
    for row in rows:
        symbol = _lookup_key(row, "gene", "gene_symbol", "gene_name").upper()
        if symbol:
            genes_present.add(symbol)
            genes_present.update(symbol.split("--"))
    oncoref_q = load_oncoref_quantiles(cancer_type, genes=genes_present, table_path=oncoref_tsv)

    annotated, calibration = harmonize_rna_expression(
        rows,
        sample_id=eff_sample,
        gene_tpm_by_gene=gene_tpm_map or None,
        oncoref_quantiles=oncoref_q or None,
        flagstat=flagstat_obj,
        proteins_by_id=proteins_map or None,
        flank_length=flank_length,
    )

    if peptide_transcripts_tsv or transcript_tpm_tsv or transcript_translation_tsv or translation_units:
        if not transcript_translation_tsv or not translation_units:
            raise ValueError("Transcript annotation requires --transcript-translation and --translation-units")
        pd = importlib.import_module("pandas")
        annotated = annotate_protein_synthesis(
            annotated,
            peptide_transcripts=pd.read_csv(peptide_transcripts_tsv or cand_path, sep="\t", comment="#"),
            transcript_tpm=pd.read_csv(transcript_tpm_tsv, sep="\t", comment="#") if transcript_tpm_tsv else None,
            transcript_translation=pd.read_csv(transcript_translation_tsv, sep="\t", comment="#"),
            translation_units=translation_units,
        )
    out_tsv = write_tsv_records(annotated, out_root / f"{eff_sample}_rna_harmonized.tsv")
    cal_json = out_root / "rna_library_calibration.json"
    cal_json.write_text(json.dumps(calibration.to_dict(), indent=2) + "\n", encoding="utf-8")
    return out_tsv, cal_json, calibration
