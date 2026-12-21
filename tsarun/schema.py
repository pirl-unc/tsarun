"""Patient case, longitudinal sequencing, artifact, precomputed TSA, and experiment schemas for ``tsarun``.

All canonical normalizers (``normalize_timepoints``, ``normalize_sequencing``,
``classify_sequencing_modality``) intentionally match ``tsamerge.runs`` so that
every manifest emitted by ``tsarun`` round-trips cleanly into ``tsamerge merge --runs``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

_NAT_SORT_RE = re.compile(r"(\d+)")

_SEQ_ORDER: dict[str, int] = {"ILMN": 0, "PacBio": 1, "ONT": 2}
_SEQ_ALIASES: dict[str, str] = {
    "ilmn": "ILMN",
    "illumina": "ILMN",
    "sr": "ILMN",
    "short_read": "ILMN",
    "short-read": "ILMN",
    "pacbio": "PacBio",
    "pb": "PacBio",
    "hifi": "PacBio",
    "pacbio_hifi": "PacBio",
    "pacbio-hifi": "PacBio",
    "kinnex": "PacBio",
    "ont": "ONT",
    "nanopore": "ONT",
    "oxford_nanopore": "ONT",
    "oxford-nanopore": "ONT",
}

_ROLE_ALIASES: dict[str, str] = {
    "tumor_dna": "tumor_dna",
    "tumour_dna": "tumor_dna",
    "dna_tumor": "tumor_dna",
    "tumor": "tumor_dna",
    "normal_dna": "normal_dna",
    "dna_normal": "normal_dna",
    "normal": "normal_dna",
    "germline": "normal_dna",
    "tumor_rna": "tumor_rna",
    "tumour_rna": "tumor_rna",
    "rna_tumor": "tumor_rna",
    "rna": "tumor_rna",
    "normal_rna": "normal_rna",
    "rna_normal": "normal_rna",
}


def _natural_key(text: str) -> tuple[tuple[int, int | str], ...]:
    return tuple((0, int(tok)) if tok.isdigit() else (1, tok.lower()) for tok in _NAT_SORT_RE.split(text))


def _is_blank(val: object) -> bool:
    if val is None:
        return True
    s = str(val).strip()
    return not s or s == "-" or s.upper() == "NA"


def normalize_timepoints(raw: str | Iterable[str] | None) -> tuple[str, ...]:
    """Normalize timepoint spec(s) such as ``'T0'``, ``'T0+T1'``, or ``['T1', 'T0']`` -> ``('T0', 'T1')``."""
    if raw is None:
        return ()
    tokens: list[str] = []
    if isinstance(raw, str):
        if _is_blank(raw):
            return ()
        tokens.extend(p.strip() for p in re.split(r"[+,;]+", raw) if p.strip() and not _is_blank(p))
    else:
        for item in raw:
            if not _is_blank(item):
                for p in re.split(r"[+,;]+", str(item)):
                    if p.strip() and not _is_blank(p):
                        tokens.append(p.strip())
    dedup = list(dict.fromkeys(tokens))
    return tuple(sorted(dedup, key=_natural_key))


def normalize_sequencing(raw: str | Iterable[str] | None) -> tuple[str, ...]:
    """Normalize sequencing technology spec(s) into a canonical ordered tuple (e.g. ``('ILMN', 'PacBio')``)."""
    if raw is None:
        return ()
    raw_items: list[str] = []
    if isinstance(raw, str):
        if _is_blank(raw):
            return ()
        raw_items.extend(re.split(r"[+,;]+", raw))
    else:
        for item in raw:
            if not _is_blank(item):
                raw_items.extend(re.split(r"[+,;]+", str(item)))
    seen: set[str] = set()
    out: list[str] = []
    for item in raw_items:
        tok = re.sub(r"\s+", "_", item.strip())
        if not tok or _is_blank(tok):
            continue
        canon = _SEQ_ALIASES.get(tok.lower(), tok)
        if canon not in seen:
            seen.add(canon)
            out.append(canon)
    out.sort(key=lambda x: (_SEQ_ORDER.get(x, 99), x))
    return tuple(out)


def classify_sequencing_modality(sequencing: str | Iterable[str] | None) -> str:
    """Classify sequencing tuple into ``short_read``, ``long_read``, ``hybrid``, ``other``, or ``unspecified``."""
    techs = set(normalize_sequencing(sequencing))
    if not techs:
        return "unspecified"
    has_short = "ILMN" in techs
    has_long = bool(techs & {"PacBio", "ONT"})
    if has_short and has_long:
        return "hybrid"
    if techs == {"ILMN"}:
        return "short_read"
    if has_long and techs <= {"PacBio", "ONT"}:
        return "long_read"
    return "other"


def format_plus(items: Sequence[str]) -> str:
    return "+".join(items)


def _normalize_role(raw: str) -> str:
    key = re.sub(r"[\s-]+", "_", raw.strip().lower())
    return _ROLE_ALIASES.get(key, key)


def _normalize_alleles(raw: str | Iterable[str] | None) -> tuple[str, ...]:
    if raw is None:
        return ()
    items: list[str] = []
    if isinstance(raw, str):
        items.extend(tok.strip() for tok in re.split(r"[,;\s]+", raw) if tok.strip())
    else:
        for entry in raw:
            if entry is not None:
                for tok in re.split(r"[,;\s]+", str(entry)):
                    if tok.strip():
                        items.append(tok.strip())
    return tuple(dict.fromkeys(items))


def _str_tuple(raw: Any) -> tuple[str, ...]:
    if not raw:
        return ()
    if isinstance(raw, str):
        return tuple(tok.strip() for tok in raw.split(",") if tok.strip())
    return tuple(str(x).strip() for x in raw if str(x).strip())


def _int_tuple(raw: Any) -> tuple[int, ...]:
    if not raw:
        return ()
    if isinstance(raw, int):
        return (raw,)
    if isinstance(raw, str):
        return tuple(int(tok.strip()) for tok in re.split(r"[,\s]+", raw) if tok.strip())
    return tuple(int(x) for x in raw)


def _optional_float(raw: Any) -> float | None:
    if raw is None or str(raw).strip() == "":
        return None
    return float(raw)


def load_yaml_or_json(path: str | Path) -> dict[str, Any]:
    """Load a YAML or JSON mapping file."""
    p = Path(path)
    raw = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        data = json.loads(raw)
    else:
        data = yaml.safe_load(raw)
    if not isinstance(data, Mapping):
        raise ValueError(f"Expected a top-level mapping in {p}, got {type(data).__name__}")
    return dict(data)


@dataclass(frozen=True)
class SequencingDataset:
    """One raw or aligned sequencing input stream for a sample/timepoint."""

    sequencing: str  # ILMN, PacBio, ONT
    role: str  # tumor_dna, normal_dna, tumor_rna, normal_rna
    assay: str = ""  # WGS, WES, RNA, cDNA, dRNA, Kinnex
    reads_1: str = ""
    reads_2: str = ""
    bam: str = ""
    bai: str = ""
    cram: str = ""
    sample_label: str = ""
    metadata: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        seq_tuple = normalize_sequencing(self.sequencing)
        canon_seq = seq_tuple[0] if seq_tuple else self.sequencing.strip()
        object.__setattr__(self, "sequencing", canon_seq)
        object.__setattr__(self, "role", _normalize_role(self.role))
        if not self.assay:
            default_assay = "RNA" if "rna" in self.role else "WGS"
            object.__setattr__(self, "assay", default_assay)

    @property
    def primary_path(self) -> str:
        return self.bam or self.cram or self.reads_1

    @property
    def is_aligned(self) -> bool:
        return bool(self.bam or self.cram)

    @property
    def is_long_read(self) -> bool:
        return self.sequencing in {"PacBio", "ONT"}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SequencingDataset:
        meta = data.get("metadata")
        return cls(
            sequencing=str(data.get("sequencing") or data.get("tech") or data.get("platform") or ""),
            role=str(data.get("role") or data.get("type") or ""),
            assay=str(data.get("assay") or data.get("library") or ""),
            reads_1=str(data.get("reads_1") or data.get("fastq_1") or data.get("fastq") or ""),
            reads_2=str(data.get("reads_2") or data.get("fastq_2") or ""),
            bam=str(data.get("bam") or ""),
            bai=str(data.get("bai") or ""),
            cram=str(data.get("cram") or ""),
            sample_label=str(data.get("sample_label") or data.get("label") or ""),
            metadata={str(k): str(v) for k, v in meta.items()} if isinstance(meta, Mapping) else {},
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "sequencing": self.sequencing,
            "role": self.role,
            "assay": self.assay,
        }
        for key in ("reads_1", "reads_2", "bam", "bai", "cram", "sample_label"):
            val = getattr(self, key)
            if val:
                out[key] = val
        if self.metadata:
            out["metadata"] = dict(self.metadata)
        return out


@dataclass(frozen=True)
class MaterializedArtifacts:
    """Pre-materialized Stage-1/Stage-2 artifacts that can bypass or feed downstream stages."""

    genomics_pipeline: str = ""
    sequencing: tuple[str, ...] = ()
    somatic_vcf: str = ""
    germline_vcf: str = ""
    sv_vcf: str = ""
    sv_vcfs: tuple[str, ...] = ()
    tumor_rna_bam: str = ""
    normal_rna_bam: str = ""
    tumor_dna_bam: str = ""
    normal_dna_bam: str = ""
    cram_reference: str = ""
    fusions_tsv: str = ""
    splice_tsv: str = ""
    expression_tsv: str = ""
    hla_file: str = ""
    hla_alleles: tuple[str, ...] = ()
    vep_vcf: str = ""
    lens_report: str = ""
    exacto_tsv: str = ""
    pvacseq_tsv: str = ""
    metadata: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "sequencing", normalize_sequencing(self.sequencing))
        object.__setattr__(self, "hla_alleles", _normalize_alleles(self.hla_alleles))
        svs = list(self.sv_vcfs)
        if self.sv_vcf and self.sv_vcf not in svs:
            svs.insert(0, self.sv_vcf)
        object.__setattr__(self, "sv_vcfs", tuple(svs))
        if svs and not self.sv_vcf:
            object.__setattr__(self, "sv_vcf", svs[0])

    def as_artifact_map(self) -> dict[str, str]:
        mapping: dict[str, str] = {}
        for key in (
            "somatic_vcf",
            "germline_vcf",
            "sv_vcf",
            "tumor_rna_bam",
            "normal_rna_bam",
            "tumor_dna_bam",
            "normal_dna_bam",
            "cram_reference",
            "fusions_tsv",
            "splice_tsv",
            "expression_tsv",
            "hla_file",
            "vep_vcf",
            "lens_report",
            "exacto_tsv",
            "pvacseq_tsv",
        ):
            val = getattr(self, key)
            if val:
                mapping[key] = val
        if self.sv_vcfs:
            mapping["sv_vcfs"] = ";".join(self.sv_vcfs)
        return mapping

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MaterializedArtifacts:
        meta = data.get("metadata")
        return cls(
            genomics_pipeline=str(data.get("genomics_pipeline") or data.get("genomics") or ""),
            sequencing=normalize_sequencing(data.get("sequencing")),
            somatic_vcf=str(data.get("somatic_vcf") or ""),
            germline_vcf=str(data.get("germline_vcf") or ""),
            sv_vcf=str(data.get("sv_vcf") or ""),
            sv_vcfs=_str_tuple(data.get("sv_vcfs")),
            tumor_rna_bam=str(data.get("tumor_rna_bam") or data.get("rna_bam") or ""),
            normal_rna_bam=str(data.get("normal_rna_bam") or ""),
            tumor_dna_bam=str(data.get("tumor_dna_bam") or ""),
            normal_dna_bam=str(data.get("normal_dna_bam") or ""),
            cram_reference=str(data.get("cram_reference") or ""),
            fusions_tsv=str(data.get("fusions_tsv") or data.get("fusions") or ""),
            splice_tsv=str(data.get("splice_tsv") or ""),
            expression_tsv=str(data.get("expression_tsv") or ""),
            hla_file=str(data.get("hla_file") or ""),
            hla_alleles=_normalize_alleles(data.get("hla_alleles")),
            vep_vcf=str(data.get("vep_vcf") or ""),
            lens_report=str(data.get("lens_report") or ""),
            exacto_tsv=str(data.get("exacto_tsv") or ""),
            pvacseq_tsv=str(data.get("pvacseq_tsv") or ""),
            metadata={str(k): str(v) for k, v in meta.items()} if isinstance(meta, Mapping) else {},
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.genomics_pipeline:
            out["genomics_pipeline"] = self.genomics_pipeline
        if self.sequencing:
            out["sequencing"] = list(self.sequencing)
        out.update(self.as_artifact_map())
        if self.sv_vcfs:
            out["sv_vcfs"] = list(self.sv_vcfs)
        if self.hla_alleles:
            out["hla_alleles"] = list(self.hla_alleles)
        if self.metadata:
            out["metadata"] = dict(self.metadata)
        return out


@dataclass(frozen=True)
class PrecomputedTSARun:
    """An already-materialized external TSA pipeline output imported directly into the run plan & ``tsamerge``."""

    run_id: str
    format: str
    file: str
    timepoints: tuple[str, ...] = ("T0",)
    sequencing: tuple[str, ...] = ()
    genomics: str = ""
    orf_method: str = ""
    epitope_method: str = ""
    metadata_file: str = ""
    cancer_type: str = ""
    expression_source: str = ""
    min_rna_depth: float | None = None
    min_rna_vaf: float | None = None
    include_unfiltered: bool | None = None
    metadata: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "timepoints", normalize_timepoints(self.timepoints) or ("T0",))
        object.__setattr__(self, "sequencing", normalize_sequencing(self.sequencing))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PrecomputedTSARun:
        run_id = str(data.get("run_id") or "").strip()
        fmt = str(data.get("format") or "").strip()
        fpath = str(data.get("file") or "").strip()
        if not run_id or not fmt or not fpath:
            raise ValueError("PrecomputedTSARun requires non-empty 'run_id', 'format', and 'file'")
        meta = data.get("metadata")
        inc_raw = data.get("include_unfiltered")
        return cls(
            run_id=run_id,
            format=fmt,
            file=fpath,
            timepoints=normalize_timepoints(data.get("timepoints") or data.get("timepoint") or ("T0",)),
            sequencing=normalize_sequencing(data.get("sequencing")),
            genomics=str(data.get("genomics") or ""),
            orf_method=str(data.get("orf_method") or ""),
            epitope_method=str(data.get("epitope_method") or ""),
            metadata_file=str(data.get("metadata_file") or ""),
            cancer_type=str(data.get("cancer_type") or ""),
            expression_source=str(data.get("expression_source") or ""),
            min_rna_depth=_optional_float(data.get("min_rna_depth")),
            min_rna_vaf=_optional_float(data.get("min_rna_vaf")),
            include_unfiltered=bool(inc_raw) if inc_raw is not None else None,
            metadata={str(k): str(v) for k, v in meta.items()} if isinstance(meta, Mapping) else {},
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "run_id": self.run_id,
            "format": self.format,
            "file": self.file,
            "timepoints": list(self.timepoints),
            "sequencing": list(self.sequencing),
            "genomics": self.genomics,
            "orf_method": self.orf_method,
            "epitope_method": self.epitope_method,
        }
        if self.metadata_file:
            out["metadata_file"] = self.metadata_file
        if self.cancer_type:
            out["cancer_type"] = self.cancer_type
        if self.expression_source:
            out["expression_source"] = self.expression_source
        if self.min_rna_depth is not None:
            out["min_rna_depth"] = self.min_rna_depth
        if self.min_rna_vaf is not None:
            out["min_rna_vaf"] = self.min_rna_vaf
        if self.include_unfiltered is not None:
            out["include_unfiltered"] = self.include_unfiltered
        if self.metadata:
            out["metadata"] = dict(self.metadata)
        return out


@dataclass(frozen=True)
class TimepointData:
    """All sequencing datasets and optional pre-materialized artifacts for a single timepoint."""

    timepoint: str
    sample_name: str = ""
    datasets: tuple[SequencingDataset, ...] = ()
    artifacts: tuple[MaterializedArtifacts, ...] = ()

    def available_sequencing(self, role: str | None = None) -> tuple[str, ...]:
        techs: list[str] = []
        norm_role = _normalize_role(role) if role else None
        for ds in self.datasets:
            if norm_role is None or ds.role == norm_role:
                techs.append(ds.sequencing)
        if norm_role is None:
            for art in self.artifacts:
                techs.extend(art.sequencing)
        return normalize_sequencing(techs)

    def datasets_for(
        self,
        role: str,
        sequencing: Sequence[str] | None = None,
    ) -> list[SequencingDataset]:
        want_role = _normalize_role(role)
        want_seq = set(normalize_sequencing(sequencing)) if sequencing else None
        return [
            ds
            for ds in self.datasets
            if ds.role == want_role and (want_seq is None or ds.sequencing in want_seq)
        ]

    @classmethod
    def from_dict(cls, timepoint: str, data: Mapping[str, Any], default_sample: str = "") -> TimepointData:
        raw_ds = data.get("datasets") or ()
        raw_art = data.get("artifacts") or ()
        if isinstance(raw_art, Mapping):
            raw_art = [raw_art]
        return cls(
            timepoint=timepoint,
            sample_name=str(data.get("sample_name") or data.get("sample") or f"{default_sample}_{timepoint}".strip("_")),
            datasets=tuple(SequencingDataset.from_dict(d) for d in raw_ds if isinstance(d, Mapping)),
            artifacts=tuple(MaterializedArtifacts.from_dict(a) for a in raw_art if isinstance(a, Mapping)),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"sample_name": self.sample_name}
        if self.datasets:
            out["datasets"] = [d.to_dict() for d in self.datasets]
        if self.artifacts:
            out["artifacts"] = [a.to_dict() for a in self.artifacts]
        return out


@dataclass(frozen=True)
class PatientCase:
    """Complete multi-timepoint, multi-modality patient/case manifest."""

    sample_id: str
    cancer_type: str = ""
    genome: str = "GRCh38"
    genome_fasta: str = ""
    annotation_gtf: str = ""
    cram_reference: str = ""
    ensembl_release: int = 115
    ensembl_releases: tuple[int, ...] = ()
    hla_alleles: tuple[str, ...] = ()
    germline_vcf: str = ""
    germline_sv_vcf: str = ""
    germline_cache_fasta: str = ""
    netmhcpan_bin: str = ""
    score_cache: str = ""
    normal_datasets: tuple[SequencingDataset, ...] = ()
    timepoints: dict[str, TimepointData] = field(default_factory=dict)
    joint_artifacts: dict[tuple[str, ...], tuple[MaterializedArtifacts, ...]] = field(default_factory=dict)
    precomputed_tsa: tuple[PrecomputedTSARun, ...] = ()
    metadata: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "hla_alleles", _normalize_alleles(self.hla_alleles))
        if not self.ensembl_releases:
            object.__setattr__(self, "ensembl_releases", (self.ensembl_release,))

    def sorted_timepoints(self) -> tuple[str, ...]:
        return normalize_timepoints(self.timepoints.keys())

    def datasets_for(
        self,
        timepoints: Sequence[str],
        role: str,
        sequencing: Sequence[str] | None = None,
    ) -> list[SequencingDataset]:
        want_role = _normalize_role(role)
        want_seq = set(normalize_sequencing(sequencing)) if sequencing else None
        out: list[SequencingDataset] = []
        for tp in normalize_timepoints(timepoints):
            tp_data = self.timepoints.get(tp)
            if tp_data is not None:
                out.extend(tp_data.datasets_for(want_role, sequencing))
        if want_role == "normal_dna" and not out:
            out.extend(
                ds
                for ds in self.normal_datasets
                if ds.role == "normal_dna" and (want_seq is None or ds.sequencing in want_seq)
            )
        return out

    def available_sequencing_for(self, timepoints: Sequence[str]) -> tuple[str, ...]:
        techs: list[str] = []
        for tp in normalize_timepoints(timepoints):
            tp_data = self.timepoints.get(tp)
            if tp_data is not None:
                techs.extend(tp_data.available_sequencing())
        return normalize_sequencing(techs)

    def find_materialized_artifacts(
        self,
        timepoints: Sequence[str],
        sequencing: Sequence[str],
        genomics_pipeline: str = "",
    ) -> MaterializedArtifacts | None:
        tps = normalize_timepoints(timepoints)
        seq = normalize_sequencing(sequencing)
        want_gen = genomics_pipeline.strip().lower()
        candidates: list[MaterializedArtifacts] = []
        if len(tps) == 1 and tps[0] in self.timepoints:
            candidates.extend(self.timepoints[tps[0]].artifacts)
        elif tps in self.joint_artifacts:
            candidates.extend(self.joint_artifacts[tps])
        for art in candidates:
            if art.sequencing and seq and art.sequencing != seq:
                continue
            if want_gen and art.genomics_pipeline and art.genomics_pipeline.lower() != want_gen:
                continue
            return art
        # Fallback: match artifact with empty sequencing or subset sequencing when genomics matches
        if want_gen:
            for art in candidates:
                if art.genomics_pipeline and art.genomics_pipeline.lower() == want_gen and (
                    not art.sequencing or set(art.sequencing) <= set(seq)
                ):
                    return art
        return None

    def all_referenced_input_paths(self) -> list[tuple[str, str]]:
        """Return ``(label, path)`` pairs for all declared input files (for preflight QC)."""
        refs: list[tuple[str, str]] = []
        for label, val in (
            ("genome_fasta", self.genome_fasta),
            ("annotation_gtf", self.annotation_gtf),
            ("cram_reference", self.cram_reference),
            ("germline_vcf", self.germline_vcf),
            ("germline_sv_vcf", self.germline_sv_vcf),
            ("germline_cache_fasta", self.germline_cache_fasta),
        ):
            if val:
                refs.append((label, val))
        for ds in self.normal_datasets:
            for k in ("reads_1", "reads_2", "bam", "bai", "cram"):
                v = getattr(ds, k)
                if v:
                    refs.append((f"normal:{ds.sequencing}:{k}", v))
        for tp, tp_data in self.timepoints.items():
            for ds in tp_data.datasets:
                for k in ("reads_1", "reads_2", "bam", "bai", "cram"):
                    v = getattr(ds, k)
                    if v:
                        refs.append((f"{tp}:{ds.role}:{ds.sequencing}:{k}", v))
            for art in tp_data.artifacts:
                for k, v in art.as_artifact_map().items():
                    if k == "sv_vcfs":
                        for svp in v.split(";"):
                            if svp:
                                refs.append((f"{tp}:artifact:sv_vcf", svp))
                    elif v:
                        refs.append((f"{tp}:artifact:{k}", v))
        for pre in self.precomputed_tsa:
            refs.append((f"precomputed_tsa:{pre.run_id}:file", pre.file))
            if pre.metadata_file:
                refs.append((f"precomputed_tsa:{pre.run_id}:metadata_file", pre.metadata_file))
        return refs

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PatientCase:
        sample_id = str(data.get("sample_id") or data.get("patient_id") or data.get("case_id") or "").strip()
        if not sample_id:
            raise ValueError("PatientCase requires a non-empty 'sample_id' (or 'patient_id')")

        normal_raw = data.get("normal_datasets") or data.get("normal") or ()
        if isinstance(normal_raw, Mapping):
            normal_raw = [normal_raw]
        normal_ds: list[SequencingDataset] = []
        for item in normal_raw:
            if isinstance(item, Mapping):
                patched = dict(item)
                patched.setdefault("role", "normal_dna")
                normal_ds.append(SequencingDataset.from_dict(patched))

        tp_map: dict[str, TimepointData] = {}
        raw_tps = data.get("timepoints")
        if isinstance(raw_tps, Mapping):
            for tp_key, tp_val in raw_tps.items():
                if isinstance(tp_val, Mapping):
                    tp_map[str(tp_key)] = TimepointData.from_dict(str(tp_key), tp_val, default_sample=sample_id)
        elif data.get("datasets") or data.get("artifacts"):
            tp_name = str(data.get("timepoint") or "T0")
            tp_map[tp_name] = TimepointData.from_dict(tp_name, data, default_sample=sample_id)

        joint_map: dict[tuple[str, ...], tuple[MaterializedArtifacts, ...]] = {}
        raw_joint = data.get("joint_artifacts")
        if isinstance(raw_joint, Mapping):
            for k, v in raw_joint.items():
                key = normalize_timepoints(str(k))
                items = [v] if isinstance(v, Mapping) else (list(v) if isinstance(v, list) else [])
                joint_map[key] = tuple(MaterializedArtifacts.from_dict(a) for a in items if isinstance(a, Mapping))

        raw_pre_tsa = data.get("precomputed_tsa") or ()
        pre_tsa = tuple(PrecomputedTSARun.from_dict(p) for p in raw_pre_tsa if isinstance(p, Mapping))

        ens_rel = int(data.get("ensembl_release") or 115)
        ens_rels = _int_tuple(data.get("ensembl_releases")) or (ens_rel,)

        meta = data.get("metadata")
        return cls(
            sample_id=sample_id,
            cancer_type=str(data.get("cancer_type") or ""),
            genome=str(data.get("genome") or "GRCh38"),
            genome_fasta=str(data.get("genome_fasta") or ""),
            annotation_gtf=str(data.get("annotation_gtf") or ""),
            cram_reference=str(data.get("cram_reference") or ""),
            ensembl_release=ens_rel,
            ensembl_releases=ens_rels,
            hla_alleles=_normalize_alleles(data.get("hla_alleles") or data.get("hla")),
            germline_vcf=str(data.get("germline_vcf") or ""),
            germline_sv_vcf=str(data.get("germline_sv_vcf") or ""),
            germline_cache_fasta=str(data.get("germline_cache_fasta") or ""),
            netmhcpan_bin=str(data.get("netmhcpan_bin") or ""),
            score_cache=str(data.get("score_cache") or ""),
            normal_datasets=tuple(normal_ds),
            timepoints=tp_map,
            joint_artifacts=joint_map,
            precomputed_tsa=pre_tsa,
            metadata={str(k): str(v) for k, v in meta.items()} if isinstance(meta, Mapping) else {},
        )

    @classmethod
    def from_file(cls, path: str | Path) -> PatientCase:
        return cls.from_dict(load_yaml_or_json(path))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "sample_id": self.sample_id,
            "genome": self.genome,
            "ensembl_release": self.ensembl_release,
            "ensembl_releases": list(self.ensembl_releases),
        }
        for k in (
            "cancer_type",
            "genome_fasta",
            "annotation_gtf",
            "cram_reference",
            "germline_vcf",
            "germline_sv_vcf",
            "germline_cache_fasta",
            "netmhcpan_bin",
            "score_cache",
        ):
            val = getattr(self, k)
            if val:
                out[k] = val
        if self.hla_alleles:
            out["hla_alleles"] = list(self.hla_alleles)
        if self.normal_datasets:
            out["normal_datasets"] = [d.to_dict() for d in self.normal_datasets]
        if self.timepoints:
            out["timepoints"] = {k: v.to_dict() for k, v in self.timepoints.items()}
        if self.joint_artifacts:
            out["joint_artifacts"] = {
                format_plus(k): [a.to_dict() for a in v] for k, v in self.joint_artifacts.items()
            }
        if self.precomputed_tsa:
            out["precomputed_tsa"] = [p.to_dict() for p in self.precomputed_tsa]
        if self.metadata:
            out["metadata"] = dict(self.metadata)
        return out


@dataclass(frozen=True)
class TrackSpec:
    """Explicit single TSA track wiring Stage 1 (genomics) -> Stage 2 (ORF) -> Stage 3 (epitope)."""

    genomics: str = ""
    orf_method: str = ""
    epitope_method: str = ""
    timepoints: tuple[str, ...] = ()
    sequencing: tuple[str, ...] = ()
    run_id: str = ""
    mhc_predictor: str = "mhcflurry"
    cancer_type: str = ""
    profile: str = ""
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "timepoints", normalize_timepoints(self.timepoints))
        object.__setattr__(self, "sequencing", normalize_sequencing(self.sequencing))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TrackSpec:
        params = data.get("params")
        return cls(
            genomics=str(data.get("genomics") or data.get("pipeline") or ""),
            orf_method=str(data.get("orf_method") or data.get("orf") or ""),
            epitope_method=str(data.get("epitope_method") or data.get("epitope") or ""),
            timepoints=normalize_timepoints(data.get("timepoints") or data.get("timepoint")),
            sequencing=normalize_sequencing(data.get("sequencing")),
            run_id=str(data.get("run_id") or ""),
            mhc_predictor=str(data.get("mhc_predictor") or "mhcflurry"),
            cancer_type=str(data.get("cancer_type") or ""),
            profile=str(data.get("profile") or ""),
            params=dict(params) if isinstance(params, Mapping) else {},
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.run_id:
            out["run_id"] = self.run_id
        if self.timepoints:
            out["timepoints"] = list(self.timepoints)
        if self.sequencing:
            out["sequencing"] = list(self.sequencing)
        if self.genomics:
            out["genomics"] = self.genomics
        if self.orf_method:
            out["orf_method"] = self.orf_method
        if self.epitope_method:
            out["epitope_method"] = self.epitope_method
        if self.mhc_predictor:
            out["mhc_predictor"] = self.mhc_predictor
        if self.cancer_type:
            out["cancer_type"] = self.cancer_type
        if self.profile:
            out["profile"] = self.profile
        if self.params:
            out["params"] = dict(self.params)
        return out


@dataclass(frozen=True)
class ExperimentSpec:
    """Declarative multi-pipeline experiment plan (matrix expansion, explicit tracks, budget & schedule controls)."""

    name: str = "default"
    timepoint_groups: tuple[tuple[str, ...], ...] = ()
    sequencing_groups: tuple[tuple[str, ...], ...] = ()
    genomics: tuple[str, ...] = ()
    orf_methods: tuple[str, ...] = ()
    epitope_methods: tuple[str, ...] = ()
    native_tsa_pipelines: tuple[str, ...] = ()
    rescore_native_with_topiary: bool = False
    include_precomputed_tsa: bool = True
    tracks: tuple[TrackSpec, ...] = ()
    mhc_predictor: str = "mhcflurry"
    profile: str = "singularity"
    compute_target: str = "local"
    max_parallel: int = 2
    budget_usd: float | None = None
    continue_on_error: bool = True
    allow_partial_merge: bool = False
    run_tsamerge: bool = True
    tsamerge_preset: str = "mutant-only"
    tsamerge_wt_action: str = "filter"
    tsamerge_il_indistinguishable: bool = True
    tsamerge_germline_action: str = "mark"
    tsamerge_score_mhcflurry: bool = True
    tsamerge_score_netmhcpan: bool = False
    tsamerge_selection_mode: str = "union"
    tsamerge_pdf_report: bool = True
    tsamerge_extra_args: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExperimentSpec:
        def _groups(raw: Any, norm_fn: Any) -> tuple[tuple[str, ...], ...]:
            if not raw:
                return ()
            out: list[tuple[str, ...]] = []
            for item in raw:
                normed = norm_fn(item)
                if normed:
                    out.append(normed)
            return tuple(out)

        raw_matrix = data.get("matrix")
        matrix: Mapping[str, Any] = raw_matrix if isinstance(raw_matrix, Mapping) else data
        raw_tracks = data.get("tracks") or ()
        raw_compute = data.get("compute")
        compute: Mapping[str, Any] = raw_compute if isinstance(raw_compute, Mapping) else data
        raw_merge = data.get("tsamerge")
        merge_cfg: Mapping[str, Any] = raw_merge if isinstance(raw_merge, Mapping) else data

        return cls(
            name=str(data.get("name") or "default"),
            timepoint_groups=_groups(matrix.get("timepoint_groups") or matrix.get("timepoints"), normalize_timepoints),
            sequencing_groups=_groups(matrix.get("sequencing_groups") or matrix.get("sequencing"), normalize_sequencing),
            genomics=_str_tuple(matrix.get("genomics")),
            orf_methods=_str_tuple(matrix.get("orf_methods") or matrix.get("orf")),
            epitope_methods=_str_tuple(matrix.get("epitope_methods") or matrix.get("epitope")),
            native_tsa_pipelines=_str_tuple(
                matrix.get("native_tsa_pipelines") or matrix.get("native_tsa") or matrix.get("end_to_end")
            ),
            rescore_native_with_topiary=bool(matrix.get("rescore_native_with_topiary", False)),
            include_precomputed_tsa=bool(data.get("include_precomputed_tsa", True)),
            tracks=tuple(TrackSpec.from_dict(t) for t in raw_tracks if isinstance(t, Mapping)),
            mhc_predictor=str(data.get("mhc_predictor") or "mhcflurry"),
            profile=str(data.get("profile") or "singularity"),
            compute_target=str(compute.get("target") or compute.get("compute_target") or "local"),
            max_parallel=max(1, int(compute.get("max_parallel") or 2)),
            budget_usd=_optional_float(compute.get("budget_usd")),
            continue_on_error=bool(compute.get("continue_on_error", True)),
            allow_partial_merge=bool(compute.get("allow_partial_merge", False)),
            run_tsamerge=bool(data.get("run_tsamerge", True)),
            tsamerge_preset=str(merge_cfg.get("preset") or data.get("tsamerge_preset") or "mutant-only"),
            tsamerge_wt_action=str(merge_cfg.get("wt_action") or data.get("tsamerge_wt_action") or "filter"),
            tsamerge_il_indistinguishable=bool(
                merge_cfg.get("il_indistinguishable", data.get("tsamerge_il_indistinguishable", True))
            ),
            tsamerge_germline_action=str(
                merge_cfg.get("germline_action") or data.get("tsamerge_germline_action") or "mark"
            ),
            tsamerge_score_mhcflurry=bool(
                merge_cfg.get("score_mhcflurry", data.get("tsamerge_score_mhcflurry", True))
            ),
            tsamerge_score_netmhcpan=bool(
                merge_cfg.get("score_netmhcpan", data.get("tsamerge_score_netmhcpan", False))
            ),
            tsamerge_selection_mode=str(
                merge_cfg.get("selection_mode") or data.get("tsamerge_selection_mode") or "union"
            ),
            tsamerge_pdf_report=bool(merge_cfg.get("pdf_report", data.get("tsamerge_pdf_report", True))),
            tsamerge_extra_args=_str_tuple(merge_cfg.get("extra_args") or data.get("tsamerge_extra_args")),
        )

    @classmethod
    def from_file(cls, path: str | Path) -> ExperimentSpec:
        return cls.from_dict(load_yaml_or_json(path))
