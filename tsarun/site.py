"""Unified execution site profiles (``gcp.yaml``, ``longleaf.yaml``, ``local.yaml``),
cloud engine config emitters, controller-vs-worker dispatch classification, and GCS staging.
"""

from __future__ import annotations

import importlib
import json
import logging
import re
import shlex
import shutil
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .schema import PatientCase, load_yaml_or_json

logger = logging.getLogger(__name__)

VALID_SITE_PROVIDERS: tuple[str, ...] = (
    "local",
    "slurm",
    "gcp",
    "aws",
    "brev",
    "modal",
    "colab",
    "ssh",
)

VALID_RUNPLZ_TARGETS: tuple[str, ...] = (
    "local",
    "slurm",
    "gcp",
    "aws",
    "brev",
    "modal",
    "colab",
    "ssh",
)

VALID_EXECUTION_SCOPES: tuple[str, ...] = ("controller", "worker")
VALID_NEXTFLOW_EXECUTORS: tuple[str, ...] = ("local", "slurm", "google-batch")
VALID_WDL_EXECUTORS: tuple[str, ...] = ("miniwdl", "cromwell-local", "cromwell-gcpbatch")
VALID_SNAKEMAKE_EXECUTORS: tuple[str, ...] = ("local", "slurm", "googlebatch")
VALID_CWL_RUNNERS: tuple[str, ...] = ("cwltool", "toil-cwl-runner")

DEFAULT_EXPERIMENTS_BUCKET: str = "gs://tsamerge-experiments-us-east1"
DEFAULT_GCP_RUNNER_IMAGE: str = "ghcr.io/pirl-unc/tsarun-runner:latest"
DEFAULT_GCP_CPU_IMAGE_FAMILY: str = "ubuntu-2404-lts-amd64"
DEFAULT_GCP_CPU_IMAGE_PROJECT: str = "ubuntu-os-cloud"
DEFAULT_GCP_GPU_IMAGE_FAMILY: str = "ubuntu-accelerator-2404-amd64-with-nvidia-595"
DEFAULT_GCP_GPU_IMAGE_PROJECT: str = "ubuntu-os-accelerator-images"

EXPERIMENT_FOLDER_RE = re.compile(
    r"^(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})-"
    r"(?P<hour>\d{2})h(?P<minute>\d{2})m(?P<second>\d{2})s-"
    r"(?P<slug>[a-z0-9][a-z0-9-]*)$"
)

GCloudRunner = Callable[[Sequence[str]], str]

_INDEX_SUFFIX_CANDIDATES: dict[str, tuple[str, ...]] = {
    ".bam": (".bai",),
    ".cram": (".crai",),
    ".vcf.gz": (".tbi", ".csi"),
    ".bcf": (".csi",),
    ".fa": (".fai",),
    ".fasta": (".fai",),
    ".fa.gz": (".fai", ".gzi"),
    ".fasta.gz": (".fai", ".gzi"),
}


def is_gcs_uri(path: str) -> bool:
    """Return ``True`` when ``path`` is a Google Cloud Storage (``gs://``) URI.

    Parameters
    ----------
    path : str
        Local filesystem path or remote URI.

    Returns
    -------
    bool
        ``True`` if ``path`` begins with ``gs://``.
    """
    return str(path or "").strip().lower().startswith("gs://")


def normalize_gcs_prefix(uri: str) -> str:
    """Normalize and validate a ``gs://bucket[/prefix]`` URI without trailing slash.

    Parameters
    ----------
    uri : str
        Raw GCS bucket or prefix URI.

    Returns
    -------
    str
        Normalized URI with trailing slashes removed, or ``""`` if blank.
    """
    cleaned = str(uri or "").strip().rstrip("/")
    if not cleaned:
        return ""
    if not cleaned.lower().startswith("gs://") or len(cleaned) <= 5:
        raise ValueError(f"Expected a gs://bucket[/prefix] URI, got {uri!r}")
    return cleaned


def parse_gcs_bucket_root(uri: str) -> str:
    """Return the top-level ``gs://<bucket>`` URI for any GCS bucket or prefix URI.

    Parameters
    ----------
    uri : str
        GCS URI (e.g. ``"gs://tsamerge-experiments-us-east1/foo/bar"``).

    Returns
    -------
    str
        Root bucket URI (e.g. ``"gs://tsamerge-experiments-us-east1"``).
    """
    cleaned = normalize_gcs_prefix(uri)
    if not cleaned:
        raise ValueError("GCS URI must be non-empty")
    bucket_name = cleaned[5:].split("/", 1)[0]
    if not bucket_name:
        raise ValueError(f"Invalid GCS URI: {uri!r}")
    return f"gs://{bucket_name}"


def format_experiment_folder(
    sample_id: str,
    experiment_name: str,
    *,
    timestamp: datetime | None = None,
    experiment_folder: str = "",
) -> str:
    """Format a UTC-timestamped folder name ``YYYY-MM-DD-HHhMMmSSs-<sample>-<experiment>``.

    Reuses ``tsamerge.experiments.format_experiment_folder`` when installed.
    If ``experiment_folder`` or ``experiment_name`` already carries a valid
    ``YYYY-MM-DD-HHhMMmSSs-<slug>`` prefix (for resuming a prior cloud run),
    it is preserved verbatim without double-stamping.

    Parameters
    ----------
    sample_id : str
        Sample or patient identifier (e.g. ``"COLO829"``).
    experiment_name : str
        Experiment name (e.g. ``"gcp_smoke"``).
    timestamp : datetime or None
        Optional timestamp (converted to UTC if timezone-aware, or assumed UTC).
        Defaults to current UTC time.
    experiment_folder : str
        Optional explicit folder override (already timestamped or bare slug).

    Returns
    -------
    str
        Canonical UTC-timestamped folder name.
    """
    explicit = (experiment_folder or "").strip().strip("/")
    if explicit:
        if EXPERIMENT_FOLDER_RE.match(explicit):
            return explicit
        raw_label = explicit
    else:
        exp_clean = (experiment_name or "").strip().strip("/")
        if EXPERIMENT_FOLDER_RE.match(exp_clean):
            return exp_clean
        parts = [p.strip() for p in (sample_id, exp_clean) if p and p.strip()]
        raw_label = "-".join(parts) or "tsarun"

    try:
        tsamerge_exp = importlib.import_module("tsamerge.experiments")
        return str(tsamerge_exp.format_experiment_folder(raw_label, timestamp=timestamp))
    except ImportError:
        ts = timestamp if timestamp is not None else datetime.now(timezone.utc)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        else:
            ts = ts.astimezone(timezone.utc)
        slug = re.sub(r"[^a-z0-9]+", "-", raw_label.lower()).strip("-")
        slug = re.sub(r"-{2,}", "-", slug) or "tsarun"
        return ts.strftime("%Y-%m-%d-%Hh%Mm%Ss") + f"-{slug}"


def infer_gcp_region_from_zone(zone: str) -> str:
    """Derive a GCP region name (e.g. ``us-east1``) from a zone (e.g. ``us-east1-b``).

    Parameters
    ----------
    zone : str
        GCE zone string.

    Returns
    -------
    str
        Region prefix, or ``""`` when ``zone`` is empty.
    """
    z = zone.strip()
    if not z:
        return ""
    parts = z.rsplit("-", 1)
    if len(parts) == 2 and len(parts[1]) == 1 and parts[1].isalpha():
        return parts[0]
    return z


@dataclass(frozen=True)
class SiteReferences:
    """Shared read-only reference caches declared in a site profile.

    Attributes
    ----------
    grch38_fasta : str
        GRCh38 reference genome FASTA path or ``gs://`` URI.
    grch38_gtf : str
        GRCh38 GENCODE/Ensembl GTF annotation path or URI.
    vep_cache : str
        Ensembl VEP cache directory or GCS prefix.
    hmf_bundle : str
        Hartwig Medical Foundation reference bundle path/URI (for ``nf-core/oncoanalyser``).
    lens_refs : str
        LENS/RAFT reference directory or GCS prefix.
    star_index : str
        STAR genome index directory or GCS prefix.
    ensembl_cache : str
        PyEnsembl / Ensembl release cache directory or GCS prefix.
    proteome_fasta : str
        Reference proteome translations FASTA (for Exacto / Nexus ``peptide_prediction_exacto``).
    extra : dict[str, str]
        Additional named reference paths or URIs.
    """

    grch38_fasta: str = ""
    grch38_gtf: str = ""
    vep_cache: str = ""
    hmf_bundle: str = ""
    lens_refs: str = ""
    star_index: str = ""
    ensembl_cache: str = ""
    proteome_fasta: str = ""
    extra: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> SiteReferences:
        """Construct :class:`SiteReferences` from a YAML/JSON mapping."""
        if not isinstance(data, Mapping):
            return cls()
        known = {
            "grch38_fasta",
            "grch38_gtf",
            "vep_cache",
            "hmf_bundle",
            "lens_refs",
            "star_index",
            "ensembl_cache",
            "proteome_fasta",
            "extra",
        }
        raw_extra = data.get("extra")
        extra_map: dict[str, str] = (
            {str(k): str(v) for k, v in raw_extra.items() if v is not None and str(v).strip()}
            if isinstance(raw_extra, Mapping)
            else {}
        )
        for k, v in data.items():
            if k not in known and v is not None and str(v).strip():
                extra_map[str(k)] = str(v).strip()
        return cls(
            grch38_fasta=str(data.get("grch38_fasta") or "").strip(),
            grch38_gtf=str(data.get("grch38_gtf") or "").strip(),
            vep_cache=str(data.get("vep_cache") or "").strip(),
            hmf_bundle=str(data.get("hmf_bundle") or "").strip(),
            lens_refs=str(data.get("lens_refs") or "").strip(),
            star_index=str(data.get("star_index") or "").strip(),
            ensembl_cache=str(data.get("ensembl_cache") or "").strip(),
            proteome_fasta=str(data.get("proteome_fasta") or "").strip(),
            extra=extra_map,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize non-empty reference entries to a plain dictionary."""
        out: dict[str, Any] = {}
        for key in (
            "grch38_fasta",
            "grch38_gtf",
            "vep_cache",
            "hmf_bundle",
            "lens_refs",
            "star_index",
            "ensembl_cache",
            "proteome_fasta",
        ):
            val = getattr(self, key)
            if val:
                out[key] = val
        if self.extra:
            out["extra"] = dict(self.extra)
        return out


@dataclass(frozen=True)
class SiteConfig:
    """Unified site execution profile shared across all workflow engines in ``tsarun``.

    Captures cloud project/region/zone/network/buckets, spot/machine/GPU defaults,
    dollar budget guardrails, shared reference caches, and per-engine executor policies
    in one reusable YAML/JSON file (e.g. ``gcp.yaml``, ``longleaf.yaml``, ``local.yaml``).
    """

    name: str = "local"
    provider: str = "local"
    project: str = ""
    region: str = ""
    zone: str = ""
    fallback_zones: tuple[str, ...] = ()
    service_account: str = ""
    network: str = ""
    subnet: str = ""
    no_address: bool = False
    iap_tunnel: bool = False
    scopes: str = "storage-rw"
    work_bucket: str = ""
    results_bucket: str = ""
    scratch_dir: str = ""
    spot: bool = True
    spot_fallback_to_on_demand: bool = False
    machine_type: str = ""
    gpu_type: str = ""
    image_family: str = ""
    image_project: str = ""
    use_docker: bool = True
    boot_disk_gb: int = 200
    nextflow_resume: bool = True
    cromwell_call_caching: bool = True
    budget_usd: float | None = None
    max_parallel: int | None = None
    compute_target: str = ""
    runplz_target: str = ""
    runner_image: str = ""
    container_profile: str = ""
    nextflow_executor: str = ""
    wdl_executor: str = ""
    snakemake_executor: str = ""
    cwl_runner: str = ""
    slurm_partition: str = ""
    slurm_gpu_partition: str = ""
    slurm_account: str = ""
    slurm_host: str = ""
    slurm_runtime: str = "apptainer"
    slurm_sif_cache: str = ""
    aws_region: str = ""
    aws_key_name: str = ""
    ssh_host: str = ""
    modal_volume: str = ""
    references: SiteReferences = field(default_factory=SiteReferences)
    metadata: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        prov = str(self.provider or "local").strip().lower()
        if prov not in VALID_SITE_PROVIDERS:
            raise ValueError(
                f"Unsupported site provider {self.provider!r}; expected one of {VALID_SITE_PROVIDERS}"
            )
        object.__setattr__(self, "provider", prov)

        if self.runplz_target:
            rt = self.runplz_target.strip().lower()
            if rt not in VALID_RUNPLZ_TARGETS:
                raise ValueError(
                    f"Unsupported runplz_target {self.runplz_target!r}; expected one of {VALID_RUNPLZ_TARGETS}"
                )
            object.__setattr__(self, "runplz_target", rt)

        if self.nextflow_executor:
            nfe = self.nextflow_executor.strip().lower()
            if nfe not in VALID_NEXTFLOW_EXECUTORS:
                raise ValueError(
                    f"Unsupported nextflow_executor {self.nextflow_executor!r}; expected one of {VALID_NEXTFLOW_EXECUTORS}"
                )
            object.__setattr__(self, "nextflow_executor", nfe)

        if self.wdl_executor:
            we = self.wdl_executor.strip().lower()
            if we not in VALID_WDL_EXECUTORS:
                raise ValueError(
                    f"Unsupported wdl_executor {self.wdl_executor!r}; expected one of {VALID_WDL_EXECUTORS}"
                )
            object.__setattr__(self, "wdl_executor", we)

        if self.snakemake_executor:
            se = self.snakemake_executor.strip().lower()
            if se not in VALID_SNAKEMAKE_EXECUTORS:
                raise ValueError(
                    f"Unsupported snakemake_executor {self.snakemake_executor!r}; expected one of {VALID_SNAKEMAKE_EXECUTORS}"
                )
            object.__setattr__(self, "snakemake_executor", se)

        if self.cwl_runner:
            cr = self.cwl_runner.strip().lower()
            if cr not in VALID_CWL_RUNNERS:
                raise ValueError(
                    f"Unsupported cwl_runner {self.cwl_runner!r}; expected one of {VALID_CWL_RUNNERS}"
                )
            object.__setattr__(self, "cwl_runner", cr)

        if self.boot_disk_gb < 20:
            raise ValueError(f"boot_disk_gb must be >= 20, got {self.boot_disk_gb}")
        if self.budget_usd is not None and self.budget_usd < 0:
            raise ValueError(f"budget_usd must be non-negative, got {self.budget_usd}")
        if self.max_parallel is not None and self.max_parallel < 1:
            raise ValueError(f"max_parallel must be >= 1, got {self.max_parallel}")

        if prov == "gcp":
            if self.spot_fallback_to_on_demand and not self.spot:
                raise ValueError("GCP SiteConfig spot_fallback_to_on_demand=True requires spot=True")
            if not self.project.strip():
                raise ValueError("GCP SiteConfig requires a non-empty 'project'")
            reg = self.region.strip()
            zn = self.zone.strip()
            if not reg and zn:
                reg = infer_gcp_region_from_zone(zn)
                object.__setattr__(self, "region", reg)
            elif reg and not zn:
                zn = f"{reg}-b"
                object.__setattr__(self, "zone", zn)
            if not reg:
                raise ValueError("GCP SiteConfig requires 'region' or 'zone'")
            if self.fallback_zones:
                seen_z: set[str] = {zn} if zn else set()
                for fz in self.fallback_zones:
                    if fz in seen_z:
                        raise ValueError(
                            f"GCP SiteConfig fallback_zones must be distinct from zone {zn!r} and each other; duplicate {fz!r}"
                        )
                    seen_z.add(fz)
                    fz_reg = infer_gcp_region_from_zone(fz)
                    if fz_reg != reg:
                        raise ValueError(
                            f"GCP SiteConfig fallback zone {fz!r} (region {fz_reg!r}) must match site region {reg!r}"
                        )
            wb = normalize_gcs_prefix(self.work_bucket)
            rb = normalize_gcs_prefix(self.results_bucket)
            object.__setattr__(self, "work_bucket", wb)
            object.__setattr__(self, "results_bucket", rb)
            if self.effective_nextflow_executor() == "google-batch" and not wb:
                raise ValueError("GCP SiteConfig with google-batch requires a gs:// 'work_bucket'")
            if self.effective_wdl_executor() == "cromwell-gcpbatch" and not wb:
                raise ValueError("GCP SiteConfig with cromwell-gcpbatch requires a gs:// 'work_bucket'")
        else:
            if self.work_bucket and is_gcs_uri(self.work_bucket):
                object.__setattr__(self, "work_bucket", normalize_gcs_prefix(self.work_bucket))
            if self.results_bucket and is_gcs_uri(self.results_bucket):
                object.__setattr__(self, "results_bucket", normalize_gcs_prefix(self.results_bucket))

    def effective_nextflow_executor(self) -> str:
        """Resolve the Nextflow executor (``google-batch``, ``slurm``, or ``local``)."""
        if self.nextflow_executor:
            return self.nextflow_executor
        if self.provider == "gcp":
            return "google-batch"
        if self.provider == "slurm":
            return "slurm"
        return "local"

    def effective_wdl_executor(self) -> str:
        """Resolve the WDL execution mode (``cromwell-gcpbatch``, ``miniwdl``, or ``cromwell-local``)."""
        if self.wdl_executor:
            return self.wdl_executor
        if self.provider == "gcp":
            return "cromwell-gcpbatch"
        return "miniwdl"

    def effective_snakemake_executor(self) -> str:
        """Resolve the Snakemake executor (``local``, ``googlebatch``, or ``slurm``)."""
        if self.snakemake_executor:
            return self.snakemake_executor
        if self.provider == "slurm":
            return "slurm"
        return "local"

    def effective_cwl_runner(self) -> str:
        """Resolve the CWL runner binary (``cwltool`` or ``toil-cwl-runner``)."""
        return self.cwl_runner or "cwltool"

    def effective_runplz_target(self) -> str:
        """Resolve the ``runplz`` backend target for Tier-A worker dispatch."""
        return self.runplz_target or self.provider

    def effective_compute_target(self) -> str:
        """Resolve the compute target key in :data:`tsarun.schedule.COMPUTE_TARGETS`."""
        if self.compute_target:
            return self.compute_target
        if self.provider == "gcp":
            if self.gpu_type.upper() == "H100":
                return "gcp-a3-h100"
            if self.gpu_type:
                return "gcp-g2-l4"
            return "gcp-c3-standard-16"
        return {
            "local": "local",
            "slurm": "slurm",
            "aws": "aws-c7i-4xlarge",
            "brev": "brev-l4",
            "modal": "modal-cpu-8",
            "colab": "colab-highmem",
            "ssh": "local",
        }.get(self.provider, "local")

    def effective_container_profile(self, fallback: str = "singularity") -> str:
        """Resolve container profile (``docker``, ``singularity``, ``apptainer``, ``conda``)."""
        if self.container_profile:
            return self.container_profile
        if self.provider in {"gcp", "aws", "brev", "modal", "colab"}:
            return "docker"
        if self.provider == "slurm":
            return "singularity"
        return fallback

    def effective_runner_image(self) -> str:
        """Resolve Tier-A unified Linux bioinformatics runner container image."""
        if self.runner_image:
            return self.runner_image
        if self.provider == "gcp":
            return DEFAULT_GCP_RUNNER_IMAGE
        return "ubuntu:22.04"

    def effective_image_family(self) -> str:
        """Resolve GCE boot image family, avoiding deprecated Deep Learning VM families."""
        if self.image_family:
            return self.image_family
        if self.provider == "gcp":
            return DEFAULT_GCP_GPU_IMAGE_FAMILY if self.gpu_type else DEFAULT_GCP_CPU_IMAGE_FAMILY
        return ""

    def effective_image_project(self) -> str:
        """Resolve GCE boot image project corresponding to :meth:`effective_image_family`."""
        if self.image_project:
            return self.image_project
        if self.provider == "gcp":
            return DEFAULT_GCP_GPU_IMAGE_PROJECT if self.gpu_type else DEFAULT_GCP_CPU_IMAGE_PROJECT
        return ""

    def nextflow_work_dir(self, sample_id: str = "", experiment_name: str = "") -> str:
        """Return the Nextflow ``workDir`` URI or path for a run."""
        slug_parts = [p for p in (sample_id, experiment_name) if p]
        suffix = "/".join(["nextflow-work", *slug_parts])
        if self.work_bucket:
            return f"{self.work_bucket.rstrip('/')}/{suffix}"
        if self.scratch_dir:
            return str(Path(self.scratch_dir) / suffix)
        return "./work"

    def nextflow_cache_gcs_uri(self, sample_id: str = "", experiment_name: str = "") -> str:
        """Return the GCS prefix for syncing Nextflow ``.nextflow/cache`` across restarts."""
        if not self.work_bucket:
            return ""
        slug_parts = [p for p in (sample_id, experiment_name) if p]
        suffix = "/".join(["nextflow-cache", *slug_parts])
        return f"{self.work_bucket.rstrip('/')}/{suffix}"

    def cromwell_root_uri(self, sample_id: str = "", experiment_name: str = "") -> str:
        """Return the Cromwell ``GCPBATCH`` execution root GCS URI."""
        slug_parts = [p for p in (sample_id, experiment_name) if p]
        suffix = "/".join(["cromwell-root", *slug_parts])
        if self.work_bucket:
            return f"{self.work_bucket.rstrip('/')}/{suffix}"
        if self.results_bucket:
            return f"{self.results_bucket.rstrip('/')}/{suffix}"
        return ""

    def experiment_remote_prefix(
        self,
        sample_id: str,
        experiment_name: str,
        *,
        experiment_folder: str = "",
    ) -> str:
        """Return the canonical UTC-timestamped GCS experiment root URI under ``results_bucket``."""
        if not self.results_bucket:
            return ""
        folder = format_experiment_folder(
            sample_id,
            experiment_name,
            experiment_folder=experiment_folder,
        )
        return f"{self.results_bucket.rstrip('/')}/{folder}"

    def experiment_metadata_uri(
        self,
        sample_id: str,
        experiment_name: str,
        *,
        experiment_folder: str = "",
    ) -> str:
        """Return the GCS ``EXPERIMENT.yaml`` provenance URI for a run."""
        exp_prefix = self.experiment_remote_prefix(
            sample_id,
            experiment_name,
            experiment_folder=experiment_folder,
        )
        return f"{exp_prefix}/EXPERIMENT.yaml" if exp_prefix else ""

    def step_remote_prefix(
        self,
        sample_id: str,
        experiment_name: str,
        step_id: str,
        *,
        experiment_folder: str = "",
    ) -> str:
        """Return the deterministic remote GCS output directory URI for one DAG step."""
        exp_prefix = self.experiment_remote_prefix(
            sample_id,
            experiment_name,
            experiment_folder=experiment_folder,
        )
        return f"{exp_prefix}/steps/{step_id}" if exp_prefix else ""

    def step_success_marker_uri(
        self,
        sample_id: str,
        experiment_name: str,
        step_id: str,
        *,
        experiment_folder: str = "",
    ) -> str:
        """Return the atomic GCS ``_SUCCESS.json`` receipt URI for one DAG step."""
        prefix = self.step_remote_prefix(
            sample_id,
            experiment_name,
            step_id,
            experiment_folder=experiment_folder,
        )
        return f"{prefix}/_SUCCESS.json" if prefix else ""

    def enrich_case(self, case: PatientCase) -> PatientCase:
        """Return a :class:`PatientCase` with blank reference paths populated from site caches.

        Case-explicit values always take precedence over site defaults.

        Parameters
        ----------
        case : PatientCase
            Input patient manifest.

        Returns
        -------
        PatientCase
            Enriched case (or ``case`` unchanged when no fields need filling).
        """
        genome_fasta = case.genome_fasta or self.references.grch38_fasta
        annotation_gtf = case.annotation_gtf or self.references.grch38_gtf
        cram_reference = case.cram_reference or self.references.grch38_fasta
        if (
            genome_fasta == case.genome_fasta
            and annotation_gtf == case.annotation_gtf
            and cram_reference == case.cram_reference
        ):
            return case
        return PatientCase(
            sample_id=case.sample_id,
            cancer_type=case.cancer_type,
            genome=case.genome,
            genome_fasta=genome_fasta,
            annotation_gtf=annotation_gtf,
            cram_reference=cram_reference,
            ensembl_release=case.ensembl_release,
            ensembl_releases=case.ensembl_releases,
            hla_alleles=case.hla_alleles,
            germline_vcf=case.germline_vcf,
            germline_sv_vcf=case.germline_sv_vcf,
            germline_cache_fasta=case.germline_cache_fasta,
            netmhcpan_bin=case.netmhcpan_bin,
            score_cache=case.score_cache,
            ms_results=case.ms_results,
            ms_sheet=case.ms_sheet,
            ms_raw_files=case.ms_raw_files,
            normal_datasets=case.normal_datasets,
            timepoints=case.timepoints,
            joint_artifacts=case.joint_artifacts,
            precomputed_tsa=case.precomputed_tsa,
            metadata={**case.metadata, "site_profile": self.name},
        )

    @classmethod
    def local(cls, name: str = "local") -> SiteConfig:
        """Build a default local workstation :class:`SiteConfig`."""
        return cls(
            name=name,
            provider="local",
            spot=False,
            compute_target="local",
            runplz_target="local",
            container_profile="docker",
            nextflow_executor="local",
            wdl_executor="miniwdl",
            snakemake_executor="local",
        )

    @classmethod
    def slurm_default(cls, name: str = "slurm") -> SiteConfig:
        """Build a default Slurm HPC :class:`SiteConfig`."""
        return cls(
            name=name,
            provider="slurm",
            spot=False,
            compute_target="slurm",
            runplz_target="slurm",
            container_profile="singularity",
            nextflow_executor="slurm",
            wdl_executor="miniwdl",
            snakemake_executor="slurm",
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SiteConfig:
        """Parse a :class:`SiteConfig` from a YAML/JSON mapping."""
        raw_exec = data.get("executors")
        exec_cfg: Mapping[str, Any] = raw_exec if isinstance(raw_exec, Mapping) else {}
        raw_compute = data.get("compute")
        comp_cfg: Mapping[str, Any] = raw_compute if isinstance(raw_compute, Mapping) else {}
        raw_slurm = data.get("slurm")
        slurm_cfg: Mapping[str, Any] = raw_slurm if isinstance(raw_slurm, Mapping) else {}
        raw_aws = data.get("aws")
        aws_cfg: Mapping[str, Any] = raw_aws if isinstance(raw_aws, Mapping) else {}
        raw_meta = data.get("metadata")

        raw_fb = data.get("fallback_zones") or ()
        if isinstance(raw_fb, str):
            fb_zones = tuple(z.strip() for z in raw_fb.split(",") if z.strip())
        else:
            fb_zones = tuple(str(z).strip() for z in raw_fb if str(z).strip())

        budget_raw = data.get("budget_usd", comp_cfg.get("budget_usd"))
        budget_val = float(budget_raw) if budget_raw is not None and str(budget_raw).strip() != "" else None
        max_p_raw = data.get("max_parallel", comp_cfg.get("max_parallel"))
        max_p_val = int(max_p_raw) if max_p_raw is not None and str(max_p_raw).strip() != "" else None
        raw_use_docker = data.get("use_docker", comp_cfg.get("use_docker", True))
        use_docker_val = True if raw_use_docker is None else bool(raw_use_docker)

        provider = str(data.get("provider") or ("gcp" if data.get("project") else "local")).strip().lower()
        return cls(
            name=str(data.get("name") or provider).strip(),
            provider=provider,
            project=str(data.get("project") or data.get("gcp_project") or "").strip(),
            region=str(data.get("region") or data.get("gcp_region") or "").strip(),
            zone=str(data.get("zone") or data.get("gcp_zone") or "").strip(),
            fallback_zones=fb_zones,
            service_account=str(data.get("service_account") or "").strip(),
            network=str(data.get("network") or "").strip(),
            subnet=str(data.get("subnet") or "").strip(),
            no_address=bool(data.get("no_address", False)),
            iap_tunnel=bool(data.get("iap_tunnel", data.get("no_address", False))),
            scopes=str(data.get("scopes") or "storage-rw").strip(),
            work_bucket=str(data.get("work_bucket") or "").strip(),
            results_bucket=str(data.get("results_bucket") or "").strip(),
            scratch_dir=str(data.get("scratch_dir") or "").strip(),
            spot=bool(data.get("spot", comp_cfg.get("spot", provider == "gcp"))),
            spot_fallback_to_on_demand=bool(
                data.get("spot_fallback_to_on_demand", comp_cfg.get("spot_fallback_to_on_demand", False))
            ),
            machine_type=str(data.get("machine_type") or comp_cfg.get("machine_type") or "").strip(),
            gpu_type=str(data.get("gpu_type") or comp_cfg.get("gpu_type") or "").strip(),
            image_family=str(data.get("image_family") or comp_cfg.get("image_family") or "").strip(),
            image_project=str(data.get("image_project") or comp_cfg.get("image_project") or "").strip(),
            use_docker=use_docker_val,
            boot_disk_gb=int(data.get("boot_disk_gb") or comp_cfg.get("boot_disk_gb") or 200),
            nextflow_resume=bool(data.get("nextflow_resume", exec_cfg.get("nextflow_resume", True))),
            cromwell_call_caching=bool(
                data.get("cromwell_call_caching", exec_cfg.get("cromwell_call_caching", True))
            ),
            budget_usd=budget_val,
            max_parallel=max_p_val,
            compute_target=str(data.get("compute_target") or comp_cfg.get("target") or "").strip(),
            runplz_target=str(data.get("runplz_target") or comp_cfg.get("runplz_target") or "").strip(),
            runner_image=str(data.get("runner_image") or comp_cfg.get("runner_image") or "").strip(),
            container_profile=str(data.get("container_profile") or data.get("profile") or "").strip(),
            nextflow_executor=str(
                data.get("nextflow_executor") or exec_cfg.get("nextflow") or ""
            ).strip(),
            wdl_executor=str(data.get("wdl_executor") or exec_cfg.get("wdl") or "").strip(),
            snakemake_executor=str(
                data.get("snakemake_executor") or exec_cfg.get("snakemake") or ""
            ).strip(),
            cwl_runner=str(data.get("cwl_runner") or exec_cfg.get("cwl") or "").strip(),
            slurm_partition=str(data.get("slurm_partition") or slurm_cfg.get("partition") or "").strip(),
            slurm_gpu_partition=str(
                data.get("slurm_gpu_partition") or slurm_cfg.get("gpu_partition") or ""
            ).strip(),
            slurm_account=str(data.get("slurm_account") or slurm_cfg.get("account") or "").strip(),
            slurm_host=str(data.get("slurm_host") or slurm_cfg.get("host") or "").strip(),
            slurm_runtime=str(
                data.get("slurm_runtime") or slurm_cfg.get("runtime") or "apptainer"
            ).strip(),
            slurm_sif_cache=str(
                data.get("slurm_sif_cache") or slurm_cfg.get("sif_cache") or ""
            ).strip(),
            aws_region=str(data.get("aws_region") or aws_cfg.get("region") or "").strip(),
            aws_key_name=str(data.get("aws_key_name") or aws_cfg.get("key_name") or "").strip(),
            ssh_host=str(data.get("ssh_host") or "").strip(),
            modal_volume=str(data.get("modal_volume") or "").strip(),
            references=SiteReferences.from_dict(data.get("references")),
            metadata={str(k): str(v) for k, v in raw_meta.items()} if isinstance(raw_meta, Mapping) else {},
        )

    @classmethod
    def from_file(cls, path: str | Path) -> SiteConfig:
        """Load a :class:`SiteConfig` from a YAML or JSON file."""
        return cls.from_dict(load_yaml_or_json(path))

    @classmethod
    def for_name_or_path(cls, spec: str | Path) -> SiteConfig:
        """Load a site profile from a YAML/JSON path or built-in shorthand (``local``, ``slurm``)."""
        p = Path(spec)
        if p.is_file():
            return cls.from_file(p)
        key = str(spec).strip().lower()
        if key == "local":
            return cls.local()
        if key == "slurm":
            return cls.slurm_default()
        raise FileNotFoundError(
            f"Site profile {spec!r} not found (pass a YAML/JSON site file such as examples/sites/gcp.yaml, "
            "or a built-in shorthand: 'local', 'slurm')"
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the resolved :class:`SiteConfig` to a JSON/YAML-ready dictionary."""
        out: dict[str, Any] = {
            "name": self.name,
            "provider": self.provider,
            "compute_target": self.effective_compute_target(),
            "runplz_target": self.effective_runplz_target(),
            "container_profile": self.effective_container_profile(),
            "runner_image": self.effective_runner_image(),
            "use_docker": self.use_docker,
            "spot": self.spot,
            "spot_fallback_to_on_demand": self.spot_fallback_to_on_demand,
            "boot_disk_gb": self.boot_disk_gb,
            "nextflow_resume": self.nextflow_resume,
            "cromwell_call_caching": self.cromwell_call_caching,
            "executors": {
                "nextflow": self.effective_nextflow_executor(),
                "wdl": self.effective_wdl_executor(),
                "snakemake": self.effective_snakemake_executor(),
                "cwl": self.effective_cwl_runner(),
            },
        }
        for key in (
            "project",
            "region",
            "zone",
            "service_account",
            "network",
            "subnet",
            "scopes",
            "work_bucket",
            "results_bucket",
            "scratch_dir",
            "machine_type",
            "gpu_type",
            "slurm_partition",
            "slurm_gpu_partition",
            "slurm_account",
            "slurm_host",
            "slurm_runtime",
            "slurm_sif_cache",
            "aws_region",
            "aws_key_name",
            "ssh_host",
            "modal_volume",
        ):
            val = getattr(self, key)
            if val:
                out[key] = val
        if self.effective_image_family():
            out["image_family"] = self.effective_image_family()
        if self.effective_image_project():
            out["image_project"] = self.effective_image_project()
        if self.fallback_zones:
            out["fallback_zones"] = list(self.fallback_zones)
        if self.no_address:
            out["no_address"] = True
        if self.iap_tunnel:
            out["iap_tunnel"] = True
        if self.budget_usd is not None:
            out["budget_usd"] = self.budget_usd
        if self.max_parallel is not None:
            out["max_parallel"] = self.max_parallel
        refs = self.references.to_dict()
        if refs:
            out["references"] = refs
        if self.metadata:
            out["metadata"] = dict(self.metadata)
        return out


def classify_execution_scope(
    engine: str,
    pipeline_id: str,
    site: SiteConfig | None,
    *,
    wdl_runner: str = "",
) -> str:
    """Classify whether a DAG step executes on the controller or on a Tier-A worker VM.

    Controller-dispatched steps launch their own remote workers/jobs (Magnetar/OpenVax via
    native ``runplz``, Nextflow/RAFT via ``google-batch`` or ``slurm``, Cromwell via
    ``GCPBATCH``, Snakemake via ``googlebatch``) and must never be double-wrapped inside
    another ``runplz`` worker container.

    Parameters
    ----------
    engine : str
        Catalog engine identifier (``nextflow``, ``raft``, ``wdl``, ``snakemake``,
        ``cwl``, ``docker``, ``python``, ``runplz``).
    pipeline_id : str
        Canonical catalog pipeline identifier.
    site : SiteConfig or None
        Active site configuration, if any.
    wdl_runner : str, optional
        Explicit per-step WDL runner override (``"miniwdl"`` or ``"cromwell"``).

    Returns
    -------
    str
        Either ``"controller"`` or ``"worker"``.
    """
    eng = engine.strip().lower()
    pid = pipeline_id.strip().lower()
    if eng == "runplz" or pid in {"magnetar", "openvax"}:
        return "controller"
    if site is None:
        return "worker"
    if eng in {"nextflow", "raft"} and site.effective_nextflow_executor() in {"google-batch", "slurm"}:
        return "controller"
    if eng == "wdl":
        eff_wdl = wdl_runner.strip().lower()
        if eff_wdl == "miniwdl":
            return "worker"
        if eff_wdl == "cromwell" and site.provider == "gcp":
            return "controller"
        if not eff_wdl and site.effective_wdl_executor() == "cromwell-gcpbatch":
            return "controller"
        return "worker"
    if eng == "snakemake" and site.effective_snakemake_executor() in {"googlebatch", "slurm"}:
        return "controller"
    return "worker"


def render_nextflow_gcp_batch_config(
    site: SiteConfig,
    *,
    sample_id: str = "",
    experiment_name: str = "",
) -> str:
    """Render a shared Nextflow ``google-batch`` configuration file from ``site``.

    Parameters
    ----------
    site : SiteConfig
        GCP site profile supplying project, region, work bucket, spot policy, and network.
    sample_id : str, optional
        Sample identifier appended to the Nextflow ``workDir`` prefix.
    experiment_name : str, optional
        Experiment name appended to the Nextflow ``workDir`` prefix.

    Returns
    -------
    str
        Valid Nextflow Groovy configuration text.
    """
    work_dir = site.nextflow_work_dir(sample_id=sample_id, experiment_name=experiment_name)
    spot_lit = "true" if site.spot else "false"
    lines = [
        f"// Auto-generated by tsarun from SiteConfig ({site.name})",
        f"workDir = '{work_dir}'",
        "",
        "docker {",
        "  enabled = true",
        "}",
        "",
        "process {",
        "  executor = 'google-batch'",
        "  errorStrategy = { task.exitStatus in [14, 137, 143, 50001, 50003, 50006] ? 'retry' : 'finish' }",
        "  maxRetries = 3",
    ]
    if site.machine_type:
        lines.append(f"  machineType = '{site.machine_type}'")
    lines.extend(
        [
            "}",
            "",
            "google {",
            f"  project = '{site.project}'",
            f"  location = '{site.region}'",
            "  batch {",
            f"    spot = {spot_lit}",
            f"    bootDiskSize = '{site.boot_disk_gb}.GB'",
        ]
    )
    if site.spot and site.spot_fallback_to_on_demand:
        lines.append("    maxSpotAttempts = 2")
    if site.service_account:
        lines.append(f"    serviceAccountEmail = '{site.service_account}'")
    if site.network:
        lines.append(f"    network = '{site.network}'")
    if site.subnet:
        lines.append(f"    subnetwork = '{site.subnet}'")
    if site.no_address:
        lines.append("    usePrivateAddress = true")
    lines.extend(["  }", "}", ""])
    return "\n".join(lines)


def render_nextflow_slurm_config(site: SiteConfig) -> str:
    """Render a shared Nextflow Slurm + Singularity/Apptainer configuration from ``site``."""
    lines = [
        f"// Auto-generated by tsarun from SiteConfig ({site.name})",
        "process {",
        "  executor = 'slurm'",
        "  errorStrategy = 'retry'",
        "  maxRetries = 2",
    ]
    if site.slurm_partition:
        lines.append(f"  queue = '{site.slurm_partition}'")
    if site.slurm_account:
        lines.append(f"  clusterOptions = '--account={site.slurm_account}'")
    lines.append("}")
    rt = "apptainer" if site.slurm_runtime == "apptainer" else "singularity"
    lines.extend(["", f"{rt} {{", "  enabled = true", "  autoMounts = true"])
    if site.slurm_sif_cache:
        lines.append(f"  cacheDir = '{site.slurm_sif_cache}'")
    lines.extend(["}", ""])
    return "\n".join(lines)


def render_cromwell_gcp_batch_config(
    site: SiteConfig,
    *,
    sample_id: str = "",
    experiment_name: str = "",
) -> str:
    """Render a Cromwell ``GCPBATCH`` HOCON configuration file from ``site``.

    Parameters
    ----------
    site : SiteConfig
        GCP site profile supplying project, region, work bucket, service account, and spot flag.
    sample_id : str, optional
        Sample identifier appended to the Cromwell execution root prefix.
    experiment_name : str, optional
        Experiment name appended to the Cromwell execution root prefix.

    Returns
    -------
    str
        Valid Cromwell HOCON configuration text targeting ``GCPBATCH``.
    """
    root_uri = site.cromwell_root_uri(sample_id=sample_id, experiment_name=experiment_name)
    sa = site.service_account or "default"
    preempt_val = 2 if site.spot else 0
    vpc_block = ""
    if site.network:
        sub_line = f'\n          subnetwork = "{site.subnet}"' if site.subnet else ""
        vpc_block = (
            "\n        virtual-private-cloud {\n"
            f'          network-name = "{site.network}"{sub_line}\n'
            "        }"
        )
    no_addr_line = "\n          noAddress = true" if site.no_address else ""
    cache_block = (
        "\ncall-caching {\n"
        "  enabled = true\n"
        "  invalidate-bad-cache-results = true\n"
        "}\n"
        if site.cromwell_call_caching
        else ""
    )
    return (
        'include required(classpath("application"))\n\n'
        f"// Auto-generated by tsarun from SiteConfig ({site.name})\n"
        f"{cache_block}"
        "google {\n"
        '  application-name = "cromwell"\n'
        "  auths = [\n"
        "    {\n"
        '      name = "application-default"\n'
        '      scheme = "application_default"\n'
        "    }\n"
        "  ]\n"
        "}\n\n"
        "engine {\n"
        "  filesystems {\n"
        "    gcs {\n"
        '      auth = "application-default"\n'
        "    }\n"
        "  }\n"
        "}\n\n"
        "backend {\n"
        '  default = "GCPBATCH"\n'
        "  providers {\n"
        "    GCPBATCH {\n"
        '      actor-factory = "cromwell.backend.google.batch.GcpBatchBackendLifecycleActorFactory"\n'
        "      config {\n"
        f'        project = "{site.project}"\n'
        f'        root = "{root_uri}"\n'
        "        maximum-polling-interval = 600\n"
        "        genomics {\n"
        '          auth = "application-default"\n'
        f'          compute-service-account = "{sa}"\n'
        f'          location = "{site.region}"\n'
        "        }\n"
        "        default-runtime-attributes {\n"
        f"          preemptible = {preempt_val}{no_addr_line}\n"
        "        }"
        f"{vpc_block}\n"
        "        filesystems {\n"
        "          gcs {\n"
        '            auth = "application-default"\n'
        "          }\n"
        "        }\n"
        "      }\n"
        "    }\n"
        "  }\n"
        "}\n"
    )


def build_magnetar_runtime_profile(site: SiteConfig) -> dict[str, Any]:
    """Build a ``magnetar.workflow.BackendRuntimeConfig``-compatible profile dictionary.

    Parameters
    ----------
    site : SiteConfig
        Unified ``tsarun`` site configuration.

    Returns
    -------
    dict[str, Any]
        Mapping matching ``magnetar``'s exact ``BackendRuntimeConfig`` schema.
    """
    profile: dict[str, Any] = {
        "backend": site.effective_runplz_target(),
        "use_gpu": bool(site.gpu_type),
        "max_workers": site.max_parallel or 8,
    }
    if site.gpu_type:
        profile["gpu_model"] = site.gpu_type
    if site.provider == "gcp":
        gcp_fields = {
            "gcp_project": site.project,
            "gcp_zone": site.zone,
            "gcp_network": site.network,
            "gcp_subnet": site.subnet,
            "gcp_service_account": site.service_account,
            "gcp_scopes": site.scopes,
            "gcp_no_address": True if site.no_address else None,
            "gcp_iap_tunnel": True if site.iap_tunnel else None,
            "gcp_spot": True if site.spot else None,
            "gcp_spot_fallback_to_on_demand": True if (site.spot and site.spot_fallback_to_on_demand) else None,
            "gcp_fallback_zones": list(site.fallback_zones) or None,
            "handoff_root": (
                f"{site.work_bucket.rstrip('/')}/magnetar-handoff"
                if site.work_bucket
                else (f"{site.results_bucket.rstrip('/')}/magnetar-handoff" if site.results_bucket else None)
            ),
        }
        profile.update({k: v for k, v in gcp_fields.items() if v})
    elif site.provider == "slurm":
        profile["slurm_runtime"] = site.slurm_runtime
        if site.slurm_partition:
            profile["slurm_partition"] = site.slurm_partition
        if site.slurm_gpu_partition:
            profile["slurm_gpu_partition"] = site.slurm_gpu_partition
        if site.slurm_host:
            profile["slurm_host"] = site.slurm_host
    elif site.provider == "aws":
        if site.aws_region:
            profile["aws_region"] = site.aws_region
        if site.aws_key_name:
            profile["aws_key_name"] = site.aws_key_name
    elif site.provider == "ssh" and site.ssh_host:
        profile["ssh_host"] = site.ssh_host
    elif site.provider == "modal" and site.modal_volume:
        profile["modal_volume"] = site.modal_volume
    if site.scratch_dir and Path(site.scratch_dir).is_absolute():
        profile["scratch_root"] = site.scratch_dir
    return profile


def plan_step_remote_outputs(
    outputs: Mapping[str, str],
    site: SiteConfig,
    *,
    sample_id: str,
    experiment_name: str,
    step_id: str,
    experiment_folder: str = "",
) -> dict[str, str]:
    """Compute deterministic ``gs://`` remote URIs for a step's curated outputs.

    Parameters
    ----------
    outputs : Mapping[str, str]
        Local output key -> local path map declared by a step.
    site : SiteConfig
        Active site profile (must set ``results_bucket`` to emit remote URIs).
    sample_id : str
        Patient/sample identifier.
    experiment_name : str
        Experiment name.
    step_id : str
        DAG step identifier.
    experiment_folder : str
        Canonical UTC-timestamped folder name shared across every step in the plan.

    Returns
    -------
    dict[str, str]
        Output key -> ``gs://...`` URI map (empty when ``site.results_bucket`` is unset).
    """
    prefix = site.step_remote_prefix(
        sample_id,
        experiment_name,
        step_id,
        experiment_folder=experiment_folder,
    )
    if not prefix:
        return {}
    remote: dict[str, str] = {}
    used_names: dict[str, str] = {}
    for key, local_path in outputs.items():
        if not local_path:
            continue
        if is_gcs_uri(local_path):
            remote[key] = local_path
            continue
        base = Path(local_path).name or key
        if base in used_names and used_names[base] != local_path:
            base = f"{key}_{base}"
        used_names[base] = local_path
        remote[key] = f"{prefix}/{base}"
    return remote


def index_sidecar_uris(uri: str) -> tuple[str, ...]:
    """Return candidate sibling index URIs (``.bai``, ``.crai``, ``.tbi``, ``.fai``) for a genomic file."""
    low = uri.lower()
    for suffix, idx_exts in _INDEX_SUFFIX_CANDIDATES.items():
        if low.endswith(suffix):
            return tuple(f"{uri}{ext}" for ext in idx_exts)
    return ()


def gcs_step_resume_guard_script(
    uploads: Sequence[tuple[str, str]],
    marker_uri: str,
    *,
    step_id: str,
    command_sha256: str,
) -> list[str]:
    """Emit shell lines that skip a step if an atomic GCS ``_SUCCESS.json`` matches ``command_sha256``."""
    if not marker_uri or not uploads:
        return []
    remote_uris = [r_uri for _, r_uri in uploads]
    verify_py = (
        "import json, sys; "
        "doc = json.loads(sys.stdin.read()); "
        "ok = doc.get('schema') == 'tsarun.gcs_step_success.v1' "
        "and doc.get('step_id') == sys.argv[1] "
        "and (not sys.argv[2] or doc.get('command_sha256') == sys.argv[2]); "
        "sys.exit(0 if ok else 1)"
    )
    lines = [
        f"# --- tsarun GCS atomic _SUCCESS resume guard ({step_id}) ---",
        'if [ "${TSARUN_NO_RESUME:-0}" != "1" ]; then',
        f"  _TSARUN_MARKER_JSON=$(_tsarun_gcs cat {shlex.quote(marker_uri)} 2>/dev/null || true)",
        '  if [ -n "${_TSARUN_MARKER_JSON}" ] && printf "%s" "${_TSARUN_MARKER_JSON}" | '
        f"python3 -c {shlex.quote(verify_py)} {shlex.quote(step_id)} {shlex.quote(command_sha256)}; then",
        "    _TSARUN_ALL_REMOTE_OK=1",
    ]
    for r_uri in remote_uris:
        lines.append(
            f"    if ! _tsarun_gcs ls {shlex.quote(r_uri)} >/dev/null 2>&1; then _TSARUN_ALL_REMOTE_OK=0; fi"
        )
    lines.extend(
        [
            '    if [ "${_TSARUN_ALL_REMOTE_OK}" = "1" ]; then',
            f'      echo "[tsarun] GCS cache hit for {step_id} ({marker_uri}); skipping execution."',
            "      exit 0",
            "    fi",
            "  fi",
            "fi",
        ]
    )
    return lines


def gcs_step_success_script(
    uploads: Sequence[tuple[str, str]],
    marker_uri: str,
    *,
    step_id: str,
    command_sha256: str,
) -> list[str]:
    """Emit shell lines that upload curated outputs and then publish an atomic ``_SUCCESS.json`` marker last."""
    lines = ["# --- Publish curated outputs to GCS results_bucket ---"]
    for l_path, r_uri in uploads:
        lines.append(
            f'if [ -e {shlex.quote(l_path)} ]; then '
            f"_tsarun_gcs cp -r {shlex.quote(l_path)} {shlex.quote(r_uri)}; fi"
        )
    if marker_uri:
        manifest_py = (
            "import datetime, hashlib, json, pathlib, sys\n"
            "step_id, sha, out_file = sys.argv[1], sys.argv[2], sys.argv[3]\n"
            "pairs = json.loads(sys.argv[4])\n"
            "files = []\n"
            "for lp, ru in pairs:\n"
            "  p = pathlib.Path(lp)\n"
            "  if p.is_file():\n"
            "    h = hashlib.sha256()\n"
            "    with p.open('rb') as fh:\n"
            "      for chunk in iter(lambda: fh.read(1048576), b''): h.update(chunk)\n"
            "    files.append({'local_path': lp, 'remote_uri': ru, 'size_bytes': p.stat().st_size, 'sha256': h.hexdigest()})\n"
            "  elif p.is_dir():\n"
            "    cnt = sum(1 for x in p.rglob('*') if x.is_file())\n"
            "    files.append({'local_path': lp, 'remote_uri': ru, 'kind': 'directory', 'file_count': cnt})\n"
            "doc = {'schema': 'tsarun.gcs_step_success.v1', 'step_id': step_id, 'command_sha256': sha, "
            "'completed_at': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'outputs': files}\n"
            "pathlib.Path(out_file).write_text(json.dumps(doc, indent=2) + '\\n', encoding='utf-8')\n"
        )
        pairs_json = json.dumps([[lp, ru] for lp, ru in uploads])
        lines.extend(
            [
                'mkdir -p "${TSARUN_STEP_STAGE}"',
                f'TSARUN_SUCCESS_TMP="${{TSARUN_STEP_STAGE}}/{step_id}._SUCCESS.json"',
                f"python3 -c {shlex.quote(manifest_py)} {shlex.quote(step_id)} "
                f"{shlex.quote(command_sha256)} \"${{TSARUN_SUCCESS_TMP}}\" {shlex.quote(pairs_json)}",
                f'_tsarun_gcs cp "${{TSARUN_SUCCESS_TMP}}" {shlex.quote(marker_uri)}',
            ]
        )
    return lines


def wrap_shell_with_gcs_staging(
    shell_command: str,
    *,
    input_files: Mapping[str, str],
    upstream_remote_by_local_path: Mapping[str, str],
    local_outputs: Mapping[str, str],
    remote_outputs: Mapping[str, str],
    step_id: str,
    localize_direct_gcs: bool = True,
    generated_files: Mapping[str, str] | None = None,
    bundle_dir: Path | None = None,
    success_marker_uri: str = "",
    command_sha256: str = "",
    enable_gcs_resume: bool = True,
    nextflow_cache_gcs_uri: str = "",
) -> tuple[str, dict[str, str]]:
    """Wrap a step command with auditable GCS input localization, atomic ``_SUCCESS.json`` publication, and resume.

    - Direct ``gs://`` inputs from a case manifest are localized into
      ``${TSARUN_STAGE_DIR}/<step_id>/inputs/<basename>`` (with optional sibling index sidecars)
      and substituted cleanly inside the step shell command.
    - Upstream cross-stage outputs published to ``gs://`` are fetched to their expected local
      path on demand when not already present on local disk.
    - Curated ``local_outputs`` are published back to ``remote_outputs`` (never scratch), followed
      atomically by ``_SUCCESS.json`` when ``success_marker_uri`` is provided.
    - When ``nextflow_cache_gcs_uri`` is set, restores and traps-syncs ``.nextflow/cache`` so
      ``nextflow run -resume`` survives controller restarts.
    """
    direct_gcs_inputs: list[tuple[str, str]] = []
    cross_stage_fetches: list[tuple[str, str]] = []
    seen_gcs: set[str] = set()
    seen_cross: set[str] = set()

    for _k, path_str in input_files.items():
        if not path_str:
            continue
        if is_gcs_uri(path_str) and path_str not in seen_gcs:
            if localize_direct_gcs:
                seen_gcs.add(path_str)
                direct_gcs_inputs.append((path_str, Path(path_str.split("://", 1)[1]).name or "input"))
        elif path_str in upstream_remote_by_local_path and path_str not in seen_cross:
            seen_cross.add(path_str)
            cross_stage_fetches.append((upstream_remote_by_local_path[path_str], path_str))

    uploads: list[tuple[str, str]] = []
    seen_uploads: set[tuple[str, str]] = set()
    for key, r_uri in remote_outputs.items():
        l_path = local_outputs.get(key, "")
        if l_path and r_uri and not is_gcs_uri(l_path) and (l_path, r_uri) not in seen_uploads:
            seen_uploads.add((l_path, r_uri))
            uploads.append((l_path, r_uri))

    if not direct_gcs_inputs and not cross_stage_fetches and not uploads and not nextflow_cache_gcs_uri:
        return shell_command, {}

    lines = [
        "# --- tsarun GCS cross-stage artifact staging ---",
        'TSARUN_STAGE_ROOT="${TSARUN_STAGE_DIR:-${RUNPLZ_SCRATCH:-/tmp/tsarun_stage}}"',
        f'TSARUN_STEP_STAGE="${{TSARUN_STAGE_ROOT}}/{step_id}"',
        "_tsarun_gcs() {",
        '  local sub="$1"; shift',
        "  if command -v gcloud >/dev/null 2>&1; then",
        '    gcloud storage "$sub" "$@"',
        "  elif [ -x /snap/bin/gcloud ]; then",
        '    /snap/bin/gcloud storage "$sub" "$@"',
        '  elif [ "$sub" = "cp" ]; then',
        '    gsutil -m cp "$@"',
        "  else",
        '    gsutil "$sub" "$@"',
        "  fi",
        "}",
    ]

    if enable_gcs_resume and success_marker_uri and uploads:
        lines.extend(
            gcs_step_resume_guard_script(
                uploads,
                success_marker_uri,
                step_id=step_id,
                command_sha256=command_sha256,
            )
        )

    if nextflow_cache_gcs_uri:
        nf_cache_prefix = f"{nextflow_cache_gcs_uri.rstrip('/')}/{step_id}"
        lines.extend(
            [
                f"# --- Sync Nextflow .nextflow/cache for -resume ({step_id}) ---",
                'mkdir -p "${TSARUN_STEP_STAGE}/nf_cache"',
                'export NXF_CACHE_DIR="${TSARUN_STEP_STAGE}/nf_cache"',
                f'_tsarun_gcs cp -r {shlex.quote(nf_cache_prefix + "/*")} "${{NXF_CACHE_DIR}}/" 2>/dev/null || true',
                f"_tsarun_sync_nf_cache() {{ _tsarun_gcs cp -r \"${{NXF_CACHE_DIR}}/*\" {shlex.quote(nf_cache_prefix + '/')} 2>/dev/null || true; }}",
                "trap _tsarun_sync_nf_cache EXIT",
            ]
        )

    staged_map: dict[str, str] = {}
    staged_fnames: dict[str, str] = {}
    rewritten_cmd = shell_command
    if direct_gcs_inputs:
        lines.append('mkdir -p "${TSARUN_STEP_STAGE}/inputs"')
        used_basenames: set[str] = set()
        for idx, (gcs_uri, base_name) in enumerate(direct_gcs_inputs, 1):
            fname = base_name if base_name not in used_basenames else f"{idx}_{base_name}"
            used_basenames.add(fname)
            local_expr = f"${{TSARUN_STEP_STAGE}}/inputs/{fname}"
            staged_map[gcs_uri] = local_expr
            staged_fnames[gcs_uri] = fname
            lines.append(
                f'if [ ! -e "{local_expr}" ]; then _tsarun_gcs cp {shlex.quote(gcs_uri)} "{local_expr}"; fi'
            )
            for idx_uri in index_sidecar_uris(gcs_uri):
                idx_name = Path(idx_uri.split("://", 1)[1]).name
                idx_local = f"${{TSARUN_STEP_STAGE}}/inputs/{idx_name}"
                lines.append(
                    f'if [ ! -e "{idx_local}" ]; then _tsarun_gcs cp {shlex.quote(idx_uri)} "{idx_local}" 2>/dev/null || true; fi'
                )
            # Replace both shlex-quoted and raw occurrences of gcs_uri cleanly
            quoted_uri = shlex.quote(gcs_uri)
            if quoted_uri in rewritten_cmd:
                rewritten_cmd = rewritten_cmd.replace(quoted_uri, f'"{local_expr}"')
            if gcs_uri in rewritten_cmd:
                rewritten_cmd = rewritten_cmd.replace(gcs_uri, f'"{local_expr}"')

        if generated_files and bundle_dir is not None:
            rewrite_py = (
                "import json, pathlib, sys; "
                "txt = pathlib.Path(sys.argv[1]).read_text(encoding='utf-8'); "
                "st = sys.argv[3]; "
                "mp = json.loads(sys.argv[4]); "
                "[txt := txt.replace(u, f'{st}/inputs/{f}') for u, f in mp.items()]; "
                "pathlib.Path(sys.argv[2]).write_text(txt, encoding='utf-8')"
            )
            for rel_path, content in sorted(generated_files.items()):
                matched = {u: f for u, f in staged_fnames.items() if u in content}
                if not matched:
                    continue
                abs_cfg = str(bundle_dir / rel_path)
                if abs_cfg not in rewritten_cmd:
                    continue
                loc_cfg_expr = f"${{TSARUN_STEP_STAGE}}/{Path(rel_path).name}"
                lines.append(
                    f"python3 -c {shlex.quote(rewrite_py)} "
                    f"{shlex.quote(abs_cfg)} \"{loc_cfg_expr}\" \"${{TSARUN_STEP_STAGE}}\" "
                    f"{shlex.quote(json.dumps(matched, sort_keys=True))}"
                )
                quoted_cfg = shlex.quote(abs_cfg)
                if quoted_cfg in rewritten_cmd:
                    rewritten_cmd = rewritten_cmd.replace(quoted_cfg, f'"{loc_cfg_expr}"')
                if abs_cfg in rewritten_cmd:
                    rewritten_cmd = rewritten_cmd.replace(abs_cfg, f'"{loc_cfg_expr}"')

    for remote_uri, local_target in cross_stage_fetches:
        parent_dir = str(Path(local_target).parent)
        lines.append(
            f'if [ ! -e {shlex.quote(local_target)} ]; then '
            f"mkdir -p {shlex.quote(parent_dir)} && "
            f"_tsarun_gcs cp -r {shlex.quote(remote_uri)} {shlex.quote(local_target)}; fi"
        )
        for idx_uri in index_sidecar_uris(remote_uri):
            idx_ext = idx_uri[len(remote_uri) :]
            idx_local = f"{local_target}{idx_ext}"
            lines.append(
                f'if [ ! -e {shlex.quote(idx_local)} ]; then '
                f"_tsarun_gcs cp {shlex.quote(idx_uri)} {shlex.quote(idx_local)} 2>/dev/null || true; fi"
            )

    lines.append("")
    lines.append(rewritten_cmd)

    if uploads:
        lines.append("")
        lines.extend(
            gcs_step_success_script(
                uploads,
                success_marker_uri,
                step_id=step_id,
                command_sha256=command_sha256,
            )
        )

    return "\n".join(lines), staged_map


def render_experiment_yaml(
    *,
    folder: str,
    uri: str,
    sample_id: str,
    experiment_name: str,
    backend: str = "",
    command: str = "",
    note: str = "",
    tsarun_version: str = "",
    timestamp_utc: str = "",
    shared_dependencies: Sequence[str] = (),
) -> str:
    """Render a ``tsamerge.experiment.v1`` ``EXPERIMENT.yaml`` document for a ``tsarun`` run.

    Delegates to ``tsamerge.experiments.render_experiment_yaml`` when
    ``tsamerge>=0.7.8`` is installed, and emits the identical YAML schema
    directly otherwise.

    Parameters
    ----------
    folder : str
        Canonical UTC-timestamped folder name.
    uri : str
        Remote GCS URI (or empty string for local-only plans).
    sample_id : str
        Sample or patient identifier.
    experiment_name : str
        Experiment label from ``ExperimentSpec``.
    backend : str
        Execution backend label (e.g. ``"runplz:gcp"``, ``"local"``, ``"script"``).
    command : str
        Command label recorded in provenance.
    note : str
        Human-readable run summary.
    tsarun_version : str
        Package version string recorded alongside the command.
    timestamp_utc : str
        Optional explicit ISO-8601 UTC timestamp (inferred from ``folder`` if omitted).
    shared_dependencies : Sequence[str]
        Optional shared GCS cache URIs referenced by this experiment.

    Returns
    -------
    str
        YAML document text.
    """
    ts_utc = timestamp_utc.strip()
    if not ts_utc:
        m = EXPERIMENT_FOLDER_RE.match(folder.strip().strip("/"))
        if m:
            ts_utc = (
                f"{m.group('year')}-{m.group('month')}-{m.group('day')}"
                f"T{m.group('hour')}:{m.group('minute')}:{m.group('second')}Z"
            )
        else:
            ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    eff_cmd = command.strip() or f"tsarun run ({backend or 'script'})"
    ver_tag = f"tsarun {tsarun_version}".strip() if tsarun_version else "tsarun"
    eff_note = note.strip() or f"{sample_id} {experiment_name} ({ver_tag}, backend={backend or 'script'})".strip()
    deps = tuple(str(d).strip() for d in shared_dependencies if str(d).strip())

    try:
        tsamerge_pkg = importlib.import_module("tsamerge")
        tsamerge_exp = importlib.import_module("tsamerge.experiments")
        tsamerge_ver = str(getattr(tsamerge_pkg, "__version__", ""))
        rec = tsamerge_exp.ExperimentRecord(
            folder=folder,
            uri=uri,
            timestamp_utc=ts_utc,
            sample_id=sample_id,
            tsamerge_version=tsamerge_ver,
            command=eff_cmd,
            note=eff_note,
            timestamp_source=f"{ver_tag} plan timestamp (UTC)",
            source_retention="primary_in_bucket",
            original_uris=(),
            shared_dependencies=deps,
        )
        return str(tsamerge_exp.render_experiment_yaml(rec))
    except ImportError:
        lines = [
            "schema: tsamerge.experiment.v1",
            f"folder: {folder}",
            f"uri: {json.dumps(uri) if not uri else uri}",
            f"timestamp_utc: {json.dumps(ts_utc)}",
            f"timestamp_source: {json.dumps(f'{ver_tag} plan timestamp (UTC)')}",
            f"sample_id: {sample_id or json.dumps('')}",
            'tsamerge_version: ""',
            f"command: {json.dumps(eff_cmd)}",
            f"note: {json.dumps(eff_note)}",
            "source_retention: primary_in_bucket",
            "original_uris: []",
        ]
        if deps:
            lines.append("shared_dependencies:")
            for dep in deps:
                lines.append(f"  - {dep}")
        else:
            lines.append("shared_dependencies: []")
        return "\n".join(lines) + "\n"


def run_gcloud_storage(args: Sequence[str]) -> str:
    """Execute ``gcloud storage <args>`` (with ``/snap/bin/gcloud`` fallback) and return stdout."""
    gcloud_bin = shutil.which("gcloud") or (
        "/snap/bin/gcloud" if Path("/snap/bin/gcloud").is_file() else None
    )
    if not gcloud_bin:
        raise RuntimeError(
            "Google Cloud SDK ('gcloud') not found on PATH or at /snap/bin/gcloud."
        )
    proc = subprocess.run([gcloud_bin, "storage", *args], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"gcloud storage {' '.join(args)} failed (exit {proc.returncode}): {err}")
    return proc.stdout


def reindex_experiments_bucket(
    results_bucket: str,
    *,
    region: str = "US-EAST1",
    runner: GCloudRunner | None = None,
) -> bool:
    """Refresh root ``INDEX.yaml``, ``MANIFEST.tsv``, and ``README.md`` via ``tsamerge``.

    Parameters
    ----------
    results_bucket : str
        GCS bucket or prefix URI (root bucket is extracted automatically).
    region : str
        GCP region label recorded in ``INDEX.yaml`` (default ``"US-EAST1"``).
    runner : callable or None
        Optional ``gcloud storage`` command runner injected for deterministic tests.

    Returns
    -------
    bool
        ``True`` if reindexing succeeded, ``False`` if ``tsamerge`` is unavailable.
    """
    root_bucket = parse_gcs_bucket_root(results_bucket)
    eff_region = (region or "US-EAST1").strip().upper()
    try:
        tsamerge_exp = importlib.import_module("tsamerge.experiments")
        tsamerge_exp.reindex_experiments_bucket(bucket=root_bucket, region=eff_region, runner=runner)
        return True
    except ImportError:
        pass

    if runner is not None:
        logger.warning(
            "tsamerge>=0.7.8 not installed; cannot invoke custom runner reindex for %s",
            root_bucket,
        )
        return False

    tsamerge_bin = shutil.which("tsamerge")
    if not tsamerge_bin:
        logger.warning(
            "tsamerge CLI not found on PATH; skipping bucket reindex for %s",
            root_bucket,
        )
        return False

    proc = subprocess.run(
        [tsamerge_bin, "experiments", "reindex", "--bucket", root_bucket, "--region", eff_region],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"tsamerge experiments reindex failed for {root_bucket}: {err}")
    return True


def publish_experiment_metadata(
    target_dir: str | Path,
    *,
    folder: str,
    sample_id: str,
    experiment_name: str,
    site: SiteConfig | None = None,
    backend: str = "",
    command: str = "",
    note: str = "",
    tsarun_version: str = "",
    upload: bool = True,
    reindex: bool = True,
    runner: GCloudRunner | None = None,
) -> tuple[Path, str, bool]:
    """Write ``EXPERIMENT.yaml`` locally and optionally publish + reindex it in GCS.

    Parameters
    ----------
    target_dir : str or Path
        Local run output directory.
    folder : str
        Canonical UTC-timestamped folder name.
    sample_id : str
        Sample or patient identifier.
    experiment_name : str
        Experiment name.
    site : SiteConfig or None
        Active site profile. When ``site.results_bucket`` is set and ``upload=True``,
        ``EXPERIMENT.yaml`` and curated run summaries are uploaded to
        ``<results_bucket>/<folder>/``.
    backend : str
        Execution backend string (e.g. ``"runplz:gcp"``, ``"local"``, ``"script"``).
    command : str
        Command label recorded in ``EXPERIMENT.yaml``.
    note : str
        Human-readable run summary.
    tsarun_version : str
        Installed ``tsarun`` version string.
    upload : bool
        When ``True`` and ``site.results_bucket`` is configured, upload metadata and
        curated summaries to GCS.
    reindex : bool
        When ``True`` (and ``upload=True``), call :func:`reindex_experiments_bucket`
        so root ``INDEX.yaml``, ``MANIFEST.tsv``, and ``README.md`` stay in sync.
    runner : callable or None
        Optional ``gcloud storage`` command runner replacing :func:`run_gcloud_storage`.

    Returns
    -------
    tuple[Path, str, bool]
        ``(local_experiment_yaml_path, remote_experiment_yaml_uri, reindexed)``.
    """
    out_dir = Path(target_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    exp_prefix = (
        site.experiment_remote_prefix(sample_id, experiment_name, experiment_folder=folder)
        if (site is not None and site.results_bucket)
        else ""
    )
    exp_uri = f"{exp_prefix}/" if exp_prefix else ""
    remote_yaml_uri = f"{exp_prefix}/EXPERIMENT.yaml" if exp_prefix else ""

    yaml_text = render_experiment_yaml(
        folder=folder,
        uri=exp_uri,
        sample_id=sample_id,
        experiment_name=experiment_name,
        backend=backend,
        command=command,
        note=note,
        tsarun_version=tsarun_version,
    )
    local_yaml = out_dir / "EXPERIMENT.yaml"
    local_yaml.write_text(yaml_text, encoding="utf-8")

    reindexed = False
    if upload and exp_prefix and site is not None:
        exec_gcloud = runner or run_gcloud_storage
        curated_names = (
            "EXPERIMENT.yaml",
            "plan.json",
            "dag.md",
            "execution_state.json",
            "report.md",
            "report.html",
            "site.json",
            f"{sample_id}_tsamerge_runs.tsv",
            f"{sample_id}_tsamerge_runs.json",
        )
        to_upload = [str(out_dir / name) for name in curated_names if (out_dir / name).is_file()]
        if to_upload:
            exec_gcloud(["cp", *to_upload, f"{exp_prefix}/"])
        if reindex:
            reindexed = reindex_experiments_bucket(
                site.results_bucket,
                region=(site.region or "US-EAST1").upper(),
                runner=runner,
            )

    return local_yaml, remote_yaml_uri, reindexed
