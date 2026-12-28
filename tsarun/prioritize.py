"""Two-tier checkpointed ``mhctools`` scoring and decoupled prioritization sweep (``tsarun prioritize``).

Implements empirical predictor length/allele guards, flank-safe cleavage handling
(``len(c_flank) < 3`` -> ``NaN``/neutral), per-predictor atomic checkpointing, and
strict separation of HLA-I physical presentation ranking from opt-in Stage-2 T-cell
immunogenicity features.
"""

from __future__ import annotations

import importlib
import logging
import math
import platform
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .rna import (
    RNA_FILTER_PRESETS,
    VALID_ONCOREF_QUANTILES,
    evaluate_rna_gate,
    load_tsv_records,
    write_tsv_records,
)

LOGGER = logging.getLogger(__name__)

PRIORITIZATION_PRESETS: tuple[str, ...] = (
    "practical_100pct",
    "rna_filtered_multi_el",
    "custom",
)

DEFAULT_TIER_A_PREDICTORS: tuple[str, ...] = (
    "mhcflurry",
    "mhcflurry_wt",
    "netmhcpan_el",
    "netmhcpan_ba",
    "mixmhcpred",
    "pepsickle",
    "cavaco_halflife",
)

DEFAULT_TIER_B_PREDICTORS: tuple[str, ...] = (
    "netmhc4",
    "netmhcstabpan",
    "mhcprime",
    "netcleave_i",
    "deeptap",
    "netmhcpan_wt",
)

DEFAULT_HEAVY_PREDICTORS: tuple[str, ...] = (
    "bigmhc_el",
    "caphla_el",
    "caphla_ba",
)

IMMUNOGENICITY_PREDICTORS: tuple[str, ...] = (
    "calis",
    "deepimmuno",
    "weirdo",
    "neoaggbm",
    "iedb_foreignness",
    "tesla",
    "bigmhc_im",
)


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


def _is_finite(val: float) -> bool:
    return not math.isnan(val) and not math.isinf(val)


def normalize_mhc_allele(allele: str) -> str:
    """Normalize an MHC allele name using ``mhcgnomes`` when available.

    Parameters
    ----------
    allele : str
        Raw MHC allele name (human or non-human, e.g. ``HLA-A*02:01``, ``H2-Kb``).

    Returns
    -------
    str
        Canonical normalized allele string.
    """
    raw = str(allele or "").strip()
    if not raw:
        return ""
    try:
        mhcgnomes = importlib.import_module("mhcgnomes")

        parsed = mhcgnomes.parse(raw, raise_on_error=False)
        if parsed is not None:
            return str(parsed.to_string())
    except Exception:
        pass
    return raw


@dataclass(frozen=True)
class PredictorConstraint:
    """Empirical length, allele, flank, and scoring contract for one ``mhctools`` predictor."""

    name: str
    tier: str  # tier_a, tier_b, heavy, immunogenicity
    score_column: str
    min_length: int = 8
    max_length: int = 15
    requires_allele: bool = True
    requires_flanks: bool = False
    min_c_flank: int = 0
    requires_wt_peptide: bool = False
    higher_is_better: bool = True
    unsupported_alleles: tuple[str, ...] = ()
    notes: str = ""


PREDICTOR_CONSTRAINTS: dict[str, PredictorConstraint] = {
    "mhcflurry_no_flank": PredictorConstraint(
        name="mhcflurry_no_flank",
        tier="tier_a",
        score_column="mhcflurry_pres_pr_no_flank",
        min_length=8,
        max_length=15,
        higher_is_better=False,
        notes="MHCflurry presentation percentile rank without flanks.",
    ),
    "mhcflurry": PredictorConstraint(
        name="mhcflurry",
        tier="tier_a",
        score_column="mhcflurry_pres_pr",
        min_length=8,
        max_length=15,
        requires_flanks=True,
        higher_is_better=False,
        notes="MHCflurry presentation percentile rank with 15-aa N/C flanks (+ processing score).",
    ),
    "mhcflurry_proc": PredictorConstraint(
        name="mhcflurry_proc",
        tier="tier_a",
        score_column="mhcflurry_proc",
        min_length=8,
        max_length=15,
        requires_allele=False,
        requires_flanks=True,
        higher_is_better=True,
        notes="MHCflurry antigen processing score with 15-aa flanks.",
    ),
    "mhcflurry_wt": PredictorConstraint(
        name="mhcflurry_wt",
        tier="tier_a",
        score_column="mhcflurry_wt_ba",
        min_length=8,
        max_length=15,
        requires_wt_peptide=True,
        higher_is_better=False,
        notes="MHCflurry WT counterpart affinity for DAI / agretopicity.",
    ),
    "netmhcpan_el": PredictorConstraint(
        name="netmhcpan_el",
        tier="tier_a",
        score_column="netmhcpan_el_pr",
        min_length=8,
        max_length=15,
        higher_is_better=False,
        notes="NetMHCpan 4.2 eluted ligand percentile rank.",
    ),
    "netmhcpan_ba": PredictorConstraint(
        name="netmhcpan_ba",
        tier="tier_a",
        score_column="netmhcpan_ba",
        min_length=8,
        max_length=15,
        higher_is_better=False,
        notes="NetMHCpan 4.2 binding affinity (nM).",
    ),
    "mixmhcpred": PredictorConstraint(
        name="mixmhcpred",
        tier="tier_a",
        score_column="mixmhcpred_pr",
        min_length=8,
        max_length=14,
        higher_is_better=False,
        unsupported_alleles=("HLA-C*07:06",),
        notes="MixMHCpred 2.0.2 (8-14m; lacks HLA-C*07:06).",
    ),
    "pepsickle": PredictorConstraint(
        name="pepsickle",
        tier="tier_a",
        score_column="pepsickle_human_cterm",
        min_length=8,
        max_length=15,
        requires_allele=False,
        requires_flanks=True,
        min_c_flank=3,
        higher_is_better=True,
        notes="Pepsickle (human_only=True, scoring='cterm'); requires len(c_flank) >= 3.",
    ),
    "cavaco_halflife": PredictorConstraint(
        name="cavaco_halflife",
        tier="tier_a",
        score_column="cavaco_halflife",
        min_length=8,
        max_length=15,
        requires_allele=False,
        higher_is_better=True,
        notes="CavacoHalfLife sequence stability feature.",
    ),
    "netmhcpan41": PredictorConstraint(
        name="netmhcpan41",
        tier="tier_b",
        score_column="netmhcpan41_el_pr",
        min_length=8,
        max_length=15,
        higher_is_better=False,
    ),
    "netmhc4": PredictorConstraint(
        name="netmhc4",
        tier="tier_b",
        score_column="netmhc4_ba_pr",
        min_length=8,
        max_length=14,
        higher_is_better=False,
        unsupported_alleles=("HLA-C*03:04", "HLA-C*07:06"),
        notes="NetMHC 4.0 (lacks HLA-C*03:04 and HLA-C*07:06).",
    ),
    "netmhcstabpan": PredictorConstraint(
        name="netmhcstabpan",
        tier="tier_b",
        score_column="netmhcstabpan_hl",
        min_length=8,
        max_length=15,
        higher_is_better=True,
    ),
    "mhcprime": PredictorConstraint(
        name="mhcprime",
        tier="tier_b",
        score_column="mhcprime_score",
        min_length=8,
        max_length=14,
        higher_is_better=True,
    ),
    "netcleave_i": PredictorConstraint(
        name="netcleave_i",
        tier="tier_b",
        score_column="netcleave_i",
        min_length=8,
        max_length=15,
        requires_allele=False,
        requires_flanks=True,
        min_c_flank=3,
        higher_is_better=True,
        notes="NetCleave Class I; requires len(c_flank) >= 3 (otherwise NaN/neutral).",
    ),
    "deeptap": PredictorConstraint(
        name="deeptap",
        tier="tier_b",
        score_column="deeptap",
        min_length=8,
        max_length=15,
        requires_allele=False,
        higher_is_better=True,
    ),
    "netmhcpan_wt": PredictorConstraint(
        name="netmhcpan_wt",
        tier="tier_b",
        score_column="netmhcpan_wt_el_pr",
        min_length=8,
        max_length=15,
        requires_wt_peptide=True,
        higher_is_better=False,
    ),
    "bigmhc_el": PredictorConstraint(
        name="bigmhc_el",
        tier="heavy",
        score_column="bigmhc_el",
        min_length=8,
        max_length=15,
        higher_is_better=True,
    ),
    "caphla_el": PredictorConstraint(
        name="caphla_el",
        tier="heavy",
        score_column="caphla_el",
        min_length=8,
        max_length=15,
        higher_is_better=True,
    ),
    "caphla_ba": PredictorConstraint(
        name="caphla_ba",
        tier="heavy",
        score_column="caphla_ba",
        min_length=8,
        max_length=15,
        higher_is_better=False,
    ),
    "calis": PredictorConstraint(
        name="calis",
        tier="immunogenicity",
        score_column="calis_score",
        min_length=8,
        max_length=11,
        requires_allele=False,
        higher_is_better=True,
    ),
    "deepimmuno": PredictorConstraint(
        name="deepimmuno",
        tier="immunogenicity",
        score_column="deepimmuno_score",
        min_length=9,
        max_length=10,
        higher_is_better=True,
    ),
    "weirdo": PredictorConstraint(
        name="weirdo",
        tier="immunogenicity",
        score_column="weirdo_score",
        min_length=8,
        max_length=11,
        requires_allele=False,
        higher_is_better=True,
    ),
    "neoaggbm": PredictorConstraint(
        name="neoaggbm",
        requires_allele=False,
        tier="immunogenicity",
        score_column="neoaggbm_score",
        min_length=8,
        max_length=11,
        requires_wt_peptide=True,
        higher_is_better=True,
    ),
    "iedb_foreignness": PredictorConstraint(
        name="iedb_foreignness",
        tier="immunogenicity",
        score_column="iedb_foreignness_score",
        min_length=8,
        max_length=11,
        requires_allele=False,
        higher_is_better=True,
    ),
    "tesla": PredictorConstraint(
        name="tesla",
        tier="immunogenicity",
        score_column="tesla_score",
        min_length=8,
        max_length=15,
        higher_is_better=True,
    ),
    "bigmhc_im": PredictorConstraint(
        name="bigmhc_im",
        tier="immunogenicity",
        score_column="bigmhc_im",
        min_length=8,
        max_length=15,
        higher_is_better=True,
    ),
}


def filter_peptides_for_predictor(
    rows: Sequence[Mapping[str, Any]],
    predictor_name: str,
    alleles: Sequence[str],
    *,
    min_c_flank_override: int | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Filter candidate rows and patient alleles to the empirical domain of ``predictor_name``.

    Enforces peptide length bounds, predictor-specific unsupported alleles (via ``mhcgnomes``
    normalization), WT-counterpart availability, and flank-safe cleavage guards
    (``len(c_flank) < min_c_flank`` excluded so callers record ``NaN``/neutral rather than ``0.0``).

    Parameters
    ----------
    rows : Sequence[Mapping[str, Any]]
        Candidate peptide records.
    predictor_name : str
        Key in :data:`PREDICTOR_CONSTRAINTS`.
    alleles : Sequence[str]
        Patient MHC alleles.
    min_c_flank_override : int or None, optional
        Optional override for cleavage C-flank minimum length.

    Returns
    -------
    tuple[list[dict[str, Any]], list[str]]
        ``(eligible_rows, supported_alleles)``.
    """
    key = predictor_name.strip().lower()
    if key not in PREDICTOR_CONSTRAINTS:
        raise ValueError(
            f"Unknown predictor {predictor_name!r}; expected one of {sorted(PREDICTOR_CONSTRAINTS)}"
        )
    spec = PREDICTOR_CONSTRAINTS[key]
    unsup = {normalize_mhc_allele(a) for a in spec.unsupported_alleles}
    supported_alleles = [
        a for a in alleles if normalize_mhc_allele(a) and normalize_mhc_allele(a) not in unsup
    ]
    req_c_flank = spec.min_c_flank if min_c_flank_override is None else max(spec.min_c_flank, min_c_flank_override)

    eligible: list[dict[str, Any]] = []
    for row in rows:
        pep = str(row.get("peptide") or "").strip().upper()
        if not pep or not (spec.min_length <= len(pep) <= spec.max_length):
            continue
        if req_c_flank > 0:
            c_flank = str(row.get("c_flank") or "").strip()
            if len(c_flank) < req_c_flank:
                continue
        if spec.requires_wt_peptide:
            wt = str(row.get("wt_peptide") or "").strip().upper()
            if not wt or len(wt) != len(pep):
                continue
        eligible.append(dict(row))
    return eligible, supported_alleles


def _configure_apple_silicon_torch_guard() -> None:
    """Disable MKL-DNN on Apple Silicon where some PyTorch MHC models hit backend bugs."""
    if platform.system() == "Darwin" and platform.machine().lower() in {"arm64", "aarch64"}:
        try:
            torch = importlib.import_module("torch")
            mkldnn = getattr(getattr(torch, "backends", None), "mkldnn", None)
            if mkldnn is not None and hasattr(mkldnn, "enabled"):
                setattr(mkldnn, "enabled", False)
        except Exception:
            pass


def predictor_scores(predictor_name: str, result: Any) -> dict[str, Any]:
    """Extract canonical columns from one mhctools PeptideResult.

    Parameters
    ----------
    predictor_name : str
        Registered tsarun predictor.
    result : mhctools.PeptideResult
        Predictions for one peptide, possibly empty.

    Returns
    -------
    dict[str, Any]
        Predictor-specific scores, ranks and alleles. Missing numbers are NaN.
    """
    key = predictor_name
    column = PREDICTOR_CONSTRAINTS[key].score_column
    if key in {"pepsickle", "netcleave_i"}:
        cleavage = result.cleavage
        return {column: _safe_float(cleavage.score) if cleavage is not None else math.nan}

    if key in {"mhcflurry", "mhcflurry_no_flank"}:
        presentation = result.best_presentation_by_rank or result.presentation
        allele = presentation.allele if presentation else ""
        if allele:
            affinity = next(iter(result.filter(kind="pMHC_affinity", allele=allele)), None)
        else:
            affinity = result.affinity
        processing = result.processing
        metrics = {
            "pres": _safe_float(presentation.score) if presentation else math.nan,
            "pres_pr": _safe_float(presentation.percentile_rank) if presentation else math.nan,
            "ba": _safe_float(affinity.value) if affinity else math.nan,
            "ba_pr": _safe_float(affinity.percentile_rank) if affinity else math.nan,
            "proc": _safe_float(processing.score) if processing else math.nan,
            "best_allele": allele,
        }
        suffix = "_no_flank" if key == "mhcflurry_no_flank" else ""
        return {f"mhcflurry_{name}{suffix}": value for name, value in metrics.items()}

    if key in {"netmhcpan_el", "netmhcpan41", "netmhcpan_wt", "mixmhcpred", "mhcprime"}:
        pred = result.best_presentation_by_rank or result.presentation
        score = _safe_float(pred.score) if pred else math.nan
        rank = _safe_float(pred.percentile_rank) if pred else math.nan
        if key in {"mixmhcpred", "mhcprime"}:
            return {f"{key}_score": score, f"{key}_pr": rank}
        return {column.removesuffix("_pr"): score, column: rank}

    if key in {"netmhcpan_ba", "netmhc4", "caphla_ba", "mhcflurry_wt"}:
        pred = result.best_by_value("pMHC_affinity") or result.best_affinity_by_rank
        base = column.removesuffix("_pr")
        return {
            base: _safe_float(pred.value) if pred else math.nan,
            f"{base}_pr": _safe_float(pred.percentile_rank) if pred else math.nan,
        }

    if key == "netmhcstabpan":
        pred = result.stability
        return {
            column: _safe_float(pred.value) if pred else math.nan,
            "netmhcstabpan_pr": _safe_float(pred.percentile_rank) if pred else math.nan,
        }

    if key == "cavaco_halflife":
        pred = result.peptide_half_life
        return {column: _safe_float(pred.value) if pred else math.nan}
    if key == "mhcflurry_proc":
        pred = result.processing
    elif key == "deeptap":
        pred = result.tap_transport
    elif key in {"bigmhc_el", "caphla_el"}:
        pred = result.presentation
    elif key in {"iedb_foreignness", "weirdo"}:
        pred = result.foreignness
    else:
        pred = result.immunogenicity
    return {column: _safe_float(pred.score) if pred else math.nan}


def default_mhctools_scorer(
    predictor_name: str,
    rows: Sequence[Mapping[str, Any]],
    alleles: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Score eligible rows using the mhctools PeptideResult API.

    Parameters
    ----------
    predictor_name : str
        Registered tsarun predictor.
    rows : sequence of mappings
        Filtered candidates with peptide, context and optional wild-type sequence.
    alleles : sequence of str
        Supported alleles for this predictor.

    Returns
    -------
    dict
        Scores keyed by candidate peptide, including for wild-type comparisons.
    """
    key = predictor_name.strip().lower()
    spec = PREDICTOR_CONSTRAINTS[key]
    by_peptide = {str(r["peptide"]).strip().upper(): r for r in rows if r.get("peptide")}
    if not by_peptide:
        return {}

    _configure_apple_silicon_torch_guard()
    mhctools = importlib.import_module("mhctools")
    peptides = list(by_peptide)
    kwargs: dict[str, Any] = {}
    if spec.requires_flanks:
        for flank in ("n_flank", "c_flank"):
            kwargs[f"{flank}s"] = [str(r.get(flank) or "").strip().upper() for r in by_peptide.values()]
    inputs = peptides
    if spec.requires_wt_peptide:
        wt = [str(r.get("wt_peptide") or "").strip().upper() for r in by_peptide.values()]
        if key == "neoaggbm":
            kwargs["reference_peptides"] = wt
        else:
            inputs = wt

    if key == "pepsickle":
        model = mhctools.Pepsickle(human_only=True, scoring="cterm")
    elif key == "netcleave_i":
        model = mhctools.NetCleave(mhc_class="I")
    elif key in {"netmhcpan_el", "netmhcpan_ba", "netmhcpan_wt"}:
        mode = "binding_affinity" if key == "netmhcpan_ba" else "elution_score"
        model = mhctools.NetMHCpan42(alleles=list(alleles), mode=mode)
    else:
        names = {
            "mhcflurry": "MHCflurry",
            "mhcflurry_no_flank": "MHCflurry",
            "mhcflurry_wt": "MHCflurry",
            "mhcflurry_proc": "MHCflurry_Processing",
            "mixmhcpred": "MixMHCpred",
            "netmhcpan41": "NetMHCpan41",
            "netmhc4": "NetMHC4",
            "netmhcstabpan": "NetMHCstabpan",
            "mhcprime": "MHCPrime",
            "deeptap": "DeepTAP",
            "bigmhc_el": "BigMHC_EL",
            "bigmhc_im": "BigMHC_IM",
            "caphla_el": "CapHLA_EL",
            "caphla_ba": "CapHLA_BA",
            "calis": "Calis",
            "deepimmuno": "DeepImmuno",
            "weirdo": "WEIRDO",
            "cavaco_halflife": "CavacoHalfLife",
            "iedb_foreignness": "IEDBForeignness",
            "neoaggbm": "NeoAgGBM",
        }
        if key not in names:
            raise ValueError(f"No standalone mhctools predictor for {key!r}")
        predictor_cls = getattr(mhctools, names[key])
        model = predictor_cls(alleles=list(alleles)) if spec.requires_allele else predictor_cls()

    results = {}
    # Empty NetCleave results carry no peptide ID. Match them by position only.
    for peptide, requested, result in zip(peptides, inputs, model.predict(inputs, **kwargs), strict=True):
        if result.peptide and result.peptide.upper() != requested:
            raise ValueError(f"{key} returned {result.peptide!r} for {requested!r}")
        results[peptide] = predictor_scores(key, result)
    return results


ScorerCallable = Callable[[str, Sequence[Mapping[str, Any]], Sequence[str]], Mapping[str, Mapping[str, Any]]]


class CheckpointedPredictorRunner:
    """Two-tier per-predictor checkpointed scoring engine with clean resume semantics.

    Each predictor writes an independent TSV checkpoint under ``cache_dir/v2/<predictor>.tsv``.
    Interrupting a sweep never discards completed predictors: re-running immediately reloads
    existing checkpoints and only executes remaining predictors.
    """

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        scorer_fn: ScorerCallable | None = None,
        min_cleavage_c_flank: int = 3,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.scorer_fn: ScorerCallable = scorer_fn or default_mhctools_scorer
        self.min_cleavage_c_flank = min_cleavage_c_flank

    def checkpoint_path(self, predictor_name: str) -> Path:
        safe = predictor_name.strip().lower().replace("/", "_")
        # Pre-0.7 checkpoints used different columns and lost nested mhctools scores.
        return self.cache_dir / "v2" / f"{safe}.tsv"

    def run_predictor(
        self,
        predictor_name: str,
        rows: Sequence[Mapping[str, Any]],
        alleles: Sequence[str],
    ) -> tuple[dict[str, dict[str, Any]], bool]:
        """Run one predictor (or load from checkpoint), returning ``(peptide_scores, from_cache)``."""
        key = predictor_name.strip().lower()
        spec = PREDICTOR_CONSTRAINTS[key]
        ckpt = self.checkpoint_path(key)
        if ckpt.is_file():
            loaded: dict[str, dict[str, Any]] = {}
            for rec in load_tsv_records(ckpt):
                pep = str(rec.get("peptide") or "").strip().upper()
                if not pep:
                    continue
                vals: dict[str, Any] = {}
                for k, v in rec.items():
                    if k == "peptide":
                        continue
                    fval = _safe_float(v)
                    vals[k] = fval if _is_finite(fval) else (math.nan if v == "" else v)
                loaded[pep] = vals
            return loaded, True

        min_cf = self.min_cleavage_c_flank if spec.min_c_flank > 0 else 0
        eligible, sup_alleles = filter_peptides_for_predictor(
            rows,
            key,
            alleles,
            min_c_flank_override=min_cf if min_cf > 0 else None,
        )
        if spec.requires_allele and not sup_alleles:
            LOGGER.warning("Predictor %s supports 0 of patient alleles %s; emitting NaNs", key, list(alleles))
            scores: dict[str, dict[str, Any]] = {}
        elif not eligible:
            scores = {}
        else:
            raw_scores = self.scorer_fn(key, eligible, sup_alleles)
            scores = {str(p).upper(): dict(v) for p, v in raw_scores.items()}

        # Ensure ineligible peptides (e.g. len(c_flank) < 3 or unsupported length) get explicit NaN
        out_rows: list[dict[str, Any]] = []
        seen_peps: set[str] = set()
        for r in rows:
            pep = str(r.get("peptide") or "").strip().upper()
            if not pep or pep in seen_peps:
                continue
            seen_peps.add(pep)
            entry = dict(scores.get(pep, {spec.score_column: math.nan}))
            entry.setdefault(spec.score_column, math.nan)
            scores[pep] = entry
            out_rows.append({"peptide": pep, **entry})

        write_tsv_records(out_rows, ckpt)
        return scores, False

    def run_two_tier_sweep(
        self,
        rows: Sequence[Mapping[str, Any]],
        alleles: Sequence[str],
        *,
        tier_a_predictors: Sequence[str] = DEFAULT_TIER_A_PREDICTORS,
        tier_b_predictors: Sequence[str] = DEFAULT_TIER_B_PREDICTORS,
        heavy_predictors: Sequence[str] = (),
        tier_b_screen_pct: float = 3.0,
        heavy_screen_pct: float = 1.0,
    ) -> tuple[list[dict[str, Any]], dict[str, str]]:
        """Execute Tier-A (full union) -> Tier-B (<=3% screen) -> Heavy (<=1% screen) sweep.

        Returns ``(annotated_rows, status_by_predictor)`` where status is ``"cached"`` or ``"computed"``.
        """
        working = [dict(r) for r in rows]
        status: dict[str, str] = {}

        def _merge_scores(pred_name: str, subset: Sequence[Mapping[str, Any]]) -> None:
            scores, from_cache = self.run_predictor(pred_name, subset, alleles)
            status[pred_name] = "cached" if from_cache else "computed"
            spec = PREDICTOR_CONSTRAINTS[pred_name.strip().lower()]
            for rec in working:
                pep = str(rec.get("peptide") or "").strip().upper()
                if pep in scores:
                    for k, v in scores[pep].items():
                        rec[k] = v
                else:
                    rec.setdefault(spec.score_column, math.nan)

        # Tier A on full unfiltered candidate union
        for pred in tier_a_predictors:
            _merge_scores(pred, working)

        # Tier B screen: any Tier-A EL/presentation percentile <= tier_b_screen_pct
        def _best_tier_a_pct(rec: Mapping[str, Any]) -> float:
            vals = [
                _safe_float(rec.get(col))
                for col in ("mhcflurry_pres_pr", "mhcflurry_pres_pr_no_flank", "netmhcpan_el_pr", "mixmhcpred_pr")
            ]
            finite = [v for v in vals if _is_finite(v)]
            return min(finite) if finite else math.inf

        if tier_b_predictors:
            tier_b_rows = [r for r in working if _best_tier_a_pct(r) <= tier_b_screen_pct]
            for pred in tier_b_predictors:
                _merge_scores(pred, tier_b_rows)

        if heavy_predictors:
            heavy_rows = [r for r in working if _best_tier_a_pct(r) <= heavy_screen_pct]
            for pred in heavy_predictors:
                _merge_scores(pred, heavy_rows)

        return working, status


def _zscore_column(rows: Sequence[Mapping[str, Any]], col: str, *, higher_is_better: bool) -> list[float]:
    raw = [_safe_float(r.get(col)) for r in rows]
    finite = [v for v in raw if _is_finite(v)]
    if len(finite) < 2:
        return [0.0 for _ in rows]
    mean = sum(finite) / len(finite)
    var = sum((v - mean) ** 2 for v in finite) / len(finite)
    std = math.sqrt(var) if var > 1e-12 else 1.0
    sign = 1.0 if higher_is_better else -1.0
    return [sign * (v - mean) / std if _is_finite(v) else 0.0 for v in raw]


def _passes_cleavage_neutral(value: float, threshold: float) -> bool:
    """Flank-safe cleavage gate: missing/NaN (e.g. len(c_flank) < 3) is treated as neutral (True)."""
    if not _is_finite(value):
        return True
    return value >= threshold


def score_and_prioritize_candidates(
    rows: Sequence[Mapping[str, Any]],
    *,
    preset: str = "practical_100pct",
    rna_gate: str = "patient_alt_tpm_025",
    min_alt_tpm: float = 0.25,
    min_gene_tpm: float = 0.0,
    oncoref_quantile: str = "p80",
    oncoref_min_tpm: float = 2.0,
    include_immunogenicity_tier: bool = False,
) -> list[dict[str, Any]]:
    """Apply RNA gates, presentation prioritization composite, and optional Stage-2 immunogenicity tier.

    Strictly separates physical HLA-I presentation + RNA expression ranking (``priority_score``)
    from T-cell immunogenicity / agretopicity features (``immunogenicity_score``), which are
    only emitted as a distinct Stage-2 column when ``include_immunogenicity_tier=True``.

    Parameters
    ----------
    rows : Sequence[Mapping[str, Any]]
        Annotated candidate peptide records.
    preset : str, optional
        One of ``practical_100pct``, ``rna_filtered_multi_el``, or ``custom``.
    rna_gate : str, optional
        Named RNA gate from :data:`tsarun.rna.RNA_FILTER_PRESETS`.
    min_alt_tpm : float, optional
        Minimum ``alt_tpm`` threshold for ``patient_alt_tpm_025`` (default ``0.25``).
    min_gene_tpm : float, optional
        Optional additional ``tpm`` floor (default ``0.0``).
    oncoref_quantile : str, optional
        OncoRef quantile for DNA-only fallback (default ``p80``).
    oncoref_min_tpm : float, optional
        OncoRef TPM cutoff for DNA-only fallback (default ``2.0``).
    include_immunogenicity_tier : bool, optional
        When ``True``, computes a separate ``immunogenicity_score`` column without altering
        ``priority_score`` (default ``False``).

    Returns
    -------
    list[dict[str, Any]]
        Candidates sorted descending by ``priority_score`` with deterministic tie-breaking.
    """
    eff_preset = preset.strip().lower()
    if eff_preset not in PRIORITIZATION_PRESETS:
        raise ValueError(
            f"Unsupported prioritization preset {preset!r}; expected one of {PRIORITIZATION_PRESETS}"
        )
    if rna_gate.strip().lower() not in RNA_FILTER_PRESETS:
        raise ValueError(f"Unsupported rna_gate {rna_gate!r}; expected one of {RNA_FILTER_PRESETS}")
    if oncoref_quantile.strip().lower() not in VALID_ONCOREF_QUANTILES:
        raise ValueError(
            f"Unsupported oncoref_quantile {oncoref_quantile!r}; expected one of {VALID_ONCOREF_QUANTILES}"
        )

    out = [dict(r) for r in rows]
    if not out:
        return out

    # Compute log1p RNA helper features for z-score composite
    for rec in out:
        obsolete = {"mf_flank_pres_pct", "mf_noflank_pres_pct", "nmp42_el_pct", "nmp42_ba_nm"}.intersection(rec)
        if obsolete:
            raise ValueError(f"Regenerate 0.6 predictor columns {sorted(obsolete)} before prioritizing")
        if not rec.get("best_allele"):
            rec["best_allele"] = rec.get("mhcflurry_best_allele") or rec.get("mhcflurry_best_allele_no_flank") or ""
        at = _safe_float(rec.get("alt_tpm"))
        gt = _safe_float(rec.get("tpm"))
        oq = _safe_float(rec.get(f"oncoref_{oncoref_quantile.lower()}"))
        rec["_log_alt_tpm"] = math.log1p(max(0.0, at)) if _is_finite(at) else math.nan
        rec["_log_gene_tpm"] = math.log1p(max(0.0, gt)) if _is_finite(gt) else math.nan
        rec["_log_oncoref"] = math.log1p(max(0.0, oq)) if _is_finite(oq) else math.nan

    # Presentation-only weighted z-score components (never includes immunogenicity/DAI)
    pres_components: list[tuple[str, bool, float]] = [
        ("mhcflurry_pres_pr", False, 1.5),
        ("mhcflurry_pres_pr_no_flank", False, 1.0),
        ("netmhcpan_el_pr", False, 1.2),
        ("mixmhcpred_pr", False, 0.7),
        ("bigmhc_el", True, 0.9),
        ("caphla_el", True, 1.0),
        ("mhcprime_score", True, 0.8),
        ("netmhcstabpan_hl", True, 0.7),
        ("mhcflurry_proc", True, 0.8),
        ("pepsickle_human_cterm", True, 0.4),
        ("netcleave_i", True, 0.5),
        ("deeptap", True, 0.4),
        ("_log_alt_tpm", True, 1.4),
        ("_log_gene_tpm", True, 0.6),
        ("_log_oncoref", True, 0.4),
    ]

    z_cols: list[tuple[list[float], float]] = []
    for col, hib, weight in pres_components:
        if any(_is_finite(_safe_float(r.get(col))) for r in out):
            z_cols.append((_zscore_column(out, col, higher_is_better=hib), weight))

    immuno_cols: list[tuple[list[float], float]] = []
    if include_immunogenicity_tier:
        for col, hib in (
            ("bigmhc_im", True),
            ("calis_score", True),
            ("weirdo_score", True),
            ("iedb_foreignness_score", True),
            ("neoaggbm_score", True),
            ("deepimmuno_score", True),
            ("tesla_score", True),
        ):
            if any(_is_finite(_safe_float(r.get(col))) for r in out):
                immuno_cols.append((_zscore_column(out, col, higher_is_better=hib), 1.0))

    total_w = sum(w for _, w in z_cols) or 1.0
    total_imm_w = sum(w for _, w in immuno_cols) or 1.0

    for idx, rec in enumerate(out):
        pass_rna = evaluate_rna_gate(
            rec,
            preset=rna_gate,
            min_alt_tpm=min_alt_tpm,
            min_gene_tpm=max(min_gene_tpm, 5.0) if rna_gate == "patient_gene_tpm_5" else min_gene_tpm,
            oncoref_quantile=oncoref_quantile,
            oncoref_min_tpm=oncoref_min_tpm,
        )
        if pass_rna and min_gene_tpm > 0 and rna_gate != "patient_gene_tpm_5":
            gt = _safe_float(rec.get("tpm"))
            if _is_finite(gt) and gt < min_gene_tpm:
                pass_rna = False

        mhcflurry_rank = _safe_float(rec.get("mhcflurry_pres_pr"))
        if not _is_finite(mhcflurry_rank):
            mhcflurry_rank = _safe_float(rec.get("mhcflurry_pres_pr_no_flank"))
        netmhcpan_rank = _safe_float(rec.get("netmhcpan_el_pr"))
        pep_clv = _safe_float(rec.get("pepsickle_human_cterm"))
        nc_clv = _safe_float(rec.get("netcleave_i"))

        pass_mhcflurry = (not _is_finite(mhcflurry_rank)) or (mhcflurry_rank <= 0.5)
        pass_netmhcpan = (not _is_finite(netmhcpan_rank)) or (netmhcpan_rank <= 2.5)
        pass_clv = _passes_cleavage_neutral(pep_clv, 0.015) and _passes_cleavage_neutral(nc_clv, 0.05)
        pass_practical = bool(pass_rna and pass_mhcflurry and pass_netmhcpan and pass_clv)

        comp = sum(zs[idx] * w for zs, w in z_cols) / total_w
        if eff_preset == "practical_100pct":
            score = (10.0 + comp) if pass_practical else comp
        elif eff_preset == "rna_filtered_multi_el":
            score = (5.0 + comp) if pass_rna else (comp - 5.0)
        else:
            score = comp

        rec["pass_rna_gate"] = pass_rna
        rec["pass_practical_100pct"] = pass_practical
        rec["priority_score"] = round(score, 6)
        if include_immunogenicity_tier:
            imm_val = sum(zs[idx] * w for zs, w in immuno_cols) / total_imm_w if immuno_cols else math.nan
            rec["immunogenicity_score"] = round(imm_val, 6) if _is_finite(imm_val) else math.nan

        rec.pop("_log_alt_tpm", None)
        rec.pop("_log_gene_tpm", None)
        rec.pop("_log_oncoref", None)

    out.sort(
        key=lambda r: (
            -_safe_float(r.get("priority_score"), -math.inf),
            str(r.get("peptide") or ""),
            str(r.get("mutation_id") or ""),
        )
    )
    for rank, rec in enumerate(out, 1):
        rec["priority_rank"] = rank
    return out


def build_prioritization_sweep_reports(
    rows: Sequence[Mapping[str, Any]],
    *,
    ms_truth_peptides: Sequence[str] | None = None,
    out_dir: str | Path | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Build structured decoupled Part 1 & Part 2 sweep reports (TSV-ready).

    Emits:
    - ``part1_sequence_identification.tsv``: per-run/pipeline sequence recovery & burden.
    - ``part2_threshold_matrix.tsv``: candidate counts & MS recall across standard threshold × RNA rules.
    - ``part2_threshold_sensitivity.tsv``: sensitivity/precision sweep across ``MHCflurry`` & ``alt_tpm`` cutoffs.
    - ``part2_100pct_sensitivity.tsv``: exact 100%-sensitivity bottleneck thresholds (when ``ms_truth_peptides`` supplied).
    """
    truth = {p.strip().upper() for p in (ms_truth_peptides or ()) if p.strip()}
    total_n = len(rows)

    # Part 1: Sequence-only recovery by run_id/source_runs
    by_run: dict[str, set[str]] = {}
    all_peps: set[str] = set()
    for r in rows:
        pep = str(r.get("peptide") or "").strip().upper()
        if not pep:
            continue
        all_peps.add(pep)
        runs_raw = str(r.get("source_runs") or r.get("run_id") or "union").strip()
        for rid in [tok.strip() for tok in runs_raw.replace(";", ",").split(",") if tok.strip()]:
            by_run.setdefault(rid, set()).add(pep)

    part1_rows: list[dict[str, Any]] = []
    for rid, peps in sorted(by_run.items()):
        hits = len(peps & truth) if truth else 0
        part1_rows.append(
            {
                "run_id": rid,
                "n_peptides": len(peps),
                "n_ms_hits": hits if truth else "",
                "recall": round(hits / len(truth), 4) if truth else "",
            }
        )
    part1_rows.append(
        {
            "run_id": "UNION_ALL",
            "n_peptides": len(all_peps),
            "n_ms_hits": len(all_peps & truth) if truth else "",
            "recall": round(len(all_peps & truth) / len(truth), 4) if truth else "",
        }
    )

    # Part 2: Threshold × RNA matrix
    rules: list[tuple[str, Callable[[Mapping[str, Any]], bool]]] = [
        ("unfiltered", lambda _r: True),
        ("alt_tpm>=0.25", lambda r: evaluate_rna_gate(r, "patient_alt_tpm_025")),
        ("n_alt_reads>1", lambda r: evaluate_rna_gate(r, "patient_n_alt_reads_gt1")),
        ("oncoref_p80>=2.0", lambda r: evaluate_rna_gate(r, "oncoref_p80_2")),
        ("mhcflurry_pres_pr<=0.5%", lambda r: _safe_float(r.get("mhcflurry_pres_pr"), math.inf) <= 0.5),
        ("netmhcpan_el_pr<=2.0%", lambda r: _safe_float(r.get("netmhcpan_el_pr"), math.inf) <= 2.0),
        ("netmhcpan_ba<=500nM", lambda r: _safe_float(r.get("netmhcpan_ba"), math.inf) <= 500.0),
        (
            "practical_100pct",
            lambda r: bool(r.get("pass_practical_100pct")),
        ),
    ]
    matrix_rows: list[dict[str, Any]] = []
    for rule_name, pred_fn in rules:
        kept = [r for r in rows if pred_fn(r)]
        kept_peps = {str(r.get("peptide") or "").strip().upper() for r in kept}
        hits = len(kept_peps & truth) if truth else 0
        prec = (hits / len(kept)) if (truth and kept) else 0.0
        matrix_rows.append(
            {
                "rule": rule_name,
                "n_candidates": len(kept),
                "fraction_retained": round(len(kept) / total_n, 4) if total_n else 0.0,
                "n_ms_hits": hits if truth else "",
                "sensitivity": round(hits / len(truth), 4) if truth else "",
                "precision": round(prec, 5) if truth else "",
            }
        )

    # Sensitivity curve over alt_tpm & mhcflurry_pres_pr cutoffs
    sens_rows: list[dict[str, Any]] = []
    for mhcflurry_cutoff in (0.25, 0.5, 1.0, 2.0, 3.0):
        for rna_cut in (0.0, 0.25, 0.5, 1.0):
            kept = [
                r
                for r in rows
                if _safe_float(r.get("mhcflurry_pres_pr"), math.inf) <= mhcflurry_cutoff
                and (rna_cut == 0.0 or _safe_float(r.get("alt_tpm"), -1.0) >= rna_cut)
            ]
            kept_peps = {str(r.get("peptide") or "").strip().upper() for r in kept}
            hits = len(kept_peps & truth) if truth else 0
            sens_rows.append(
                {
                    "mhcflurry_pres_pr_max": mhcflurry_cutoff,
                    "min_alt_tpm": rna_cut,
                    "n_candidates": len(kept),
                    "n_ms_hits": hits if truth else "",
                    "sensitivity": round(hits / len(truth), 4) if truth else "",
                }
            )

    # Exact 100%-sensitivity bottleneck table when truth is supplied
    exact_100_rows: list[dict[str, Any]] = []
    if truth:
        truth_rows = [r for r in rows if str(r.get("peptide") or "").strip().upper() in truth]
        for col, hib in (
            ("mhcflurry_pres_pr", False),
            ("mhcflurry_pres_pr_no_flank", False),
            ("netmhcpan_el_pr", False),
            ("netmhcpan_ba", False),
            ("alt_tpm", True),
            ("oncoref_p80", True),
        ):
            t_vals = [(_safe_float(r.get(col)), str(r.get("peptide") or "")) for r in truth_rows]
            finite_t = [(v, p) for v, p in t_vals if _is_finite(v)]
            if not finite_t:
                continue
            bottleneck_val, bottleneck_pep = min(finite_t) if hib else max(finite_t)
            passing = [
                r
                for r in rows
                if _is_finite(_safe_float(r.get(col)))
                and ((_safe_float(r.get(col)) >= bottleneck_val) if hib else (_safe_float(r.get(col)) <= bottleneck_val))
            ]
            exact_100_rows.append(
                {
                    "feature": col,
                    "direction": ">=" if hib else "<=",
                    "exact_100pct_threshold": round(bottleneck_val, 5),
                    "bottleneck_peptide": bottleneck_pep,
                    "n_candidates": len(passing),
                    "n_ms_hits_covered": len(finite_t),
                    "precision": round(len(finite_t) / len(passing), 5) if passing else 0.0,
                }
            )

    reports = {
        "part1_sequence_identification.tsv": part1_rows,
        "part2_threshold_matrix.tsv": matrix_rows,
        "part2_threshold_sensitivity.tsv": sens_rows,
        "part2_100pct_sensitivity.tsv": exact_100_rows,
    }
    if out_dir is not None:
        out_root = Path(out_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        for fname, table in reports.items():
            if table:
                write_tsv_records(table, out_root / fname)
    return reports
