"""Greedy vaccine/panel selection strategies and diversity scorecards (``tsarun select``).

Implements five deterministic selection strategies for fixed clinical panel budgets ``K``:
``global_topk``, ``mut_cap``, ``allele_round_robin``, ``class_stratified``, and
``submodular_coverage`` (recommended default).
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .prioritize import normalize_mhc_allele
from .rna import load_tsv_records, write_tsv_records

SELECTION_STRATEGIES: tuple[str, ...] = (
    "global_topk",
    "mut_cap",
    "allele_round_robin",
    "class_stratified",
    "submodular_coverage",
)

_SNV_CLASSES: frozenset[str] = frozenset({"snv", "missense", "missense_variant", "point_mutation"})
_SAFE_FASTA_ID_RE = re.compile(r"[^A-Za-z0-9._:|/-]+")


def _safe_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return default if (math.isnan(value) or math.isinf(value)) else float(value)
    text = str(value).strip()
    if not text or text.lower() in {"na", "nan", "none", "."}:
        return default
    try:
        v = float(text)
        return default if (math.isnan(v) or math.isinf(v)) else v
    except ValueError:
        return default


def is_nonsnv_variant_class(variant_class: str) -> bool:
    """Return ``True`` when ``variant_class`` denotes a non-SNV neoantigen (frameshift, fusion, indel, splice)."""
    cleaned = str(variant_class or "").strip().lower()
    if not cleaned:
        return False
    return cleaned not in _SNV_CLASSES


def compute_allele_entropy_bits(allele_counts: Mapping[str, int]) -> float:
    """Compute Shannon entropy in bits across allele counts."""
    total = sum(c for c in allele_counts.values() if c > 0)
    if total <= 0:
        return 0.0
    entropy = 0.0
    for count in allele_counts.values():
        if count > 0:
            p = count / total
            entropy -= p * math.log2(p)
    return entropy


@dataclass(frozen=True)
class PanelScorecard:
    """Diversity and target-coverage summary for a selected peptide panel."""

    strategy: str
    budget: int
    n_selected: int
    unique_mutations: int
    allele_entropy_bits: float
    min_peptides_per_allele: int
    allele_counts: dict[str, int]
    nonsnv_count: int
    nonsnv_fraction: float
    mean_priority_score: float
    ms_hits_recovered: int | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "schema": "tsarun.panel_scorecard.v1",
            "strategy": self.strategy,
            "budget": self.budget,
            "n_selected": self.n_selected,
            "unique_mutations": self.unique_mutations,
            "allele_entropy_bits": round(self.allele_entropy_bits, 4),
            "min_peptides_per_allele": self.min_peptides_per_allele,
            "allele_counts": dict(self.allele_counts),
            "nonsnv_count": self.nonsnv_count,
            "nonsnv_fraction": round(self.nonsnv_fraction, 4),
            "mean_priority_score": round(self.mean_priority_score, 5),
        }
        if self.ms_hits_recovered is not None:
            out["ms_hits_recovered"] = self.ms_hits_recovered
        return out


def _candidate_sort_key(
    rec: Mapping[str, Any],
    *,
    score_column: str,
    mutation_column: str,
    allele_column: str,
) -> tuple[float, str, str, str]:
    return (
        -_safe_float(rec.get(score_column), -math.inf),
        str(rec.get("peptide") or "").upper(),
        str(rec.get(mutation_column) or ""),
        normalize_mhc_allele(str(rec.get(allele_column) or "")),
    )


def _mutation_key(rec: Mapping[str, Any], mutation_column: str, fallback_idx: int) -> str:
    raw = str(rec.get(mutation_column) or rec.get("variant") or rec.get("gene") or "").strip()
    return raw or f"mut_{fallback_idx}"


def _best_allele_for_row(
    rec: Mapping[str, Any],
    allele_column: str,
    per_allele_scores: Mapping[str, Mapping[str, float]] | None,
    target_alleles: Sequence[str],
) -> str:
    pep = str(rec.get("peptide") or "").strip().upper()
    if per_allele_scores and pep in per_allele_scores:
        amap = per_allele_scores[pep]
        eligible = [
            (score, normalize_mhc_allele(al))
            for al, score in amap.items()
            if (not target_alleles or normalize_mhc_allele(al) in target_alleles)
        ]
        if eligible:
            eligible.sort(key=lambda x: (-x[0], x[1]))
            return eligible[0][1]
    return normalize_mhc_allele(str(rec.get(allele_column) or rec.get("allele") or ""))


def select_panel(
    candidates: Sequence[Mapping[str, Any]],
    *,
    budget: int = 50,
    strategy: str = "submodular_coverage",
    alleles: Sequence[str] = (),
    per_allele_scores: Mapping[str, Mapping[str, float]] | None = None,
    score_column: str = "priority_score",
    mutation_column: str = "mutation_id",
    allele_column: str = "best_allele",
    class_column: str = "variant_class",
    max_per_mutation: int = 2,
    nonsnv_quota: float = 0.25,
    allele_balance_weight: float = 0.35,
    nonsnv_boost: float = 0.15,
    mutation_decay: float = 0.5,
    ms_truth_peptides: Sequence[str] | None = None,
) -> tuple[list[dict[str, Any]], PanelScorecard]:
    """Select a fixed-size neoantigen panel using one of five deterministic greedy strategies.

    Parameters
    ----------
    candidates : Sequence[Mapping[str, Any]]
        Ranked candidate peptide records.
    budget : int, optional
        Panel size ``K`` (must be >= 1; default ``50``).
    strategy : str, optional
        One of ``global_topk``, ``mut_cap``, ``allele_round_robin``, ``class_stratified``,
        or ``submodular_coverage`` (recommended default).
    alleles : Sequence[str], optional
        Patient MHC alleles tracked for round-robin balance and entropy scorecards.
    per_allele_scores : Mapping[str, Mapping[str, float]] or None, optional
        Optional ``peptide -> {allele -> score}`` matrix (higher is better) for
        ``allele_round_robin`` and ``submodular_coverage``.
    score_column : str, optional
        Priority score column name (default ``priority_score``).
    mutation_column : str, optional
        Unique mutation identifier column name (default ``mutation_id``).
    allele_column : str, optional
        Best-presenting MHC allele column name (default ``best_allele``).
    class_column : str, optional
        Variant class column name (default ``variant_class``).
    max_per_mutation : int, optional
        Maximum peptides per unique mutation for ``mut_cap``, ``allele_round_robin``,
        ``class_stratified``, and ``submodular_coverage`` (default ``2``).
    nonsnv_quota : float, optional
        Target non-SNV fraction in ``[0, 1]`` for ``class_stratified`` (default ``0.25``).
    allele_balance_weight : float, optional
        Weight on underrepresented-allele marginal gain in ``submodular_coverage`` (default ``0.35``).
    nonsnv_boost : float, optional
        Additive diversity boost for non-SNV candidates in ``submodular_coverage`` (default ``0.15``).
    mutation_decay : float, optional
        Multiplicative diminishing-returns factor in ``(0, 1]`` for repeated mutations
        in ``submodular_coverage`` (default ``0.5``).
    ms_truth_peptides : Sequence[str] or None, optional
        Optional ground-truth MS peptides for reporting ``ms_hits_recovered``.

    Returns
    -------
    tuple[list[dict[str, Any]], PanelScorecard]
        Selected candidate rows (with ``selection_rank``, ``selection_strategy``, and
        ``selected_allele`` stamped) and the corresponding :class:`PanelScorecard`.
    """
    strat = strategy.strip().lower()
    if strat not in SELECTION_STRATEGIES:
        raise ValueError(
            f"Unsupported selection strategy {strategy!r}; expected one of {SELECTION_STRATEGIES}"
        )
    if budget < 1:
        raise ValueError(f"budget must be >= 1, got {budget}")
    if max_per_mutation < 1:
        raise ValueError(f"max_per_mutation must be >= 1, got {max_per_mutation}")
    if not (0.0 <= nonsnv_quota <= 1.0):
        raise ValueError(f"nonsnv_quota must be in [0, 1], got {nonsnv_quota}")
    if not (0.0 < mutation_decay <= 1.0):
        raise ValueError(f"mutation_decay must be in (0, 1], got {mutation_decay}")

    norm_alleles = list(dict.fromkeys(normalize_mhc_allele(a) for a in alleles if str(a).strip()))
    norm_per_allele: dict[str, dict[str, float]] | None = None
    if per_allele_scores is not None:
        norm_per_allele = {
            str(pep).strip().upper(): {normalize_mhc_allele(al): float(sc) for al, sc in amap.items()}
            for pep, amap in per_allele_scores.items()
        }

    # Deduplicate input rows by peptide keeping the highest-scoring occurrence
    dedup_rows: dict[str, dict[str, Any]] = {}
    for row in candidates:
        pep = str(row.get("peptide") or "").strip().upper()
        if not pep:
            continue
        rec = dict(row)
        rec["peptide"] = pep
        prev = dedup_rows.get(pep)
        if prev is None or _candidate_sort_key(
            rec, score_column=score_column, mutation_column=mutation_column, allele_column=allele_column
        ) < _candidate_sort_key(
            prev, score_column=score_column, mutation_column=mutation_column, allele_column=allele_column
        ):
            dedup_rows[pep] = rec

    pool = sorted(
        dedup_rows.values(),
        key=lambda r: _candidate_sort_key(
            r, score_column=score_column, mutation_column=mutation_column, allele_column=allele_column
        ),
    )

    if not norm_alleles:
        inferred = [
            normalize_mhc_allele(str(r.get(allele_column) or r.get("allele") or ""))
            for r in pool
            if str(r.get(allele_column) or r.get("allele") or "").strip()
        ]
        norm_alleles = list(dict.fromkeys(inferred))

    selected: list[dict[str, Any]] = []
    mut_counts: dict[str, int] = {}
    allele_counts: dict[str, int] = {a: 0 for a in norm_alleles}

    def _record_pick(rec: dict[str, Any], mut_k: str, picked_allele: str) -> None:
        picked = dict(rec)
        picked["selection_rank"] = len(selected) + 1
        picked["selection_strategy"] = strat
        picked["selected_allele"] = picked_allele
        selected.append(picked)
        mut_counts[mut_k] = mut_counts.get(mut_k, 0) + 1
        if picked_allele:
            allele_counts[picked_allele] = allele_counts.get(picked_allele, 0) + 1

    if strat == "global_topk":
        for idx, rec in enumerate(pool[:budget]):
            mut_k = _mutation_key(rec, mutation_column, idx)
            al = _best_allele_for_row(rec, allele_column, norm_per_allele, norm_alleles)
            _record_pick(rec, mut_k, al)

    elif strat == "mut_cap":
        for idx, rec in enumerate(pool):
            if len(selected) >= budget:
                break
            mut_k = _mutation_key(rec, mutation_column, idx)
            if mut_counts.get(mut_k, 0) >= max_per_mutation:
                continue
            al = _best_allele_for_row(rec, allele_column, norm_per_allele, norm_alleles)
            _record_pick(rec, mut_k, al)

    elif strat == "allele_round_robin":
        remaining = list(enumerate(pool))
        rr_alleles = norm_alleles or [""]
        while len(selected) < budget and remaining:
            picked_in_round = False
            for target_al in rr_alleles:
                if len(selected) >= budget:
                    break
                best_pos: int | None = None
                best_key: tuple[float, str, str] | None = None
                for pos, (orig_idx, rec) in enumerate(remaining):
                    mut_k = _mutation_key(rec, mutation_column, orig_idx)
                    if mut_counts.get(mut_k, 0) >= max_per_mutation:
                        continue
                    pep = str(rec["peptide"])
                    if norm_per_allele is not None and pep in norm_per_allele and target_al in norm_per_allele[pep]:
                        al_score = norm_per_allele[pep][target_al]
                    else:
                        row_al = normalize_mhc_allele(str(rec.get(allele_column) or rec.get("allele") or ""))
                        if target_al and row_al != target_al:
                            continue
                        al_score = _safe_float(rec.get(score_column), -math.inf)
                    cand_key = (-al_score, pep, mut_k)
                    if best_key is None or cand_key < best_key:
                        best_key = cand_key
                        best_pos = pos
                if best_pos is not None:
                    orig_idx, rec = remaining.pop(best_pos)
                    mut_k = _mutation_key(rec, mutation_column, orig_idx)
                    al = target_al or _best_allele_for_row(rec, allele_column, norm_per_allele, norm_alleles)
                    _record_pick(rec, mut_k, al)
                    picked_in_round = True
            if not picked_in_round:
                # Fill any leftover slots from remaining eligible pool if some alleles ran out
                for pos, (orig_idx, rec) in list(enumerate(remaining)):
                    if len(selected) >= budget:
                        break
                    mut_k = _mutation_key(rec, mutation_column, orig_idx)
                    if mut_counts.get(mut_k, 0) >= max_per_mutation:
                        continue
                    al = _best_allele_for_row(rec, allele_column, norm_per_allele, norm_alleles)
                    _record_pick(rec, mut_k, al)
                    remaining.remove((orig_idx, rec))
                break

    elif strat == "class_stratified":
        nonsnv_target = int(round(budget * nonsnv_quota))
        nonsnv_pool = [(i, r) for i, r in enumerate(pool) if is_nonsnv_variant_class(str(r.get(class_column) or ""))]
        snv_pool = [(i, r) for i, r in enumerate(pool) if not is_nonsnv_variant_class(str(r.get(class_column) or ""))]
        chosen_peps: set[str] = set()

        def _take_from(subpool: Sequence[tuple[int, dict[str, Any]]], limit: int) -> None:
            taken = 0
            for orig_idx, rec in subpool:
                if taken >= limit or len(selected) >= budget:
                    break
                if rec["peptide"] in chosen_peps:
                    continue
                mut_k = _mutation_key(rec, mutation_column, orig_idx)
                if mut_counts.get(mut_k, 0) >= max_per_mutation:
                    continue
                al = _best_allele_for_row(rec, allele_column, norm_per_allele, norm_alleles)
                _record_pick(rec, mut_k, al)
                chosen_peps.add(str(rec["peptide"]))
                taken += 1

        _take_from(nonsnv_pool, nonsnv_target)
        _take_from(snv_pool, budget - len(selected))
        if len(selected) < budget:
            _take_from(nonsnv_pool, budget - len(selected))

    elif strat == "submodular_coverage":
        # Normalize base scores to [0, 1] so mutation_decay, allele_balance_weight, and nonsnv_boost are scale-free
        raw_scores = [_safe_float(r.get(score_column), 0.0) for r in pool]
        min_s = min(raw_scores) if raw_scores else 0.0
        max_s = max(raw_scores) if raw_scores else 1.0
        span = (max_s - min_s) if (max_s - min_s) > 1e-12 else 1.0

        remaining_sub = [
            (
                idx,
                rec,
                (raw_scores[idx] - min_s) / span,
                _mutation_key(rec, mutation_column, idx),
                _best_allele_for_row(rec, allele_column, norm_per_allele, norm_alleles),
                is_nonsnv_variant_class(str(rec.get(class_column) or "")),
            )
            for idx, rec in enumerate(pool)
        ]

        while len(selected) < budget and remaining_sub:
            best_i: int | None = None
            best_gain_key: tuple[float, float, str, str] | None = None
            for pos, (_idx, rec, norm_s, mut_k, best_al, is_nsnv) in enumerate(remaining_sub):
                m_cnt = mut_counts.get(mut_k, 0)
                if m_cnt >= max_per_mutation:
                    continue
                a_cnt = allele_counts.get(best_al, 0) if best_al else 0
                # Marginal gain: diminishing returns on repeated mutations + underrepresented allele + non-SNV boost
                gain = (
                    (0.1 + norm_s) * (mutation_decay**m_cnt)
                    + allele_balance_weight * (1.0 / (1.0 + a_cnt))
                    + (nonsnv_boost if is_nsnv else 0.0)
                )
                g_key = (-gain, -norm_s, str(rec["peptide"]), mut_k)
                if best_gain_key is None or g_key < best_gain_key:
                    best_gain_key = g_key
                    best_i = pos
            if best_i is None:
                break
            _idx, rec, _ns, mut_k, best_al, _is_nsnv = remaining_sub.pop(best_i)
            _record_pick(rec, mut_k, best_al)

    unique_muts = len(mut_counts)
    nonsnv_cnt = sum(1 for r in selected if is_nonsnv_variant_class(str(r.get(class_column) or "")))
    n_sel = len(selected)
    mean_score = (
        sum(_safe_float(r.get(score_column), 0.0) for r in selected) / n_sel if n_sel > 0 else 0.0
    )
    tracked_counts = {a: allele_counts.get(a, 0) for a in norm_alleles} if norm_alleles else dict(allele_counts)
    min_per_al = min(tracked_counts.values()) if tracked_counts else 0
    entropy = compute_allele_entropy_bits(tracked_counts)

    ms_hits: int | None = None
    if ms_truth_peptides is not None:
        truth = {p.strip().upper() for p in ms_truth_peptides if p.strip()}
        ms_hits = sum(1 for r in selected if str(r.get("peptide") or "").upper() in truth)

    scorecard = PanelScorecard(
        strategy=strat,
        budget=budget,
        n_selected=n_sel,
        unique_mutations=unique_muts,
        allele_entropy_bits=entropy,
        min_peptides_per_allele=min_per_al,
        allele_counts=tracked_counts,
        nonsnv_count=nonsnv_cnt,
        nonsnv_fraction=(nonsnv_cnt / n_sel) if n_sel > 0 else 0.0,
        mean_priority_score=mean_score,
        ms_hits_recovered=ms_hits,
    )
    return selected, scorecard


def write_selected_panel(
    selected_rows: Sequence[Mapping[str, Any]],
    scorecard: PanelScorecard,
    out_dir: str | Path,
    *,
    prefix: str = "selected_panel",
) -> tuple[Path, Path, Path]:
    """Write selected panel TSV, clean machine-parsed FASTA, and scorecard JSON.

    Returns ``(tsv_path, fasta_path, scorecard_json_path)``.
    """
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    tsv_path = write_tsv_records(selected_rows, out_root / f"{prefix}.tsv")

    fasta_lines: list[str] = []
    for idx, rec in enumerate(selected_rows, 1):
        pep = str(rec.get("peptide") or "").strip().upper()
        mut = _SAFE_FASTA_ID_RE.sub("_", str(rec.get("mutation_id") or rec.get("gene") or f"cand{idx}")).strip("_")
        al = _SAFE_FASTA_ID_RE.sub("_", str(rec.get("selected_allele") or rec.get("best_allele") or "MHC")).strip("_")
        header = f"rank{idx}|{mut}|{al}|{pep}"
        fasta_lines.append(f">{header}")
        fasta_lines.append(pep)
    fasta_path = out_root / f"{prefix}.fasta"
    fasta_path.write_text("\n".join(fasta_lines) + ("\n" if fasta_lines else ""), encoding="utf-8")

    sc_path = out_root / f"{prefix}_scorecard.json"
    sc_path.write_text(json.dumps(scorecard.to_dict(), indent=2) + "\n", encoding="utf-8")
    return tsv_path, fasta_path, sc_path


def run_panel_selection(
    candidates_tsv: str | Path,
    output_dir: str | Path,
    *,
    budgets: Sequence[int] = (50,),
    strategy: str = "submodular_coverage",
    alleles: Sequence[str] = (),
    per_allele_tsv: str | Path | None = None,
    score_column: str = "priority_score",
    max_per_mutation: int = 2,
    nonsnv_quota: float = 0.25,
    ms_truth_peptides: Sequence[str] | None = None,
) -> dict[int, tuple[Path, Path, Path, PanelScorecard]]:
    """Run panel selection across one or more budgets ``K`` and write outputs under ``output_dir``."""
    rows = load_tsv_records(candidates_tsv)
    per_allele_map: dict[str, dict[str, float]] | None = None
    if per_allele_tsv is not None and Path(per_allele_tsv).is_file():
        per_allele_map = {}
        for rec in load_tsv_records(per_allele_tsv):
            pep = str(rec.get("peptide") or "").strip().upper()
            al = normalize_mhc_allele(str(rec.get("allele") or ""))
            sc = _safe_float(rec.get("score") if "score" in rec else rec.get(score_column), math.nan)
            if pep and al and not math.isnan(sc):
                per_allele_map.setdefault(pep, {})[al] = sc

    results: dict[int, tuple[Path, Path, Path, PanelScorecard]] = {}
    for k in budgets:
        picked, scorecard = select_panel(
            rows,
            budget=int(k),
            strategy=strategy,
            alleles=alleles,
            per_allele_scores=per_allele_map,
            score_column=score_column,
            max_per_mutation=max_per_mutation,
            nonsnv_quota=nonsnv_quota,
            ms_truth_peptides=ms_truth_peptides,
        )
        prefix = f"panel_{strategy}_K{int(k)}"
        tsv_p, fa_p, sc_p = write_selected_panel(picked, scorecard, output_dir, prefix=prefix)
        results[int(k)] = (tsv_p, fa_p, sc_p, scorecard)
    return results
