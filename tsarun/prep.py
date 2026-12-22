"""Lightweight built-in data preparation utilities (``python3 -m tsarun.prep ...``).

Absorbs production preprocessing steps from the COLO829/HCC1395 multi-pipeline benchmark
without introducing heavyweight dependencies:
- ``filter-canonical-csq``: filters VEP VCFs to protein-coding canonical/MANE CSQ entries
  so ``nf-core/epitopeprediction`` (epytope) does not fail on non-canonical transcripts.
- ``sanitize-lens-for-topiary``: renames reserved Topiary occurrence columns (e.g.
  LENS v1.9+ ``candidate_id`` -> ``lens_candidate_id``) losslessly so ``topiary
  --external-input`` ingests LENS v1.9+ reports cleanly without column collisions.
- ``stamp-provenance-header``: atomically prepends ``#key=value`` provenance and exact
  installed tool version headers (e.g. ``#topiary_version=6.29.0``) to TSV/CSV outputs
  for airtight ``tsarun sniff`` and ``tsamerge merge --strict-provenance`` round-tripping.
- ``nextneopi-config``: emits the hardened 50 GB / rootless Singularity Nextflow config
  for ``icbi-lab/nextNEOpi v1.5.0``.
"""

from __future__ import annotations

import argparse
import gzip
import importlib.metadata
import os
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

from . import __version__ as _TSARUN_VERSION

TOPIARY_RESERVED_LENS_COLUMNS: frozenset[str] = frozenset(
    {
        "candidate_id",
        "candidate_allele",
        "candidate_mhc_class",
        "offset",
        "predictor_name",
        "value_unit",
        "measurement_context",
        "prediction_mhc_dependence",
        "prediction_flanks_supplied",
        "prediction_n_flank_limit",
        "prediction_c_flank_limit",
        "software_version",
        "model_name",
        "weights_version",
        "weights_sha256",
    }
)

CODING_TERMS: tuple[str, ...] = (
    "missense_variant",
    "inframe_insertion",
    "inframe_deletion",
    "frameshift_variant",
    "protein_altering_variant",
    "stop_lost",
    "start_lost",
    "stop_gained",
    "coding_sequence_variant",
)

NEXTNEOPI_50GB_CONFIG = """// Hardened Nextflow config for nextNEOpi v1.5.0 on 50 GB / 8 vCPU Linux or Colab CPU High-RAM VMs.
params {
  resultsDir = './results'
  ref = 'hg38'
  use_sequenza_cnvs = true
  classI = true
  classII = false
  mhc_binders = 'MHCflurry,MHCflurryEL,MHCnuggetsI,NetMHCpan,NetMHCpanEL,BigMHC_IM,DeepImmuno'
  use_existing_vep_cache = true
  skip_HLA_typing = true
  skip_mixcr = true
  skip_immunedeconv = true
}
singularity {
  enabled = true
  autoMounts = true
  pullTimeout = '60m'
  cacheDir = './singularity_cache'
}
executor {
  name = 'local'
  cpus = 8
  memory = '48 GB'
}
process {
  withName: 'make_uBAM|merge_uBAM_BAM|MarkDuplicates|SortBam|BaseRecalibrator|ApplyBQSR|GatherBQSR' {
    cpus = 8
    memory = '32 GB'
  }
  withName: ReadBackedphasing {
    cpus = 2
    memory = '12 GB'
    maxForks = 2
  }
  withName: 'VEP.*|mkCombinedVCF|MutationalBurden.*|blast_epitopes|pVACseq|pVACsplice' {
    cpus = 8
    memory = '32 GB'
  }
  withName: Ascat3 {
    cpus = 8
    memory = '32 GB'
    errorStrategy = 'ignore'
  }
  withName: Neofuse {
    cpus = 8
    memory = '46 GB'
    maxForks = 1
    containerOptions = '--no-home'
  }
}
"""


def filter_canonical_csq(src: str | Path, canon_dst: str | Path, coding_dst: str | Path | None = None) -> int:
    """Filter a VEP-annotated VCF to coding canonical/MANE CSQ entries (for ``nf-core/epitopeprediction``).

    Returns the number of retained coding variant records.
    """
    src_path = Path(src)
    canon_path = Path(canon_dst)
    canon_path.parent.mkdir(parents=True, exist_ok=True)
    coding_path = Path(coding_dst) if coding_dst is not None else None
    if coding_path is not None:
        coding_path.parent.mkdir(parents=True, exist_ok=True)

    opener = gzip.open if src_path.suffix == ".gz" else open
    canon_idx: int | None = None
    mane_idx: int | None = None
    kept = 0

    with opener(src_path, "rt", encoding="utf-8", errors="replace") as fin, canon_path.open("w", encoding="utf-8") as f_can:
        f_cod = coding_path.open("w", encoding="utf-8") if coding_path is not None else None
        try:
            for line in fin:
                if line.startswith("##INFO=<ID=CSQ,"):
                    if "Format: " in line:
                        fmt = line.split("Format: ", 1)[1].split('"', 1)[0].split("|")
                        canon_idx = fmt.index("CANONICAL") if "CANONICAL" in fmt else None
                        mane_idx = fmt.index("MANE_SELECT") if "MANE_SELECT" in fmt else None
                    f_can.write(line)
                    if f_cod is not None:
                        f_cod.write(line)
                    continue
                if line.startswith("#"):
                    f_can.write(line)
                    if f_cod is not None:
                        f_cod.write(line)
                    continue
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 8:
                    continue
                if parts[6] not in {".", "PASS"}:
                    continue
                info_cod: list[str] = []
                info_can: list[str] = []
                has_coding = False
                for tok in parts[7].split(";"):
                    if tok.startswith("CSQ="):
                        coding_entries: list[str] = []
                        for entry in tok[4:].split(","):
                            flds = entry.split("|")
                            conseq = flds[1] if len(flds) > 1 else ""
                            biotype = flds[7] if len(flds) > 7 else ""
                            if any(t in conseq for t in CODING_TERMS) and (
                                "protein_coding" in biotype or not biotype
                            ):
                                coding_entries.append(entry)
                        if coding_entries:
                            has_coding = True
                            info_cod.append("CSQ=" + ",".join(coding_entries))
                            picked = [
                                e
                                for e in coding_entries
                                if (canon_idx is not None and len(e.split("|")) > canon_idx and e.split("|")[canon_idx] == "YES")
                                or (mane_idx is not None and len(e.split("|")) > mane_idx and bool(e.split("|")[mane_idx]))
                            ] or coding_entries[:1]
                            seen_tx: set[str] = set()
                            dedup: list[str] = []
                            for e in picked:
                                tx = e.split("|")[6] if len(e.split("|")) > 6 else e
                                if tx not in seen_tx:
                                    seen_tx.add(tx)
                                    dedup.append(e)
                            info_can.append("CSQ=" + ",".join(dedup))
                    else:
                        info_cod.append(tok)
                        info_can.append(tok)
                if has_coding:
                    kept += 1
                    f_can.write("\t".join(parts[:7] + [";".join(info_can)] + parts[8:]) + "\n")
                    if f_cod is not None:
                        f_cod.write("\t".join(parts[:7] + [";".join(info_cod)] + parts[8:]) + "\n")
        finally:
            if f_cod is not None:
                f_cod.close()
    return kept


def sanitize_lens_for_topiary(src: str | Path, dst: str | Path) -> tuple[int, list[str]]:
    """Losslessly rename reserved Topiary occurrence columns in a LENS TSV report.

    LENS v1.9+ reports include columns such as ``candidate_id`` that collide with
    ``topiary.peptide_occurrences._RESERVED_OCCURRENCE_COLUMNS`` during
    ``topiary --external-input ... --external-policy rescore``.  This helper renames
    every colliding column to ``lens_<col>`` (preserving all data) while keeping all
    LENS binding, peptide, allele, and context columns intact.

    Returns ``(n_data_rows, renamed_column_pairs)``.
    """
    src_path = Path(src)
    dst_path = Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    in_opener = gzip.open if src_path.suffix.lower() == ".gz" else open
    out_opener = gzip.open if dst_path.suffix.lower() == ".gz" else open

    renamed: list[str] = []
    n_rows = 0
    with (
        in_opener(src_path, "rt", encoding="utf-8", errors="replace") as fin,
        out_opener(dst_path, "wt", encoding="utf-8") as fout,
    ):
        header_written = False
        for line in fin:
            if not header_written:
                if line.startswith("#") or not line.strip():
                    fout.write(line)
                    continue
                eol = "\r\n" if line.endswith("\r\n") else ("\n" if line.endswith("\n") else "")
                cols = line.rstrip("\r\n").split("\t")
                existing = set(cols)
                new_cols: list[str] = []
                for col in cols:
                    if col in TOPIARY_RESERVED_LENS_COLUMNS:
                        cand = f"lens_{col}"
                        if cand in existing:
                            cand = f"lens_{col}_orig"
                        existing.add(cand)
                        new_cols.append(cand)
                        renamed.append(f"{col}->{cand}")
                    else:
                        new_cols.append(col)
                fout.write("\t".join(new_cols) + eol)
                header_written = True
                continue
            fout.write(line)
            if line.strip():
                n_rows += 1
    return n_rows, renamed


def stamp_provenance_header(
    path: str | Path,
    headers: Mapping[str, str],
    *,
    tool_version_pkgs: Sequence[str] = (),
) -> list[str]:
    """Atomically prepend ``#key=value`` provenance comment headers to a TSV/CSV file (plain or ``.gz``).

    Existing comment keys already present at the top of the file are never duplicated.
    Returns the list of newly stamped ``key=value`` strings.
    """
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Cannot stamp provenance header on missing file: {target}")

    desired: dict[str, str] = {}
    for pkg in tool_version_pkgs:
        pkg_clean = pkg.strip()
        if not pkg_clean:
            continue
        key = f"{pkg_clean.lower().replace('-', '_')}_version"
        try:
            desired[key] = importlib.metadata.version(pkg_clean)
        except importlib.metadata.PackageNotFoundError:
            pass
    for k, v in headers.items():
        ks = str(k).strip()
        vs = str(v).strip()
        if ks and vs:
            desired[ks] = vs
    desired.setdefault("tsarun_version", _TSARUN_VERSION)

    is_gz = target.suffix.lower() == ".gz"
    in_opener = gzip.open if is_gz else open
    existing_keys: set[str] = set()
    with in_opener(target, "rt", encoding="utf-8", errors="replace") as fin:
        for line in fin:
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("#"):
                body = stripped.lstrip("#").strip()
                if "=" in body:
                    ek = body.split("=", 1)[0].strip().lower()
                    if ek:
                        existing_keys.add(ek)
                continue
            break

    to_add = [(k, v) for k, v in desired.items() if k.lower() not in existing_keys]
    if not to_add:
        return []

    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    out_opener = gzip.open if is_gz else open
    try:
        with (
            in_opener(target, "rt", encoding="utf-8", errors="replace") as fin,
            out_opener(tmp_path, "wt", encoding="utf-8") as fout,
        ):
            for k, v in to_add:
                fout.write(f"#{k}={v}\n")
            while True:
                chunk = fin.read(1024 * 1024)
                if not chunk:
                    break
                fout.write(chunk)
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return [f"{k}={v}" for k, v in to_add]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m tsarun.prep")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_csq = sub.add_parser("filter-canonical-csq", help="Filter VEP VCF to canonical/MANE coding CSQ entries")
    p_csq.add_argument("--input", required=True)
    p_csq.add_argument("--output", required=True)
    p_csq.add_argument("--coding-output", default="")

    p_lens = sub.add_parser(
        "sanitize-lens-for-topiary",
        help="Rename Topiary-reserved columns (e.g. candidate_id) in LENS v1.9+ reports",
    )
    p_lens.add_argument("--input", required=True)
    p_lens.add_argument("--output", required=True)

    p_stamp = sub.add_parser(
        "stamp-provenance-header",
        help="Atomically prepend #key=value provenance and exact tool versions to a TSV/CSV output",
    )
    p_stamp.add_argument("--file", required=True)
    p_stamp.add_argument(
        "--tool-version",
        action="append",
        default=[],
        help="Installed Python package name whose version should be stamped as #<pkg>_version=<ver>",
    )
    p_stamp.add_argument(
        "--kv",
        action="append",
        default=[],
        help="Provenance key=value pair to prepend (repeatable)",
    )

    p_nn = sub.add_parser("nextneopi-config", help="Write hardened 50 GB nextNEOpi Nextflow config")
    p_nn.add_argument("--output", required=True)

    args = parser.parse_args(argv)
    if args.cmd == "filter-canonical-csq":
        n = filter_canonical_csq(args.input, args.output, args.coding_output or None)
        print(f"Filtered {args.input} -> {args.output} ({n} canonical coding variants)")
        return 0
    if args.cmd == "sanitize-lens-for-topiary":
        n_rows, renamed = sanitize_lens_for_topiary(args.input, args.output)
        ren_str = ", ".join(renamed) if renamed else "none"
        print(f"Sanitized {args.input} -> {args.output} ({n_rows} rows; renamed: {ren_str})")
        return 0
    if args.cmd == "stamp-provenance-header":
        kv_map: dict[str, str] = {}
        for item in args.kv:
            if "=" not in item:
                raise ValueError(f"--kv expects KEY=VALUE, got {item!r}")
            k, v = item.split("=", 1)
            kv_map[k.strip()] = v.strip()
        added = stamp_provenance_header(args.file, kv_map, tool_version_pkgs=args.tool_version)
        print(f"Stamped {len(added)} provenance header(s) onto {args.file}")
        return 0
    if args.cmd == "nextneopi-config":
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(NEXTNEOPI_50GB_CONFIG, encoding="utf-8")
        print(f"Wrote hardened nextNEOpi 50 GB config -> {out}")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
