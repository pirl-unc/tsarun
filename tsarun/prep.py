"""Lightweight built-in data preparation utilities (``python3 -m tsarun.prep ...``).

Absorbs production preprocessing steps from the COLO829/HCC1395 multi-pipeline benchmark
without introducing heavyweight dependencies:
- ``filter-canonical-csq``: filters VEP VCFs to protein-coding canonical/MANE CSQ entries
  so ``nf-core/epitopeprediction`` (epytope) does not fail on non-canonical transcripts.
- ``nextneopi-config``: emits the hardened 50 GB / rootless Singularity Nextflow config
  for ``icbi-lab/nextNEOpi v1.5.0``.
"""

from __future__ import annotations

import argparse
import gzip
import sys
from collections.abc import Sequence
from pathlib import Path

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


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m tsarun.prep")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_csq = sub.add_parser("filter-canonical-csq", help="Filter VEP VCF to canonical/MANE coding CSQ entries")
    p_csq.add_argument("--input", required=True)
    p_csq.add_argument("--output", required=True)
    p_csq.add_argument("--coding-output", default="")

    p_nn = sub.add_parser("nextneopi-config", help="Write hardened 50 GB nextNEOpi Nextflow config")
    p_nn.add_argument("--output", required=True)

    args = parser.parse_args(argv)
    if args.cmd == "filter-canonical-csq":
        n = filter_canonical_csq(args.input, args.output, args.coding_output or None)
        print(f"Filtered {args.input} -> {args.output} ({n} canonical coding variants)")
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
