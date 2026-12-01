"""Select a fixed, label-blind sample from the local Polaris log snapshot."""

import argparse
import hashlib
import heapq
import json
import logging
from pathlib import Path


LOGGER = logging.getLogger(__name__)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select(root: Path, years: tuple[str, ...], per_year: int, seed: int) -> dict:
    heaps: dict[str, list[tuple[int, str]]] = {year: [] for year in years}
    counts = {year: 0 for year in years}
    for path in root.rglob("*.darshan"):
        relative = path.relative_to(root).as_posix()
        year = relative.split("/", 1)[0]
        if year not in heaps:
            raise ValueError(f"unexpected Darshan year: {relative}")
        counts[year] += 1
        score = int.from_bytes(hashlib.blake2b(
            f"{seed}:{relative}".encode(), digest_size=8).digest(), "big")
        entry = (-score, relative)
        if len(heaps[year]) < per_year:
            heapq.heappush(heaps[year], entry)
        elif entry > heaps[year][0]:
            heapq.heapreplace(heaps[year], entry)
    if any(counts[year] < per_year for year in years):
        raise ValueError(f"requested {per_year} logs per year; found {counts}")
    selected = []
    for year in years:
        for negative_score, relative in sorted(heaps[year], reverse=True):
            path = root / relative
            selected.append({
                "relative_path": relative,
                "selection_score": -negative_score,
                "bytes": path.stat().st_size,
                "sha256": file_sha256(path),
            })
    return {
        "logs_root": str(root.resolve()),
        "source": "https://doi.org/10.5281/zenodo.15052603",
        "method": "lowest_blake2b_64_of_seed_colon_relative_path_per_year",
        "seed": seed, "years": list(years), "per_year": per_year,
        "scanned_by_year": counts, "selected": selected,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs-root", type=Path, required=True)
    parser.add_argument("--years", nargs="+", default=("2024", "2025", "2026"))
    parser.add_argument("--per-year", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if not args.logs_root.is_dir() or args.per_year < 1 or len(set(args.years)) != len(args.years):
        parser.error("invalid log root, yearly count, or duplicate year")
    if args.output.exists():
        parser.error(f"selection output already exists: {args.output}")
    result = select(args.logs_root, tuple(args.years), args.per_year, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    LOGGER.info("selected %d logs from %s", len(result["selected"]),
                result["scanned_by_year"])


if __name__ == "__main__":
    main()
