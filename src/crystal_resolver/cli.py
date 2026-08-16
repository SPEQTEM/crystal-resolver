from __future__ import annotations

import argparse
import json

from .resolver import CrystalStructureResolver
from .serialization import result_summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Resolve crystal structures from OPTIMADE.")
    parser.add_argument("formula", help="Chemical formula, e.g. Na4Fe3(PO4)2(P2O7)")
    parser.add_argument(
        "--provider",
        action="append",
        dest="providers",
        help="Restrict discovery to an OPTIMADE provider ID. Repeat to add providers.",
    )
    parser.add_argument("--max-results", type=int, default=250, help="Maximum hits per provider")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    resolver = CrystalStructureResolver()
    resolver.search.max_results_per_provider = args.max_results
    if args.providers:
        resolver.search.include_providers = tuple(args.providers)

    result = resolver.resolve_formula(args.formula)
    print(json.dumps(result_summary(result), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
