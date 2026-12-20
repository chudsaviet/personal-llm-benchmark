"""Command-line entry point."""

import argparse
import sys

from personal_llm_benchmark import fill_ids


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="personal-llm-benchmark")
    subparsers = parser.add_subparsers(dest="command")

    fill = subparsers.add_parser(
        "fill-ids",
        help="replace `id: GENERATE` placeholders with UUIDv4s",
    )
    fill.add_argument(
        "paths",
        nargs="*",
        metavar="PATH",
        help=f"YAML files or directories (default: {fill_ids.DEFAULT_PATH})",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "fill-ids":
        return fill_ids.main([str(p) for p in args.paths])
    return 0


if __name__ == "__main__":
    sys.exit(main())
