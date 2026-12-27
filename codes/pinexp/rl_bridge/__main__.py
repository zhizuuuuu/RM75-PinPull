"""Offline only. Inspect one low-level session or reconcile a high-level transaction."""
from argparse import ArgumentParser
from pathlib import Path

from ..design import load_json
from . import commands, journal, training


def main():
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True, dest="mode")
    low = sub.add_parser("commands", help="SDK calls, returns and subsequent readings")
    low.add_argument("session", type=Path)
    low.add_argument("--start-s", type=float)
    low.add_argument("--end-s", type=float)
    low.add_argument("--detail", action="store_true")
    high = sub.add_parser("verify", help="replay a completed transaction with its original inputs")
    high.add_argument("journal", type=Path)
    high.add_argument("--snapshot", type=Path)
    high.add_argument("--annotation", type=Path)
    for mode in (low, high):
        mode.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "commands":
        output = commands.replay_command_history(args.session, start_s=args.start_s,
                                                  end_s=args.end_s, detail=args.detail)
    else:
        model = load_json(args.snapshot) if args.snapshot else None
        output = (journal.reviewed(args.journal, load_json(args.annotation), snapshot=model)
                  if args.annotation else journal.read(args.journal, snapshot=model))
    training.save(output, args.out)


if __name__ == "__main__":
    main()
