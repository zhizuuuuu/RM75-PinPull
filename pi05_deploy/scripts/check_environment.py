#!/usr/bin/env python3
"""Check Windows client dependency metadata without importing device drivers."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import sys


def inspect_environment(requirements: Path) -> dict:
    required = {}
    for raw in requirements.read_text(encoding='utf-8').splitlines():
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        if line.count('==') != 1:
            raise ValueError(f'Expected an exact package pin: {line}')
        name, version = line.split('==', 1)
        required[name] = version
    installed = {}
    for name in required:
        try:
            installed[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            installed[name] = None
    return {
        'python': sys.version, 'executable': sys.executable,
        'required': required, 'installed': installed,
        'passed': sys.version_info[:2] == (3, 11) and all(installed[name] == version for name, version in required.items()),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--requirements', type=Path,
                        default=Path(__file__).resolve().parents[1] / 'requirements-client.txt')
    args = parser.parse_args(argv)
    report = inspect_environment(args.requirements)
    print(json.dumps(report, indent=2))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
