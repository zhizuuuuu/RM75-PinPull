#!/usr/bin/env python3
"""Verify a streamed RM75 upload against its immutable source SHA256 manifest."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import time


BLOCK = 4 * 1024 * 1024


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    os.replace(temporary, path)


def fingerprint(value):
    return {'size': value.st_size, 'mtime_ns': value.st_mtime_ns, 'ctime_ns': value.st_ctime_ns,
            'device': value.st_dev, 'inode': value.st_ino}


def safe_path(root, relative):
    parsed = PurePosixPath(relative)
    if (not isinstance(relative, str) or not parsed.parts or parsed.is_absolute()
            or '..' in parsed.parts or '\\' in relative or any(c in relative for c in ('\n', '\r', '\x00'))
            or parsed.as_posix() != relative):
        raise ValueError(f'Unsafe manifest path: {relative!r}')
    candidate = root
    for part in parsed.parts:
        candidate = candidate / part
        if candidate.is_symlink():
            raise ValueError(f'Symlink in upload path: {candidate}')
    if not candidate.resolve().is_relative_to(root):
        raise ValueError(f'Upload path escapes root: {relative}')
    return candidate


def inspect_inventory(root, expected):
    extras, partials = [], []
    if not root.exists():
        return extras, partials
    for directory, subdirs, names in os.walk(root, followlinks=False):
        for name in list(subdirs):
            path = Path(directory) / name
            if path.is_symlink():
                extras.append(path.relative_to(root).as_posix() + ' [symlink]')
                subdirs.remove(name)
        for name in names:
            path = Path(directory) / name
            relative = path.relative_to(root).as_posix()
            if any(part in ('.rsync-partial', '.rsync_partial', '.partial') for part in path.relative_to(root).parts[:-1]):
                partials.append(relative)
            elif relative not in expected:
                extras.append(relative)
    return sorted(extras), sorted(partials)


def run(args):
    root = args.root.expanduser().resolve()
    manifest_bytes = args.manifest.read_bytes()
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    manifest = json.loads(manifest_bytes)
    expected = {}
    for item in manifest['files']:
        relative, size, digest = item['path'], item['size'], item['sha256']
        safe_path(root, relative)
        if relative in expected or not isinstance(size, int) or isinstance(size, bool) or size < 0:
            raise ValueError(f'Invalid or duplicate file specification: {relative}')
        if not isinstance(digest, str) or not re.fullmatch(r'[0-9a-f]{64}', digest):
            raise ValueError(f'Invalid SHA256: {relative}')
        expected[relative] = item
    if len(expected) != manifest['file_count'] or sum(x['size'] for x in expected.values()) != manifest['total_bytes']:
        raise ValueError('Manifest totals do not match file entries')
    if not expected:
        raise ValueError('Refusing an empty manifest')

    args.output.mkdir(parents=True, exist_ok=True)
    receipt_path = args.output / 'verified_files.json'
    progress_path = args.output / 'upload_verification.json'
    receipts = {'manifest_sha256': manifest_sha, 'root': str(root), 'files': {}}
    if receipt_path.exists():
        receipts = json.loads(receipt_path.read_text())
        if receipts.get('manifest_sha256') != manifest_sha or receipts.get('root') != str(root):
            raise ValueError('Existing receipts belong to a different manifest or destination root')
    if not isinstance(receipts.get('files'), dict) or set(receipts['files']) - set(expected):
        raise ValueError('Invalid receipt file inventory')
    progress = {'state': 'verifying', 'started_at': now(), 'manifest_sha256': manifest_sha,
                'manifest_path': str(args.manifest.resolve()), 'root': str(root),
                'expected_files': len(expected), 'expected_bytes': manifest['total_bytes'],
                'verified_files': 0, 'verified_bytes': 0, 'watch': args.watch,
                'raw_files_modified': False, 'failure': None}
    last_save, since_save = 0.0, 0

    def save(state=None):
        nonlocal last_save, since_save
        if state:
            progress['state'] = state
        progress.update(updated_at=now(), verified_files=len(receipts['files']),
                        verified_bytes=sum(expected[name]['size'] for name in receipts['files']))
        write_json(receipt_path, receipts)
        write_json(progress_path, progress)
        print(json.dumps({key: progress[key] for key in ('state', 'verified_files', 'expected_files', 'verified_bytes', 'expected_bytes')}) , flush=True)
        last_save, since_save = time.monotonic(), 0

    save()
    try:
        while True:
            waiting = []
            for relative, spec in expected.items():
                path = safe_path(root, relative)
                try:
                    before = path.stat()
                except FileNotFoundError:
                    receipts['files'].pop(relative, None)
                    waiting.append({'path': relative, 'reason': 'missing'})
                    continue
                if not stat.S_ISREG(before.st_mode):
                    raise ValueError(f'Expected a regular file: {relative}')
                if before.st_size != spec['size']:
                    receipts['files'].pop(relative, None)
                    waiting.append({'path': relative, 'reason': 'size_mismatch', 'actual_size': before.st_size,
                                    'expected_size': spec['size']})
                    continue
                old = receipts['files'].get(relative)
                if old and old.get('stat') == fingerprint(before) and old.get('sha256') == spec['sha256']:
                    continue
                receipts['files'].pop(relative, None)
                digest = hashlib.sha256()
                try:
                    descriptor = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0))
                    with os.fdopen(descriptor, 'rb') as stream:
                        opened = os.fstat(stream.fileno())
                        if fingerprint(opened) != fingerprint(before):
                            waiting.append({'path': relative, 'reason': 'changed_before_read'})
                            continue
                        while chunk := stream.read(BLOCK):
                            digest.update(chunk)
                        after_open = os.fstat(stream.fileno())
                    after = path.stat()
                except FileNotFoundError:
                    waiting.append({'path': relative, 'reason': 'changed_during_read'})
                    continue
                if fingerprint(before) != fingerprint(after_open) or fingerprint(before) != fingerprint(after):
                    waiting.append({'path': relative, 'reason': 'changed_during_read'})
                    continue
                actual = digest.hexdigest()
                if actual != spec['sha256']:
                    progress['failure'] = {'path': relative, 'reason': 'sha256_mismatch',
                                           'expected_sha256': spec['sha256'], 'actual_sha256': actual,
                                           'stat': fingerprint(after)}
                    save('failed')
                    return 1
                receipts['files'][relative] = {'sha256': actual, 'stat': fingerprint(after), 'verified_at': now()}
                since_save += 1
                if since_save >= 20 or time.monotonic() - last_save >= 5:
                    save()
            progress['waiting_files'] = len(waiting)
            progress['waiting_examples'] = waiting[:50]
            if len(receipts['files']) == len(expected):
                # Recheck every fingerprint after the sweep to catch replacement
                # of a file previously verified in this or an earlier sweep.
                changed = []
                for relative in list(receipts['files']):
                    try:
                        current = safe_path(root, relative).stat()
                        valid = fingerprint(current) == receipts['files'][relative]['stat']
                    except FileNotFoundError:
                        valid = False
                    if not valid:
                        receipts['files'].pop(relative)
                        changed.append(relative)
                if changed:
                    progress['changed_after_sweep'] = changed
                    save('verifying')
                    continue
                extras, partials = inspect_inventory(root, set(expected))
                progress.update(completed_at=now(), extra_files=extras, ignored_rsync_partial_files=partials,
                                exact_expected_inventory=not extras,
                                all_expected_sha256_match=True, waiting_files=0, waiting_examples=[])
                save('complete')
                return 0
            save('waiting' if args.watch else 'incomplete')
            if not args.watch:
                return 2
            time.sleep(args.poll_seconds)
            progress['state'] = 'verifying'
    except BaseException as exc:
        progress['failure'] = {'reason': type(exc).__name__, 'message': str(exc)}
        save('failed')
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/root/autodl-tmp/pi_real/data/rm75_lerobot'))
    parser.add_argument('--manifest', type=Path, default=Path('/root/autodl-tmp/pi_real/configs/rm75_pi05/file_manifest.json'))
    parser.add_argument('--output', type=Path, default=Path('/root/autodl-tmp/pi_real/outputs/rm75_upload_verification'))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--watch', action='store_true')
    mode.add_argument('--once', action='store_true', help='Check once; exit 2 when files are missing or incomplete (default)')
    parser.add_argument('--poll-seconds', type=float, default=30.0)
    args = parser.parse_args()
    if args.poll_seconds <= 0:
        parser.error('--poll-seconds must be positive')
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'verifier.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
