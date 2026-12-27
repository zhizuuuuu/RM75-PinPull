#!/usr/bin/env python3
"""Wait for upload verification, run one CPU pipeline check, and record acceptance."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

TASKS = ('pull_out_ld', 'pull_out_lu', 'pull_out_rd', 'pull_out_ru')


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(4 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def save(path, value):
    value['updated_at'] = timestamp()
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)
    print(json.dumps({'state': value['state'], 'updated_at': value['updated_at']}) , flush=True)


def fingerprints(root):
    paths = sorted(path for path in (root / 'scripts').glob('*rm75*') if path.is_file())
    paths += sorted(path for path in (root / 'configs/rm75_pi05').rglob('*') if path.is_file())
    paths.append(root / 'assets/pi05_rm75_multitask/rm75/norm_stats.json')
    return {path.relative_to(root).as_posix(): sha256(path) for path in paths}


def validate_pipeline(report, split):
    assert report['status'] == 'passed' and report['mode'] == 'full_split_datasets'
    assert report['sparse_episode_boundary_test'] == 'passed'
    assert report['tiny_cpu_checkpoint_save_load_test'] == 'passed'
    assert report['model_loaded'] is False and report['training_started'] is False
    assert report['source_data_modified'] is False
    assert set(split['datasets']) == set(TASKS)
    samples = report['samples']
    assert {(s['split'], s['task_source']) for s in samples} == {
        (partition, task) for partition in ('train', 'validation') for task in TASKS}
    for partition in ('train', 'validation'):
        for task in TASKS:
            entry, seen = split['datasets'][task], set()
            episodes = entry[partition]
            for sample in (s for s in samples if s['split'] == partition and s['task_source'] == task):
                assert sample['task'] == entry['task'], f'Wrong prompt: {partition}/{task}'
                assert sample['episode_index'] in episodes
                assert sample['state_shape'] == [32] and sample['action_shape'] == [50, 32]
                assert sample['image_shape_per_camera'] == [224, 224, 3]
                assert 0 < sample['tokens'] < 200
                seen.add((sample['episode_index'], sample['frame_index']))
            required = {(ep, frame) for ep in (episodes[0], episodes[-1])
                        for frame in (0, entry['episode_lengths'][str(ep)] - 1)}
            assert required <= seen, f'Missing boundary coverage: {partition}/{task}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/root/autodl-tmp/pi_real'))
    parser.add_argument('--poll-seconds', type=float, default=30)
    args = parser.parse_args()
    if args.poll_seconds <= 0:
        parser.error('--poll-seconds must be positive')
    root = args.root.resolve()
    output = root / 'outputs/rm75_training_setup_20261128'
    output.mkdir(parents=True, exist_ok=True)
    receipt_path = output / 'setup_acceptance.json'
    upload_path = root / 'outputs/rm75_upload_verification/upload_verification.json'
    pipeline_path = output / 'pipeline_full_check.json'
    with (output / 'finalization.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipt = {'state': 'waiting', 'started_at': timestamp(), 'root': str(root),
                   'gpu_weight_conversion_done': False, 'gpu_model_load_tested': False,
                   'formal_training_started': False, 'service_started': False,
                   'source_data_modified': False, 'pipeline_check_runs': 0}
        save(receipt_path, receipt)
        try:
            while True:
                if upload_path.exists():
                    upload = json.loads(upload_path.read_text())
                    if upload['state'] == 'failed':
                        raise RuntimeError(f'Upload verification failed: {upload.get("failure")}')
                    if upload['state'] == 'complete':
                        break
                    receipt['upload_progress'] = {key: upload.get(key) for key in
                                                 ('state', 'verified_files', 'expected_files', 'verified_bytes')}
                save(receipt_path, receipt)
                time.sleep(args.poll_seconds)
            manifest_path = root / 'configs/rm75_pi05/file_manifest.json'
            manifest = json.loads(manifest_path.read_text())
            assert upload['all_expected_sha256_match'] is True
            assert upload['manifest_sha256'] == sha256(manifest_path)
            assert Path(upload['root']).resolve() == root / 'data/rm75_lerobot'
            assert upload['verified_files'] == manifest['file_count'] == 5540
            assert upload['verified_bytes'] == manifest['total_bytes']
            split = json.loads((root / 'configs/rm75_pi05/split_manifest.json').read_text())
            artifact_hashes = fingerprints(root)
            assert artifact_hashes['configs/rm75_pi05/norm_stats.json'] == artifact_hashes[
                'assets/pi05_rm75_multitask/rm75/norm_stats.json'], 'Normalization copies differ'
            receipt.update(state='verifying', source_manifest_sha256=upload['manifest_sha256'],
                           verified_source_files=upload['verified_files'], verified_source_bytes=upload['verified_bytes'],
                           upload_extra_files=upload.get('extra_files', []), artifact_sha256=artifact_hashes,
                           normalization_copies_identical=True, pipeline_check_runs=1)
            save(receipt_path, receipt)
            env = os.environ.copy()
            env.update(RM75_PROJECT_ROOT=str(root), OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                       OPENBLAS_NUM_THREADS='1', JAX_PLATFORMS='cpu', CUDA_VISIBLE_DEVICES='',
                       XLA_PYTHON_CLIENT_PREALLOCATE='false', HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1')
            check_started_ns = time.time_ns()
            with (output / 'fullcheck.log').open('w') as log:
                process = subprocess.run([sys.executable, str(root / 'scripts/check_rm75_pipeline.py'),
                                          '--output', str(pipeline_path)], cwd=root, env=env,
                                         stdout=log, stderr=subprocess.STDOUT)
            receipt['pipeline_exit_code'] = process.returncode
            if process.returncode:
                raise RuntimeError(f'Pipeline check exited {process.returncode}; see {output / "fullcheck.log"}')
            assert pipeline_path.stat().st_mtime_ns >= check_started_ns, 'Pipeline report was not refreshed'
            pipeline = json.loads(pipeline_path.read_text())
            validate_pipeline(pipeline, split)
            assert fingerprints(root) == artifact_hashes, 'Scripts/configs changed during the pipeline check'
            git = lambda *cmd: subprocess.run(['git', '-C', str(root / 'openpi'), *cmd],
                                             capture_output=True, text=True, check=True).stdout.strip()
            receipt.update(state='configured_data_verified_gpu_pending', completed_at=timestamp(),
                           pipeline_report_sha256=sha256(pipeline_path), pipeline_samples=len(pipeline['samples']),
                           pipeline_mode=pipeline['mode'], checked_tasks=list(TASKS),
                           checked_partitions=['train', 'validation'], all_pipeline_checks_passed=True,
                           upstream_openpi_commit=git('rev-parse', 'HEAD'), upstream_git_status=git('status', '--porcelain=v1'),
                           free_disk_bytes=shutil.disk_usage(root).free)
            save(receipt_path, receipt)
            return 0
        except BaseException as exc:
            receipt.update(state='failed', error=f'{type(exc).__name__}: {exc}')
            save(receipt_path, receipt)
            raise


if __name__ == '__main__':
    raise SystemExit(main())
