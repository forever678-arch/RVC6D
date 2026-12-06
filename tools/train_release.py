import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs' / 'training.json'


def build_command(args):
    config = json.loads(CONFIG.read_text(encoding='utf-8'))
    settings = dict(config['shared'])
    settings.update(config['dataset_overrides'].get(args.dataset, {}))
    name = f'{args.dataset}-sm'
    if args.object_id is not None:
        specialists = config['specialists']
        key = str(args.object_id)
        if args.dataset == 'lmo' and key not in specialists:
            raise ValueError(f'LM-O object ID must be one of: {", ".join(specialists)}')
        if args.dataset == 'tless' and not 1 <= args.object_id <= 30:
            raise ValueError('T-LESS object ID must be between 1 and 30')
        if args.warm_start is None:
            raise ValueError('--object-id requires --warm-start with the shared final checkpoint')
        settings.update(config['fine_tuning'])
        settings.update(specialists[key] if args.dataset == 'lmo' else config['tless_specialist_overrides'])
        settings.update(object_id=args.object_id, warm_start=str(args.warm_start.resolve()))
        name = f'{args.dataset}-obj{args.object_id:02d}'
    elif args.warm_start is not None:
        raise ValueError('--warm-start is used with --object-id')

    if args.workers is not None:
        settings['workers'] = args.workers
    settings.update(
        experiment=name,
        outf_override=str(args.output_dir.resolve() / 'checkpoints'),
        log_dir_override=str(args.output_dir.resolve() / 'logs'),
    )
    argv = [sys.executable, str(ROOT / 'train.py')]
    for key, value in settings.items():
        argv.append('--' + key)
        values = value if isinstance(value, list) else [value]
        argv.extend(str(v).lower() if isinstance(v, bool) else str(v) for v in values)
    env = {**config['environment'], f'{args.dataset.upper()}_ROOT': str(args.dataset_root.resolve())}
    return argv, env


def main():
    parser = argparse.ArgumentParser(description='Launch the shared or per-object RVC6D training recipe.')
    parser.add_argument('--dataset', choices=('lmo', 'tless'), default='lmo')
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--object-id', type=int, help='omit for shared training')
    parser.add_argument('--warm-start', type=Path, help='inference export from shared training')
    parser.add_argument('--workers', type=int, help='override the configured number of loader workers')
    parser.add_argument('--dry-run', action='store_true', help='print the expanded command and environment')
    args = parser.parse_args()
    if args.workers is not None and args.workers < 0:
        parser.error('--workers must be non-negative')
    try:
        argv, env = build_command(args)
    except ValueError as error:
        parser.error(str(error))
    print(shlex.join([f'{key}={value}' for key, value in env.items()] + argv), flush=True)
    if args.dry_run:
        return
    if not args.dataset_root.is_dir():
        parser.error(f'Dataset root not found: {args.dataset_root}')
    if args.warm_start and not args.warm_start.is_file():
        parser.error(f'Shared checkpoint not found: {args.warm_start}')
    subprocess.run(argv, cwd=ROOT, env={**os.environ, **env}, check=True)


if __name__ == '__main__':
    main()
