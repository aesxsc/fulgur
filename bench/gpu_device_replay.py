"""Compare complete host and CUDA device archive boundaries."""

import argparse
import csv
import json
from pathlib import Path
import statistics
import subprocess

from gpu_compare import sha256


def run(binary, path, preset, offset, size, *, whole, reverse, queues):
    command = [str(binary), preset, str(path), str(offset), f'--queues={queues}']
    if whole:
        command.append('--whole')
    if reverse:
        command.append('--reverse')
    output = subprocess.check_output(command, text=True)
    rows = list(csv.reader(output.splitlines()))
    if len(rows) != 5:
        raise RuntimeError(f'Expected five exact trials for {path.name} at {offset}')
    trials = []
    for iteration, row in enumerate(rows):
        mode, start, index, raw, packed, host, device = row
        if (mode, int(start), int(index), int(raw)) != (preset, offset, iteration, size):
            raise RuntimeError(f'Unexpected trial {row!r}')
        trials.append({'iteration': iteration, 'archive_bytes': int(packed),
                       'host_ms': float(host), 'device_ms': float(device)})
    if len({trial['archive_bytes'] for trial in trials}) != 1:
        raise RuntimeError(f'Archive length varies for {path.name} at {offset}')
    return trials


def rates(cases):
    size = sum(case['bytes'] for case in cases)
    return {f'{boundary}_mb_s': size / 1000 / sum(statistics.median(
            trial[f'{boundary}_ms'] for trial in case['trials'][1:]) for case in cases)
            for boundary in ('host', 'device')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', type=Path)
    parser.add_argument('report', type=Path)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--whole', action='store_true')
    parser.add_argument('--reverse', action='store_true')
    parser.add_argument('--queues', type=int, choices=(1, 2, 3), nargs='+', default=[1])
    args = parser.parse_args()
    if len(set(args.queues)) != len(args.queues):
        parser.error('--queues must contain distinct values')
    binary = args.binary.resolve(strict=True)
    manifests = Path(__file__).resolve().parent
    batch = 8 << 20
    report = {'binary_sha256': sha256(binary), 'whole': args.whole,
              'reverse': args.reverse, 'queues': args.queues, 'suites': {}}
    for suite in ('real-extended', 'real-specialized'):
        manifest = manifests / f'{suite}-manifest.json'
        members = json.loads(manifest.read_bytes())
        cases = {queues: [] for queues in args.queues}
        for index, member in enumerate(members):
            path = args.data_root / suite / member['name']
            size = member['bytes']
            if path.stat().st_size != size or sha256(path) != member['sha256']:
                raise RuntimeError(f'Corpus hash or length mismatch for {path}')
            last = (size - 1) // batch if size else 0
            shift = index % len(args.queues)
            queue_order = args.queues[shift:] + args.queues[:shift]
            if args.reverse:
                queue_order.reverse()
            for start in [0] if args.whole else sorted({0, last // 2, last}):
                offset = start * batch
                raw = size if args.whole else min(size - offset, batch)
                for queues in queue_order:
                    trials = run(binary, path, 'high', offset, raw,
                                 whole=args.whole, reverse=args.reverse, queues=queues)
                    cases[queues].append({'file': path.name, 'category': member['category'],
                                          'offset': offset, 'bytes': raw, 'trials': trials})
            print(suite, path.name, 'verified', flush=True)
        report['suites'][suite] = {'manifest_sha256': sha256(manifest), 'variants': {
            queues: {'cases': trials, 'summary': rates(trials)} for queues, trials in cases.items()}}
    args.report.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
