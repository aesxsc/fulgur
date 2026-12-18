"""Compare complete host and CUDA device archive boundaries."""

import argparse
import csv
import json
from pathlib import Path
import statistics
import subprocess

from gpu_compare import sha256

DEVELOPMENT_SUITES = ('real-extended', 'real-specialized', 'real-general-v1-dev',
                      'real-general-v2-dev')


def run(binary, path, preset, offset, size, *, whole, reverse, queues, page_locked=False, decode=False):
    command = [str(binary), preset, str(path), str(offset), f'--queues={queues}']
    if decode:
        command.append('--decode')
    if whole:
        command.append('--whole')
    if reverse:
        command.append('--reverse')
    if page_locked:
        command.append('--page-locked-input')
    output = subprocess.check_output(command, text=True)
    rows = list(csv.reader(output.splitlines()))
    if len(rows) != 5:
        raise RuntimeError(f'Expected five exact trials for {path.name} at {offset}')
    trials = []
    for iteration, row in enumerate(rows):
        if len(row) != (8 if decode else 7):
            raise RuntimeError(f'Unexpected trial {row!r}')
        mode, start, index, raw, packed, host, device = row[:7]
        if (mode, int(start), int(index), int(raw)) != (preset, offset, iteration, size):
            raise RuntimeError(f'Unexpected trial {row!r}')
        trials.append({'iteration': iteration, 'archive_bytes': int(packed),
                       'host_ms': float(host), 'device_ms': float(device)})
        if decode:
            trials[-1]['device_decode_ms'] = float(row[7])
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
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument('--candidate', type=Path,
                            help='alternate a second build with the baseline on the same inputs')
    comparison.add_argument('--compare-page-locked-input', action='store_true',
                            help='alternate pageable and page-locked input in the same build')
    parser.add_argument('--page-locked-input', action='store_true',
                        help='use page-locked host input for every measured build')
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--corpus', choices=DEVELOPMENT_SUITES, action='append',
                        help='development suite to replay, repeatable (default: real-extended and real-specialized)')
    parser.add_argument('--file', action='append', dest='files', metavar='NAME',
                        help='limit the replay to the named manifest member, repeatable')
    parser.add_argument('--preset', choices=('fast', 'balanced', 'high'), default='high')
    parser.add_argument('--whole', action='store_true')
    parser.add_argument('--reverse', action='store_true')
    parser.add_argument('--queues', type=int, choices=range(1, 9), nargs='+', default=[1])
    args = parser.parse_args()
    if len(set(args.queues)) != len(args.queues):
        parser.error('--queues must contain distinct values')
    if args.compare_page_locked_input and args.page_locked_input:
        parser.error('--page-locked-input conflicts with --compare-page-locked-input')
    binary = args.binary.resolve(strict=True)
    manifests = Path(__file__).resolve().parent
    suites = {}
    for suite in dict.fromkeys(args.corpus or DEVELOPMENT_SUITES[:2]):
        manifest = manifests / f'{suite}-manifest.json'
        members = json.loads(manifest.read_bytes())
        suites[suite] = (manifest, [member for member in members
                                   if not args.files or member['name'] in args.files])
    missing = set(args.files or ()) - {member['name'] for _, members in suites.values() for member in members}
    if missing:
        parser.error(f'files absent from selected manifests: {", ".join(sorted(missing))}')
    batch = 8 << 20
    report = {'binary_sha256': sha256(binary), 'whole': args.whole,
              'reverse': args.reverse, 'queues': args.queues, 'preset': args.preset, 'suites': {}}
    if args.page_locked_input:
        report['page_locked_input'] = True
    variants = {queues: (binary, queues, args.page_locked_input) for queues in args.queues}
    if args.candidate is not None:
        candidate = args.candidate.resolve(strict=True)
        report['candidate_sha256'] = sha256(candidate)
        variants = {f'{label}-{queues}': (executable, queues, args.page_locked_input)
                    for queues in args.queues
                    for label, executable in (('baseline', binary), ('candidate', candidate))}
    elif args.compare_page_locked_input:
        variants = {f'{label}-{queues}': (binary, queues, locked) for queues in args.queues
                    for label, locked in (('pageable', False), ('page-locked', True))}
    variant_keys = list(variants)
    for suite, (manifest, members) in suites.items():
        if not members:
            continue
        cases = {key: [] for key in variants}
        for index, member in enumerate(members):
            path = args.data_root / suite / member['name']
            size = member['bytes']
            if path.stat().st_size != size or sha256(path) != member['sha256']:
                raise RuntimeError(f'Corpus hash or length mismatch for {path}')
            last = (size - 1) // batch if size else 0
            shift = index % len(variants)
            order = variant_keys[shift:] + variant_keys[:shift]
            if args.reverse:
                order.reverse()
            for start in [0] if args.whole else sorted({0, last // 2, last}):
                offset = start * batch
                raw = size if args.whole else min(size - offset, batch)
                for key in order:
                    executable, queues, page_locked = variants[key]
                    trials = run(executable, path, args.preset, offset, raw,
                                 whole=args.whole, reverse=args.reverse, queues=queues,
                                 page_locked=page_locked)
                    cases[key].append({'file': path.name, 'category': member['category'],
                                       'offset': offset, 'bytes': raw, 'trials': trials})
            print(suite, path.name, 'verified', flush=True)
        report['suites'][suite] = {'manifest_sha256': sha256(manifest), 'variants': {
            key: {'cases': trials, 'summary': rates(trials)} for key, trials in cases.items()}}
    args.report.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
