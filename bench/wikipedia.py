"""Replay Wikipedia measurements using Linux tmpfs files and byte-verified restores."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from statistics import median
import subprocess
import tempfile
import time

from exclusive import guarded


INPUTS = {
    'enwik8': (100_000_000, 'a1fa5ffddb56f4953e226637dabbb36a'),
    'enwik9': (1_000_000_000, 'e206c3450ac99950df65bf70ef61a12d'),
}
MODES = {
    f'{backend}-{preset}': (f'fulgur --no-daemon -f --backend {backend} -l {preset} -o archive.fg INPUT',
                            'fulgur -d -f -o restored archive.fg')
    for preset in ('high', 'extreme', 'max-ratio') for backend in ('cuda', 'cpu')
}
MODES['auto-high'] = (
    'fulgur --no-daemon -f --backend auto -l high -o archive.fg INPUT',
    'fulgur -d -f -o restored archive.fg',
)
MODES.update({
    'zstd3': ('zstd -3 -T0 -f -o archive.fg INPUT', 'zstd -d -T0 -f -o restored archive.fg'),
    'zstd19': ('zstd -19 -T0 -f -o archive.fg INPUT', 'zstd -d -T0 -f -o restored archive.fg'),
    'bzip2': ('bzip2 -9 -k -f -c INPUT > archive.fg', 'bzip2 -d -c archive.fg > restored'),
    'xz': ('xz -6 -T0 -f -c INPUT > archive.fg', 'xz -d -T0 -c archive.fg > restored'),
    'gzip': ('gzip -6 -c INPUT > archive.fg', 'gzip -d -c archive.fg > restored'),
    'lz4': ('lz4 -1 -f INPUT archive.fg', 'lz4 -d -f archive.fg restored'),
})


def digest(path, algorithm):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def measure(template, binary, folder, name):
    command, _, target = template.replace('INPUT', name).partition(' > ')
    args = [binary, *command.split()[1:]]
    with (folder / target if target else Path('/dev/null')).open('wb') as output:
        start = time.perf_counter_ns()
        subprocess.run(args, cwd=folder, stdout=output, check=True)
        return (time.perf_counter_ns() - start) / 1e9


def trial(folder, name, mode, encoder, decoder):
    size, md5 = INPUTS[name]
    enc, dec = MODES[mode]
    archive = folder / 'archive.fg'
    restored = folder / 'restored'
    trials = []
    for index in range(3):
        encode = measure(enc, encoder, folder, name)
        length = archive.stat().st_size
        decode = measure(dec, decoder, folder, name)
        if digest(restored, 'md5') != md5:
            raise ValueError(f'{mode} failed restore digest')
        subprocess.run(['cmp', '-s', folder / name, restored], check=True)
        restored.unlink()
        archive.unlink()
        if index and length != previous and not mode.startswith('auto-'):
            raise ValueError(f'{mode} archive size changed between trials')
        previous = length
        print(name, mode, length, encode, decode, 'verified', flush=True)
        trials.append(dict(encode_wall_s=encode, decode_wall_s=decode,
                           compressed_bytes=length, verified_md5=True))
        if not index and max(encode, decode) >= 5:
            break
    e = median(t['encode_wall_s'] for t in trials)
    d = median(t['decode_wall_s'] for t in trials)
    med_len = int(median(t['compressed_bytes'] for t in trials))
    return dict(codec=mode, compressed_bytes=med_len, ratio_pct=med_len*100/size,
                bpb=med_len*8/size, encode_s=e, decode_s=d, encode_mb_s=size/1e6/e,
                decode_mb_s=size/1e6/d, verified_md5=True, runs=len(trials),
                command_template=enc, decode_template=dec, trials=trials)


def benchmark(args, report):
    size, md5 = INPUTS[args.dataset]
    modes = args.mode or list(MODES)
    if shutil.disk_usage('/dev/shm').free < 3 * size:
        raise ValueError(f'Allow at least {3 * size:,} free bytes in /dev/shm')
    binaries = {}
    for mode in modes:
        tool = MODES[mode][0].split()[0]
        if tool == 'fulgur':
            needs_cuda = mode.startswith('cuda-') or mode.startswith('auto-')
            if not args.cpu or (needs_cuda and not args.cuda):
                raise ValueError(f'Provide --cpu and, for GPU encoding, --cuda for {mode}')
            binaries[mode] = (args.cuda if needs_cuda else args.cpu, args.cpu)
        else:
            exe = shutil.which(tool)
            if not exe:
                raise ValueError(f'{tool} missing from PATH')
            binaries[mode] = (Path(exe), Path(exe))
    paths = {path for pair in binaries.values() for path in pair}
    if args.cpu in paths:
        help_text = subprocess.check_output([args.cpu.absolute(), '--help'])
        if b'(CPU build)' not in help_text and b'CPU build' not in help_text:
            raise ValueError('--cpu must be the CPU-only Fulgur executable')
    hashes = {exe: digest(exe, 'sha256') for exe in paths}
    with tempfile.TemporaryDirectory(dir='/dev/shm', prefix='fulgur-wiki-') as tmp:
        folder = Path(tmp)
        source = folder / args.dataset
        with args.input.open('rb') as original, source.open('wb') as staged:
            for pos in range(0, size, 1_000_000):
                staged.write(original.read(min(size-pos, 1_000_000)))
        if source.stat().st_size != size or digest(source, 'md5') != md5:
            raise ValueError(f'Input does not start with {args.dataset}')
        results = []
        for mode, (encoder, decoder) in binaries.items():
            row = trial(folder, args.dataset, mode, encoder.absolute(), decoder.absolute())
            row.update(encoder_sha256=hashes[encoder], decoder_sha256=hashes[decoder],
                       decode_backend='cpu')
            results.append(row)
        report.update(dataset=args.dataset, raw_bytes=size, md5=md5, results=results,
                      boundary='Fresh CLI processes and tmpfs files. MD5 and cmp outside timing.',
                      statistics='Separate medians of three pairs if both first times <5 s, else one.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='Uncompressed enwik9 or its enwik8 prefix')
    parser.add_argument('output', type=Path, help='New JSON file for clean, verified results')
    parser.add_argument('--dataset', choices=INPUTS, default='enwik9')
    parser.add_argument('--cpu', type=Path, help='CPU-only Fulgur for all restores and CPU encodes')
    parser.add_argument('--cuda', type=Path, help='CUDA Fulgur for GPU encodes')
    parser.add_argument('--mode', choices=MODES, action='append', help='Repeat to select a subset')
    args = parser.parse_args()
    conditions = args.output.with_name(args.output.name + '.conditions.json')
    if args.output.exists() or conditions.exists() or args.output.is_symlink() or conditions.is_symlink():
        parser.error('Choose a new path for results and host conditions')
    report = {}
    status = guarded(lambda: benchmark(args, report), conditions=conditions, label='wikipedia')
    if status:
        return status
    with args.output.open('x') as output:
        json.dump(report, output, indent=2)
        output.write('\n')


if __name__ == '__main__':
    raise SystemExit(main())
