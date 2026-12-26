"""Render the ten public charts from the frozen 0.1.0 trials (stdlib only)."""
from dataclasses import dataclass
from hashlib import sha256
from html import escape
import json
from math import isclose
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parents[1] / "assets"
HIGH, CUDA, ZSTD, LZ4 = "auto-high", "cuda-high", "zstd3-auto", "lz4-1-auto"
SDK = {
    "fulgur-high": "Fulgur High", "fulgur-balanced": "Fulgur Balanced",
    "fulgur-fast": "Fulgur Fast", "nvcomp-zstd-256k": "nvCOMP Zstd 256 KiB",
    "nvcomp-zstd": "nvCOMP Zstd", "nvcomp-gdeflate-1": "nvCOMP GDeflate 1",
    "nvcomp-lz4": "nvCOMP LZ4",
}


def load(stem):
    return json.loads((HERE / f"v010-{stem}.json").read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def manifest(data, name):
    raw = (HERE.parent / f"{name}-manifest.json").read_bytes()
    require(sha256(raw).hexdigest() == data["manifest_sha256"], name)
    return {r["name"]: (r["bytes"], r["category"]) for r in json.loads(raw)}


@dataclass(frozen=True)
class Rate:
    value: float
    low: float
    high: float


@dataclass(frozen=True)
class Result:
    size: float
    raw: int
    enc: Rate
    dec: Rate

    @property
    def stored(self):
        return 100 * self.size / self.raw


def rate(raw, times, scale):
    """Each row is one input, each column one complete repetition."""
    central = sum(map(median, times))
    totals = list(map(sum, zip(*times)))
    return Rate(*(raw / scale / t for t in (central, max(totals), min(totals))))


def wikipedia():
    data = load("ltcb")
    results = {}
    for r in data["results"]:
        trials = r["trials"]
        require(r["codec"] not in results and r["decode_backend"] == "cpu" and
                r["verified_md5"] and len(trials) == r["runs"] > 0 and
                all(t["verified_md5"] and t["compressed_bytes"] == r["compressed_bytes"]
                    for t in trials), r["codec"])
        for direction in ("encode", "decode"):
            seconds = median(t[f"{direction}_wall_s"] for t in trials)
            require(isclose(seconds, r[f"{direction}_s"]) and
                    isclose(data["raw_bytes"] / 1e6 / seconds, r[f"{direction}_mb_s"]),
                    f'Inconsistent {direction} summary for {r["codec"]}')
        results[r["codec"]] = r
    return data, results


def cli(stem, corpus):
    data = load(stem)
    members = manifest(data, corpus)
    n = data["repeats"]
    results, sizes = {}, {}
    raw = sum(size for size, _ in members.values())
    # run.py records trials only after comparing the complete restored file.
    for key in data["configurations"]:
        trials = [t for t in data["trials"] if t["codec"] == key]
        rounds = [{t["file"]: t for t in trials if t["repeat"] == i} for i in range(n)]
        require(n >= 2 and len(trials) == n * len(members) and all(
            {f: (t["input"], t["category"]) for f, t in group.items()} == members
            for group in rounds), f"Incomplete {stem} / {key}")
        # Adaptive routing can change sizes. Keep one real, conservative
        # round per codec, including for every category and file breakdown.
        largest = max(rounds, key=lambda g: sum(t["output"] for t in g.values()))
        sizes[key] = {f: t["output"] for f, t in largest.items()}
        rates = [rate(raw, [[g[f][field] for g in rounds] for f in members], 1e6)
                 for field in ("compress_s", "decompress_s")]
        results[key] = Result(sum(sizes[key].values()), raw, *rates)
    return members, n, results, sizes


def corpus_pair(cold, warm, corpus):
    members, n, a, sizes = cli(cold, corpus)
    other, repeats, b, warm_sizes = cli(warm, corpus)
    require((members, n) == (other, repeats), corpus)
    rows = [("Fulgur High (warm session)", b[HIGH]), ("Fulgur High (warm CUDA)", b[CUDA]),
            ("Fulgur High (cold auto)", a[HIGH]), ("Fulgur High (cold CUDA)", a[CUDA]),
            ("Fulgur High (CPU)", a["cpu-high"]), ("zstd -6 -T0", a["zstd6-auto"]),
            ("zstd -3 -T0", a[ZSTD]), ("lz4 -1 -T0", a[LZ4])]
    return members, n, rows, (sizes[HIGH], warm_sizes[HIGH], sizes[ZSTD])


def sdk(device):
    data = load("resident" if device else "warm-host")
    members = manifest(data, "real-general-v1-dev")
    if device:
        cases = data["cases"]
        require(len({c["file"] for c in cases}) == len(cases) and all(
            c["offset"] == 0 and c["bytes"] == min(members[c["file"]][0], data["input_prefix_limit"])
            for c in cases), "Unexpected VRAM samples")
        raw = sum(c["bytes"] for c in cases)
    else:
        cases = data["inputs"]
        require({c["name"]: (c["bytes"], c["category"]) for c in cases} == members
                and data["fulgur_host_decoder"] == "sdk", "Host workload changed")
        raw = sum(c["bytes"] for c in cases)
        trials = {(t["codec"], t["file"], t["repeat"]): t for t in data["trials"]}
        require(len(trials) == len(data["trials"]) == len(SDK) * len(cases) * data["repeats"]
                and all(t["verified"] for t in trials.values()), "Incomplete host trials")
    rows = []
    for key, label in SDK.items():
        if device and key == "nvcomp-zstd":  # Only the 256 KiB variant ran in VRAM.
            continue
        summary = data["summary"]["overall"][key]
        if device:
            # gpu_resident_compare.py emits five verified iterations per sample.
            groups = [c["codecs"][key] for c in cases]
            require(all([t["iteration"] for t in g] == list(range(5)) for g in groups), key)
            rates = [rate(raw, [[t[field] for t in g[1:]] for g in groups], 1e6)
                     for field in ("device_ms", "device_decode_ms")]
            size = sum(median(t["archive_bytes"] for t in g[1:]) for g in groups)
            for r, field in zip(rates, ("encode_mb_s", "decode_mb_s")):
                require(isclose(r.value * 1000, summary[field]), key)
        else:
            size = summary["archive_median"]
            rates = [Rate(*(summary[field][s] / 1000 for s in ("median", "min", "max")))
                     for field in ("encode_mb_s", "decode_mb_s")]
            for name in members:
                for i in range(data["repeats"]):
                    t = trials[key, name, i]
                    if key.startswith("fulgur"):
                        backend = "cpu" if name == "luxembourg-261210.osm.pbf" else "cuda"
                        require(t["decode_backends"] == [backend] * 5, "Update SDK fallback note")
        require(raw == summary["input_bytes"] and isclose(size / raw, summary["archive_fraction"]), key)
        rows.append((label, Result(size, raw, *rates)))
    return len(cases), rows


STYLE = """
text { font-family:Inter,'DejaVu Sans',sans-serif; font-size:16px; font-variant-numeric:tabular-nums; fill:#12223c }
.title { font-size:23px; font-weight:700 }
.head { font-size:14px; font-weight:700; letter-spacing:.6px }
.note { font-size:14px }
.value { font-size:18px; font-weight:700 }
.bg { fill:#fafcff }
.grid { fill:#dce4ef }
.peer { fill:#78889f }
.bar { fill:#165bd7 }
.loss { fill:#b1471d }
.hi { fill:#104db8; font-weight:700 }
.note,.head { fill:#415773 }
@media (prefers-color-scheme: dark) {
  text { fill:#eff5ff }
  .bg { fill:#101a2e }
  .grid { fill:#293952 }
  .peer { fill:#9babbe }
  .bar { fill:#64b0ff }
  .loss { fill:#ffad7f }
  .hi { fill:#88c4ff }
  .note,.head { fill:#bdcde3 }
}
"""


def text(x, y, label, cls="", align="start"):
    return f'<text x="{x}" y="{y}" class="{cls}" text-anchor="{align}">{escape(label)}</text>'


def rect(x, y, width, height, cls="grid"):
    return f'<rect x="{x:.2f}" y="{y}" width="{width:.2f}" height="{height}" class="{cls}"/>'


def write(stem, height, title, desc, lines, width=1040):
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
        f'<title id="title">{escape(title)}</title>', f'<desc id="desc">{escape(desc)}</desc>',
        f"<style>{STYLE}</style>", rect(0, 0, width, height, "bg"), *lines, "</svg>",
    ]
    (ASSETS / f"performance-{stem}.svg").write_text("\n".join(svg) + "\n", encoding="utf-8")


def draw_enwik9(data, wiki, bwt, daemonless):
    repeated = [(HIGH, "Fulgur High (cold auto)"), ("zstd3", "zstd -3 -T0"), ("lz4", "lz4 -1")]
    n = wiki[HIGH]["runs"]
    require(n > 1 and all(wiki[k]["runs"] == n for k, _ in repeated), "Check text trial counts")
    warm_row = next(r for r in daemonless["crossover"] if r["label"] == "enwik9-1000MB")["modes"]["resident-auto"]
    require(warm_row["verified"], "Warm enwik9 trial must be verified")
    bwt_wiki = next(f for f in bwt["files"] if f["file"] == "enwik9")["codecs"]
    archival = [
        ("Fulgur Extreme (CUDA)", bwt_wiki["fulgur-extreme-cuda"]),
        ("bzip3 -b 256 -j 32", bwt_wiki["bzip3-b256-mt"]),
        ("bsc -b128 -e2 -G (GPU)", bwt_wiki["bsc-b128-e2-gpu"]),
        ("xz -6 -T0", bwt_wiki["xz-6-mt"]),
        ("zstd -19 -T0", bwt_wiki["zstd-19-mt"]),
    ]
    require(all(c["verified"] for _, c in archival), "Archival enwik9 trials must be verified")
    title = f'{data["dataset"]}  /  {data["raw_bytes"] / 1e9:.2f} GB'
    desc = f"Verified on tmpfs (Ryzen 9 5900XT + RTX 4070 Ti SUPER). Everyday medians of {n}; archival one run each. Bars start at zero."
    lines = [text(24, 36, title, "title"),
             text(936, 35, "tmpfs · byte-verified CPU restore", "note", "end"),
             text(24, 72, "EVERYDAY  /  MEDIAN OF 3 RUNS", "head"),
             text(286, 72, "ARCHIVE SIZE", "head"),
             text(748, 72, "ENCODE", "head", "end"),
             text(936, 72, "CPU RESTORE", "head", "end"),
             rect(24, 83, 912, 1)]
    everyday = [
        ("Fulgur High (warm session)", warm_row["compressed_bytes"], warm_row["encode_s"],
         warm_row["encode_mb_s"], warm_row["decode_cpu_s"], warm_row["decode_cpu_mb_s"]),
    ] + [
        (label, wiki[k]["compressed_bytes"], wiki[k]["encode_s"], wiki[k]["encode_mb_s"],
         wiki[k]["decode_s"], wiki[k]["decode_mb_s"])
        for k, label in repeated
    ]
    max_bytes = max(max(row[1] for row in everyday), max(c["compressed_bytes"] for _, c in archival))
    scale = 236 / max_bytes
    y = 118
    for label, cbytes, enc_s, enc_mb, dec_s, dec_mb in everyday:
        fg = label.startswith("Fulgur")
        lines += [text(24, y, label, "hi" if fg else ""),
                  rect(286, y - 14, cbytes * scale, 15, "bar" if fg else "peer"),
                  text(612, y, f"{cbytes/1e6:.1f} MB", "hi" if fg else "", "end"),
                  text(748, y, f"{enc_s:.3f} s", "value", "end"),
                  text(748, y + 18, f"{enc_mb:,.0f} MB/s", "note", "end"),
                  text(936, y, f"{dec_s:.3f} s", "value", "end"),
                  text(936, y + 18, f"{dec_mb:,.0f} MB/s", "note", "end")]
        y += 50
    lines += [rect(24, y - 18, 912, 1),
              text(24, y + 8, "ARCHIVAL DENSITY (BWT & LZMA2)  /  ONE RUN EACH", "head"),
              text(936, y + 8, "All 32 CPU threads where supported", "note", "end")]
    y += 42
    for label, c in archival:
        fg = label.startswith("Fulgur")
        lines += [text(24, y, label, "hi" if fg else ""),
                  rect(286, y - 14, c["compressed_bytes"] * scale, 15, "bar" if fg else "peer"),
                  text(612, y, f'{c["compressed_bytes"]/1e6:.1f} MB', "hi" if fg else "", "end"),
                  text(748, y, f'{c["encode_s"]:.2f} s', "value", "end"),
                  text(748, y + 18, f'{c["encode_mb_s"]:,.0f} MB/s', "note", "end"),
                  text(936, y, f'{c["decode_s"]:.2f} s', "value", "end"),
                  text(936, y + 18, f'{c["decode_mb_s"]:,.0f} MB/s', "note", "end")]
        y += 50
    write("enwik9", y + 10, title, desc, lines, 960)


def draw_bwt(bwt):
    require(not bwt.get("contaminated", True), "BWT report must be uncontaminated")
    agg = bwt["aggregate"]
    total_gb = bwt["total_raw_bytes"] / 1e9
    selected = [
        ("fulgur-extreme-cuda", "Fulgur Extreme (CUDA)"),
        ("bzip3-b256-mt", "bzip3 -b 256 -j 32"),
        ("bsc-b128-e2-gpu", "bsc -b128 -e2 -G (GPU)"),
        ("bsc-b128-e2-cpu", "bsc -b128 -e2 (CPU)"),
        ("bzip3-b64-mt", "bzip3 -b 64 -j 32"),
        ("bsc-default-cpu", "bsc default (CPU)"),
        ("bzip3-default-mt", "bzip3 default (-j 32)"),
        ("xz-6-mt", "xz -6 -T0"),
        ("zstd-19-mt", "zstd -19 -T0"),
    ]
    title = f"Archival BWT & LZMA2  /  4 real-world files ({total_gb:.2f} GB)"
    desc = "enwik9 (1.00 GB), HDFS.log (1.58 GB), linux-6.12.tar (1.55 GB), ghcn-2020.csv (1.33 GB). Verified CPU restores on tmpfs."
    lines = [text(26, 36, title, "title"), text(26, 63, desc, "note"),
             text(26, 100, "ENCODER", "head"),
             text(558, 100, "TOTAL SIZE (5.46 GB IN)", "head", "end"),
             text(782, 100, "ENCODE · MB/s", "head", "end"),
             text(1012, 100, "CPU RESTORE · MB/s", "head", "end"),
             rect(26, 111, 986, 1)]
    max_sz = max(agg[k]["compressed_bytes"] for k, _ in selected)
    max_enc = max(agg[k]["encode_mb_s"] for k, _ in selected)
    max_dec = max(agg[k]["decode_mb_s"] for k, _ in selected)
    y = 144
    for key, label in selected:
        a = agg[key]
        fg = key.startswith("fulgur")
        cls = "bar" if fg else "peer"
        lines += [
            text(26, y, label, "hi" if fg else ""),
            rect(262, y - 11, 108, 10),
            rect(262, y - 11, 108 * a["compressed_bytes"] / max_sz, 10, cls),
            text(558, y, f'{a["compressed_bytes"]/1e6:.1f} MB ({a["stored_pct"]:.2f}%)', "hi" if fg else "", "end"),
            rect(596, y - 11, 98, 10),
            rect(596, y - 11, 98 * a["encode_mb_s"] / max_enc, 10, cls),
            text(782, y, f'{a["encode_mb_s"]:,.0f}', "value", "end"),
            rect(822, y - 11, 98, 10),
            rect(822, y - 11, 98 * a["decode_mb_s"] / max_dec, 10, cls),
            text(1012, y, f'{a["decode_mb_s"]:,.0f}', "value", "end"),
        ]
        y += 38
    # Per-file breakdown table (compressed MB)
    y += 14
    lines += [rect(26, y - 14, 986, 1),
              text(26, y + 10, "PER-FILE ARCHIVE SIZE (MB · SMALLER IS BETTER)", "head"),
              text(540, y + 10, "enwik9", "head", "end"),
              text(695, y + 10, "HDFS.log", "head", "end"),
              text(855, y + 10, "linux-6.12", "head", "end"),
              text(1012, y + 10, "ghcn-2020.csv", "head", "end")]
    y += 42
    by_file = {f["file"]: f["codecs"] for f in bwt["files"]}
    for key, label in [
        ("fulgur-extreme-cuda", "Fulgur Extreme (CUDA)"),
        ("bzip3-b256-mt", "bzip3 -b 256 -j 32"),
        ("bsc-b128-e2-gpu", "bsc -b128 -e2 -G (GPU)"),
        ("xz-6-mt", "xz -6 -T0"),
        ("zstd-19-mt", "zstd -19 -T0"),
    ]:
        fg = key.startswith("fulgur")
        lines.append(text(26, y, label, "hi" if fg else ""))
        for x, fname in [(540, "enwik9"), (695, "HDFS.log"), (855, "linux-6.12.tar"), (1012, "ghcn-2020.csv")]:
            c = by_file[fname][key]
            best = min(by_file[fname][k]["compressed_bytes"] for k, _ in selected)
            is_best = c["compressed_bytes"] == best
            lines.append(text(x, y, f'{c["compressed_bytes"]/1e6:.1f} MB', "hi" if is_best else "", "end"))
        y += 32
    lines.append(text(26, y + 10, "Fulgur Extreme leads enwik9 (-11.2 MB), HDFS.log (-18.0 MB), ghcn-2020.csv (-30.4 MB vs xz, -50.6 MB vs bsc/bzip3), and total (-83.4 MB).", "note"))
    write("bwt", y + 36, title, desc, lines)


def draw_cuda_batch(batch_data):
    summary = batch_data["summary"]
    title = "Batched CUDA Device API vs nvCOMP 6.1  /  64 KiB & 256 KiB chunks"
    desc = "377 MB across 6 real-world files in VRAM · zero host payload copy · zero temp VRAM for Fulgur Fast · 5 repeats verified"
    lines = [text(26, 36, title, "title"), text(26, 63, desc, "note")]
    y = 100
    for cs_str, chunk_label in [("65536", "64 KiB CHUNKS (1,024 / 64 MiB)"), ("262144", "256 KiB CHUNKS (256 / 64 MiB)")]:
        tbl = summary[cs_str]
        rows = [
            ("fulgur-fast-batch", "Fulgur Fast Batch (0 B temp VRAM)"),
            ("nvcomp-lz4-batch", "nvCOMP 6.1 LZ4 Batch"),
            ("nvcomp-snappy-batch", "nvCOMP 6.1 Snappy Batch"),
            ("nvcomp-zstd-batch", "nvCOMP 6.1 Zstd Batch"),
        ]
        lines += [
            text(26, y, chunk_label, "head"),
            text(560, y, "ENCODE · GB/s", "head", "end"),
            text(840, y, "DECODE · GB/s", "head", "end"),
            text(1012, y, "STORED", "head", "end"),
            rect(26, y + 10, 986, 1),
        ]
        max_enc = max(tbl[k]["encode_gb_s"] for k, _ in rows)
        max_dec = max(tbl[k]["decode_gb_s"] for k, _ in rows)
        y += 40
        for k, label in rows:
            v = tbl[k]
            fg = k.startswith("fulgur")
            cls = "bar" if fg else "peer"
            lines += [
                text(26, y, label, "hi" if fg else ""),
                rect(356, y - 11, 118, 9),
                rect(356, y - 11, 118 * v["encode_gb_s"] / max_enc, 9, cls),
                text(560, y, f'{v["encode_gb_s"]:.2f}', "value", "end"),
                rect(624, y - 11, 128, 9),
                rect(624, y - 11, 128 * v["decode_gb_s"] / max_dec, 9, cls),
                text(840, y, f'{v["decode_gb_s"]:.2f}', "value", "end"),
                text(1012, y, f'{v["stored_pct"]:.2f}%', "hi" if fg else "", "end"),
            ]
            y += 38
        y += 18
    lines.append(text(26, y - 4, "Every Fulgur chunk is a standalone Adler-32 verified .fg frame decodable on any CPU. 16 KiB: 78.26% vs nvCOMP LZ4 79.40% @ 9.72 / 42.72 GB/s.", "note"))
    write("batch", y + 24, title, desc, lines)


def table(lines, top, title, subtitle, rows, restore, unit, compact=False):
    lines += [text(26, top, title, "title"), text(26, top + 27, subtitle, "note")]
    y = top + 64
    for x, label in [(26, "ENCODER"), (520, f"ENCODE · {unit}"), (804, f"{restore} · {unit}"),
                     (1012, "STORED")]:
        lines.append(text(x, y, label, "head", "start" if x == 26 else "end"))
    lines.append(rect(26, y + 10, 986, 1))
    fmt = ",.0f" if unit == "MB/s" else ".2f"
    y += 41
    for label, r in rows:
        fg = label.startswith("Fulgur")
        lines.append(text(26, y, label, "hi" if fg else ""))
        for end, value, peak in [(520, r.enc, max(v.enc.value for _, v in rows)),
                                 (804, r.dec, max(v.dec.value for _, v in rows)),
                                 (1012, None, 100)]:
            number = value.value if value else r.stored
            width = 142 if value else 82
            x = end - width - 85
            lines += [rect(x, y - 11, width, 9),
                      rect(x, y - 11, width * number / peak, 9, "bar" if fg else "peer"),
                      text(end, y, f"{number:{fmt}}" if value else
                           f"{number:.1f}%" if compact else f"{number:.2f}%", "value", "end")]
            if value and not compact:
                lines.append(text(end, y + 19, f"{value.low:{fmt}}–{value.high:{fmt}}", "note", "end"))
        y += 36 if compact else 55
    return y


def draw_deltas(stem, members, sizes, by_category):
    cold, warm, peer = sizes
    groups = {}
    for name, (_, category) in members.items():
        groups.setdefault(category if by_category else name, []).append(name)
    title = "High vs zstd -3 -T0  /  " + (f"{len(groups)} holdout categories" if by_category
                                         else f"{len(groups)} production files")
    desc = "CLI archive bytes relative to zstd. Left is smaller. Gray indicates size parity within 0.5%."
    lines = [text(26, 36, title, "title"), text(26, 65, desc, "note"),
             text(26, 103, "CATEGORY" if by_category else "FILE", "head")]
    deltas = []
    for name, files in groups.items():
        baseline = sum(peer[f] for f in files)
        deltas.append((name, *(100 * (sum(s[f] for f in files) / baseline - 1) for s in (cold, warm))))
    scale = 94 / max(abs(v) for _, a, b in deltas for v in (a, b))
    for x, label in [(512, "COLD AUTO"), (825, "WARM SESSION")]:
        lines += [text(x, 103, label, "head", "middle"), rect(x, 116, 1, len(groups)*34)]
    y = 138
    for name, a, b in sorted(deltas, key=lambda row: row[2]):
        label = name.replace("_", " ").capitalize() if by_category else name
        lines.append(text(26, y, label, "" if by_category else "note"))
        for x, v in [(512, a), (825, b)]:
            color = "peer" if abs(v) <= .5 else "bar" if v < 0 else "loss"
            lines += [rect(x + min(v, 0)*scale, y - 12, abs(v)*scale, 12, color),
                      text(x + 186, y, f"{v:+.2f}%", "", "end")]
        y += 34
    lines.append(text(26, y + 8, "Fresh CLI per file · tmpfs outputs · largest complete round per configuration", "note"))
    write(stem, y + 34, title, desc, lines)


def main():
    data, wiki = wikipedia()
    bwt = load("bwt-compare")
    daemonless = load("daemonless")
    cuda_batch = load("cuda-batch")
    draw_enwik9(data, wiki, bwt, daemonless)
    draw_bwt(bwt)
    draw_cuda_batch(cuda_batch)
    hold, n, cli_rows, sizes = corpus_pair("holdout-cli", "holdout-resident", "real-general-v2-holdout")
    work, m, prod_rows, prod_sizes = corpus_pair("workloads-2026", "workloads-2026-resident", "real-workloads-2026")
    draw_deltas("holdout", hold, sizes, True)
    draw_deltas("workloads-2026", work, prod_sizes, False)
    host_n, host = sdk(False)
    dev_n, device = sdk(True)
    host_title = f"Host buffers · {host_n} files · {host[0][1].raw/1e9:.2f} GB"
    dev_title = f"Device buffers · {dev_n} samples · {device[0][1].raw/1e6:.0f} MB"
    cli_title = f"Single-file CLI · {len(hold)}-file holdout"
    sections = [
        ("host", host_title, "Warm SDK · PCIe and synchronization included · initialization excluded",
         host, "SDK RESTORE", "GB/s"),
        ("device", dev_title, "Ready VRAM buffers to synchronized completion · PCIe excluded",
         device, "GPU DECODE", "GB/s"),
        ("cli", cli_title, f"One process per file · tmpfs outputs · {n} rounds · CPU restore",
         cli_rows, "CPU RESTORE", "MB/s"),
    ]
    overview = []
    top = 38
    for stem, title, desc, rows, restore, unit in sections:
        lines = []
        foot = table(lines, 38, title, desc, rows, restore, unit)
        note = {"host": "SDK CPU fallback on luxembourg-261210.osm.pbf · ranges across rotated runs",
                "device": "Ranges across warm iterations · first call excluded",
                "cli": "Largest complete archive total · ranges across complete rounds"}[stem]
        lines.append(text(26, foot + 4, note, "note"))
        if stem == "cli":
            foot = table(lines, foot + 62, f"Single-file CLI · {len(work)} production files",
                         f"One process per file · tmpfs outputs · {m} rounds · CPU restore",
                         prod_rows, restore, unit)
        write(stem, foot + 32, title, desc, lines)
        selected = [row for row in rows if row[0] in {
            "Fulgur High", "Fulgur Balanced", "nvCOMP LZ4", "nvCOMP GDeflate 1",
            "Fulgur High (warm session)", "Fulgur High (cold auto)", "zstd -3 -T0", "lz4 -1 -T0"}]
        top = table(overview, top, title, desc, selected, restore, unit, compact=True) + 31
    overview.append(text(26, top - 7, "Independent speed scales per column and section · stored as a share of input · see detailed charts for ranges", "note"))
    write("overview", top + 20, "Fulgur performance", "Host, device and CLI measurements use different boundaries.", overview)

    # Verified 6-command realistic workflow (cold-to-warm and warm) + isolated enwik9 latency.
    mixed = daemonless["mixed6"]
    require(all(m["verified"] for m in mixed["modes"].values()), "mixed6 must verify every peer")
    title = f'Realistic 6-command CLI workflow  /  {mixed["raw_bytes"]/1e6:.1f} MB'
    desc = "Fresh CLI invocations on tmpfs · median of 3 full sequences · every output SHA-256 verified"
    lines = [text(26, 38, title, "title"), text(26, 66, desc, "note"),
             text(26, 108, "MODE", "head"),
             text(620, 108, "TOTAL TIME", "head", "end"),
             text(820, 108, "THROUGHPUT", "head", "end"),
             text(1012, 108, "STORED", "head", "end"),
             rect(26, 119, 986, 1)]
    m_rows = [
        ("default-warm", "Fulgur High (warm session, zero flags)"),
        ("default-cold-to-warm", "Fulgur High (cold → warm, zero flags)"),
        ("lz4", "lz4 -1"),
        ("zstd3", "zstd -3 -T0"),
        ("optout-cold", "Fulgur High (--no-gpu-session)"),
    ]
    max_ms = max(mixed["modes"][k]["encode_ms"] for k, _ in m_rows)
    y = 155
    for key, label in m_rows:
        m = mixed["modes"][key]
        fg = label.startswith("Fulgur")
        lo, hi = min(m["trials_s"]) * 1000, max(m["trials_s"]) * 1000
        lines += [
            text(26, y, label, "hi" if fg else ""),
            rect(375, y - 12, 145, 10),
            rect(375, y - 12, 145 * m["encode_ms"] / max_ms, 10, "bar" if fg else "peer"),
            text(620, y, f'{m["encode_ms"]:.0f} ms', "value", "end"),
            text(620, y + 18, f"{lo:.0f}–{hi:.0f} ms", "note", "end"),
            text(820, y, f'{m["encode_mb_s"]:,.0f} MB/s', "value", "end"),
            text(1012, y, f'{m["ratio_pct"]:.2f}%', "hi" if fg else "", "end"),
        ]
        y += 50
    lines.append(text(26, y + 8, "Sequence: go-8MB, go-217MB, go-40MB, whisper-151MB, cpython-110MB, go-2MB. GPU session trims at 5 s and exits at 60 s.", "note"))
    write("daemonless", y + 34, title, desc, lines)


if __name__ == "__main__":
    main()
