"""Draw the published comparison figures from the archived beta reports."""
from html import escape
import json
from statistics import median
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CODECS = {
    "fulgur-high": "Fulgur High",
    "nvcomp-lz4": "nvCOMP LZ4",
    "nvcomp-gdeflate-1": "nvCOMP GDeflate 1",
    "nvcomp-zstd-256k": "nvCOMP Zstandard",
}
LABELS = {
    "analytics": "Analytics", "camera_raw": "Camera RAW", "database": "SQLite",
    "debug_symbols": "Debug symbols", "disk_image": "Disk image", "font": "Font",
    "game_assets": "Game assets", "genomic": "Genome", "geospatial": "Geospatial",
    "office": "Office", "packet_capture": "Packet capture", "pdf": "PDF",
    "sdr": "SDR", "small_files": "Small files", "web": "Web",
}


def load(stem):
    return json.loads((ROOT / "bench/public" / f"beta1-{stem}.json").read_text())


STYLE = """
text { font-family: system-ui, sans-serif; font-size: 16px; font-variant-numeric: tabular-nums; fill: #172045 }
.title { font-weight: 650 }
.encode { fill: #484fd5 }
.restore { fill: #008275 }
.loss { fill: #b14924 }
.note { fill: #57647c }
.grid { fill: #dce2ef }
.bg { fill: #f6f8fd }
@media (prefers-color-scheme: dark) {
  text { fill: #f4f6ff }
  .encode { fill: #a6a4ff }
  .restore { fill: #55d9c9 }
  .loss { fill: #ffad7c }
  .note { fill: #bac5db }
  .grid { fill: #343e58 }
  .bg { fill: #13192a }
}
"""


def label(x, y, text, style="", anchor="start"):
    return (f'<text x="{x}" y="{y}" class="{style}" text-anchor="{anchor}">'
            f'{escape(text)}</text>')


def bar(x, y, width, height, style, radius=0):
    return (f'<rect x="{x:.2f}" y="{y}" width="{width:.2f}" height="{height}" '
            f'rx="{radius}" class="{style}"/>')


def write(stem, height, title, desc, elements):
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="960" viewBox="0 0 640 {height}" '
        'role="img" aria-labelledby="title desc">',
        f'<title id="title">{escape(title)}</title>',
        f'<desc id="desc">{escape(desc)}</desc>',
        f'<style>{STYLE}</style>',
        bar(0, 0, 640, height, "bg", 14),
        *elements,
        '</svg>',
    ]
    (ROOT / "assets" / f"performance-{stem}.svg").write_text("\n".join(svg) + "\n")


def draw_cli():
    sizes = {codec: {} for codec in ("high", "zstd3-auto")}
    for row in load("cli")["files"]:
        if row["codec"] in sizes:
            counts = sizes[row["codec"]]
            category = row["category"]
            counts[category] = counts.get(category, 0) + row["output"]
    changes = sorted((100 * (size / sizes["zstd3-auto"][category] - 1), LABELS[category])
                     for category, size in sizes["high"].items())
    axis, scale = 470, 16
    elements = [
        label(20, 32, "Fulgur High vs. Zstandard 3", "title"),
        label(620, 32, "Archive size", "note", "end"),
        bar(20, 47, 600, 1, "grid"),
        bar(axis, 56, 1, 446, "note"),
    ]
    for index, (change, name) in enumerate(changes):
        y = 69 + index * 30
        end = axis + change * scale
        style = "encode" if change < 0 else "loss"
        value = f"{change:+.1f}%".replace("-", "−")
        elements.append(label(20, y + 6, name))
        if abs(change) < 0.05:
            style, value = "note", "0.0%"
        else:
            elements.append(bar(min(axis, end), y - 6, abs(end - axis), 12, style, 2))
        elements.append(label(620, y + 6, value, style + " title", "end"))
    write("cli", 520, "Archive size by workload",
          "Percent change against Zstandard 3. Negative values mean smaller Fulgur archives.",
          elements)


def draw_buffers(host):
    rows = load("warm-host" if host else "resident")["summary"]["overall"]
    spacing = 78 if host else 56
    elements = [
        bar(20, 21, 14, 14, "encode", 4),
        label(42, 34, "Encode", "title"),
        label(620, 34, "Input stored", "title", "end"),
    ]
    if host:
        elements += [bar(124, 21, 14, 14, "restore", 4), label(146, 34, "Restore", "title")]
    elements.append(label(227 if host else 115, 34, "GB/s", "note"))
    for index, (codec, name) in enumerate(CODECS.items()):
        row = rows[codec]
        y = 50 + index * spacing
        center = y + spacing // 2
        speed = row["encode_mb_s"]
        measures = [(center, speed, "encode")]
        if host:
            measures = [(center - 12, speed["median"], "encode"),
                        (center + 12, row["decode_mb_s"]["median"], "restore")]
        elements += [
            bar(20, y, 600, 1, "grid"),
            label(20, center + (5 if host else 11), name.removeprefix("nvCOMP "), "title"),
            label(620, center + 6, f'{100 * row["archive_fraction"]:.1f}%', "title", "end"),
        ]
        if index:
            elements.append(label(20, center - (14 if host else 8), "nvCOMP", "note"))
        if host:
            elements.append(label(20, center + 24, "CPU restore" if index == 0 else "GPU restore", "note"))
        for baseline, rate, style in measures:
            length = rate / 1000 * 49
            elements += [
                bar(149, baseline - 7, length, 14, style, 3),
                label(round(158 + length, 2), baseline + 6, f"{rate / 1000:.2f}", style + " title"),
            ]
    location = "host" if host else "device"
    write(location, 54 + 4 * spacing, f"Throughput on {location} buffers",
          "Fulgur High compared with nvCOMP LZ4, GDeflate 1 and Zstandard with 256 KiB chunks.",
          elements)


def draw_overview():
    device = load("resident")["summary"]["overall"]
    host = load("warm-host")["summary"]["overall"]
    batch = load("batch")

    def batch_metrics(codec):
        trials = [t for t in batch["trials"] if t["codec"] == codec]
        rate = batch["input_bytes"] / median(t["encode_s"] for t in trials) / 1e9
        stored = median(sum(t["stored_bytes"].values()) for t in trials)
        return rate, stored / batch["input_bytes"]

    def metrics(report, codec):
        result = report[codec]
        speed = result["encode_mb_s"]
        if isinstance(speed, dict):
            speed = speed["median"]
        return speed / 1000, result["archive_fraction"]

    rows = [
        ("Device buffers", "nvCOMP LZ4", metrics(device, "fulgur-high"), metrics(device, "nvcomp-lz4")),
        ("Host buffers", "nvCOMP LZ4", metrics(host, "fulgur-high"), metrics(host, "nvcomp-lz4")),
        ("CLI batch", "Zstandard 3", batch_metrics("high"), batch_metrics("zstd3-auto")),
    ]
    elements = [bar(16, 16, 13, 13, "encode", 3), label(37, 28, "Fulgur High", "encode title"),
                label(168, 28, "Encode · GB/s ↑", "title"),
                label(403, 28, "Input stored ↓", "title")]
    for index, (boundary, reference, fulgur, other) in enumerate(rows):
        y = 81 + index * 72
        elements += [bar(16, y - 36, 608, 1, "grid"),
                     label(16, y - 5, boundary, "title"),
                     label(16, y + 18, reference, "restore")]
        for (rate, fraction), offset, style in [(fulgur, -11, "encode"), (other, 11, "restore")]:
            for x, length, value in [(168, rate * 29, f"{rate:.2f}"),
                                     (403, fraction * 178, f"{fraction:.1%}")]:
                elements += [bar(x, y + offset - 7, length, 14, style, 3),
                             label(round(x + length + 8, 2), y + offset + 6, value, style + " title")]
    write("overview", 264, "Fulgur High encoding speed and compressed size",
          "Fulgur High is the top bar in each pair. Smaller percentages mean smaller archives. "
          "The device and host samples differ. Batch jobs use RAM-backed files.", elements)


def draw_beta3():
    import sys
    sys.path.insert(0, str(ROOT / "bench"))
    from report import measure, validate_cpu_v2

    result = json.loads((ROOT / "bench/public/beta3-cli.json").read_bytes())
    validate_cpu_v2(result)
    # Use the same axes on both panels. Each mark is an attained operating point.
    names = {
        "auto-fast": ("Fast", "encode"),
        "cpu-high": ("CPU High", "encode"),
        "cuda-balanced": ("GPU Bal.", "encode"),
        "cuda-high": ("GPU High", "encode"),
        "lz4-1-auto": ("LZ4", "restore"),
        "zstd1-auto": ("Zstd 1", "restore"),
        "zstd3-auto": ("Zstd 3", "restore"),
        "zstd6-auto": ("Zstd 6", "restore"),
    }
    if names.keys() != result["configurations"].keys():
        raise ValueError("unexpected beta.3 configurations")
    offsets = {
        "auto-fast": ((10, 7), (-10, 6)),
        "cpu-high": ((-10, 31), (-10, 31)),
        "cuda-balanced": ((-6, 15), (-10, 15)),
        "cuda-high": ((5, -11), (-10, -10)),
        "lz4-1-auto": ((10, -5), (-10, 5)),
        "zstd1-auto": ((10, 5), (9, 5)),
        "zstd3-auto": ((10, 5), (10, 8)),
        "zstd6-auto": ((10, -5), (10, -7)),
    }
    elements = [label(9, 25, "Stored", "note"), label(79, 25, "Encode", "title"),
                label(353, 25, "Restore", "title")]
    for percent in (55, 60, 65, 70, 75):
        y = 48 + (percent - 55) * 10
        elements.append(label(41, y + 5, f"{percent}%", "note", "end"))
        for start in (65, 353):
            elements.append(bar(start, y, 264, 1, "grid"))
    for start in (65, 353):
        for tick in range(3):
            x = start + tick * 110
            elements.extend([bar(x, 46, 1, 218, "grid"),
                             label(x, 284, str(tick), "note", "middle")])
    for codec, (name, style) in names.items():
        rows = [r for r in result["files"] if r["codec"] == codec]
        size, enc, dec = measure(rows)
        stored = 100 * size / sum(r["input"] for r in rows)
        y = 48 + (stored - 55) * 10
        for phase, rate in enumerate((enc, dec)):
            x = 65 + phase * 288 + rate * .11
            elements.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" class="{style}"/>')
            dx, dy = offsets[codec][phase]
            elements.append(label(round(x + dx), round(y + dy), name,
                                  style, "start" if dx > 0 else "end"))
    elements.append(label(320, 310, "Throughput in GB/s", "note", "middle"))
    write("beta3", 324, "Linux beta.3 cold CLI throughput and archive size",
          "Smaller stored percentages and higher rates are better. One process per file, automatic Fulgur restoration. "
          "CUDA High writes the smallest total. LZ4 restores fastest.", elements)


if __name__ == "__main__":
    draw_beta3()
    draw_overview()
    draw_cli()
    draw_buffers(host=True)
    draw_buffers(host=False)
