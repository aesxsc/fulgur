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

    def batch_rate(codec):
        times = [t["encode_s"] for t in batch["trials"] if t["codec"] == codec]
        return batch["input_bytes"] / median(times) / 1e6

    rows = [
        ("Device buffers", "nvCOMP LZ4",
         device["fulgur-high"]["encode_mb_s"], device["nvcomp-lz4"]["encode_mb_s"]),
        ("Host buffers", "nvCOMP LZ4",
         host["fulgur-high"]["encode_mb_s"]["median"], host["nvcomp-lz4"]["encode_mb_s"]["median"]),
        ("CLI batch", "Zstandard 3", batch_rate("high"), batch_rate("zstd3-auto")),
    ]
    elements = [label(18, 31, "Compression", "title"), label(620, 31, "GB/s", "note", "end"),
                bar(199, 19, 14, 14, "encode", 4), label(221, 32, "Fulgur High", "title"),
                bar(351, 19, 14, 14, "restore", 4), label(373, 32, "Comparison", "title")]
    for index, (boundary, reference, rate, other) in enumerate(rows):
        y = 84 + index * 72
        elements += [bar(18, y - 36, 602, 1, "grid"),
                     label(18, y - 5, boundary, "title"),
                     label(18, y + 18, reference, "restore")]
        for value, offset, style in [(rate, -11, "encode"), (other, 11, "restore")]:
            length = value * 0.073
            elements += [bar(176, y + offset - 7, length, 14, style, 3),
                         label(round(186 + length, 2), y + offset + 6, f"{value / 1000:.2f}", style + " title")]
    write("overview", 268, "Fulgur High compression throughput",
          "Compare within each pair. Device and host results use different inputs. "
          "Batch jobs read and write RAM-backed files.", elements)


if __name__ == "__main__":
    draw_overview()
    draw_cli()
    draw_buffers(host=True)
    draw_buffers(host=False)
