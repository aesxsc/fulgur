"""Draw the published comparison figures from the archived beta reports."""
from html import escape
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAPER, INK, RULE, ACCENT, REFERENCE = "#f5efe0", "#24211d", "#c7beab", "#a93822", "#505c69"
SANS, MONO = "system-ui, sans-serif", "ui-monospace, monospace"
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


def label(x, y, value, *, size=16, color=INK, anchor="start", mono=False, bold=False, halo=False):
    outline = f' stroke="{PAPER}" stroke-width="5" paint-order="stroke"' if halo else ""
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}" '
            f'font-family="{MONO if mono else SANS}" font-weight="{700 if bold else 400}"{outline}>'
            f'{escape(value)}</text>')


def rule(x1, y1, x2, y2, color=RULE):
    return f'<path d="M{x1} {y1}L{x2} {y2}" fill="none" stroke="{color}"/>'


def block(x, y, width, height, color):
    return f'<rect x="{x}" y="{y}" width="{width:.2f}" height="{height}" fill="{color}"/>'


def write(stem, width, height, title, desc, elements):
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
        f'<title id="title">{escape(title)}</title>',
        f'<desc id="desc">{escape(desc)}</desc>',
        block(0, 0, width, height, PAPER),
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
    axis, scale, top, spacing = 535, 16, 136, 26
    elements = [
        label(24, 32, "COLD CLI  /  ARCHIVE SIZE", mono=True, bold=True),
        rule(0, 46, 768, 46),
        label(24, 77, "Fulgur High vs. Zstandard 3", size=22, bold=True),
        label(212, 107, "Smaller", color=ACCENT, mono=True),
        label(550, 107, "Larger", color=REFERENCE, mono=True),
    ]
    for tick in (-20, -15, -10, -5, 0, 5):
        x = axis + tick * scale
        elements += [
            rule(x, 116, x, 519, INK if tick == 0 else RULE),
            label(x, 544, f"{tick:+d}%" if tick else "0%", size=14, anchor="middle", mono=True),
        ]
    for index, (change, name) in enumerate(changes):
        y = top + index * spacing
        end = axis + change * scale
        color = ACCENT if change < 0 else REFERENCE
        elements.append(label(24, y + 5, name, size=18))
        if abs(change) >= 0.05:
            elements.append(block(round(min(axis, end), 2), y - 6, abs(end - axis), 12, color))
        value = "0.0%" if abs(change) < 0.05 else f"{change:+.1f}%"
        elements.append(label(744, y + 5, value, size=17, color=color, anchor="end", mono=True))
    write("cli", 768, 568, "Archive size by workload",
          "Percent change for Fulgur High against Zstandard 3 across all 15 development categories. "
          "Negative percentages mean smaller Fulgur archives.", elements)


def draw_device():
    rows = load("resident")["summary"]["overall"]
    elements = [
        label(24, 32, "DEVICE BUFFERS  /  ENCODING", mono=True, bold=True),
        rule(0, 46, 768, 46),
        label(252, 79, "Input stored", bold=True, size=20),
        label(252, 101, "Smaller is better", size=15),
        label(524, 79, "Encode GB/s", bold=True, size=20),
        label(524, 101, "Faster is better", size=15),
    ]
    for index, (codec, name) in enumerate(CODECS.items()):
        row = rows[codec]
        y = 141 + index * 43
        color = ACCENT if index == 0 else REFERENCE
        elements.append(label(24, y + 5, name, size=18, bold=index == 0))
        measures = (
            (252, 0.9, row["archive_fraction"], f'{100 * row["archive_fraction"]:.1f}%'),
            (524, 6000, row["encode_mb_s"], f'{row["encode_mb_s"] / 1000:.2f}'),
        )
        for x, scale, value, display in measures:
            elements.append(block(x, y - 7, 145, 12, RULE))
            elements.append(block(x, y - 7, 145 * value / scale, 12, color))
            elements.append(label(x + 214, y + 5, display, size=17, anchor="end", mono=True))
    write("device", 768, 300, "Compression on device buffers",
          "Input fraction stored and encoding throughput for seven samples. "
          "All inputs and outputs were in GPU memory.", elements)


def draw_host():
    rows = load("warm-host")["summary"]["overall"]
    left, right, top, bottom = 88, 594, 77, 270

    def point(speed, stored):
        return left + speed / 5 * (right - left), bottom - (85 - stored) / 25 * (bottom - top)

    elements = [
        label(24, 32, "REUSED ENCODERS  /  HOST BUFFERS", mono=True, bold=True),
        rule(0, 46, 768, 46),
        label(left, 65, "Input stored (%)  ·  smaller ↑", size=16),
    ]
    for stored in (60, 65, 70, 75, 80, 85):
        _, y = point(0, stored)
        elements += [rule(left, y, right, y),
                     label(left - 12, y + 6, f"{stored}", mono=True, anchor="end")]
    for speed in range(6):
        x, _ = point(speed, 85)
        elements += [rule(x, top, x, bottom),
                     label(x, bottom + 23, str(speed), mono=True, anchor="middle")]
    elements += [
        rule(left, top, left, bottom, INK),
        rule(left, bottom, right, bottom, INK),
        label(right, 323, "Encode (GB/s)  ·  faster →", size=16, anchor="end"),
    ]
    for index, (codec, name) in enumerate(CODECS.items()):
        row = rows[codec]
        speed = row["encode_mb_s"]["median"] / 1000
        x, y = point(speed, row["archive_fraction"] * 100)
        color = ACCENT if index == 0 else REFERENCE
        elements += [
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{7 if index == 0 else 5}" fill="{color}"/>',
            label(round(x + 12, 2), round(y + 6, 2), name, color=color, size=18, bold=index == 0, halo=True),
        ]
    write("host", 768, 343, "Reused encoders on host buffers",
          "Four codecs on 15 development workloads. Faster encoding is to the right, "
          "and smaller archives are higher on the plot.", elements)


if __name__ == "__main__":
    draw_cli()
    draw_device()
    draw_host()
