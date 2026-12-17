"""Generate light/dark-mode performance charts from published benchmark JSON."""
from html import escape
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))
from report import measure, validate_cpu_v2  # noqa: E402

WIDTH = 1120
MARGIN = 32

HOST_CODECS = [
    ("fulgur-high", "Fulgur High", True),
    ("fulgur-balanced", "Fulgur Balanced", True),
    ("fulgur-fast", "Fulgur Fast", True),
    ("nvcomp-zstd-256k", "nvCOMP Zstd-256k", False),
    ("nvcomp-zstd", "nvCOMP Zstd", False),
    ("nvcomp-gdeflate-1", "nvCOMP GDeflate 1", False),
    ("nvcomp-lz4", "nvCOMP LZ4", False),
]

DEVICE_CODECS = [
    ("fulgur-high", "Fulgur High", True),
    ("nvcomp-lz4", "nvCOMP LZ4", False),
    ("nvcomp-gdeflate-1", "nvCOMP GDeflate 1", False),
    ("nvcomp-zstd-256k", "nvCOMP Zstd-256k", False),
]

LABELS = {
    "already_compressed": "Already compressed",
    "audio": "Audio (WAV)",
    "binary_assets": "Binary assets",
    "database": "SQLite database",
    "documents": "Documents (PDF/XLSX)",
    "executables": "Executables",
    "game_assets": "Game assets",
    "imagery": "Imagery (RAW/EXR/FITS)",
    "logs": "System logs",
    "numerical": "Numerical / SDR",
    "small_files": "Small files",
    "source": "Source archives",
    "structured": "Structured (CSV)",
    "text": "Plain text",
}

STYLE = """
text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, system-ui, sans-serif; font-variant-numeric: tabular-nums; fill: #0f172a }
.title { font-size: 24px; font-weight: 700; letter-spacing: -0.01em }
.section { font-size: 18px; font-weight: 700 }
.sub { font-size: 14px; fill: #475569 }
.head { font-size: 14px; font-weight: 700; fill: #334155 }
.head-sub { font-size: 12px; font-weight: 500; fill: #64748b }
.row { font-size: 15px; font-weight: 500 }
.row-hi { font-size: 15px; font-weight: 700 }
.val { font-size: 14px; font-weight: 600 }
.val-hi { font-size: 14px; font-weight: 700 }
.tag { font-size: 12px; font-weight: 600; fill: #64748b }
.foot { font-size: 13px; fill: #475569 }
.enc { fill: #2563eb }
.dec { fill: #0d9488 }
.sto { fill: #d97706 }
.win { fill: #2563eb }
.loss { fill: #dc2626 }
.bg { fill: #f8fafc; stroke: #e2e8f0; stroke-width: 1 }
.row-tint { fill: #eff6ff }
.zebra { fill: #f1f5f9 }
.track { fill: #e2e8f0 }
.grid { fill: #e2e8f0 }
.axis { fill: #94a3b8 }
@media (prefers-color-scheme: dark) {
  text { fill: #f1f5f9 }
  .sub, .foot { fill: #94a3b8 }
  .head { fill: #cbd5e1 }
  .head-sub, .tag { fill: #94a3b8 }
  .enc, .win { fill: #60a5fa }
  .dec { fill: #2dd4bf }
  .sto { fill: #fbbf24 }
  .loss { fill: #f87171 }
  .bg { fill: #0f172a; stroke: #1e293b; stroke-width: 1 }
  .row-tint { fill: #172554 }
  .zebra { fill: #162033 }
  .track { fill: #1e293b }
  .grid { fill: #1e293b }
  .axis { fill: #64748b }
}
"""


def load(stem):
    return json.loads((ROOT / "bench/public" / f"{stem}.json").read_text(encoding="utf-8"))


def text(x, y, content, cls="", anchor="start"):
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" text-anchor="{anchor}">{escape(content)}</text>'


def rect(x, y, w, h, cls, r=0):
    rx = f' rx="{r}"' if r else ""
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(w, 0.0):.1f}" height="{h:.1f}"{rx} class="{cls}"/>'


def write(stem, height, title, desc, elements):
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" '
        f'viewBox="0 0 {WIDTH} {height}" role="img" aria-labelledby="title desc">',
        f'<title id="title">{escape(title)}</title>',
        f'<desc id="desc">{escape(desc)}</desc>',
        f'<style>{STYLE}</style>',
        rect(0.5, 0.5, WIDTH - 1, height - 1, "bg", 14),
        *elements,
        "</svg>",
    ]
    (ROOT / "assets" / f"performance-{stem}.svg").write_text("\n".join(svg) + "\n", encoding="utf-8")


def draw_metric_table(elements, top, rows, enc_unit, dec_unit, enc_max, dec_max,
                      dec_heading="Restore ↑", stored_digits=1, show_tags=False):
    """Render aligned 3-column horizontal bar table starting at `top`."""
    x_name = MARGIN + 10
    x_enc = 250
    x_dec = 555
    x_sto = 865
    bar_w_enc = 185
    bar_w_dec = 170 if show_tags else 185
    bar_w_sto = 145

    elements.extend([
        text(x_name, top, "Encoder", "head"),
        text(x_enc, top, "Encode ↑", "head"),
        text(x_enc, top + 16, enc_unit, "head-sub"),
        text(x_dec, top, dec_heading, "head"),
        text(x_dec, top + 16, dec_unit, "head-sub"),
        text(x_sto, top, "Stored ↓", "head"),
        text(x_sto, top + 16, "% of input", "head-sub"),
        rect(MARGIN, top + 26, WIDTH - 2 * MARGIN, 1, "grid"),
    ])

    y = top + 34
    pitch = 44
    for row in rows:
        name, is_fg, enc_val, enc_lbl, dec_val, dec_lbl, dec_tag, sto_pct = row
        if is_fg:
            elements.append(rect(MARGIN, y, WIDTH - 2 * MARGIN, pitch - 6, "row-tint", 6))
        cy = y + 23
        bar_y = y + 13
        bar_h = 12
        val_cls = "val-hi" if is_fg else "val"
        elements.append(text(x_name, cy, name, "row-hi" if is_fg else "row"))

        # Encode column
        elements.append(rect(x_enc, bar_y, bar_w_enc, bar_h, "track", 3))
        ew = bar_w_enc * min(enc_val / enc_max, 1.0)
        elements.append(rect(x_enc, bar_y, ew, bar_h, "enc", 3))
        elements.append(text(x_enc + bar_w_enc + 10, cy, enc_lbl, val_cls))

        # Restore column
        if dec_val is None:
            elements.append(text(x_dec, cy, "—", "tag"))
        else:
            elements.append(rect(x_dec, bar_y, bar_w_dec, bar_h, "track", 3))
            dw = bar_w_dec * min(dec_val / dec_max, 1.0)
            elements.append(rect(x_dec, bar_y, dw, bar_h, "dec", 3))
            lbl = dec_lbl if not dec_tag else f"{dec_lbl} {dec_tag}"
            elements.append(text(x_dec + bar_w_dec + 10, cy, lbl, val_cls))

        # Stored % column (fixed 0..100%)
        elements.append(rect(x_sto, bar_y, bar_w_sto, bar_h, "track", 3))
        sw = bar_w_sto * min(sto_pct / 100.0, 1.0)
        elements.append(rect(x_sto, bar_y, sw, bar_h, "sto", 3))
        elements.append(text(x_sto + bar_w_sto + 10, cy, f"{sto_pct:.{stored_digits}f}%", val_cls))

        y += pitch
    return y


def host_rows(subset=None):
    overall = load("release-warm-host")["summary"]["overall"]
    rows = []
    for key, name, is_fg in HOST_CODECS:
        if subset is not None and key not in subset:
            continue
        r = overall[key]
        enc = (r["encode_mb_s"]["median"] if isinstance(r["encode_mb_s"], dict) else r["encode_mb_s"]) / 1000.0
        dec = (r["decode_mb_s"]["median"] if isinstance(r["decode_mb_s"], dict) else r["decode_mb_s"]) / 1000.0
        sto = 100.0 * r["archive_fraction"]
        rows.append((name, is_fg, enc, f"{enc:.2f}", dec, f"{dec:.2f}", "", sto))
    return rows


def device_rows():
    overall = load("release-resident")["summary"]["overall"]
    rows = []
    for key, name, is_fg in DEVICE_CODECS:
        r = overall[key]
        enc = r["encode_mb_s"] / 1000.0
        dec = None if r.get("decode_mb_s") is None else r["decode_mb_s"] / 1000.0
        sto = 100.0 * r["archive_fraction"]
        rows.append((name, is_fg, enc, f"{enc:.2f}", dec, "" if dec is None else f"{dec:.2f}", "", sto))
    return rows


def cold_cli_rows(subset=None):
    result = load("release-holdout-cli")
    validate_cpu_v2(result)
    order = [
        ("auto-high", "Fulgur High (default)", True),
        ("auto-balanced", "Fulgur Balanced (auto)", True),
        ("auto-fast", "Fulgur Fast (auto)", True),
        ("cpu-high", "Fulgur CPU High", True),
        ("cuda-high", "Fulgur CUDA High", True),
        ("zstd6-auto", "Zstandard 6 (-T0)", False),
        ("zstd3-auto", "Zstandard 3 (-T0)", False),
        ("zstd1-auto", "Zstandard 1 (-T0)", False),
        ("lz4-1-auto", "LZ4 1 (-T0)", False),
    ]
    rows = []
    for key, name, is_fg in order:
        if subset is not None and key not in subset:
            continue
        items = [r for r in result["files"] if r["codec"] == key]
        size, enc, dec = measure(items)
        sto = 100.0 * size / sum(r["input"] for r in items)
        rows.append((name, is_fg, enc, f"{enc:,.0f}", dec, f"{dec:,.0f}", "", sto))
    return rows


def draw_overview():
    elements = [
        text(MARGIN, 46, "Fulgur Performance Overview", "title"),
        text(MARGIN, 70, "Linux x86-64 · AMD Ryzen 9 5900XT (32 threads) · NVIDIA RTX 4070 Ti SUPER · CUDA 13.5", "sub"),
        rect(MARGIN, 84, WIDTH - 2 * MARGIN, 1, "grid"),

        # Panel 1: Warm GPU encoding & GPU restoration from host memory vs nvCOMP
        text(MARGIN, 114, "Warm GPU host SDK (vs nvCOMP 6.1)", "section"),
        text(MARGIN, 134, "15 real files · 3.54 GB · Reused GPU encoders & decoders · Host–GPU transfers included · Median of 3 repeats", "sub"),
    ]
    y = draw_metric_table(
        elements, 162,
        host_rows(subset={"fulgur-high", "fulgur-balanced", "fulgur-fast", "nvcomp-zstd-256k", "nvcomp-gdeflate-1", "nvcomp-lz4"}),
        enc_unit="GB/s (0–7)", dec_unit="GB/s (0–10)",
        enc_max=7.0, dec_max=10.0, dec_heading="GPU restore ↑", stored_digits=1, show_tags=False,
    )

    y += 14
    elements.extend([
        rect(MARGIN, y, WIDTH - 2 * MARGIN, 1, "grid"),
        text(MARGIN, y + 30, "Cold single-file CLI on frozen Holdout-33 (vs Zstandard 1.6.0 & LZ4 1.11.1)", "section"),
        text(MARGIN, y + 50, "33 unseen real files · 4.60 GB · Fresh process per file · Stream checksums on · RAM-backed · Median of 3 runs", "sub"),
    ])
    y = draw_metric_table(
        elements, y + 78,
        cold_cli_rows(subset={"auto-high", "auto-balanced", "cpu-high", "zstd6-auto", "zstd3-auto", "lz4-1-auto"}),
        enc_unit="MB/s (0–1,800)", dec_unit="MB/s (0–2,400)",
        enc_max=1800.0, dec_max=2400.0, stored_digits=2, show_tags=False,
    )

    y += 10
    elements.append(rect(MARGIN, y, WIDTH - 2 * MARGIN, 1, "grid"))
    elements.append(text(
        MARGIN, y + 24,
        "Higher throughput is better; lower stored % is smaller. Single-process batch (15 files): Fulgur 2,517 MB/s enc / 2,005 dec / 61.7% vs Zstd 3 -T0 1,560 / 1,709 / 67.3%.",
        "foot",
    ))
    write(
        "overview", int(y + 44),
        "Fulgur performance overview: warm GPU host SDK and cold single-file CLI",
        "Two-panel comparison. Top: warm GPU host SDK (encode and GPU restore) on 15 files (3.54 GB) vs nvCOMP 6.1. "
        "Bottom: cold process-per-file CLI on 33 unseen holdout files (4.60 GB) vs Zstandard 1.6.0 and LZ4 1.11.1.",
        elements,
    )


def draw_host():
    elements = [
        text(MARGIN, 46, "Warm GPU host SDK vs nvCOMP 6.1", "title"),
        text(MARGIN, 70, "15 real files · 3.54 GB · Reused GPU encoders & decoders · Host–GPU transfers included · RTX 4070 Ti SUPER", "sub"),
    ]
    y = draw_metric_table(
        elements, 102, host_rows(),
        enc_unit="GB/s (0–7)", dec_unit="GB/s (0–10)",
        enc_max=7.0, dec_max=10.0, dec_heading="GPU restore ↑", stored_digits=1, show_tags=False,
    )
    y += 8
    elements.append(rect(MARGIN, y, WIDTH - 2 * MARGIN, 1, "grid"))
    elements.append(text(
        MARGIN, y + 24,
        "Higher throughput is better; lower stored % is smaller. Fulgur High beats nvCOMP Zstd-256k by 2.54x encode, 1.63x GPU restore, and 11.3% smaller size.",
        "foot",
    ))
    write(
        "host", int(y + 44),
        "Warm GPU host SDK vs nvCOMP 6.1",
        "Fulgur High and Balanced beat nvCOMP LZ4, GDeflate 1, and Zstandard on encode speed, GPU restore speed, and archive size across 15 files.",
        elements,
    )


def draw_device():
    elements = [
        text(MARGIN, 46, "Compression in GPU device memory", "title"),
        text(MARGIN, 70, "7 real samples · 734 MB (up to 128 MiB/file) · Input and output resident on RTX 4070 Ti SUPER · nvCOMP 6.1", "sub"),
    ]
    y = draw_metric_table(
        elements, 102, device_rows(),
        enc_unit="GB/s (0–6)", dec_unit="GB/s (0–40)",
        enc_max=6.0, dec_max=40.0, dec_heading="GPU restore ↑", stored_digits=1, show_tags=False,
    )
    y += 8
    elements.append(rect(MARGIN, y, WIDTH - 2 * MARGIN, 1, "grid"))
    elements.append(text(
        MARGIN, y + 24,
        "Higher throughput is better; lower stored % is smaller. Fulgur High encodes 1.84x faster and 12.4% smaller than nvCOMP Zstd-256k. — Device restore not timed in this script.",
        "foot",
    ))
    write(
        "device", int(y + 44),
        "Compression in GPU device memory vs nvCOMP 6.1",
        "Fulgur High leads device compression ratio while nearly matching nvCOMP LZ4 encode speed across 7 real samples.",
        elements,
    )


def draw_beta3():
    elements = [
        text(MARGIN, 46, "Cold single-file command-line performance (Holdout-33)", "title"),
        text(MARGIN, 70, "33 unseen real files · 4.60 GB · Fresh process per file · Stream checksums on · Median of 3 runs · Ryzen 9 5900XT + RTX 4070 Ti SUPER", "sub"),
    ]
    y = draw_metric_table(
        elements, 102, cold_cli_rows(),
        enc_unit="MB/s (0–1,800)", dec_unit="MB/s (0–2,400)",
        enc_max=1800.0, dec_max=2400.0, stored_digits=2, show_tags=False,
    )
    y += 8
    elements.append(rect(MARGIN, y, WIDTH - 2 * MARGIN, 1, "grid"))
    elements.append(text(
        MARGIN, y + 24,
        "Default Fulgur High (auto) beats Zstandard 6 (-T0) on both speed (+25%) and size (−46.7 MB), and saves 115.8 MB (−4.1%) vs Zstandard 3 (-T0).",
        "foot",
    ))
    write(
        "beta3", int(y + 44),
        "Cold single-file command-line performance across 33 unseen holdout files",
        "Nine encoders compared on 33 frozen holdout files (4.60 GB) with one fresh process per file. Default Fulgur High beats Zstandard 6 on speed and size.",
        elements,
    )


def draw_cli():
    data = load("release-holdout-cli")["files"]
    raw_by_cat = {}
    sizes = {"auto-high": {}, "zstd3-auto": {}}
    for row in data:
        cat = row["category"]
        if row["codec"] in sizes:
            sizes[row["codec"]][cat] = sizes[row["codec"]].get(cat, 0) + row["output"]
            raw_by_cat[cat] = raw_by_cat.get(cat, 0) + row["input"]

    raw_by_cat = {cat: total // 2 for cat, total in raw_by_cat.items()}

    rows = []
    total_fg = total_zs = 0
    for cat, fg_out in sizes["auto-high"].items():
        zs_out = sizes["zstd3-auto"][cat]
        total_fg += fg_out
        total_zs += zs_out
        raw = raw_by_cat[cat]
        diff = 100.0 * (fg_out / zs_out - 1.0)
        rows.append((diff, LABELS.get(cat, cat), 100.0 * fg_out / raw, 100.0 * zs_out / raw))
    rows.sort(key=lambda item: item[0])
    overall_diff = 100.0 * (1.0 - total_fg / total_zs)

    x_name = MARGIN + 10
    x_fg = 310
    x_zs = 410
    x_axis = 740  # 0% line
    scale = 14.0  # px per 1% (handles -16% to +16%)

    elements = [
        text(MARGIN, 46, "Archive size by file type (Holdout-33)", "title"),
        text(MARGIN, 70, "Fulgur High (default auto) vs Zstandard 3 (-T0) · 33 unseen files · 4.60 GB · Negative means smaller Fulgur archive", "sub"),
        text(x_name, 108, "File type", "head"),
        text(x_fg, 108, "Fulgur", "head", "end"),
        text(x_zs, 108, "Zstd 3", "head", "end"),
        text(x_axis - 18, 108, "← Fulgur smaller", "head-sub", "end"),
        text(x_axis, 108, "0%", "head", "middle"),
        text(x_axis + 18, 108, "Zstandard smaller →", "head-sub", "start"),
        text(WIDTH - MARGIN - 10, 108, "Difference", "head", "end"),
        rect(MARGIN, 118, WIDTH - 2 * MARGIN, 1, "grid"),
    ]

    top = 128
    pitch = 34
    chart_h = len(rows) * pitch

    for i in range(0, len(rows), 2):
        y = top + i * pitch
        elements.append(rect(MARGIN, y + 1, WIDTH - 2 * MARGIN, pitch - 4, "zebra", 4))
    elements.append(rect(x_axis, top - 4, 1.5, chart_h + 4, "axis"))

    for i, (diff, name, fg_pct, zs_pct) in enumerate(rows):
        y = top + i * pitch
        cy = y + 20
        elements.append(text(x_name, cy, name, "row"))
        elements.append(text(x_fg, cy, f"{fg_pct:.1f}%", "val", "end"))
        elements.append(text(x_zs, cy, f"{zs_pct:.1f}%", "val", "end"))

        if abs(diff) >= 0.05:
            bw = min(abs(diff) * scale, 240.0)
            bx = x_axis - bw if diff < 0 else x_axis
            cls = "win" if diff < 0 else "loss"
            elements.append(rect(bx, y + 9, bw, 12, cls, 3))
            lbl = f"{diff:+.1f}%".replace("-", "−")
            elements.append(text(WIDTH - MARGIN - 10, cy, lbl, f"val-hi {cls}", "end"))
        else:
            elements.append(text(WIDTH - MARGIN - 10, cy, "0.0%", "tag", "end"))

    foot_y = top + chart_h + 12
    elements.append(rect(MARGIN, foot_y, WIDTH - 2 * MARGIN, 1, "grid"))
    elements.append(text(
        MARGIN, foot_y + 24,
        f"Stored columns show % of uncompressed input. Difference = (Fulgur / Zstandard − 1) × 100. Overall Fulgur saved {overall_diff:.1f}% (115.8 MB).",
        "foot",
    ))
    write(
        "cli", int(foot_y + 44),
        "Archive size by file type: Fulgur High vs Zstandard 3 on Holdout-33",
        "Diverging bar chart of 14 unseen holdout file categories comparing default Fulgur High against Zstandard 3.",
        elements,
    )


if __name__ == "__main__":
    draw_overview()
    draw_host()
    draw_device()
    draw_beta3()
    draw_cli()
    print("Generated all 5 performance SVGs.")
