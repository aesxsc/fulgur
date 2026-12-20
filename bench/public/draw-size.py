"""Generate clean light/dark-mode performance charts from published benchmark JSON."""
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
    ("fulgur-balanced", "Fulgur Balanced", True),
    ("fulgur-fast", "Fulgur Fast", True),
    ("nvcomp-zstd-256k", "nvCOMP Zstd-256k", False),
    ("nvcomp-gdeflate-1", "nvCOMP GDeflate 1", False),
    ("nvcomp-lz4", "nvCOMP LZ4", False),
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
.title { font-size: 23px; font-weight: 700; letter-spacing: -0.01em }
.section { font-size: 16px; font-weight: 700 }
.sub { font-size: 13px; fill: #475569 }
.head { font-size: 13px; font-weight: 700; fill: #334155 }
.head-sub { font-size: 12px; font-weight: 500; fill: #64748b }
.row { font-size: 14px; font-weight: 500 }
.row-hi { font-size: 14px; font-weight: 700 }
.val { font-size: 13px; font-weight: 600 }
.val-hi { font-size: 13px; font-weight: 700 }
.tag { font-size: 12px; font-weight: 600; fill: #64748b }
.foot { font-size: 12px; fill: #64748b }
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


def draw_legend(elements, y):
    """Draw a simple top-right 3-item color legend."""
    items = [
        (560, "enc", "Encode (faster ↑)"),
        (735, "dec", "Restore (faster ↑)"),
        (920, "sto", "Size % (smaller ↓)"),
    ]
    for x, cls, label in items:
        elements.append(rect(x, y - 10, 11, 11, cls, 3))
        elements.append(text(x + 17, y, label, "head-sub"))


def draw_metric_table(elements, top, rows, enc_max, dec_max,
                      show_headers=True, dec_heading="Restore", stored_digits=1):
    """Render clean 3-column horizontal bar table with inline units."""
    x_name = MARGIN + 10
    x_enc = 240
    x_dec = 555
    x_sto = 870
    bar_w_enc = 195
    bar_w_dec = 195
    bar_w_sto = 140

    y = top
    if show_headers:
        elements.extend([
            text(x_name, y, "Codec", "head"),
            text(x_enc, y, "Encode", "head"),
            text(x_dec, y, dec_heading, "head"),
            text(x_sto, y, "Stored", "head"),
            rect(MARGIN, y + 10, WIDTH - 2 * MARGIN, 1, "grid"),
        ])
        y += 18

    enc_max = max(enc_max, *(row[2] for row in rows))
    dec_max = max(dec_max, *(row[4] for row in rows))
    pitch = 38
    for row in rows:
        name, is_fg, enc_val, enc_lbl, dec_val, dec_lbl, sto_pct = row
        if is_fg:
            elements.append(rect(MARGIN, y, WIDTH - 2 * MARGIN, pitch - 5, "row-tint", 6))
        cy = y + 21
        bar_y = y + 11
        bar_h = 11
        val_cls = "val-hi" if is_fg else "val"
        elements.append(text(x_name, cy, name, "row-hi" if is_fg else "row"))

        # Encode column
        elements.append(rect(x_enc, bar_y, bar_w_enc, bar_h, "track", 3))
        ew = bar_w_enc * min(enc_val / enc_max, 1.0)
        elements.append(rect(x_enc, bar_y, ew, bar_h, "enc", 3))
        elements.append(text(x_enc + bar_w_enc + 10, cy, enc_lbl, val_cls))

        # Restore column
        elements.append(rect(x_dec, bar_y, bar_w_dec, bar_h, "track", 3))
        dw = bar_w_dec * min(dec_val / dec_max, 1.0)
        elements.append(rect(x_dec, bar_y, dw, bar_h, "dec", 3))
        elements.append(text(x_dec + bar_w_dec + 10, cy, dec_lbl, val_cls))

        # Stored % column (fixed 0..100%)
        elements.append(rect(x_sto, bar_y, bar_w_sto, bar_h, "track", 3))
        sw = bar_w_sto * min(sto_pct / 100.0, 1.0)
        elements.append(rect(x_sto, bar_y, sw, bar_h, "sto", 3))
        elements.append(text(x_sto + bar_w_sto + 10, cy, f"{sto_pct:.{stored_digits}f}%", val_cls))

        y += pitch
    return y


def host_rows(subset=None, compact_names=False):
    overall = load("beta8-warm-host")["summary"]["overall"]
    rows = []
    for key, name, is_fg in HOST_CODECS:
        if subset is not None and key not in subset:
            continue
        r = overall[key]
        enc = (r["encode_mb_s"]["median"] if isinstance(r["encode_mb_s"], dict) else r["encode_mb_s"]) / 1000.0
        dec = (r["decode_mb_s"]["median"] if isinstance(r["decode_mb_s"], dict) else r["decode_mb_s"]) / 1000.0
        sto = 100.0 * r["archive_fraction"]
        label = "nvCOMP Zstd 256k" if compact_names and key == "nvcomp-zstd-256k" else name
        rows.append((label, is_fg, enc, f"{enc:.2f} GB/s", dec, f"{dec:.2f} GB/s", sto))
    return rows


def device_rows(subset=None, compact_names=False):
    overall = load("beta8-resident")["summary"]["overall"]
    rows = []
    for key, name, is_fg in DEVICE_CODECS:
        if subset is not None and key not in subset:
            continue
        r = overall[key]
        enc = r["encode_mb_s"] / 1000.0
        dec = r["decode_mb_s"] / 1000.0
        sto = 100.0 * r["archive_fraction"]
        label = "nvCOMP Zstd 256k" if compact_names and key == "nvcomp-zstd-256k" else name
        rows.append((label, is_fg, enc, f"{enc:.2f} GB/s", dec, f"{dec:.2f} GB/s", sto))
    return rows


def cold_cli_rows(subset=None):
    result = load("beta8-holdout-cli")
    validate_cpu_v2(result)
    order = [
        ("auto-high", "Fulgur High (default)", True),
        ("auto-balanced", "Fulgur Balanced", True),
        ("auto-fast", "Fulgur Fast", True),
        ("cpu-high", "Fulgur CPU High", True),
        ("cuda-high", "Fulgur CUDA High", True),
        ("zstd6-auto", "Zstd 6 (-T0)", False),
        ("zstd3-auto", "Zstd 3 (-T0)", False),
        ("zstd1-auto", "Zstd 1 (-T0)", False),
        ("lz4-1-auto", "LZ4 1 (-T0)", False),
    ]
    rows = []
    for key, name, is_fg in order:
        if subset is not None and key not in subset:
            continue
        items = [r for r in result["files"] if r["codec"] == key]
        size, enc, dec = measure(items)
        sto = 100.0 * size / sum(r["input"] for r in items)
        rows.append((name, is_fg, enc, f"{enc:,.0f} MB/s", dec, f"{dec:,.0f} MB/s", sto))
    return rows


def draw_overview():
    elements = [
        text(MARGIN, 44, "Fulgur 0.1.0-beta.8", "title"),
    ]
    draw_legend(elements, 42)
    elements.append(rect(MARGIN, 58, WIDTH - 2 * MARGIN, 1, "grid"))

    # Panel 1: GPU Host SDK (transfers included)
    elements.append(text(MARGIN, 84, "GPU Host SDK", "section"))
    elements.append(text(185, 84, "15 real files · 3.54 GB · PCIe transfers included · vs nvCOMP 6.1", "sub"))
    y = draw_metric_table(
        elements, 96,
        host_rows(subset={"fulgur-high", "fulgur-balanced", "fulgur-fast", "nvcomp-zstd-256k", "nvcomp-lz4"},
                  compact_names=True),
        enc_max=7.2, dec_max=10.5, show_headers=False, stored_digits=1,
    )

    # Panel 2: GPU Device Memory (VRAM-to-VRAM)
    y += 10
    elements.append(rect(MARGIN, y, WIDTH - 2 * MARGIN, 1, "grid"))
    elements.append(text(MARGIN, y + 26, "GPU Device Memory", "section"))
    elements.append(text(228, y + 26, "7 real samples · 734 MB · zero host copies · vs nvCOMP 6.1", "sub"))
    y = draw_metric_table(
        elements, y + 38,
        device_rows(subset={"fulgur-high", "fulgur-balanced", "fulgur-fast", "nvcomp-zstd-256k", "nvcomp-lz4"},
                    compact_names=True),
        enc_max=14.0, dec_max=40.0, show_headers=False, stored_digits=1,
    )

    # Panel 3: Command Line (Cold single-file on frozen Holdout-33)
    y += 10
    elements.append(rect(MARGIN, y, WIDTH - 2 * MARGIN, 1, "grid"))
    elements.append(text(MARGIN, y + 26, "Command Line", "section"))
    elements.append(text(185, y + 26, "33 files · 4.60 GB · fresh process per file · CPU restore", "sub"))
    y = draw_metric_table(
        elements, y + 38,
        cold_cli_rows(subset={"auto-high", "zstd6-auto", "zstd3-auto", "lz4-1-auto"}),
        enc_max=2000.0, dec_max=2300.0, show_headers=False, stored_digits=1,
    )

    y += 8
    elements.append(rect(MARGIN, y, WIDTH - 2 * MARGIN, 1, "grid"))
    elements.append(text(
        MARGIN, y + 22,
        "RTX 4070 Ti SUPER · Ryzen 9 5900XT (32T) · CUDA 13.5 · Byte-verified · Speed scales vary by panel",
        "foot",
    ))
    write(
        "overview", int(y + 38),
        "Fulgur performance: GPU host SDK, GPU device memory, and command line",
        "Three-panel summary comparing Fulgur against nvCOMP 6.1 on GPU host and VRAM buffers, and against Zstandard 1.6 and LZ4 1.11 on the command line.",
        elements,
    )


def draw_host():
    elements = [
        text(MARGIN, 44, "Warm GPU Host SDK vs nvCOMP 6.1", "title"),
        text(MARGIN, 66, "15 real files · 3.54 GB · PCIe transfers included · RTX 4070 Ti SUPER", "sub"),
    ]
    draw_legend(elements, 42)
    y = draw_metric_table(
        elements, 92, host_rows(),
        enc_max=7.2, dec_max=10.5, show_headers=True, dec_heading="GPU restore", stored_digits=1,
    )
    y += 8
    elements.append(rect(MARGIN, y, WIDTH - 2 * MARGIN, 1, "grid"))
    elements.append(text(
        MARGIN, y + 22,
        "Median of three rotated runs. Both directions include PCIe transfers and synchronization.",
        "foot",
    ))
    write(
        "host", int(y + 38),
        "Warm GPU Host SDK vs nvCOMP 6.1",
        "Fulgur High and Balanced beat nvCOMP LZ4, GDeflate 1, and Zstandard on encode speed, GPU restore speed, and archive size across 15 files.",
        elements,
    )


def draw_device():
    elements = [
        text(MARGIN, 44, "GPU Device Memory vs nvCOMP 6.1", "title"),
        text(MARGIN, 66, "7 real samples · 734 MB · zero host copies · RTX 4070 Ti SUPER", "sub"),
    ]
    draw_legend(elements, 42)
    y = draw_metric_table(
        elements, 92, device_rows(),
        enc_max=14.0, dec_max=40.0, show_headers=True, dec_heading="GPU restore", stored_digits=1,
    )
    y += 8
    elements.append(rect(MARGIN, y, WIDTH - 2 * MARGIN, 1, "grid"))
    elements.append(text(
        MARGIN, y + 22,
        "Input and output stay in device memory. Restore throughput uses the original byte count.",
        "foot",
    ))
    write(
        "device", int(y + 38),
        "GPU Device Memory vs nvCOMP 6.1",
        "Fulgur High, Balanced, and Fast compared against nvCOMP LZ4, GDeflate 1, and Zstandard in GPU device memory with full GPU restore timing.",
        elements,
    )


def draw_holdout():
    elements = [
        text(MARGIN, 44, "Cold Single-File CLI (Holdout-33)", "title"),
        text(MARGIN, 66, "33 files · 4.60 GB · fresh process per file · CPU restore", "sub"),
    ]
    draw_legend(elements, 42)
    y = draw_metric_table(
        elements, 92, cold_cli_rows(),
        enc_max=2000.0, dec_max=2300.0, show_headers=True, dec_heading="Restore", stored_digits=2,
    )
    y += 8
    elements.append(rect(MARGIN, y, WIDTH - 2 * MARGIN, 1, "grid"))
    elements.append(text(
        MARGIN, y + 22,
        "Rates use total input bytes and the sum of per-file median times. Each direction starts a fresh process.",
        "foot",
    ))
    write(
        "holdout", int(y + 38),
        "Cold single-file command-line performance across 33 unseen holdout files",
        "Nine encoders compared on 33 frozen holdout files (4.60 GB) with one fresh process per file.",
        elements,
    )


def draw_cli():
    data = load("beta8-holdout-cli")["files"]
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
        rows.append(
            (diff, LABELS.get(cat, cat), 100.0 * fg_out / raw, 100.0 * zs_out / raw)
        )
    rows.sort(key=lambda item: item[0])
    overall_diff = 100.0 * (1.0 - total_fg / total_zs)

    x_name = MARGIN + 10
    x_fg = 310
    x_zs = 410
    x_axis = 740
    scale = 14.0

    elements = [
        text(MARGIN, 44, "Archive Size by File Type (Holdout-33)", "title"),
        text(
            MARGIN,
            66,
            "Default Fulgur High vs Zstd 3 (-T0) · 33 files · 4.60 GB",
            "sub",
        ),
        text(x_name, 102, "File type", "head"),
        text(x_fg, 102, "Fulgur", "head", "end"),
        text(x_zs, 102, "Zstd 3", "head", "end"),
        text(x_axis - 18, 102, "← Fulgur smaller", "head-sub", "end"),
        text(x_axis, 102, "0%", "head", "middle"),
        text(x_axis + 18, 102, "Zstd smaller →", "head-sub", "start"),
        text(WIDTH - MARGIN - 10, 102, "Delta", "head", "end"),
        rect(MARGIN, 112, WIDTH - 2 * MARGIN, 1, "grid"),
    ]

    top = 122
    pitch = 33
    chart_h = len(rows) * pitch

    for i in range(0, len(rows), 2):
        y = top + i * pitch
        elements.append(rect(MARGIN, y + 1, WIDTH - 2 * MARGIN, pitch - 4, "zebra", 4))
    elements.append(rect(x_axis, top - 4, 1.5, chart_h + 4, "axis"))

    for i, (diff, name, fg_pct, zs_pct) in enumerate(rows):
        y = top + i * pitch
        cy = y + 19
        elements.append(text(x_name, cy, name, "row"))
        elements.append(text(x_fg, cy, f"{fg_pct:.1f}%", "val", "end"))
        elements.append(text(x_zs, cy, f"{zs_pct:.1f}%", "val", "end"))

        if abs(diff) >= 0.05:
            bw = min(abs(diff) * scale, 240.0)
            bx = x_axis - bw if diff < 0 else x_axis
            cls = "win" if diff < 0 else "loss"
            elements.append(rect(bx, y + 8, bw, 12, cls, 3))
            lbl = f"{diff:+.1f}%".replace("-", "−")
            elements.append(text(WIDTH - MARGIN - 10, cy, lbl, f"val-hi {cls}", "end"))
        else:
            elements.append(text(WIDTH - MARGIN - 10, cy, "0.0%", "tag", "end"))

    foot_y = top + chart_h + 10
    elements.append(rect(MARGIN, foot_y, WIDTH - 2 * MARGIN, 1, "grid"))
    elements.append(
        text(
            MARGIN,
            foot_y + 22,
            f"Overall Fulgur saved {overall_diff:.1f}% ({(total_zs - total_fg) / 1e6:.1f} MB). Delta = (Fulgur / Zstd − 1) × 100.",
            "foot",
        )
    )
    write(
        "cli",
        int(foot_y + 38),
        "Archive size by file type: Fulgur High vs Zstd 3 on Holdout-33",
        "Diverging bar chart of 14 holdout file categories comparing default Fulgur High against Zstandard 3.",
        elements,
    )


if __name__ == "__main__":
    draw_overview()
    draw_host()
    draw_device()
    draw_holdout()
    draw_cli()
    print("Generated all 5 performance SVGs.")
