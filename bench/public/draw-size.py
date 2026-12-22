"""Generate light/dark-mode performance charts from published benchmark JSON."""
from html import escape
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))
from report import measure, validate_cpu_v2  # noqa: E402

WIDTH = 1120
MARGIN = 32

PROVENANCE = {
    "label": "0.1.0-rc.2",
    "cpu": "Ryzen 9 5900XT",
    "gpu": "RTX 4070 Ti SUPER",
    "cuda": "CUDA 13.5",
    "verified": "byte-verified",
    "data": "bench/public/rc2-*.json",
    "stems": {
        "host": "rc2-warm-host",
        "device": "rc2-resident",
        "holdout": "rc2-holdout-cli",
        "holdout_res": "rc2-holdout-resident",
        "ltcb": "rc2-ltcb",
        "batch": "rc2-batch",
        "w26": "rc2-workloads-2026",
        "daemonless": "rc2-daemonless",
    },
}

# Cool slate + electric storm cobalt + teal palette harmonized with the
# midnight-indigo masthead (assets/fulgur-masthead.svg) and archive-flow.svg.
TOKENS = {
    "light": {
        "ground": "#FFFFFF",
        "surface": "#F8FAFC",
        "border": "#DCE3EE",
        "rule": "#E6ECF4",
        "track": "#EDF2F8",
        "fg-row": "#EFF5FF",
        "fg-track": "#DCE8FA",
        "ink": "#0F172A",
        "ink-2": "#475569",
        "ink-3": "#64748B",
        "enc": "#2563EB",
        "dec": "#0D9488",
        "sto": "#334155",
        "cpu": "#0D9488",
        "peer": "#CBD5E1",
        "peer-dot": "#94A3B8",
        "win": "#0F766E",
        "loss": "#C2410C",
        "halo": "#FFFFFF",
    },
    "dark": {
        "ground": "#0D1117",
        "surface": "#161B22",
        "border": "#263143",
        "rule": "#212936",
        "track": "#1A2230",
        "fg-row": "#121D33",
        "fg-track": "#1C2C4A",
        "ink": "#E6EDF3",
        "ink-2": "#9BA7B4",
        "ink-3": "#7D8794",
        "enc": "#58A6FF",
        "dec": "#2DD4BF",
        "sto": "#8FA6CE",
        "cpu": "#2DD4BF",
        "peer": "#3B4659",
        "peer-dot": "#6E7B91",
        "win": "#2DD4BF",
        "loss": "#FB923C",
        "halo": "#0D1117",
    },
}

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

W26_DISPLAY = [
    ("whisper-tiny.safetensors", "Whisper Tiny (FP32)"),
    ("ghcn-2020.csv", "GHCN 2020 (CSV)"),
    ("HDFS.log", "HDFS (system logs)"),
    ("librispeech-dev.s16le", "LibriSpeech (PCM16)"),
    ("kodak-rgb.tar", "Kodak (raw RGB)"),
    ("linux-6.12.tar", "Linux 6.12 (source)"),
    ("go-1.25.1-linux.tar", "Go 1.25.1 (toolchain)"),
    ("smollm2-135m-bf16.safetensors", "SmolLM2 135M (BF16)"),
    ("enwik9", "enwik9 (Wikipedia XML)"),
    ("ubuntu-24.04-oci-amd64-root.tar", "Ubuntu 24.04 (OCI)"),
    ("linux-firmware.tar", "Linux firmware (blobs)"),
    ("bert-base-uncased.safetensors", "BERT Base (FP32)"),
    ("qwen2.5-0.5b-instruct-q4_k_m.gguf", "Qwen 2.5 0.5B (Q4)"),
    ("librispeech-dev.flac", "LibriSpeech (FLAC)"),
]


def _rules(t):
    return f"""text {{ font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif; font-variant-numeric: tabular-nums; fill: {t['ink']} }}
.mono, .val, .val-hi, .foot, .tick, .anno {{ font-family: "JetBrains Mono", ui-monospace, "SF Mono", Menlo, Consolas, monospace; font-variant-numeric: tabular-nums }}
.title {{ font-size: 22px; font-weight: 700; letter-spacing: -0.015em; fill: {t['ink']} }}
.section {{ font-size: 15px; font-weight: 700; letter-spacing: -0.005em; fill: {t['ink']} }}
.sub {{ font-size: 13px; font-weight: 400; fill: {t['ink-2']} }}
.head {{ font-size: 11.5px; font-weight: 600; letter-spacing: 0.02em; fill: {t['ink-3']} }}
.head-sub {{ font-size: 11.5px; font-weight: 500; fill: {t['ink-3']} }}
.row {{ font-size: 13.5px; font-weight: 500; fill: {t['ink-2']} }}
.row-hi {{ font-size: 13.5px; font-weight: 650; fill: {t['ink']} }}
.val {{ font-size: 12.5px; font-weight: 500; fill: {t['ink-2']} }}
.val-hi {{ font-size: 12.5px; font-weight: 650; fill: {t['ink']} }}
.tag {{ font-size: 12px; font-weight: 600; fill: {t['ink-3']} }}
.foot {{ font-size: 11.5px; font-weight: 400; fill: {t['ink-3']} }}
.foot-sans {{ font-size: 12px; font-weight: 400; fill: {t['ink-2']} }}
.tick {{ font-size: 11.5px; font-weight: 500; fill: {t['ink-3']} }}
.anno {{ font-size: 11.5px; font-weight: 600; fill: {t['ink']}; paint-order: stroke; stroke: {t['halo']}; stroke-width: 4px; stroke-linejoin: round }}
.anno-peer {{ font-size: 11.5px; font-weight: 500; fill: {t['ink-2']}; paint-order: stroke; stroke: {t['halo']}; stroke-width: 4px; stroke-linejoin: round }}
.legend {{ font-size: 12px; font-weight: 500; fill: {t['ink-2']} }}
.bg {{ fill: {t['ground']}; stroke: {t['border']}; stroke-width: 1 }}
.plot-bg {{ fill: {t['surface']}; stroke: {t['rule']}; stroke-width: 1 }}
.row-fg {{ fill: {t['fg-row']} }}
.track {{ fill: {t['track']} }}
.fg-track {{ fill: {t['fg-track']} }}
.grid {{ fill: {t['rule']} }}
.axis {{ fill: {t['ink-3']} }}
.enc {{ fill: {t['enc']} }}
.dec {{ fill: {t['dec']} }}
.sto {{ fill: {t['sto']} }}
.peer-bar {{ fill: {t['peer']} }}
.win {{ fill: {t['win']} }}
.loss {{ fill: {t['loss']} }}
.dot-enc {{ fill: {t['enc']}; stroke: {t['ground']}; stroke-width: 1.75 }}
.dot-cpu {{ fill: {t['cpu']}; stroke: {t['ground']}; stroke-width: 1.75 }}
.dot-peer {{ fill: {t['peer-dot']}; stroke: {t['ground']}; stroke-width: 1.4 }}
.frontier {{ fill: none; stroke: {t['enc']}; stroke-width: 2; stroke-dasharray: 5 4; stroke-linecap: round; opacity: 0.7 }}
.enc-text {{ fill: {t['enc']} }}
.dec-text {{ fill: {t['dec']} }}
.sto-text {{ fill: {t['sto']} }}
.peer-text {{ fill: {t['ink-2']} }}
.win-text {{ fill: {t['win']} }}
.loss-text {{ fill: {t['loss']} }}"""


STYLE = (
    "\n" + _rules(TOKENS["light"]) + "\n"
    "@media (prefers-color-scheme: dark) {\n"
    + _rules(TOKENS["dark"]) + "\n}\n"
)


def load(role):
    stem = PROVENANCE["stems"][role]
    return json.loads((ROOT / "bench/public" / f"{stem}.json").read_text(encoding="utf-8"))


def text(x, y, content, cls="", anchor="start"):
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" text-anchor="{anchor}">{escape(content)}</text>'


def rect(x, y, w, h, cls, r=0):
    rx = f' rx="{r}"' if r else ""
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(w, 0.0):.1f}" height="{h:.1f}"{rx} class="{cls}"/>'


def circle(cx, cy, r, cls):
    return f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" class="{cls}"/>'


def path(d, cls):
    return f'<path d="{d}" class="{cls}"/>'


def write(stem, height, title, desc, elements):
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" '
        f'viewBox="0 0 {WIDTH} {height}" role="img" aria-labelledby="title desc">',
        f'<title id="title">{escape(title)}</title>',
        f'<desc id="desc">{escape(desc)}</desc>',
        f'<style>{STYLE}</style>',
        rect(0.5, 0.5, WIDTH - 1, height - 1, "bg", 12),
        *elements,
        "</svg>",
    ]
    (ROOT / "assets" / f"performance-{stem}.svg").write_text("\n".join(svg) + "\n", encoding="utf-8")


def provenance_line():
    p = PROVENANCE
    return f"Fulgur {p['label']} · {p['cpu']} · {p['gpu']} · {p['cuda']} · {p['verified']} · {p['data']}"


def draw_footer(elements, y, note=None):
    elements.append(rect(MARGIN, y, WIDTH - 2 * MARGIN, 1, "grid"))
    yy = y + 22
    if note:
        elements.append(text(MARGIN, yy, note, "foot-sans"))
        yy += 19
    elements.append(text(MARGIN, yy, provenance_line(), "foot"))
    return yy + 16


def draw_metric_table(elements, top, rows, dec_heading="Restore", stored_digits=1):
    """Render a 3-metric comparison table with dedicated non-overlapping value gutters."""
    x_name = MARGIN + 12
    # Three cleanly spaced metric columns: [bar track] [right-aligned tabular value]
    x_enc = 232.0
    bar_enc = 172.0
    val_enc = x_enc + bar_enc + 84.0  # 488

    x_dec = 524.0
    bar_dec = 172.0
    val_dec = x_dec + bar_dec + 84.0  # 780

    x_sto = 816.0
    bar_sto = 186.0
    val_sto = WIDTH - MARGIN - 12.0   # 1076

    y = float(top)
    elements.extend([
        text(x_name, y, "ENCODER", "head"),
        text(x_enc, y, "ENCODE (higher better)", "head"),
        text(x_dec, y, f"{dec_heading.upper()} (higher better)", "head"),
        text(x_sto, y, "STORED (lower better)", "head"),
        rect(MARGIN, y + 10, WIDTH - 2 * MARGIN, 1, "grid"),
    ])
    y += 18

    enc_max = max(row[2] for row in rows)
    dec_max = max(row[4] for row in rows)
    pitch = 34
    for row in rows:
        name, is_fg, enc_val, enc_lbl, dec_val, dec_lbl, sto_pct = row
        if is_fg:
            elements.append(rect(MARGIN, y, WIDTH - 2 * MARGIN, pitch - 5, "row-fg", 6))
        cy = y + 19.5
        bar_y = y + 10.5
        bar_h = 8.0
        elements.append(text(x_name, cy, name, "row-hi" if is_fg else "row"))

        track_cls = "fg-track" if is_fg else "track"

        # Encode
        elements.append(rect(x_enc, bar_y, bar_enc, bar_h, track_cls, 4))
        ew = max(bar_enc * min(enc_val / enc_max, 1.0), 3.0)
        elements.append(rect(x_enc, bar_y, ew, bar_h, "enc" if is_fg else "peer-bar", 4))
        elements.append(text(val_enc, cy, enc_lbl, "val-hi enc-text" if is_fg else "val peer-text", "end"))

        # Restore / Decode
        elements.append(rect(x_dec, bar_y, bar_dec, bar_h, track_cls, 4))
        dw = max(bar_dec * min(dec_val / dec_max, 1.0), 3.0)
        elements.append(rect(x_dec, bar_y, dw, bar_h, "dec" if is_fg else "peer-bar", 4))
        elements.append(text(val_dec, cy, dec_lbl, "val-hi dec-text" if is_fg else "val peer-text", "end"))

        # Stored %
        elements.append(rect(x_sto, bar_y, bar_sto, bar_h, track_cls, 4))
        sw = max(bar_sto * min(sto_pct / 100.0, 1.0), 3.0)
        elements.append(rect(x_sto, bar_y, sw, bar_h, "sto" if is_fg else "peer-bar", 4))
        elements.append(text(val_sto, cy, f"{sto_pct:.{stored_digits}f}%", "val-hi" if is_fg else "val peer-text", "end"))

        y += pitch
    return y


def host_rows(subset=None, compact_names=False):
    overall = load("host")["summary"]["overall"]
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
    overall = load("device")["summary"]["overall"]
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


COLD_CLI_ORDER = [
    ("auto-high", "Fulgur High (default)", True),
    ("auto-balanced", "Fulgur Balanced", True),
    ("auto-fast", "Fulgur Fast", True),
    ("cpu-high", "Fulgur High (CPU)", True),
    ("cuda-high", "Fulgur High (CUDA)", True),
    ("zstd6-auto", "zstd -6 -T0", False),
    ("zstd3-auto", "zstd -3 -T0", False),
    ("zstd1-auto", "zstd -1 -T0", False),
    ("lz4-1-auto", "lz4 -1 -T0", False),
]


def cold_cli_rows(subset=None):
    result = load("holdout")
    validate_cpu_v2(result)
    rows = []
    for key, name, is_fg in COLD_CLI_ORDER:
        if subset is not None and key not in subset:
            continue
        items = [r for r in result["files"] if r["codec"] == key]
        size, enc, dec = measure(items)
        sto = 100.0 * size / sum(r["input"] for r in items)
        rows.append((name, is_fg, enc, f"{enc:,.0f} MB/s", dec, f"{dec:,.0f} MB/s", sto))
    return rows


def category_deltas():
    data = load("holdout")["files"]
    raw_by_cat = {}
    sizes = {"auto-high": {}, "zstd3-auto": {}}
    for row in data:
        if row["codec"] in sizes:
            cat = row["category"]
            sizes[row["codec"]][cat] = sizes[row["codec"]].get(cat, 0) + row["output"]
            raw_by_cat[cat] = raw_by_cat.get(cat, 0) + row["input"]
    raw_by_cat = {cat: total // 2 for cat, total in raw_by_cat.items()}
    rows = []
    for cat, fg_out in sizes["auto-high"].items():
        zs_out = sizes["zstd3-auto"][cat]
        raw = raw_by_cat[cat]
        diff = 100.0 * (fg_out / zs_out - 1.0)
        rows.append((diff, LABELS.get(cat, cat), 100.0 * fg_out / raw, 100.0 * zs_out / raw, cat, fg_out - zs_out))
    rows.sort(key=lambda item: (item[0], item[4]))
    return rows


def draw_overview():
    host = host_rows(
        subset={"fulgur-high", "fulgur-balanced", "fulgur-fast", "nvcomp-zstd-256k", "nvcomp-lz4"},
        compact_names=True,
    )
    dev = device_rows(
        subset={"fulgur-high", "fulgur-balanced", "fulgur-fast", "nvcomp-zstd-256k", "nvcomp-lz4"},
        compact_names=True,
    )
    cli = cold_cli_rows(subset={"auto-high", "zstd6-auto", "zstd3-auto", "lz4-1-auto"})

    title = "Throughput and archive size across GPU SDK and CLI workloads"
    elements = [
        text(MARGIN, 44, title, "title"),
        text(MARGIN, 66, "Each section uses an independent throughput scale matched to its execution boundary", "sub"),
        rect(MARGIN, 80, WIDTH - 2 * MARGIN, 1, "grid"),
    ]

    def panel(y, heading, sub):
        elements.append(text(MARGIN, y, heading, "section"))
        elements.append(text(MARGIN, y + 19, sub, "sub"))
        return y + 40

    y = panel(106, "GPU host buffers", "15 real files · 3.54 GB · PCIe transfers and synchronization included · vs nvCOMP 6.1")
    y = draw_metric_table(elements, y, host, dec_heading="GPU restore", stored_digits=1)

    y += 12
    elements.append(rect(MARGIN, y, WIDTH - 2 * MARGIN, 1, "grid"))
    y = panel(y + 28, "GPU device memory", "7 real samples · 734 MB · resident VRAM-to-VRAM, zero host copies · vs nvCOMP 6.1")
    y = draw_metric_table(elements, y, dev, dec_heading="GPU restore", stored_digits=1)

    y += 12
    elements.append(rect(MARGIN, y, WIDTH - 2 * MARGIN, 1, "grid"))
    y = panel(y + 28, "Single-file CLI (33-file holdout)", "4.60 GB · fresh process per file · portable CPU restore · vs zstd and lz4")
    y = draw_metric_table(elements, y, cli, dec_heading="CPU restore", stored_digits=1)

    y = draw_footer(elements, y + 10, "Decimal MB/s and GB/s of uncompressed input. Complete trials and hardware metadata in bench/public/.")
    write(
        "overview",
        int(y),
        title,
        "Summary of Fulgur throughput and stored percentage across GPU host buffers, VRAM-resident device memory, and the 33-file CLI holdout.",
        elements,
    )


def draw_host():
    rows = host_rows()
    title = "GPU host buffers (3.54 GB): throughput and archive size vs nvCOMP 6.1"
    elements = [
        text(MARGIN, 44, title, "title"),
        text(MARGIN, 66, "15 real files · reused encoders · PCIe transfers and synchronization included · median of 3 rotated runs", "sub"),
        rect(MARGIN, 80, WIDTH - 2 * MARGIN, 1, "grid"),
    ]
    y = draw_metric_table(elements, 104, rows, dec_heading="GPU restore", stored_digits=1)
    y = draw_footer(
        elements, y + 10,
        "Context initialization is excluded from the timed interval. Rates use uncompressed input bytes.",
    )
    write(
        "host",
        int(y),
        title,
        "Warm host-buffer comparison of Fulgur against nvCOMP 6.1 on encode throughput, GPU restore throughput, and stored size across 15 files.",
        elements,
    )


def draw_device():
    rows = device_rows()
    title = "GPU device memory (734 MB): VRAM-to-VRAM throughput and archive size"
    elements = [
        text(MARGIN, 44, title, "title"),
        text(MARGIN, 66, "7 real samples (up to 128 MiB each) · zero host copies · vs nvCOMP 6.1", "sub"),
        rect(MARGIN, 80, WIDTH - 2 * MARGIN, 1, "grid"),
    ]
    y = draw_metric_table(elements, 104, rows, dec_heading="GPU restore", stored_digits=1)
    y = draw_footer(
        elements, y + 10,
        "Input, archive, and restored buffer remain in VRAM. nvCOMP LZ4 and GDeflate 1 lead device-side decode.",
    )
    write(
        "device",
        int(y),
        title,
        "VRAM-resident comparison of Fulgur against nvCOMP 6.1 on encode throughput, GPU restore throughput, and stored size.",
        elements,
    )


def draw_holdout():
    rows = cold_cli_rows()
    title = "Holdout-33 (4.60 GB): single-process CLI throughput and stored size"
    elements = [
        text(MARGIN, 44, title, "title"),
        text(MARGIN, 66, "33 unseen files in 14 categories · fresh process per file on tmpfs · portable CPU restore", "sub"),
        rect(MARGIN, 80, WIDTH - 2 * MARGIN, 1, "grid"),
    ]
    y = draw_metric_table(elements, 104, rows, dec_heading="CPU restore", stored_digits=2)
    y = draw_footer(
        elements, y + 10,
        "Rates divide total uncompressed bytes by the sum of per-file median wall times across three rounds.",
    )
    write(
        "holdout",
        int(y),
        title,
        "Nine CLI configurations compared on 33 unseen holdout files (4.60 GB) with one fresh process per file.",
        elements,
    )


def draw_cli():
    rows = category_deltas()
    sizes = {"auto-high": {}, "zstd3-auto": {}}
    for row in load("holdout")["files"]:
        if row["codec"] in sizes:
            sizes[row["codec"]][row["category"]] = sizes[row["codec"]].get(row["category"], 0) + row["output"]
    total_fg = sum(sizes["auto-high"].values())
    total_zs = sum(sizes["zstd3-auto"].values())
    overall_diff = 100.0 * (1.0 - total_fg / total_zs)
    saved_mb = (total_zs - total_fg) / 1e6
    wins = sum(1 for row in rows if row[0] < -0.05)
    losses = sum(1 for row in rows if row[0] > 0.05)
    ties = len(rows) - wins - losses

    title = f"Holdout-33 by category: default High vs zstd -3 ({wins} smaller, {ties} tied, {losses} larger)"
    x_name = MARGIN + 12
    x_fg = 316.0
    x_zs = 408.0
    x_axis = 776.0
    max_abs = max(abs(diff) for diff, *_ in rows)
    scale = 236.0 / max_abs

    elements = [
        text(MARGIN, 44, title, "title"),
        text(MARGIN, 66, "33 unseen files · 4.60 GB · relative size change = (Fulgur / zstd − 1) × 100", "sub"),
        rect(MARGIN, 80, WIDTH - 2 * MARGIN, 1, "grid"),
        text(x_name, 104, "CATEGORY", "head"),
        text(x_fg, 104, "FULGUR", "head", "end"),
        text(x_zs, 104, "ZSTD -3", "head", "end"),
        text(x_axis - 16, 104, "← Fulgur smaller", "head-sub", "end"),
        text(x_axis, 104, "0%", "head", "middle"),
        text(x_axis + 16, 104, "zstd smaller →", "head-sub", "start"),
        rect(MARGIN, 114, WIDTH - 2 * MARGIN, 1, "grid"),
    ]

    top = 124
    pitch = 33
    chart_h = len(rows) * pitch
    elements.append(rect(x_axis, top - 4, 1.5, chart_h + 2, "axis"))

    for i, (diff, name, fg_pct, zs_pct, cat, delta_bytes) in enumerate(rows):
        y = top + i * pitch
        cy = y + 20
        is_loss = diff > 0.05
        is_win = diff < -0.05
        name_cls = "row-hi loss-text" if is_loss else "row"
        elements.append(text(x_name, cy, name, name_cls))
        elements.append(text(x_fg, cy, f"{fg_pct:.1f}%", "val-hi", "end"))
        elements.append(text(x_zs, cy, f"{zs_pct:.1f}%", "val peer-text", "end"))
        bw = min(abs(diff) * scale, 236.0)
        if is_win:
            elements.append(rect(x_axis - bw, y + 10, max(bw, 3.0), 10, "win", 3))
            elements.append(text(x_axis - bw - 8, cy, f"{diff:+.1f}%".replace("-", "−"), "val-hi win-text", "end"))
        elif is_loss:
            elements.append(rect(x_axis, y + 10, max(bw, 3.0), 10, "loss", 3))
            elements.append(text(x_axis + bw + 8, cy, f"{diff:+.1f}%", "val-hi loss-text", "start"))
        else:
            elements.append(text(x_axis + 10, cy, f"{diff:+.2f}%", "tag", "start"))

    doc_row = next((r for r in rows if r[4] == "documents"), None)
    doc_note = (
        f"Documents differed by {doc_row[5]:+,d} bytes ({doc_row[0]:+.2f}%). "
        if doc_row is not None else ""
    )
    note = (
        f"Aggregate saving: {saved_mb:.1f} MB (−{overall_diff:.1f}%). "
        f"{doc_note}With --backend cuda, High beat zstd -3 in all 14 categories."
    )
    y = draw_footer(elements, top + chart_h + 12, note)
    write(
        "cli",
        int(y),
        title,
        "Diverging bar chart of all 14 holdout file categories comparing default Fulgur High against zstd -3.",
        elements,
    )


def draw_workloads_2026():
    data = load("w26")["files"]
    by_file = {}
    for r in data:
        by_file.setdefault(r["file"], {})[r["codec"]] = r

    rows = []
    for fname, label in W26_DISPLAY:
        pair = by_file.get(fname)
        if not pair or "cuda-high" not in pair or "zstd3-auto" not in pair:
            continue
        ch = pair["cuda-high"]
        z3 = pair["zstd3-auto"]
        fg_pct = 100.0 * ch["output"] / ch["input"]
        zs_pct = 100.0 * z3["output"] / z3["input"]
        rel = 100.0 * (ch["output"] / z3["output"] - 1.0)
        rows.append((rel, label, fg_pct, zs_pct, ch["input"]))
    rows.sort(key=lambda item: item[0])

    # Totals across all 18 files
    tot_in = sum(r["input"] for r in data if r["codec"] == "cuda-high")
    tot_fg = sum(r["output"] for r in data if r["codec"] == "cuda-high")
    tot_zs = sum(r["output"] for r in data if r["codec"] == "zstd3-auto")
    saved_mb = (tot_zs - tot_fg) / 1e6

    title = "Modern 2026 workloads: archive size vs zstd -3 (10.37 GB suite)"
    x_name = MARGIN + 12
    x_fg = 316.0
    x_zs = 408.0
    x_axis = 816.0
    max_abs = max(abs(r[0]) for r in rows)
    scale = 276.0 / max_abs

    elements = [
        text(MARGIN, 44, title, "title"),
        text(MARGIN, 66, "Fulgur High (CUDA) vs zstd -3 -T0 · 14 representative files from the 18-file frozen suite", "sub"),
        rect(MARGIN, 80, WIDTH - 2 * MARGIN, 1, "grid"),
        text(x_name, 104, "WORKLOAD", "head"),
        text(x_fg, 104, "FULGUR", "head", "end"),
        text(x_zs, 104, "ZSTD -3", "head", "end"),
        text(x_axis - 16, 104, "← Fulgur smaller", "head-sub", "end"),
        text(x_axis, 104, "0%", "head", "middle"),
        text(x_axis + 16, 104, "zstd smaller →", "head-sub", "start"),
        rect(MARGIN, 114, WIDTH - 2 * MARGIN, 1, "grid"),
    ]

    top = 124
    pitch = 33
    chart_h = len(rows) * pitch
    elements.append(rect(x_axis, top - 4, 1.5, chart_h + 2, "axis"))

    for i, (rel, label, fg_pct, zs_pct, raw_b) in enumerate(rows):
        y = top + i * pitch
        cy = y + 20
        is_loss = rel > 0.05
        is_win = rel < -0.05
        name_cls = "row-hi loss-text" if is_loss else "row"
        elements.append(text(x_name, cy, label, name_cls))
        elements.append(text(x_fg, cy, f"{fg_pct:.1f}%", "val-hi", "end"))
        elements.append(text(x_zs, cy, f"{zs_pct:.1f}%", "val peer-text", "end"))
        bw = min(abs(rel) * scale, 276.0)
        if is_win:
            elements.append(rect(x_axis - bw, y + 10, max(bw, 3.0), 10, "enc", 3))
            elements.append(text(x_axis - bw - 8, cy, f"{rel:+.1f}%".replace("-", "−"), "val-hi enc-text", "end"))
        elif is_loss:
            elements.append(rect(x_axis, y + 10, max(bw, 3.0), 10, "loss", 3))
            elements.append(text(x_axis + bw + 8, cy, f"{rel:+.1f}%", "val-hi loss-text", "start"))
        else:
            elements.append(text(x_axis + 10, cy, f"{rel:+.1f}%", "tag", "start"))

    ch_items = [r for r in data if r["codec"] == "cuda-high"]
    _, ch_enc, ch_dec = measure(ch_items)
    note = (
        f"Across all 18 files ({tot_in / 1e9:.2f} GB): Fulgur High stored {100*tot_fg/tot_in:.2f}% "
        f"vs zstd -3 {100*tot_zs/tot_in:.2f}% (−{saved_mb:.1f} MB) at {ch_enc:,.0f} MB/s encode and {ch_dec:,.0f} MB/s CPU restore."
    )
    y = draw_footer(elements, top + chart_h + 12, note)
    write(
        "workloads-2026",
        int(y),
        title,
        "Relative archive size comparison of Fulgur High (CUDA) against zstd -3 across representative 2026 production workloads.",
        elements,
    )


FRONTIER_SHORT = {
    "Fulgur High (CUDA)": "High (CUDA)",
    "Fulgur High (CPU)": "High (CPU)",
    "Fulgur Extreme (CUDA)": "Extreme (CUDA)",
    "Fulgur Extreme (CPU)": "Extreme (CPU)",
    "zstd -3": "zstd -3",
    "zstd -19": "zstd -19",
    "bzip2 -9": "bzip2 -9",
    "xz -6": "xz -6",
    "gzip -6": "gzip -6",
    "lz4 -1": "lz4 -1",
}

STRIP_LABELS = {
    "Fulgur High (CUDA)": "Fulgur High (CUDA)",
    "Fulgur High (CPU)": "Fulgur High (CPU)",
    "Fulgur Extreme (CUDA)": "Fulgur Extreme (CUDA)",
    "Fulgur Extreme (CPU)": "Fulgur Extreme (CPU)",
    "zstd -3": "zstd -3",
    "zstd -19": "zstd -19",
    "bzip2 -9": "bzip2 -9",
    "xz -6": "xz -6",
    "gzip -6": "gzip -6",
    "lz4 -1": "lz4 -1",
}

WIKI_CODEC_NAMES = {
    "cuda-high": "Fulgur High (CUDA)",
    "cpu-high": "Fulgur High (CPU)",
    "cuda-extreme": "Fulgur Extreme (CUDA)",
    "cpu-extreme": "Fulgur Extreme (CPU)",
    "zstd3": "zstd -3",
    "zstd19": "zstd -19",
    "bzip2": "bzip2 -9",
    "xz": "xz -6",
    "gzip": "gzip -6",
    "lz4": "lz4 -1",
}

FRONTIER_ANCHORS = {
    "Fulgur High (CUDA)": (8, 38, "end"),
    "Fulgur High (CPU)": (-12, 4, "end"),
    "Fulgur Extreme (CUDA)": (12, 12, "start"),
    "Fulgur Extreme (CPU)": (12, 4, "start"),
    "zstd -3": (-12, -8, "end"),
    "zstd -19": (-10, 14, "end"),
    "bzip2 -9": (-10, -4, "end"),
    "xz -6": (10, 4, "start"),
    "gzip -6": (10, 4, "start"),
    "lz4 -1": (-12, 4, "end"),
}


def draw_frontier():
    data = load("ltcb")
    raw = data["datasets"]["enwik9"]["results"] if "datasets" in data else data["results"]
    results = []
    for item in raw:
        if item["codec"] == "auto-high":
            continue
        row = dict(item)
        row["codec"] = WIKI_CODEC_NAMES.get(row["codec"], row["codec"])
        if "Max-Ratio" not in row["codec"] and "max-ratio" not in row["codec"]:
            results.append(row)

    title = "enwik9 (1.00 GB): archive size, encode speed, and CPU restore"
    L, R, T, B = 88.0, WIDTH - MARGIN, 126.0, 444.0
    X_LO, X_HI = 6.0, 3200.0
    Y_LO, Y_HI = 135.0, 535.0

    def fx(v):
        return L + (math.log10(v) - math.log10(X_LO)) / (math.log10(X_HI) - math.log10(X_LO)) * (R - L)

    def fy(mb):
        return B - (mb - Y_LO) / (Y_HI - Y_LO) * (B - T)

    elements = [
        text(MARGIN, 44, title, "title"),
        text(MARGIN, 66, "First billion bytes of English Wikipedia XML · fresh CLI process per direction on tmpfs", "sub"),
        rect(MARGIN, 80, WIDTH - 2 * MARGIN, 1, "grid"),
        # Clean plot legend aligned right above plot
        circle(WIDTH - 342, 105, 5, "dot-enc"),
        text(WIDTH - 332, 109, "Fulgur CUDA", "legend"),
        circle(WIDTH - 224, 105, 5, "dot-cpu"),
        text(WIDTH - 214, 109, "Fulgur CPU", "legend"),
        circle(WIDTH - 118, 105, 4.5, "dot-peer"),
        text(WIDTH - 108, 109, "Peer codec", "legend"),
        text(L, T - 14, "ARCHIVE SIZE (MB, lower better)", "head"),
        text(R, B + 38, "ENCODE SPEED (MB/s, log scale, higher better) →", "head", "end"),
        rect(L, T, R - L, B - T, "plot-bg", 6),
    ]

    x_ticks = [10, 20, 50, 100, 200, 500, 1000, 2000]
    for tick in x_ticks:
        tx = fx(tick)
        elements.append(rect(tx, T, 1, B - T, "grid"))
        elements.append(text(tx, B + 17, f"{tick:,}", "tick", "middle"))
    y_ticks = [200, 250, 300, 350, 400, 450, 500]
    for tick in y_ticks:
        ty = fy(tick)
        elements.append(rect(L, ty, R - L, 1, "grid"))
        elements.append(text(L - 10, ty + 4, f"{tick}", "tick", "end"))

    for r in results:
        r["_x"] = fx(r["encode_mb_s"])
        r["_y"] = fy(r["compressed_bytes"] / 1e6)

    cuda = sorted(
        (r for r in results if r["codec"].startswith("Fulgur") and "(CUDA)" in r["codec"]),
        key=lambda r: r["encode_mb_s"],
    )
    d = " ".join(("M" if i == 0 else "L") + f" {r['_x']:.1f} {r['_y']:.1f}" for i, r in enumerate(cuda))
    elements.append(path(d, "frontier"))

    for r in results:
        if r["codec"].startswith("Fulgur"):
            cls = "dot-enc" if "(CUDA)" in r["codec"] else "dot-cpu"
            rad = 6.0
        else:
            cls = "dot-peer"
            rad = 4.5
        elements.append(circle(r["_x"], r["_y"], rad, cls))

    for r in results:
        dx, dy, anchor = FRONTIER_ANCHORS.get(r["codec"], (8, -8, "start"))
        if r["codec"].startswith("Fulgur"):
            lbl_cls = "anno enc-text" if "(CUDA)" in r["codec"] else "anno dec-text"
            lbl = f"{FRONTIER_SHORT[r['codec']]} · {r['compressed_bytes'] / 1e6:.0f} MB"
        else:
            lbl_cls = "anno-peer"
            lbl = FRONTIER_SHORT.get(r["codec"], r["codec"])
        elements.append(
            text(r["_x"] + dx, r["_y"] + dy, lbl, lbl_cls, anchor)
        )

    strip_y = 502
    elements.append(rect(MARGIN, strip_y, WIDTH - 2 * MARGIN, 1, "grid"))
    elements.append(text(MARGIN, strip_y + 28, "Portable CPU restore throughput", "section"))
    elements.append(text(MARGIN, strip_y + 47, "All Fulgur archives restored with the static CPU-only executable · decimal MB/s", "sub"))

    restore_rows = sorted(results, key=lambda r: -r["decode_mb_s"])
    dec_max = max(r["decode_mb_s"] for r in restore_rows)
    x_name = MARGIN + 12
    x_bar = 232.0
    bar_w = 746.0
    x_val = WIDTH - MARGIN - 12.0
    top = strip_y + 62
    pitch = 28
    for i, r in enumerate(restore_rows):
        y = top + i * pitch
        cy = y + 17.5
        is_fg = r["codec"].startswith("Fulgur")
        if is_fg:
            elements.append(rect(MARGIN, y, WIDTH - 2 * MARGIN, pitch - 4, "row-fg", 5))
        elements.append(text(x_name, cy, STRIP_LABELS.get(r["codec"], r["codec"]), "row-hi" if is_fg else "row"))
        elements.append(rect(x_bar, y + 8, bar_w, 8.5, "fg-track" if is_fg else "track", 4))
        bw = max(bar_w * min(r["decode_mb_s"] / dec_max, 1.0), 3.0)
        elements.append(rect(x_bar, y + 8, bw, 8.5, "dec" if is_fg else "peer-bar", 4))
        lbl_cls = "val-hi dec-text" if is_fg else "val peer-text"
        elements.append(text(x_val, cy, f"{r['decode_mb_s']:,.0f} MB/s", lbl_cls, "end"))

    y = top + len(restore_rows) * pitch + 10
    y = draw_footer(
        elements, y,
        "Archive bytes exclude the decompressor. zstd 1.6.0 and xz 5.8.5 use -T0; gzip 1.15 and bzip2 1.0.8 are single-threaded.",
    )
    write(
        "enwik9",
        int(y),
        title,
        "enwik9 archive size against log encode throughput and portable CPU restore throughput for Fulgur and peer codecs.",
        elements,
    )


def draw_daemonless():
    data = load("daemonless")
    holdout = load("holdout")["files"]
    holdout_res = load("holdout_res")["files"]

    title = "Everyday single-process CLI: daemonless adaptive hybrid vs resident & peers"
    elements = [
        text(MARGIN, 44, title, "title"),
        text(MARGIN, 66, "Fresh CLI process per run on tmpfs · byte-verified portable CPU restore · daemon stopped for daemonless trials", "sub"),
        rect(MARGIN, 80, WIDTH - 2 * MARGIN, 1, "grid"),
    ]

    # Top panel: cold wall-clock time across file sizes (log-like / capped bar scale with exact ms)
    y = 108
    elements.append(text(MARGIN, y, "Cold wall-clock latency by file size (ms, lower is faster)", "section"))
    elements.append(text(MARGIN, y + 18, "Default daemonless auto starts immediately on CPU, hands off to GPU mid-stream only when profitable", "sub"))

    # Legend
    lx = WIDTH - MARGIN
    elements.append(rect(lx - 455, y - 10, 10, 10, "enc", 2))
    elements.append(text(lx - 441, y - 1, "Daemonless auto", "legend"))
    elements.append(rect(lx - 322, y - 10, 10, 10, "dec", 2))
    elements.append(text(lx - 308, y - 1, "Resident auto", "legend"))
    elements.append(rect(lx - 208, y - 10, 10, 10, "peer-bar", 2))
    elements.append(text(lx - 194, y - 1, "zstd -3 -T0", "legend"))
    elements.append(rect(lx - 106, y - 10, 10, 10, "sto", 2))
    elements.append(text(lx - 92, y - 1, "Cold CUDA", "legend"))

    selected = ["go-1MB", "go-8MB", "go-16MB", "go-64MB", "whisper-151MB", "go-200MB", "enwik9-1000MB"]
    pretty = {
        "go-1MB": "1 MB (go.tar slice)",
        "go-8MB": "8 MB (go.tar slice)",
        "go-16MB": "16 MB (go.tar slice)",
        "go-64MB": "64 MB (go.tar slice)",
        "whisper-151MB": "151 MB (Whisper FP32)",
        "go-200MB": "200 MB (go.tar slice)",
        "enwik9-1000MB": "1,000 MB (enwik9)",
    }
    rows_by_lbl = {r["label"]: r for r in data["crossover"]}
    max_ms = max(
        max(rows_by_lbl[lbl]["modes"][k]["encode_ms"] for k in ("daemonless-auto", "resident-auto", "zstd3", "daemonless-cuda"))
        for lbl in selected
    )
    x_name = MARGIN + 12
    x_bar = 248.0
    bar_w = 508.0
    x_meta = x_bar + bar_w + 18.0
    top = y + 36
    row_h = 52
    for idx, lbl in enumerate(selected):
        ry = top + idx * row_h
        m = rows_by_lbl[lbl]["modes"]
        a_ms = m["daemonless-auto"]["encode_ms"]
        r_ms = m["resident-auto"]["encode_ms"]
        z_ms = m["zstd3"]["encode_ms"]
        c_ms = m["daemonless-cuda"]["encode_ms"]
        a_bk = m["daemonless-auto"]["backend"]
        a_pct = m["daemonless-auto"]["ratio_pct"]
        z_pct = m["zstd3"]["ratio_pct"]
        elements.append(rect(MARGIN, ry, WIDTH - 2 * MARGIN, row_h - 6, "row-fg" if idx % 2 == 0 else "track", 5))
        elements.append(text(x_name, ry + 19, pretty[lbl], "row-hi"))
        elements.append(text(x_name, ry + 35, f"auto: {a_pct:.1f}% ({a_bk}) · zstd: {z_pct:.1f}%", "tag"))
        series = [
            (a_ms, "enc", 0),
            (r_ms, "dec", 9),
            (z_ms, "peer-bar", 18),
            (c_ms, "sto", 27),
        ]
        for val, cls, dy in series:
            bw = max(bar_w * min(val / max_ms, 1.0), 3.0)
            elements.append(rect(x_bar, ry + 7 + dy, bw, 6.5, cls, 3))
        elements.append(text(x_meta, ry + 19, f"auto {a_ms:5.1f} ms  ·  res {r_ms:5.1f} ms", "val-hi enc-text"))
        elements.append(text(x_meta, ry + 36, f"zstd {z_ms:5.1f} ms  ·  cuda {c_ms:5.1f} ms", "val peer-text"))

    # Bottom panel: 33-file Holdout + Folder summary
    y2 = top + len(selected) * row_h + 20
    elements.append(rect(MARGIN, y2, WIDTH - 2 * MARGIN, 1, "grid"))
    elements.append(text(MARGIN, y2 + 26, "33-file Holdout (4.60 GB, fresh process per file): daemonless vs resident vs peers", "section"))
    elements.append(text(MARGIN, y2 + 44, "Aggregate throughput and stored size across all 33 unseen files on tmpfs", "sub"))

    def agg(items, codec):
        sub = [r for r in items if r["codec"] == codec]
        sz, enc, dec = measure(sub)
        raw = sum(r["input"] for r in sub)
        return enc, f"{enc:,.0f} MB/s", dec, f"{dec:,.0f} MB/s", 100.0 * sz / raw

    h_rows = [
        ("Fulgur High (resident)", True, *agg(holdout_res, "auto-high")),
        ("Fulgur High (auto)", True, *agg(holdout, "auto-high")),
        ("Fulgur High (CUDA)", True, *agg(holdout, "cuda-high")),
        ("zstd -3 -T0", False, *agg(holdout, "zstd3-auto")),
        ("lz4 -1 -T0", False, *agg(holdout, "lz4-1-auto")),
    ]
    y_end = draw_metric_table(elements, y2 + 68, h_rows, dec_heading="CPU restore", stored_digits=2)
    y_end = draw_footer(
        elements, y_end + 6,
        "Cold CUDA floor (~170 ms) reflects NVIDIA Linux driver/RM setup; daemonless auto hides it via CPU work + mid-stream handoff.",
    )
    write(
        "daemonless",
        int(y_end),
        title,
        "Wall-clock latency across 1 MB to 1,000 MB files and 33-file holdout throughput comparing daemonless Fulgur, resident Fulgur, zstd -3, and lz4 -1.",
        elements,
    )


if __name__ == "__main__":
    draw_overview()
    draw_host()
    draw_device()
    draw_holdout()
    draw_cli()
    draw_workloads_2026()
    draw_frontier()
    draw_daemonless()
    print("Generated all 8 performance SVGs.")
