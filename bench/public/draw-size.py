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
    "label": "0.1.0-beta.8",
    "cpu": "Ryzen 9 5900XT",
    "gpu": "RTX 4070 Ti SUPER",
    "cuda": "CUDA 13.5",
    "verified": "every byte verified",
    "data": "bench/public/beta8-*.json",
    "stems": {
        "host": "beta8-warm-host",
        "device": "beta8-resident",
        "holdout": "beta8-holdout-cli",
        "ltcb": "beta8-ltcb",
        "examples": "beta8-examples",
        "batch": "beta8-batch",
    },
}

TOKENS = {
    "light": {
        "ground": "#F6F4EE",
        "surface": "#FFFFFF",
        "rule": "#E3DFD5",
        "ink": "#15161B",
        "ink-2": "#5C5E66",
        "arc": "#5B3DF5",
        "arc-glow": "#C9BDFF",
        "fulgurite": "#B86E00",
        "peer": "#A9A6A0",
        "win": "#1F8F5A",
        "loss": "#C2410C",
    },
    "dark": {
        "ground": "#0D0E12",
        "surface": "#16181E",
        "rule": "#262932",
        "ink": "#ECEAE4",
        "ink-2": "#9A9CA5",
        "arc": "#9D85FF",
        "arc-glow": "#3A2C8F",
        "fulgurite": "#F2A93B",
        "peer": "#4A4D57",
        "win": "#4ADE80",
        "loss": "#FB923C",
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

SHORT_LABELS = {
    "logs": "logs",
    "text": "plain text",
    "source": "source",
    "documents": "documents",
}


def _rules(t):
    return f"""text {{ font-family: Inter, "IBM Plex Sans", system-ui, -apple-system, "Segoe UI", sans-serif; font-variant-numeric: tabular-nums; fill: {t['ink']} }}
.mono, .val, .val-hi, .foot, .tick {{ font-family: "JetBrains Mono", "IBM Plex Mono", ui-monospace, "SF Mono", Menlo, Consolas, monospace; font-variant-numeric: tabular-nums }}
.title {{ font-size: 28px; font-weight: 700; letter-spacing: -0.01em; fill: {t['ink']} }}
.section {{ font-size: 18px; font-weight: 600; fill: {t['ink']} }}
.sub {{ font-size: 14px; font-weight: 400; fill: {t['ink-2']} }}
.head {{ font-size: 12px; font-weight: 600; fill: {t['ink-2']} }}
.head-sub {{ font-size: 12px; font-weight: 400; fill: {t['ink-2']} }}
.row {{ font-size: 14px; font-weight: 500; fill: {t['ink-2']} }}
.row-hi {{ font-size: 14px; font-weight: 700; fill: {t['ink']} }}
.val {{ font-size: 13px; font-weight: 600; fill: {t['ink']} }}
.val-hi {{ font-size: 13px; font-weight: 700; fill: {t['ink']} }}
.tag {{ font-size: 12px; font-weight: 600; fill: {t['ink-2']} }}
.foot {{ font-size: 12px; font-weight: 400; fill: {t['ink-2']} }}
.foot-sans {{ font-size: 12px; font-weight: 400; fill: {t['ink-2']} }}
.tick {{ font-size: 12px; font-weight: 500; fill: {t['ink-2']} }}
.bg {{ fill: {t['ground']}; stroke: {t['rule']}; stroke-width: 1 }}
.panel {{ fill: {t['surface']}; stroke: {t['rule']}; stroke-width: 1 }}
.row-fg {{ fill: {t['arc-glow']}; fill-opacity: 0.32 }}
.zebra {{ fill: {t['surface']} }}
.track {{ fill: {t['rule']} }}
.fg-track {{ fill: {t['arc-glow']}; fill-opacity: 0.5 }}
.grid {{ fill: {t['rule']} }}
.axis {{ fill: {t['ink-2']} }}
.enc {{ fill: {t['arc']} }}
.dec {{ fill: {t['fulgurite']} }}
.peer-bar {{ fill: {t['peer']} }}
.sto {{ fill: {t['surface']}; stroke: {t['ink']}; stroke-width: 1.25 }}
.win {{ fill: {t['win']} }}
.loss {{ fill: {t['loss']} }}
.dot-arc {{ fill: {t['arc']}; stroke: {t['ground']}; stroke-width: 1.5 }}
.dot-cpu {{ fill: {t['fulgurite']}; stroke: {t['ground']}; stroke-width: 1.5 }}
.dot-peer {{ fill: {t['peer']}; stroke: {t['ground']}; stroke-width: 1.2 }}
.frontier {{ fill: none; stroke: {t['arc']}; stroke-width: 2.2; stroke-linecap: round }}
.peer-text {{ fill: {t['ink-2']} }}
.arc-text {{ fill: {t['arc']} }}
.ful-text {{ fill: {t['fulgurite']} }}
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
        rect(0.5, 0.5, WIDTH - 1, height - 1, "bg", 14),
        *elements,
        "</svg>",
    ]
    (ROOT / "assets" / f"performance-{stem}.svg").write_text("\n".join(svg) + "\n", encoding="utf-8")


def provenance_line():
    p = PROVENANCE
    return f"Fulgur {p['label']} · {p['cpu']} · {p['gpu']} · {p['cuda']} · {p['verified']} · data: {p['data']}"


def draw_footer(elements, y, note=None):
    elements.append(rect(MARGIN, y, WIDTH - 2 * MARGIN, 1, "grid"))
    yy = y + 22
    if note:
        elements.append(text(MARGIN, yy, note, "foot-sans"))
        yy += 18
    elements.append(text(MARGIN, yy, provenance_line(), "foot"))
    return yy + 14


def draw_metric_table(elements, top, rows, dec_heading="Restore", stored_digits=1):
    """Render one panel: one scale per metric, direct monospace labels at bar ends."""
    x_name = MARGIN + 10
    x_enc = 225.0
    x_dec = 505.0
    x_sto = 800.0
    bar_w_enc = 190.0
    bar_w_dec = 190.0
    bar_w_sto = 160.0

    y = float(top)
    elements.extend([
        text(x_name, y, "Codec", "head"),
        text(x_enc, y, "Encode →", "head"),
        text(x_dec, y, dec_heading + " →", "head"),
        text(x_sto, y, "Stored ↓", "head"),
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
        cy = y + 20
        bar_y = y + 10
        bar_h = 10
        elements.append(text(x_name, cy, name, "row-hi" if is_fg else "row"))

        track_cls = "fg-track" if is_fg else "track"
        bar_cls = "peer-bar"
        enc_lbl_cls = "val-hi arc-text" if is_fg else "val peer-text"
        dec_lbl_cls = "val-hi ful-text" if is_fg else "val peer-text"
        sto_lbl_cls = "val-hi" if is_fg else "val peer-text"

        enc_cls = "enc" if is_fg else bar_cls
        elements.append(rect(x_enc, bar_y, bar_w_enc, bar_h, track_cls, 3))
        ew = bar_w_enc * min(enc_val / enc_max, 1.0)
        elements.append(rect(x_enc, bar_y, ew, bar_h, enc_cls, 3))
        elements.append(text(x_enc + ew + 8, cy, enc_lbl, enc_lbl_cls))

        dec_cls = "dec" if is_fg else bar_cls
        elements.append(rect(x_dec, bar_y, bar_w_dec, bar_h, track_cls, 3))
        dw = bar_w_dec * min(dec_val / dec_max, 1.0)
        elements.append(rect(x_dec, bar_y, dw, bar_h, dec_cls, 3))
        elements.append(text(x_dec + dw + 8, cy, dec_lbl, dec_lbl_cls))

        sto_cls = "sto" if is_fg else bar_cls
        elements.append(rect(x_sto, bar_y, bar_w_sto, bar_h, track_cls, 3))
        sw = bar_w_sto * min(sto_pct / 100.0, 1.0)
        elements.append(rect(x_sto, bar_y, sw, bar_h, sto_cls, 3))
        elements.append(text(x_sto + sw + 8, cy, f"{sto_pct:.{stored_digits}f}%", sto_lbl_cls))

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
    ("cpu-high", "Fulgur CPU High", True),
    ("cuda-high", "Fulgur CUDA High", True),
    ("zstd6-auto", "Zstd 6 (-T0)", False),
    ("zstd3-auto", "Zstd 3 (-T0)", False),
    ("zstd1-auto", "Zstd 1 (-T0)", False),
    ("lz4-1-auto", "LZ4 1 (-T0)", False),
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
        rows.append((diff, LABELS.get(cat, cat), 100.0 * fg_out / raw, 100.0 * zs_out / raw, cat))
    rows.sort(key=lambda item: (item[0], item[4]))
    return rows


def losses_text():
    deltas = category_deltas()
    losses = [
        SHORT_LABELS.get(cat, LABELS.get(cat, cat).lower())
        for diff, _, _, _, cat in sorted(deltas, key=lambda item: (-item[0], item[4]))
        if diff > 0
    ]
    return ", ".join(losses)


def _row(rows, name):
    return next(row for row in rows if row[0] == name)


def draw_overview():
    host = host_rows(
        subset={"fulgur-high", "fulgur-balanced", "fulgur-fast", "nvcomp-zstd-256k", "nvcomp-lz4"},
        compact_names=True,
    )
    fg = _row(host, "Fulgur High")
    peer_enc = _row(host, "nvCOMP LZ4")
    peer_sto = _row(host, "nvCOMP Zstd 256k")
    saving = 100.0 * (1.0 - fg[6] / peer_sto[6])
    ratio = fg[2] / peer_enc[2]
    title = f"Fulgur High: {saving:.0f}% smaller than nvCOMP Zstd-256k, {ratio:.1f}× host encode"

    elements = [
        text(MARGIN, 44, title, "title"),
        text(MARGIN, 68, "Three panels, each on its own scale · direct labels at each bar end", "sub"),
        rect(MARGIN, 80, WIDTH - 2 * MARGIN, 1, "grid"),
    ]

    def panel(y, heading, sub):
        elements.append(text(MARGIN, y, heading, "section"))
        elements.append(text(MARGIN, y + 21, sub, "sub"))
        return y + 40

    y = panel(104, "GPU Host SDK", "15 real files · 3.54 GB · PCIe transfers included · vs nvCOMP 6.1")
    y = draw_metric_table(elements, y, host, stored_digits=1)

    y += 10
    elements.append(rect(MARGIN, y, WIDTH - 2 * MARGIN, 1, "grid"))
    dev = device_rows(
        subset={"fulgur-high", "fulgur-balanced", "fulgur-fast", "nvcomp-zstd-256k", "nvcomp-lz4"},
        compact_names=True,
    )
    y = panel(y + 26, "GPU Device Memory", "7 real samples · 734 MB · zero host copies · vs nvCOMP 6.1")
    y = draw_metric_table(elements, y, dev, stored_digits=1)

    y += 10
    elements.append(rect(MARGIN, y, WIDTH - 2 * MARGIN, 1, "grid"))
    cli = cold_cli_rows(subset={"auto-high", "zstd6-auto", "zstd3-auto", "lz4-1-auto"})
    y = panel(y + 26, "Command Line", "33 files · 4.60 GB · fresh process per file · CPU restore")
    y = draw_metric_table(elements, y, cli, stored_digits=1)

    y = draw_footer(elements, y + 8, "Byte-verified runs. Each panel has one scale per metric; slower and larger is never hidden.")
    write(
        "overview",
        int(y),
        title,
        "Three-panel summary comparing Fulgur against nvCOMP on GPU host and device memory, and against Zstandard and LZ4 on the command line.",
        elements,
    )


def draw_host():
    rows = host_rows()
    fg = _row(rows, "Fulgur High")
    peer_sto = _row(rows, "nvCOMP Zstd-256k")
    peer_dec = max((row for row in rows if not row[1]), key=lambda row: row[4])
    saving = 100.0 * (1.0 - fg[6] / peer_sto[6])
    ratio = fg[4] / peer_dec[4]
    title = f"Fulgur High: {saving:.0f}% smaller than nvCOMP Zstd-256k, {ratio:.1f}× faster restore"
    elements = [
        text(MARGIN, 44, title, "title"),
        text(MARGIN, 68, "15 real files · 3.54 GB · PCIe transfers included · RTX 4070 Ti SUPER", "sub"),
    ]
    y = draw_metric_table(elements, 94, rows, dec_heading="GPU restore", stored_digits=1)
    y = draw_footer(
        elements, y + 8,
        "Median of three rotated runs. Both directions include PCIe transfers and synchronization. Peer rows stay neutral grey.",
    )
    write(
        "host",
        int(y),
        title,
        "Warm host-buffer comparison of Fulgur against nvCOMP on encode speed, GPU restore speed and archive size across 15 files.",
        elements,
    )


def draw_device():
    rows = device_rows()
    fast = _row(rows, "Fulgur Fast")
    lz4 = _row(rows, "nvCOMP LZ4")
    peer_dec = max((row for row in rows if not row[1]), key=lambda row: row[4])
    ratio = fast[2] / lz4[2]
    title = f"Fulgur Fast: {ratio:.1f}× nvCOMP LZ4 encode; {peer_dec[0]} leads restore"
    elements = [
        text(MARGIN, 44, title, "title"),
        text(MARGIN, 68, "7 real samples · 734 MB · zero host copies · RTX 4070 Ti SUPER", "sub"),
    ]
    y = draw_metric_table(elements, 94, rows, dec_heading="GPU restore", stored_digits=1)
    y = draw_footer(
        elements, y + 8,
        "Input and output stay in device memory. Restore uses the original byte count. The losing restore case is shown, not dropped.",
    )
    write(
        "device",
        int(y),
        title,
        "Device-memory comparison of Fulgur against nvCOMP on encode speed, GPU restore speed and archive size with full restore timing.",
        elements,
    )


def draw_holdout():
    rows = cold_cli_rows()
    fg = _row(rows, "Fulgur High (default)")
    zs = _row(rows, "Zstd 3 (-T0)")
    saving = 100.0 * (1.0 - fg[6] / zs[6])
    losses = losses_text()
    title = f"High: {saving:.1f}% smaller than Zstd 3; loses on {losses}"
    elements = [
        text(MARGIN, 44, title, "title"),
        text(MARGIN, 68, "33 files · 4.60 GB · fresh process per file · CPU restore", "sub"),
    ]
    y = draw_metric_table(elements, 94, rows, dec_heading="Restore", stored_digits=2)
    y = draw_footer(
        elements, y + 8,
        "Rates use total input bytes and the sum of per-file median times. Each direction starts a fresh process.",
    )
    write(
        "holdout",
        int(y),
        title,
        "Nine encoders compared on 33 frozen holdout files (4.60 GB) with one fresh process per file; losing categories are kept in the per-type chart.",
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
    wins = sum(1 for row in rows if row[0] < 0)
    losses = sum(1 for row in rows if row[0] > 0)
    losses_names = losses_text()
    title = f"High: smaller in {wins} of {len(rows)} categories; {losses} losses in loss color"

    x_name = MARGIN + 10
    x_fg = 310
    x_zs = 410
    x_axis = 740
    max_abs = max(abs(diff) for diff, *_ in rows)
    scale = 240.0 / max_abs

    elements = [
        text(MARGIN, 44, title, "title"),
        text(MARGIN, 68, "Default Fulgur High vs Zstd 3 (-T0) · 33 files · 4.60 GB · delta = (Fulgur / Zstd − 1) × 100", "sub"),
        text(x_name, 104, "File type", "head"),
        text(x_fg, 104, "Fulgur", "head", "end"),
        text(x_zs, 104, "Zstd 3", "head", "end"),
        text(x_axis - 18, 104, "← Fulgur smaller", "head-sub", "end"),
        text(x_axis, 104, "0%", "head", "middle"),
        text(x_axis + 18, 104, "Zstd smaller →", "head-sub", "start"),
        rect(MARGIN, 114, WIDTH - 2 * MARGIN, 1, "grid"),
    ]

    top = 126
    pitch = 33
    chart_h = len(rows) * pitch
    elements.append(rect(x_axis, top - 6, 1.5, chart_h + 2, "axis"))

    for i, (diff, name, fg_pct, zs_pct, cat) in enumerate(rows):
        y = top + i * pitch
        cy = y + 20
        losing = diff > 0
        name_cls = "row loss-text" if losing else "row"
        elements.append(text(x_name, cy, name, name_cls))
        elements.append(text(x_fg, cy, f"{fg_pct:.1f}%", "val-hi", "end"))
        elements.append(text(x_zs, cy, f"{zs_pct:.1f}%", "val peer-text", "end"))
        bw = min(abs(diff) * scale, 240.0)
        if diff < 0:
            elements.append(rect(x_axis - bw, y + 9, bw, 12, "win", 3))
            elements.append(text(x_axis - bw - 6, cy, f"{diff:+.1f}%".replace("-", "−"), "val-hi win-text", "end"))
        elif diff > 0:
            elements.append(rect(x_axis, y + 9, bw, 12, "loss", 3))
            elements.append(text(x_axis + bw + 6, cy, f"{diff:+.1f}%", "val-hi loss-text", "start"))
        else:
            elements.append(text(x_axis + 6, cy, "0.0%", "tag", "start"))

    note = (
        f"Overall Fulgur saved {overall_diff:.1f}% ({saved_mb:.1f} MB). "
        f"Losing categories kept and drawn in loss color: {losses_names}."
    )
    y = draw_footer(elements, top + chart_h + 12, note)
    write(
        "cli",
        int(y),
        title,
        "Diverging bar chart of all 14 holdout file categories comparing default Fulgur High against Zstandard 3; losing categories are never dropped.",
        elements,
    )


FRONTIER_LABELS = {
    "Fulgur High (CUDA)": "High · CUDA",
    "Fulgur High (CPU)": "High · CPU",
    "Fulgur Extreme (CUDA)": "Extreme · CUDA",
    "Fulgur Extreme (CPU)": "Extreme · CPU",
    "zstd -3": "zstd -3",
    "zstd -19": "zstd -19",
    "bzip2 -9": "bzip2 -9",
    "xz -6": "xz -6",
    "gzip -6": "gzip -6",
    "lz4 -1": "lz4 -1",
}

FRONTIER_ANCHORS = {
    "Fulgur High (CUDA)": (-12, -8, "end"),
    "Fulgur High (CPU)": (10, 18, "start"),
    "Fulgur Extreme (CUDA)": (10, 6, "start"),
    "Fulgur Extreme (CPU)": (10, -8, "start"),
    "zstd -3": (-10, -6, "end"),
    "zstd -19": (10, -6, "start"),
    "bzip2 -9": (-10, 4, "end"),
    "xz -6": (10, -10, "start"),
    "gzip -6": (10, -4, "start"),
    "lz4 -1": (10, 4, "start"),
}


def draw_frontier():
    data = load("ltcb")
    raw = data["datasets"]["enwik9"]["results"]
    results = [r for r in raw if "Max-Ratio" not in r["codec"]]
    high = next(r for r in results if r["codec"] == "Fulgur High (CUDA)")
    zstd3 = next(r for r in results if r["codec"] == "zstd -3")
    saving = 100.0 * (1.0 - high["compressed_bytes"] / zstd3["compressed_bytes"])
    ratio = high["decode_mb_s"] / zstd3["decode_mb_s"]
    title = f"High: {saving:.0f}% smaller than zstd -3, {ratio:.1f}× faster CPU restore"

    L, R, T, B = 90.0, 1090.0, 124.0, 452.0
    X_LO, X_HI = 15.0, 3000.0
    Y_LO, Y_HI = 175.0, 525.0

    def fx(v):
        return L + (math.log10(v) - math.log10(X_LO)) / (math.log10(X_HI) - math.log10(X_LO)) * (R - L)

    def fy(mb):
        return B - (mb - Y_LO) / (Y_HI - Y_LO) * (B - T)

    elements = [
        text(MARGIN, 44, title, "title"),
        text(MARGIN, 68, "enwik9 · 1.00 GB · archive bytes vs encode speed · 10 configurations · Max-ratio omitted", "sub"),
        rect(MARGIN, 80, WIDTH - 2 * MARGIN, 1, "grid"),
        text(L, T - 16, "Archive size (MB, decimal)", "head"),
        text(R, B + 42, "Encode speed (MB/s, log scale) →", "head", "end"),
    ]

    x_ticks = [20, 50, 100, 200, 500, 1000, 2000]
    for tick in x_ticks:
        tx = fx(tick)
        elements.append(rect(tx, T, 1, B - T, "grid"))
        elements.append(text(tx, B + 18, f"{tick:,}", "tick", "middle"))
    y_ticks = [200, 250, 300, 350, 400, 450, 500]
    for tick in y_ticks:
        ty = fy(tick)
        elements.append(rect(L, ty, R - L, 1, "grid"))
        elements.append(text(L - 10, ty + 4, f"{tick}", "tick", "end"))
    elements.append(rect(L, T, 1, B - T, "grid"))
    elements.append(rect(L, B, R - L, 1, "grid"))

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
            cls = "dot-arc" if "(CUDA)" in r["codec"] else "dot-cpu"
        else:
            cls = "dot-peer"
        elements.append(circle(r["_x"], r["_y"], 5.5 if r["codec"].startswith("Fulgur") else 4.5, cls))

    for r in results:
        dx, dy, anchor = FRONTIER_ANCHORS.get(r["codec"], (8, -8, "start"))
        if r["codec"].startswith("Fulgur"):
            lbl_cls = "tick arc-text" if "(CUDA)" in r["codec"] else "tick ful-text"
        else:
            lbl_cls = "tick"
        elements.append(
            text(r["_x"] + dx, r["_y"] + dy, FRONTIER_LABELS.get(r["codec"], r["codec"]), lbl_cls, anchor)
        )

    strip_y = 516
    elements.append(rect(MARGIN, strip_y, WIDTH - 2 * MARGIN, 1, "grid"))
    elements.append(text(MARGIN, strip_y + 28, "CPU restore speed · same configurations", "section"))
    elements.append(text(MARGIN, strip_y + 46, "Decode MB/s, decimal · one scale · direct labels in monospace", "sub"))

    restore_rows = sorted(results, key=lambda r: -r["decode_mb_s"])
    dec_max = max(r["decode_mb_s"] for r in restore_rows)
    x_name = MARGIN + 10
    x_bar = 235.0
    bar_w = 560.0
    top = strip_y + 60
    pitch = 24
    for i, r in enumerate(restore_rows):
        y = top + i * pitch
        cy = y + 15
        is_fg = r["codec"].startswith("Fulgur")
        name_cls = "row-hi" if is_fg else "row"
        elements.append(text(x_name, cy, FRONTIER_LABELS.get(r["codec"], r["codec"]), name_cls))
        elements.append(rect(x_bar, y + 5, bar_w, 12, "fg-track" if is_fg else "track", 3))
        bw = bar_w * min(r["decode_mb_s"] / dec_max, 1.0)
        elements.append(rect(x_bar, y + 5, bw, 12, "dec" if is_fg else "peer-bar", 3))
        lbl_cls = "val-hi ful-text" if is_fg else "val peer-text"
        elements.append(text(x_bar + bw + 8, cy, f"{r['decode_mb_s']:,.0f} MB/s", lbl_cls))

    y = top + len(restore_rows) * pitch + 8
    y = draw_footer(
        elements, y,
        "Frontier joins Fulgur CUDA configurations; CPU encode points use fulgurite. Max-ratio points are omitted because the preset is retired.",
    )
    write(
        "enwik9",
        int(y),
        title,
        "Enwik9 frontier: log encode throughput against archive size for every configuration in beta8-ltcb.json, plus a CPU restore strip for the same configurations without Max-ratio.",
        elements,
    )


if __name__ == "__main__":
    draw_overview()
    draw_host()
    draw_device()
    draw_holdout()
    draw_cli()
    draw_frontier()
    print("Generated all 6 performance SVGs.")
