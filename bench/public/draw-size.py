"""Render Fulgur's public benchmark visualizations from frozen 0.1.0 trials (stdlib only).

Emits explicit light and dark SVG pairs (*-light.svg, *-dark.svg) for reliable
GitHub <picture> theme switching, plus standalone adaptive *.svg files.
"""
from dataclasses import dataclass
from hashlib import sha256
from html import escape
import json
from math import isclose, log10
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parents[1] / "assets"
HIGH, CUDA, ZSTD, LZ4 = "auto-high", "cuda-high", "zstd3-auto", "lz4-1-auto"
SDK = {
    "fulgur-high": "Fulgur High",
    "fulgur-fast": "Fulgur Fast",
    "fulgur-lz": "Fulgur LZ",
    "nvcomp-zstd-256k": "nvCOMP Zstd 256 KiB",
    "nvcomp-zstd": "nvCOMP Zstd",
    "nvcomp-gdeflate-1": "nvCOMP GDeflate 1",
    "nvcomp-lz4": "nvCOMP LZ4",
}

FONT_STACK = "-apple-system,BlinkMacSystemFont,'Segoe UI',Inter,'Helvetica Neue',Arial,sans-serif"
MONO_STACK = "ui-monospace,SFMono-Regular,'SF Mono',Menlo,Consolas,monospace"

# Fulgur visual language — pulled directly from assets/fulgur-masthead.svg
# (midnight twilight indigo, electric storm cobalt, dusk violet, lightning cyan).
THEMES = {
    "light": {
        "bg": "#ffffff",
        "well": "#f7f8fc",
        "rule": "#e3e7f0",
        "grid": "#e9edf6",
        "grid_minor": "#f2f4fa",
        "ink": "#101633",
        "sub": "#4a556e",
        "muted": "#66728a",
        "fg": "#2741db",
        "fg_soft": "#dbe4ff",
        "fg_cpu": "#5b76d6",
        "fg_violet": "#6b4fd6",
        "fg_cyan": "#117f9e",
        "fg_line": "#2741db",
        "stem": "#94a3b8",
        "track": "#edf1f8",
        "peer": "#8c98ab",
        "peer_sub": "#c5cedc",
        "peer_alt": "#68788c",
        "peer_zstd": "#5c748d",
        "peer_lz4": "#8d7968",
        "peer_bwt": "#527a72",
        "peer_slow": "#8a94a6",
        "loss": "#c2410c",
        "halo": "#ffffff",
        "pill_bg": "#eef2ff",
        "pill_ink": "#2338b8",
        "badge_bg": "#f1f5f9",
        "badge_ink": "#334155",
        "mark": "#2741db",
    },
    "dark": {
        "bg": "#0d1117",
        "well": "#121822",
        "rule": "#252f40",
        "grid": "#1f2938",
        "grid_minor": "#171f2c",
        "ink": "#edf2ff",
        "sub": "#9eb0c8",
        "muted": "#7d8fa8",
        "fg": "#6fa8ff",
        "fg_soft": "#1f3254",
        "fg_cpu": "#7fa4e6",
        "fg_violet": "#b49bff",
        "fg_cyan": "#6cdcf7",
        "fg_line": "#6fa8ff",
        "stem": "#52637a",
        "track": "#1a2332",
        "peer": "#68798f",
        "peer_sub": "#3b4c63",
        "peer_alt": "#8899ae",
        "peer_zstd": "#8ca6bd",
        "peer_lz4": "#bda997",
        "peer_bwt": "#7fa89e",
        "peer_slow": "#77869c",
        "loss": "#f59e6c",
        "halo": "#0d1117",
        "pill_bg": "#172544",
        "pill_ink": "#9cc4ff",
        "badge_bg": "#182130",
        "badge_ink": "#b8c7db",
        "mark": "#6fa8ff",
    },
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
        adaptive = r["codec"].startswith("auto-")
        require(r["codec"] not in results and r["decode_backend"] == "cpu" and
                r["verified_md5"] and len(trials) == r["runs"] > 0 and
                all(t["verified_md5"] and (adaptive or t["compressed_bytes"] == r["compressed_bytes"])
                    for t in trials), r["codec"])
        if adaptive:
            r = dict(r, compressed_bytes=max(t["compressed_bytes"] for t in trials))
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
    for key in data["configurations"]:
        trials = [t for t in data["trials"] if t["codec"] == key]
        rounds = [{t["file"]: t for t in trials if t["repeat"] == i} for i in range(n)]
        require(n >= 2 and len(trials) == n * len(members) and all(
            {f: (t["input"], t["category"]) for f, t in group.items()} == members
            for group in rounds), f"Incomplete {stem} / {key}")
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
    rows = [
        ("Fulgur Fast (warm session)", b["auto-fast"]),
        ("Fulgur High (warm session)", b[HIGH]),
        ("Fulgur High (warm CUDA)", b[CUDA]),
        ("Fulgur High (cold auto)", a[HIGH]),
        ("Fulgur High (CPU)", a["cpu-high"]),
        ("zstd -6 -T0", a["zstd6-auto"]),
        ("zstd -3 -T0", a[ZSTD]),
        ("lz4 -1 -T0", a[LZ4]),
    ]
    return members, n, rows, (sizes[HIGH], warm_sizes[HIGH], sizes[ZSTD]), a, b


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
        if device and key == "nvcomp-zstd":
            continue
        summary = data["summary"]["overall"][key]
        if device:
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


def build_css(mode):
    def rules(t):
        return (
            f"text{{fill:{t['ink']};font-size:14px}}"
            f".kicker{{font-size:10.5px;font-weight:700;letter-spacing:1.25px;fill:{t['fg']}}}"
            f".title{{font-size:20px;font-weight:700;letter-spacing:-0.3px;fill:{t['ink']}}}"
            f".subtitle{{font-size:13px;fill:{t['sub']}}}"
            f".htitle{{font-size:22px;font-weight:700;letter-spacing:-0.35px;fill:{t['ink']}}}"
            f".hsub{{font-size:13.8px;fill:{t['sub']}}}"
            f".hcol{{font-size:12.5px;font-weight:600;fill:{t['muted']}}}"
            f".hsec{{font-size:14px;font-weight:700;fill:{t['ink']}}}"
            f".hlbl{{font-size:15px;font-weight:500;fill:{t['ink']}}}"
            f".hlbl-hi{{font-size:15px;font-weight:700;fill:{t['fg']}}}"
            f".hlbl-v{{font-size:15px;font-weight:700;fill:{t['fg_violet']}}}"
            f".hval{{font-size:15px;font-weight:600;fill:{t['ink']}}}"
            f".hval-hi{{font-size:15.5px;font-weight:700;fill:{t['fg']}}}"
            f".hval-c{{font-size:13px;font-weight:600;fill:{t['fg_cyan']}}}"
            f".hmeta{{font-size:12.5px;fill:{t['muted']}}}"
            f".haxis{{font-size:13.2px;fill:{t['muted']}}}"
            f".hanno{{font-size:15.5px;font-weight:700;fill:{t['fg']}}}"
            f".hanno-sm{{font-size:14.2px;font-weight:700;fill:{t['fg']}}}"
            f".hanno-v{{font-size:15.5px;font-weight:700;fill:{t['fg_violet']}}}"
            f".hanno-sub{{font-size:13.2px;fill:{t['sub']}}}"
            f".hanno-c{{font-size:13px;font-weight:600;fill:{t['fg_cyan']}}}"
            f".hanno-peer{{font-size:14px;font-weight:500;fill:{t['sub']}}}"
            f".hcure{{font-size:12.8px;font-weight:600;fill:{t['fg']};opacity:.85}}"
            f".sec{{font-size:11px;font-weight:700;letter-spacing:.95px;fill:{t['muted']}}}"
            f".lbl{{font-size:13.5px;fill:{t['ink']}}}"
            f".lbl-hi{{font-size:13.5px;font-weight:700;fill:{t['fg']}}}"
            f".lbl-v{{font-size:13.5px;font-weight:700;fill:{t['fg_violet']}}}"
            f".val{{font-size:14.5px;font-weight:700;fill:{t['ink']}}}"
            f".val-hi{{font-size:14.5px;font-weight:700;fill:{t['fg']}}}"
            f".val-v{{font-size:14.5px;font-weight:700;fill:{t['fg_violet']}}}"
            f".note{{font-size:12px;fill:{t['muted']}}}"
            f".subval{{font-size:11.5px;fill:{t['sub']}}}"
            f".axis{{font-size:11.5px;fill:{t['muted']}}}"
            f".anno{{font-size:12px;font-weight:600;fill:{t['fg']}}}"
            f".anno-v{{font-size:12px;font-weight:600;fill:{t['fg_violet']}}}"
            f".anno-sub{{font-size:11px;fill:{t['sub']}}}"
            f".anno-peer{{font-size:11.5px;font-weight:500;fill:{t['sub']}}}"
            f".bg{{fill:{t['bg']}}}"
            f".well{{fill:{t['well']}}}"
            f".rule{{fill:{t['rule']}}}"
            f".accent-bar{{fill:{t['fg']}}}"
            f".accent-v{{fill:{t['fg_violet']}}}"
            f".track{{fill:{t['track']}}}"
            f".bar-fg{{fill:{t['fg']}}}"
            f".bar-cpu{{fill:{t['fg_cpu']}}}"
            f".bar-v{{fill:{t['fg_violet']}}}"
            f".bar-cyan{{fill:{t['fg_cyan']}}}"
            f".bar-soft{{fill:{t['fg_soft']}}}"
            f".bar-peer{{fill:{t['peer']}}}"
            f".bar-peer-sub{{fill:{t['peer_sub']}}}"
            f".bar-peer-alt{{fill:{t['peer_alt']}}}"
            f".bar-loss{{fill:{t['loss']}}}"
            f".gline{{stroke:{t['grid']};stroke-width:1}}"
            f".gline-m{{stroke:{t['grid_minor']};stroke-width:1}}"
            f".axis-line{{stroke:{t['rule']};stroke-width:1.25}}"
            f".stem{{stroke:{t['stem']};stroke-width:1.25;fill:none}}"
            f".frontier{{fill:none;stroke:{t['fg_line']};stroke-width:2;stroke-dasharray:4 4;opacity:.75}}"
            f".halo-fg{{fill:{t['fg']};stroke:{t['halo']};stroke-width:2.5}}"
            f".halo-v{{fill:{t['fg_violet']};stroke:{t['halo']};stroke-width:2.5}}"
            f".halo-cpu{{fill:{t['bg']};stroke:{t['fg']};stroke-width:2.2}}"
            f".pt-zstd{{fill:{t['peer_zstd']};stroke:{t['halo']};stroke-width:1.8}}"
            f".pt-lz4{{fill:{t['peer_lz4']};stroke:{t['halo']};stroke-width:1.8}}"
            f".pt-bwt{{fill:{t['peer_bwt']};stroke:{t['halo']};stroke-width:1.8}}"
            f".pt-slow{{fill:{t['peer_slow']};stroke:{t['halo']};stroke-width:1.8}}"
            f".pt-nv{{fill:{t['peer']};stroke:{t['halo']};stroke-width:1.8}}"
            f".pill{{fill:{t['pill_bg']}}}"
            f".pill-t{{font-size:11px;font-weight:700;fill:{t['pill_ink']}}}"
            f".mark{{fill:{t['mark']};opacity:.82}}"
        )

    head = f"svg{{font-family:{FONT_STACK};font-variant-numeric:tabular-nums}}"
    if mode in ("light", "dark"):
        return head + rules(THEMES[mode])
    return head + rules(THEMES["light"]) + f"@media(prefers-color-scheme:dark){{{rules(THEMES['dark'])}}}"


def T(x, y, label, cls="", align="start"):
    c = f' class="{cls}"' if cls else ""
    a = f' text-anchor="{align}"' if align != "start" else ""
    return f'<text x="{x:.1f}" y="{y:.1f}"{c}{a}>{escape(label)}</text>'


def R(x, y, w, h, cls="rule", rx=0):
    rx_attr = f' rx="{rx}"' if rx else ""
    return f'<rect x="{x:.2f}" y="{y:.2f}" width="{max(w, 0):.2f}" height="{h:.2f}"{rx_attr} class="{cls}"/>'


def L(x1, y1, x2, y2, cls="gline"):
    return f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" class="{cls}"/>'


def bolt_mark(x, y, scale=0.115):
    """Subtle scaled lightning mark matching assets/fulgur-mark.svg geometry."""
    return (
        f'<g transform="translate({x:.1f} {y:.1f}) scale({scale:.4f})">'
        '<path class="mark" d="M101 12L35 90L75 83L57 144L126 59L86 66Z"/>'
        "</g>"
    )


def hero_header(width, title, subtitle):
    pad = 24
    return [
        R(pad, 12, width - 2 * pad, 1, "rule"),
        R(pad, 11, 52, 2.5, "accent-bar"),
        R(pad + 52, 11, 22, 2.5, "accent-v"),
        bolt_mark(width - pad - 16, 20, 0.11),
        T(pad, 44, title, "htitle"),
        T(pad, 67, subtitle, "hsub"),
    ]


def hero_footer(width, y, note):
    pad = 24
    return [T(pad, y, note, "hmeta")]


def header(width, kicker, title, subtitle):
    pad = 28
    return [
        R(pad, 14, width - 2 * pad, 1, "rule"),
        R(pad, 13, 96, 2.5, "accent-bar"),
        bolt_mark(width - pad - 16, 22, 0.115),
        T(pad, 36, kicker, "kicker"),
        T(pad, 62, title, "title"),
        T(pad, 83, subtitle, "subtitle"),
    ]


def footer(width, y, left_text, right_text=""):
    pad = 28
    out = [R(pad, y - 16, width - 2 * pad, 1, "rule"), T(pad, y + 2, left_text, "note")]
    if right_text:
        out.append(T(width - pad, y + 2, right_text, "note", "end"))
    return out


def marker(x, y, shape, cls, r=5.5):
    if shape == "circle":
        return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r:.1f}" class="{cls}"/>'
    if shape == "square":
        s = r * 1.72
        return f'<rect x="{x - s/2:.2f}" y="{y - s/2:.2f}" width="{s:.2f}" height="{s:.2f}" rx="1.5" class="{cls}"/>'
    if shape == "diamond":
        d = r * 1.25
        pts = f"{x:.2f},{y-d:.2f} {x+d:.2f},{y:.2f} {x:.2f},{y+d:.2f} {x-d:.2f},{y:.2f}"
        return f'<polygon points="{pts}" class="{cls}"/>'
    if shape == "triangle":
        d = r * 1.25
        pts = f"{x:.2f},{y-d:.2f} {x+d*1.05:.2f},{y+d*0.85:.2f} {x-d*1.05:.2f},{y+d*0.85:.2f}"
        return f'<polygon points="{pts}" class="{cls}"/>'
    raise ValueError(shape)


def write_chart(stem, width, height, title, desc, body, emit_variants=True):
    def render(mode):
        return "\n".join([
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title>',
            f'<desc id="desc">{escape(desc)}</desc>',
            f"<style>{build_css(mode)}</style>",
            R(0, 0, width, height, "bg"),
            *body,
            "</svg>",
        ]) + "\n"

    if emit_variants:
        (ASSETS / f"performance-{stem}-light.svg").write_text(render("light"), encoding="utf-8")
        (ASSETS / f"performance-{stem}-dark.svg").write_text(render("dark"), encoding="utf-8")
    else:
        (ASSETS / f"performance-{stem}.svg").write_text(render("auto"), encoding="utf-8")


# ---------------------------------------------------------------------------
# Hero Chart 1: enwik9 (1.00 GB) Speed-Size Pareto Frontier (full width, airy)
# ---------------------------------------------------------------------------
def draw_frontier(wiki_data, wiki, bwt, warm_enwik9):
    W, H = 880, 470
    bwt_wiki = next(f for f in bwt["files"] if f["file"] == "enwik9")["codecs"]
    require(all(bwt_wiki[k]["verified"] for k in ("fulgur-extreme-cuda", "fulgur-extreme-cuda-gpudec",
                                                "bzip3-b256-mt", "bsc-b128-e2-gpu", "xz-6-mt",
                                                "7z-mx9-lzma2", "zstd-19-mt")),
            "Archival enwik9 must be verified")

    title = "1 GB of Wikipedia (enwik9): archive size vs. CLI compression speed"
    subtitle = "Ryzen 9 5900XT (16C/32T) + RTX 4070 Ti SUPER · tmpfs · every Fulgur archive verified on plain CPU"
    lines = hero_header(W, title, subtitle)

    px0, px1 = 76, 852
    py0, py1 = 98, 386
    x_min, x_max = log10(5.0), log10(5200.0)
    y_min, y_max = 120.0, 535.0  # smaller at bottom => better is bottom-right

    def sx(mb_s):
        return px0 + (log10(mb_s) - x_min) / (x_max - x_min) * (px1 - px0)

    def sy(mb):
        return py1 - (mb - y_min) / (y_max - y_min) * (py1 - py0)

    # Quiet horizontal hairlines only (no vertical cage)
    for yv in (150, 200, 300, 400, 500):
        yy = sy(yv)
        lines.append(L(px0, yy, px1, yy, "gline"))
        lbl = f"{yv} MB" if yv == 500 else f"{yv}"
        lines.append(T(px0 - 12, yy + 4.5, lbl, "haxis", "end"))

    # Clean bottom baseline + subtle log-scale ticks
    lines.append(L(px0, py1, px1, py1, "axis-line"))
    for xv, xlbl in [(10, "10"), (25, "25"), (50, "50"), (100, "100"), (250, "250"),
                     (500, "500"), (1000, "1,000"), (2000, "2,000"), (4000, "4,000")]:
        xx = sx(xv)
        lines.append(L(xx, py1, xx, py1 + 5, "axis-line"))
        lines.append(T(xx, py1 + 21, xlbl, "haxis", "middle"))

    lines.append(T((px0 + px1) / 2, py1 + 45, "CLI compression speed (MB/s, log scale)", "haxis", "middle"))
    lines.append(T(px1, py1 - 12, "Smaller & faster ↘", "hcure", "end"))

    # Competitors (verified spacing in both themes)
    peers = [
        ("7z -mx=9", bwt_wiki["7z-mx9-lzma2"]["encode_mb_s"], bwt_wiki["7z-mx9-lzma2"]["compressed_bytes"] / 1e6, "triangle", "pt-slow", 0, -14, "start"),
        ("zstd -19 -T0", bwt_wiki["zstd-19-mt"]["encode_mb_s"], bwt_wiki["zstd-19-mt"]["compressed_bytes"] / 1e6, "square", "pt-zstd", 0, 22, "middle"),
        ("xz -6 -T0", bwt_wiki["xz-6-mt"]["encode_mb_s"], bwt_wiki["xz-6-mt"]["compressed_bytes"] / 1e6, "triangle", "pt-slow", 12, 4, "start"),
        ("gzip -6", wiki["gzip"]["encode_mb_s"], wiki["gzip"]["compressed_bytes"] / 1e6, "square", "pt-slow", 12, 4, "start"),
        ("bzip3 -b 256", bwt_wiki["bzip3-b256-mt"]["encode_mb_s"], bwt_wiki["bzip3-b256-mt"]["compressed_bytes"] / 1e6, "diamond", "pt-bwt", -13, 4, "end"),
        ("bsc -G (GPU)", bwt_wiki["bsc-b128-e2-gpu"]["encode_mb_s"], bwt_wiki["bsc-b128-e2-gpu"]["compressed_bytes"] / 1e6, "diamond", "pt-bwt", 13, 4, "start"),
        ("zstd -3 -T0", wiki["zstd3"]["encode_mb_s"], wiki["zstd3"]["compressed_bytes"] / 1e6, "square", "pt-zstd", 0, -14, "middle"),
        ("lz4 -1", wiki["lz4"]["encode_mb_s"], wiki["lz4"]["compressed_bytes"] / 1e6, "diamond", "pt-lz4", -13, 4, "end"),
    ]
    for label, sp, sz, shape, cls, dx, dy, align in peers:
        cx, cy = sx(sp), sy(sz)
        lines.append(marker(cx, cy, shape, cls, 5.5))
        lines.append(T(cx + dx, cy + dy, label, "hanno-peer", align))

    # Fulgur High (CPU, auto) — clean hollow ring with label to its left (open whitespace)
    fg_cpu = wiki["cpu-high"]
    cx_cpu, cy_cpu = sx(fg_cpu["encode_mb_s"]), sy(fg_cpu["compressed_bytes"] / 1e6)
    lines.append(marker(cx_cpu, cy_cpu, "circle", "halo-cpu", 6.2))
    lines.append(T(cx_cpu - 14, cy_cpu - 3, "Fulgur High (CPU, auto)", "hanno-peer", "end"))
    lines.append(T(cx_cpu - 14, cy_cpu + 14, f'{fg_cpu["compressed_bytes"]/1e6:.0f} MB · {fg_cpu["encode_mb_s"]:.0f} MB/s', "hanno-sub", "end"))

    # Fulgur Extreme (CUDA)
    fg_ext = bwt_wiki["fulgur-extreme-cuda"]
    fg_ext_g = bwt_wiki["fulgur-extreme-cuda-gpudec"]
    ex, ey = sx(fg_ext["encode_mb_s"]), sy(fg_ext["compressed_bytes"] / 1e6)
    lines.append(L(ex, ey - 10, ex, ey - 28, "stem"))
    lines.append(marker(ex, ey, "circle", "halo-v", 8.0))
    lines.append(T(ex, ey - 65, "Fulgur Extreme (CUDA)", "hanno-v", "middle"))
    lines.append(T(ex, ey - 48, f'{fg_ext["compressed_bytes"]/1e6:.1f} MB · {fg_ext["encode_mb_s"]:.0f} MB/s', "hanno-sub", "middle"))
    lines.append(T(ex, ey - 32, f'{fg_ext_g["decode_s"]:.1f} s GPU / {fg_ext["decode_s"]:.1f} s CPU restore', "hanno-c", "middle"))

    # Fulgur High (cold auto)
    fg_cold = wiki[HIGH]
    cx_c, cy_c = sx(fg_cold["encode_mb_s"]), sy(fg_cold["compressed_bytes"] / 1e6)
    lines.append(L(cx_c, cy_c + 9, cx_c, cy_c + 24, "stem"))
    lines.append(marker(cx_c, cy_c, "circle", "halo-fg", 6.8))
    lines.append(T(cx_c, cy_c + 40, "Fulgur High (cold auto)", "hanno-sm", "middle"))
    lines.append(T(cx_c, cy_c + 57, f'{fg_cold["compressed_bytes"]/1e6:.0f} MB · {fg_cold["encode_mb_s"]/1000:.2f} GB/s', "hanno-sub", "middle"))

    # Fulgur High (warm session) — flagship anchor with right-aligned callout clear of peers
    wx, wy = sx(warm_enwik9["encode_mb_s"]), sy(warm_enwik9["compressed_bytes"] / 1e6)
    lines.append(L(wx, wy - 10, wx, wy - 76, "stem"))
    lines.append(marker(wx, wy, "circle", "halo-fg", 8.5))
    lines.append(T(px1, wy - 116, "Fulgur High (warm session)", "hanno", "end"))
    lines.append(T(px1, wy - 99, f'{warm_enwik9["compressed_bytes"]/1e6:.0f} MB · {warm_enwik9["encode_mb_s"]/1000:.2f} GB/s', "hanno-sub", "end"))
    lines.append(T(px1, wy - 82, f'{warm_enwik9["decode_cpu_mb_s"]/1000:.2f} GB/s CPU restore', "hanno-c", "end"))

    lines += hero_footer(
        W, H - 14,
        "Auto-threaded CPU tools (-T0 / default MT on 16C/32T host); bzip3 -j 32; gzip is 1T. Everyday: median of 3 (warm: 2); archival: 1 run.",
    )
    write_chart("frontier", W, H, title, subtitle, lines)


# ---------------------------------------------------------------------------
# Hero Chart 2: Everyday CLI on 18 Real-World Production Files (10.37 GB)
# ---------------------------------------------------------------------------
def draw_cli_hero(work_count, raw_bytes, a, b):
    W, H = 880, 456
    raw_gb = raw_bytes / 1e9
    title = f"Everyday CLI across {work_count} production files ({raw_gb:.2f} GB)"
    subtitle = "Fresh CLI per file on tmpfs · Ryzen 9 5900XT (16C/32T) + RTX 4070 Ti SUPER · plain CPU restore"
    lines = hero_header(W, title, subtitle)

    rows = [
        ("Fulgur Fast (warm)", "warm session · auto", b["auto-fast"], "gpu"),
        ("Fulgur High (warm)", "warm session · auto (default)", b[HIGH], "gpu"),
        ("Fulgur High (cold)", "cold start · auto", a[HIGH], "gpu"),
        ("Fulgur High (CPU)", "CPU · auto threads", a["cpu-high"], "cpu"),
        ("zstd -3 -T0", "CPU · auto (-T0)", a[ZSTD], "peer"),
        ("lz4 -1 -T0", "CPU · auto (-T0)", a[LZ4], "peer"),
    ]
    z3_bytes = a[ZSTD].size

    bx0, bx1 = 224, 616
    lines += [
        T(bx0, 106, "Throughput (GB/s)", "hcol"),
        R(bx0 + 132, 97, 11, 9, "bar-fg", rx=2.5),
        T(bx0 + 148, 106, "Encode", "hmeta"),
        R(bx0 + 206, 99, 11, 6, "bar-cyan", rx=2),
        T(bx0 + 222, 106, "CPU restore", "hmeta"),
        T(W - 24, 106, "Archive size · vs zstd -3", "hcol", "end"),
        R(24, 115, W - 48, 1, "rule"),
    ]

    max_gbs = 4.3
    grid_top, grid_bot = 118, 404
    for gv in (0, 1, 2, 3, 4):
        gx = bx0 + (gv / max_gbs) * (bx1 - bx0)
        lines.append(L(gx, grid_top, gx, grid_bot, "axis-line" if gv == 0 else "gline-m"))
        lines.append(T(gx, grid_bot + 16, f"{gv} GB/s" if gv == 4 else f"{gv}", "haxis", "middle"))

    y = 144
    for idx, (name, sub, res, kind) in enumerate(rows):
        if idx == 4:
            lines.append(R(24, y - 22, W - 48, 1, "rule"))
            y += 8
        enc_gb = res.enc.value / 1000.0
        dec_gb = res.dec.value / 1000.0
        sz_gb = res.size / 1e9
        delta_mb = (res.size - z3_bytes) / 1e6
        hi = kind in ("gpu", "cpu")
        enc_bar = "bar-fg" if kind == "gpu" else ("bar-cpu" if kind == "cpu" else "bar-peer")
        dec_bar = "bar-cyan" if hi else "bar-peer-sub"

        lines.append(T(24, y, name, "hlbl-hi" if hi else "hlbl"))
        lines.append(T(24, y + 17, sub, "hmeta"))

        ew = (enc_gb / max_gbs) * (bx1 - bx0)
        dw = (dec_gb / max_gbs) * (bx1 - bx0)
        lines.append(R(bx0, y - 13, ew, 13, enc_bar, rx=3))
        lines.append(T(bx0 + ew + 8, y - 1, f"{enc_gb:.2f}", "hval-hi" if hi else "hval"))
        lines.append(R(bx0, y + 4, dw, 6.5, dec_bar, rx=2))
        lines.append(T(bx0 + dw + 8, y + 12, f"{dec_gb:.2f}", "hval-c" if hi else "hmeta"))

        if abs(delta_mb) < 1:
            dtxt, dcls = "baseline", "hmeta"
        elif delta_mb < 0:
            dtxt, dcls = f"−{abs(delta_mb):.0f} MB", ("hval-hi" if hi else "hmeta")
        else:
            dtxt = f"+{delta_mb/1000:.2f} GB" if delta_mb >= 1000 else f"+{delta_mb:.0f} MB"
            dcls = "hmeta"
        lines.append(T(W - 24, y, f"{sz_gb:.2f} GB ({res.stored:.1f}%)", "hval-hi" if hi else "hval", "end"))
        lines.append(T(W - 24, y + 17, dtxt, dcls, "end"))
        y += 45

    lines += hero_footer(W, H - 14, "2 rotated rounds on tmpfs · source trees, ML weights, logs, telemetry, Parquet, Wikipedia · bars start at zero.")
    write_chart("cli-hero", W, H, title, subtitle, lines)


# ---------------------------------------------------------------------------
# Hero Chart 3: Batched CUDA Device Memory vs. nvCOMP 6.1 (clean, full width)
# ---------------------------------------------------------------------------
def draw_gpu_sdk(batch_data):
    W = 880
    summary = batch_data["summary"]
    total_mb = summary["65536"]["fulgur-lz-batch"]["input_bytes"] / 1e6
    title = "CUDA Device SDK (VRAM-resident) vs. nvCOMP 6.1"
    subtitle = f"In-process batched VRAM API (not CLI) · {total_mb:.0f} MB in VRAM · Fulgur LZ uses 0 B temp workspace"
    lines = hero_header(W, title, subtitle)

    brows = [
        ("fulgur-lz-batch", "Fulgur LZ"),
        ("nvcomp-lz4-batch", "nvCOMP 6.1 LZ4"),
        ("nvcomp-snappy-batch", "nvCOMP 6.1 Snappy"),
        ("nvcomp-zstd-batch", "nvCOMP 6.1 Zstd"),
    ]

    ex0, ew_max = 204, 210
    dx0, dw_max = 508, 210
    y = 108
    for idx, (cs, clbl) in enumerate([("65536", "64 KiB chunks"), ("262144", "256 KiB chunks")]):
        tbl = summary[cs]
        max_e = max(tbl[k]["encode_gb_s"] for k, _ in brows)
        max_d = max(tbl[k]["decode_gb_s"] for k, _ in brows)
        if idx > 0:
            lines.append(R(24, y - 14, W - 48, 1, "rule"))
            y += 10
        lines += [
            T(24, y, clbl, "hsec"),
            T(ex0, y, "Encode (GB/s)", "hcol"),
            T(dx0, y, "Decode (GB/s)", "hcol"),
            T(W - 24, y, "Stored", "hcol", "end"),
        ]
        y += 28
        for k, label in brows:
            v = tbl[k]
            fg = k.startswith("fulgur")
            lines.append(T(24, y, label, "hlbl-hi" if fg else "hlbl"))
            ew = ew_max * v["encode_gb_s"] / max_e
            dw = dw_max * v["decode_gb_s"] / max_d
            lines.append(R(ex0, y - 11, ew_max, 11, "track", rx=3))
            lines.append(R(ex0, y - 11, ew, 11, "bar-fg" if fg else "bar-peer", rx=3))
            lines.append(T(ex0 + ew_max + 10, y, f'{v["encode_gb_s"]:.1f}', "hval-hi" if fg else "hval"))

            lines.append(R(dx0, y - 11, dw_max, 11, "track", rx=3))
            lines.append(R(dx0, y - 11, dw, 11, "bar-cyan" if fg else "bar-peer", rx=3))
            lines.append(T(dx0 + dw_max + 10, y, f'{v["decode_gb_s"]:.1f}', "hval-hi" if fg else "hval"))

            lines.append(T(W - 24, y, f'{v["stored_pct"]:.1f}%', "hval-hi" if fg else "hmeta", "end"))
            y += 31
        y += 16

    H = y + 26
    lines += hero_footer(
        W, H - 14,
        "RTX 4070 Ti SUPER · 5 warm VRAM repeats · byte-verified warmup · CPU-decodable .fg chunks. Snappy omits checksums. Independent scales per column.",
    )
    write_chart("gpu-sdk", W, H, title, subtitle, lines)


# ---------------------------------------------------------------------------
# Detailed Evidence Charts (docs/performance.md) — unified visual language
# ---------------------------------------------------------------------------
def draw_enwik9(data, wiki, bwt, warm_enwik9):
    W = 960
    repeated = [(HIGH, "Fulgur High (cold auto)"), ("cpu-high", "Fulgur High (CPU, auto)"),
                ("zstd3", "zstd -3 -T0"), ("lz4", "lz4 -1")]
    n = wiki[HIGH]["runs"]
    require(n > 1 and all(wiki[k]["runs"] == n for k, _ in repeated), "Check text trial counts")
    bwt_wiki = next(f for f in bwt["files"] if f["file"] == "enwik9")["codecs"]
    archival = [
        ("Fulgur Extreme (CUDA)", bwt_wiki["fulgur-extreme-cuda"]),
        ("bzip3 -b 256 -j 32", bwt_wiki["bzip3-b256-mt"]),
        ("bsc -b128 -e2 -G (GPU)", bwt_wiki["bsc-b128-e2-gpu"]),
        ("xz -6 -T0", bwt_wiki["xz-6-mt"]),
        ("zstd -19 -T0", bwt_wiki["zstd-19-mt"]),
    ]
    require(all(c["verified"] for _, c in archival), "Archival enwik9 trials must be verified")
    title = f'{data["dataset"]} ({data["raw_bytes"] / 1e9:.2f} GB) · Everyday and archival comparison'
    desc = f"Verified on tmpfs (Ryzen 9 5900XT + RTX 4070 Ti SUPER). Everyday medians of {n} (warm: 2); archival 1 run each. Bars start at zero."
    lines = header(W, "LARGE TEXT COMPRESSION BENCHMARK", title, desc)
    lines += [
        T(28, 114, "EVERYDAY  ·  MEDIAN OF 2–3 RUNS", "sec"),
        T(280, 114, "ARCHIVE SIZE", "sec"),
        T(748, 114, "ENCODE", "sec", "end"),
        T(932, 114, "CPU RESTORE", "sec", "end"),
        R(28, 123, W - 56, 1, "rule"),
    ]
    everyday = [
        ("Fulgur High (warm session)", warm_enwik9["compressed_bytes"], warm_enwik9["encode_s"],
         warm_enwik9["encode_mb_s"], warm_enwik9["decode_cpu_s"], warm_enwik9["decode_cpu_mb_s"]),
    ] + [
        (label, wiki[k]["compressed_bytes"], wiki[k]["encode_s"], wiki[k]["encode_mb_s"],
         wiki[k]["decode_s"], wiki[k]["decode_mb_s"])
        for k, label in repeated
    ]
    max_bytes = max(max(row[1] for row in everyday), max(c["compressed_bytes"] for _, c in archival))
    scale = 240 / max_bytes
    y = 152
    for label, cbytes, enc_s, enc_mb, dec_s, dec_mb in everyday:
        fg = label.startswith("Fulgur")
        is_cpu = "(CPU" in label
        bar_cls = "bar-cpu" if is_cpu else ("bar-fg" if fg else "bar-peer")
        lines += [
            T(28, y, label, "lbl-hi" if fg else "lbl"),
            R(280, y - 12, 240, 12, "track", rx=3),
            R(280, y - 12, cbytes * scale, 12, bar_cls, rx=3),
            T(604, y, f"{cbytes/1e6:.1f} MB", "val-hi" if fg else "lbl", "end"),
            T(748, y, f"{enc_s:.3f} s", "val", "end"),
            T(748, y + 16, f"{enc_mb:,.0f} MB/s", "note", "end"),
            T(932, y, f"{dec_s:.3f} s", "val", "end"),
            T(932, y + 16, f"{dec_mb:,.0f} MB/s", "note", "end"),
        ]
        y += 46
    lines += [
        R(28, y - 16, W - 56, 1, "rule"),
        T(28, y + 8, "ARCHIVAL DENSITY (BWT & LZMA2)  ·  1 RUN EACH", "sec"),
        T(932, y + 8, "Auto-threaded CPU (-T0 / -j 32 on 16C/32T host)", "note", "end"),
    ]
    y += 38
    for label, c in archival:
        fg = label.startswith("Fulgur")
        lines += [
            T(28, y, label, "lbl-v" if fg else "lbl"),
            R(280, y - 12, 240, 12, "track", rx=3),
            R(280, y - 12, c["compressed_bytes"] * scale, 12, "bar-v" if fg else "bar-peer", rx=3),
            T(604, y, f'{c["compressed_bytes"]/1e6:.1f} MB', "val-v" if fg else "lbl", "end"),
            T(748, y, f'{c["encode_s"]:.2f} s', "val", "end"),
            T(748, y + 16, f'{c["encode_mb_s"]:,.0f} MB/s', "note", "end"),
            T(932, y, f'{c["decode_s"]:.2f} s', "val", "end"),
            T(932, y + 16, f'{c["decode_mb_s"]:,.0f} MB/s', "note", "end"),
        ]
        y += 46
    lines += footer(W, y + 14, "All Fulgur restores run on the portable CPU-only build.", "v010-ltcb.json · v010-workloads-2026-resident.json · v010-bwt-compare.json")
    write_chart("enwik9", W, y + 32, title, desc, lines)


def draw_bwt(bwt):
    require(not bwt.get("contaminated", True), "BWT report must be uncontaminated")
    W = 1000
    agg = bwt["aggregate"]
    total_raw = sum(f["raw_bytes"] for f in bwt["files"])
    require(total_raw == bwt["total_raw_bytes"], "BWT total_raw_bytes mismatch")
    total_gb = total_raw / 1e9
    selected = [
        ("fulgur-extreme-cuda", "Fulgur Extreme (CPU restore)"),
        ("fulgur-extreme-cuda-gpudec", "Fulgur Extreme (GPU restore)"),
        ("bzip3-b256-mt", "bzip3 -b 256 -j 32"),
        ("bsc-b128-e2-gpu", "bsc -b128 -e2 -G (GPU)"),
        ("xz-9e-mt", "xz -9e -T0"),
        ("bzip3-b64-mt", "bzip3 -b 64 -j 32"),
        ("7z-mx9-lzma2", "7z -mx=9 LZMA2"),
        ("zstd-22-mt", "zstd --ultra -22 -T0"),
        ("xz-6-mt", "xz -6 -T0"),
        ("zstd-19-mt", "zstd -19 -T0"),
    ]
    for key, _ in selected:
        require(all(f["codecs"][key]["verified"] for f in bwt["files"]), f"Unverified BWT row for {key}")
        comp_sum = sum(f["codecs"][key]["compressed_bytes"] for f in bwt["files"])
        require(comp_sum == agg[key]["compressed_bytes"], f"BWT aggregate size mismatch for {key}")
    title = f"Archival BWT & LZMA2 · 4 real-world files ({total_gb:.2f} GB)"
    desc = "enwik9 (1.00 GB), HDFS.log (1.58 GB), linux-6.12.tar (1.55 GB), ghcn-2020.csv (1.33 GB) · SHA-256 verified"
    lines = header(W, "ARCHIVAL COMPRESSION", title, desc)
    lines += [
        T(28, 114, "ENCODER", "sec"),
        T(544, 114, "TOTAL SIZE (5.46 GB IN)", "sec", "end"),
        T(758, 114, "ENCODE · MB/s", "sec", "end"),
        T(972, 114, "RESTORE · MB/s", "sec", "end"),
        R(28, 123, W - 56, 1, "rule"),
    ]
    max_sz = max(agg[k]["compressed_bytes"] for k, _ in selected)
    max_enc = max(agg[k]["encode_mb_s"] for k, _ in selected)
    max_dec = max(agg[k]["decode_mb_s"] for k, _ in selected)
    y = 152
    for key, label in selected:
        a = agg[key]
        fg = key.startswith("fulgur")
        cls = "bar-v" if fg else "bar-peer"
        dec_cls = "bar-cyan" if key == "fulgur-extreme-cuda-gpudec" else cls
        lines += [
            T(28, y, label, "lbl-v" if fg else "lbl"),
            R(266, y - 10, 100, 9, "track", rx=2.5),
            R(266, y - 10, 100 * a["compressed_bytes"] / max_sz, 9, cls, rx=2.5),
            T(544, y, f'{a["compressed_bytes"]/1e6:.1f} MB ({100.0*a["compressed_bytes"]/total_raw:.2f}%)', "val-v" if fg else "lbl", "end"),
            R(584, y - 10, 96, 9, "track", rx=2.5),
            R(584, y - 10, 96 * a["encode_mb_s"] / max_enc, 9, cls, rx=2.5),
            T(758, y, f'{a["encode_mb_s"]:,.0f}', "val", "end"),
            R(794, y - 10, 96, 9, "track", rx=2.5),
            R(794, y - 10, 96 * a["decode_mb_s"] / max_dec, 9, dec_cls, rx=2.5),
            T(972, y, f'{a["decode_mb_s"]:,.0f}', "val", "end"),
        ]
        y += 33
    y += 12
    lines += [
        R(28, y - 14, W - 56, 1, "rule"),
        T(28, y + 8, "PER-FILE ARCHIVE SIZE (MB · SMALLER IS BETTER)", "sec"),
        T(520, y + 8, "enwik9", "sec", "end"),
        T(670, y + 8, "HDFS.log", "sec", "end"),
        T(822, y + 8, "linux-6.12", "sec", "end"),
        T(972, y + 8, "ghcn-2020.csv", "sec", "end"),
    ]
    y += 36
    by_file = {f["file"]: f["codecs"] for f in bwt["files"]}
    for key, label in [
        ("fulgur-extreme-cuda", "Fulgur Extreme (CUDA)"),
        ("bzip3-b256-mt", "bzip3 -b 256 -j 32"),
        ("bsc-b128-e2-gpu", "bsc -b128 -e2 -G (GPU)"),
        ("xz-9e-mt", "xz -9e -T0"),
        ("7z-mx9-lzma2", "7z -mx=9 LZMA2"),
        ("zstd-22-mt", "zstd --ultra -22 -T0"),
    ]:
        fg = key.startswith("fulgur")
        lines.append(T(28, y, label, "lbl-v" if fg else "lbl"))
        for x, fname in [(520, "enwik9"), (670, "HDFS.log"), (822, "linux-6.12.tar"), (972, "ghcn-2020.csv")]:
            c = by_file[fname][key]
            best = min(by_file[fname][k]["compressed_bytes"] for k, _ in selected)
            is_best = c["compressed_bytes"] == best
            cell_cls = "val-v" if (is_best and fg) else ("val" if is_best else "subval")
            lines.append(T(x, y, f'{c["compressed_bytes"]/1e6:.1f} MB', cell_cls, "end"))
        y += 28
    ext_tot = agg["fulgur-extreme-cuda"]["compressed_bytes"]
    bz3_tot = agg["bzip3-b256-mt"]["compressed_bytes"]
    xz9_tot = agg["xz-9e-mt"]["compressed_bytes"]
    lines += footer(
        W, y + 18,
        f"Extreme leads total (−{(bz3_tot-ext_tot)/1e6:.1f} MB vs bzip3, −{(xz9_tot-ext_tot)/1e6:.1f} MB vs xz -9e). "
        "xz -9e wins linux-6.12; bsc -G encodes faster; xz/zstd restore faster.",
        "v010-bwt-compare.json",
    )
    write_chart("bwt", W, y + 36, title, desc, lines)


def draw_silesia(silesia):
    require(not silesia.get("contaminated", True), "Silesia report must be uncontaminated")
    W = 1000
    agg = silesia["aggregate"]
    total_raw = sum(f["raw_bytes"] for f in silesia["files"])
    require(total_raw == silesia["total_raw_bytes"] and len(silesia["files"]) == 12, "Silesia corpus mismatch")
    selected = [
        ("fulgur-extreme-cuda", "Fulgur Extreme (CUDA, cold)"),
        ("bzip3-b64-mt", "bzip3 -b 64 -j 32"),
        ("bsc-b64-e2-cpu", "bsc -b64 -e2 (CPU)"),
        ("bsc-b64-e2-gpu", "bsc -b64 -e2 -G (GPU)"),
        ("xz-9e-mt", "xz -9e -T0"),
        ("7z-mx9-lzma2", "7z -mx=9 LZMA2"),
        ("xz-6-mt", "xz -6 -T0"),
        ("zstd-22-mt", "zstd --ultra -22 -T0"),
        ("zstd-19-mt", "zstd -19 -T0"),
        ("fulgur-high-cuda", "Fulgur High (CUDA, cold)"),
        ("zstd-3-mt", "zstd -3 -T0"),
        ("lz4-1", "lz4 -1"),
    ]
    for key, _ in selected:
        require(all(f["codecs"][key]["verified"] for f in silesia["files"]), f"Unverified Silesia row for {key}")
        comp_sum = sum(f["codecs"][key]["compressed_bytes"] for f in silesia["files"])
        require(comp_sum == agg[key]["compressed_bytes"], f"Silesia aggregate size mismatch for {key}")
    title = f"Silesia Corpus (12 canonical files · {total_raw/1e6:.1f} MB)"
    desc = "Fresh cold CLI processes per file on tmpfs (--no-gpu-session for Fulgur) · CPU restore · SHA-256 verified"
    lines = header(W, "STANDARD CORPUS BENCHMARK", title, desc)
    lines += [
        T(28, 114, "ENCODER", "sec"),
        T(544, 114, "TOTAL SIZE (211.9 MB IN)", "sec", "end"),
        T(758, 114, "ENCODE · s", "sec", "end"),
        T(972, 114, "CPU RESTORE · s", "sec", "end"),
        R(28, 123, W - 56, 1, "rule"),
    ]
    max_sz = max(agg[k]["compressed_bytes"] for k, _ in selected)
    y = 152
    for key, label in selected:
        a = agg[key]
        is_ext = key == "fulgur-extreme-cuda"
        is_hi = key == "fulgur-high-cuda"
        lbl_cls = "lbl-v" if is_ext else ("lbl-hi" if is_hi else "lbl")
        bar_cls = "bar-v" if is_ext else ("bar-fg" if is_hi else "bar-peer")
        val_cls = "val-v" if is_ext else ("val-hi" if is_hi else "lbl")
        lines += [
            T(28, y, label, lbl_cls),
            R(266, y - 10, 110, 9, "track", rx=2.5),
            R(266, y - 10, 110 * a["compressed_bytes"] / max_sz, 9, bar_cls, rx=2.5),
            T(544, y, f'{a["compressed_bytes"]/1e6:.2f} MB ({100.0*a["compressed_bytes"]/total_raw:.2f}%)', val_cls, "end"),
            T(758, y, f'{a["encode_s"]:.2f} s', "val", "end"),
            T(972, y, f'{a["decode_s"]:.2f} s', "val", "end"),
        ]
        y += 32
    ext_mb = agg["fulgur-extreme-cuda"]["compressed_bytes"] / 1e6
    lines += footer(
        W, y + 14,
        f"Extreme leads total ({ext_mb:.2f} MB), ooffice & xml; 7z/xz win mozilla/sao/samba; bzip3/bsc win text/x-ray/mr.",
        "v010-silesia.json",
    )
    write_chart("silesia", W, y + 32, title, desc, lines)


def draw_cuda_batch(batch_data):
    W = 1000
    require(len(batch_data.get("results", [])) == 72 and all(r.get("verified") for r in batch_data["results"]),
            "Incomplete or unverified CUDA batch results")
    summary = batch_data["summary"]
    total_mb = summary["65536"]["fulgur-lz-batch"]["input_bytes"] / 1e6
    title = "Batched CUDA Device API vs. nvCOMP 6.1 · 64 KiB & 256 KiB chunks"
    desc = f"{total_mb:.0f} MB across 6 real-world files in VRAM · zero host payload copy · 0 B temp VRAM for Fulgur LZ · 5 repeats · warmup verified"
    lines = header(W, "BATCHED DEVICE MEMORY", title, desc)
    y = 114
    for cs_str, chunk_label in [("65536", "64 KiB CHUNKS (1,024 / 64 MiB)"), ("262144", "256 KiB CHUNKS (256 / 64 MiB)")]:
        tbl = summary[cs_str]
        rows = [
            ("fulgur-lz-batch", "Fulgur LZ Batch (0 B temp VRAM)"),
            ("nvcomp-lz4-batch", "nvCOMP 6.1 LZ4 Batch"),
            ("nvcomp-snappy-batch", "nvCOMP 6.1 Snappy Batch"),
            ("nvcomp-zstd-batch", "nvCOMP 6.1 Zstd Batch"),
        ]
        lines += [
            T(28, y, chunk_label, "sec"),
            T(548, y, "ENCODE · GB/s", "sec", "end"),
            T(818, y, "DECODE · GB/s", "sec", "end"),
            T(972, y, "STORED", "sec", "end"),
            R(28, y + 9, W - 56, 1, "rule"),
        ]
        max_enc = max(tbl[k]["encode_gb_s"] for k, _ in rows)
        max_dec = max(tbl[k]["decode_gb_s"] for k, _ in rows)
        y += 38
        for k, label in rows:
            v = tbl[k]
            fg = k.startswith("fulgur")
            lines += [
                T(28, y, label, "lbl-hi" if fg else "lbl"),
                R(348, y - 10, 120, 9, "track", rx=2.5),
                R(348, y - 10, 120 * v["encode_gb_s"] / max_enc, 9, "bar-fg" if fg else "bar-peer", rx=2.5),
                T(548, y, f'{v["encode_gb_s"]:.2f}', "val-hi" if fg else "val", "end"),
                R(604, y - 10, 132, 9, "track", rx=2.5),
                R(604, y - 10, 132 * v["decode_gb_s"] / max_dec, 9, "bar-cyan" if fg else "bar-peer", rx=2.5),
                T(818, y, f'{v["decode_gb_s"]:.2f}', "val-hi" if fg else "val", "end"),
                T(972, y, f'{v["stored_pct"]:.2f}%', "val-hi" if fg else "lbl", "end"),
            ]
            y += 34
        y += 18
    t16 = summary["16384"]
    fg16, lz16 = t16["fulgur-lz-batch"], t16["nvcomp-lz4-batch"]
    lines += footer(
        W, y + 4,
        f'Standalone Adler-32 verified .fg chunks (CPU-decodable). 16 KiB: {fg16["encode_gb_s"]:.2f} / {fg16["decode_gb_s"]:.2f} GB/s ({fg16["stored_pct"]:.2f}% vs LZ4 {lz16["stored_pct"]:.2f}%).',
        "v010-cuda-batch.json",
    )
    write_chart("batch", W, y + 24, title, desc, lines)


def table_section(lines, W, top, title, subtitle, rows, restore, unit, compact=False):
    lines += [T(28, top, title, "title"), T(28, top + 21, subtitle, "subtitle")]
    y = top + 52
    for x, label in [(28, "ENCODER"), (512, f"ENCODE · {unit}"), (782, f"{restore} · {unit}"), (W - 28, "STORED")]:
        lines.append(T(x, y, label, "sec", "start" if x == 28 else "end"))
    lines.append(R(28, y + 9, W - 56, 1, "rule"))
    fmt = ",.0f" if unit == "MB/s" else ".2f"
    y += 37
    max_enc = max(v.enc.value for _, v in rows)
    max_dec = max(v.dec.value for _, v in rows)
    for label, r in rows:
        fg = label.startswith("Fulgur")
        lines.append(T(28, y, label, "lbl-hi" if fg else "lbl"))
        for end, value, peak, bcls in [
            (512, r.enc, max_enc, "bar-fg" if fg else "bar-peer"),
            (782, r.dec, max_dec, "bar-cyan" if fg else "bar-peer"),
            (W - 28, None, 100, "bar-fg" if fg else "bar-peer"),
        ]:
            number = value.value if value else r.stored
            bw = 136 if value else 76
            x = end - bw - 78
            lines += [
                R(x, y - 10, bw, 8.5, "track", rx=2.5),
                R(x, y - 10, bw * number / peak, 8.5, bcls, rx=2.5),
                T(end, y, f"{number:{fmt}}" if value else (f"{number:.1f}%" if compact else f"{number:.2f}%"),
                  "val-hi" if fg else "val", "end"),
            ]
            if value and not compact:
                lines.append(T(end, y + 16, f"{value.low:{fmt}}–{value.high:{fmt}}", "note", "end"))
        y += 33 if compact else 49
    return y


def draw_deltas(stem, members, sizes, by_category):
    W = 1000
    cold, warm, peer = sizes
    groups = {}
    for name, (_, category) in members.items():
        groups.setdefault(category if by_category else name, []).append(name)
    kicker = "MULTI-CATEGORY SIZE COMPARISON" if by_category else "PER-FILE SIZE COMPARISON"
    title = "Fulgur High vs. zstd -3 -T0 · " + (
        f"{len(groups)} categories (33 files)" if by_category else f"{len(groups)} production files"
    )
    desc = "CLI archive bytes relative to zstd -3 -T0. Left (indigo) is smaller; neutral gray indicates parity within 0.5%."
    lines = header(W, kicker, title, desc)
    lines.append(T(28, 114, "CATEGORY" if by_category else "FILE", "sec"))
    deltas = []
    for name, files in groups.items():
        baseline = sum(peer[f] for f in files)
        deltas.append((name, *(100 * (sum(s[f] for f in files) / baseline - 1) for s in (cold, warm))))
    scale = 94 / max(abs(v) for _, a, b in deltas for v in (a, b))
    for x, label in [(512, "COLD AUTO"), (812, "WARM SESSION")]:
        lines += [T(x, 114, label, "sec", "middle"), R(x, 125, 1, len(groups) * 31, "rule")]
    y = 146
    for name, a, b in sorted(deltas, key=lambda row: row[2]):
        label = name.replace("_", " ").capitalize() if by_category else name
        lines.append(T(28, y, label, "lbl" if by_category else "subval"))
        for x, v in [(512, a), (812, b)]:
            color = "bar-peer" if abs(v) <= 0.5 else ("bar-fg" if v < 0 else "bar-loss")
            lines += [
                R(x + min(v, 0) * scale, y - 10, abs(v) * scale, 10, color, rx=2),
                T(x + 162, y, f"{v:+.2f}%", "subval", "end"),
            ]
        y += 31
    lines += footer(W, y + 16, "Fresh CLI per file · tmpfs outputs · largest complete round per configuration.",
                    "v010-holdout-*.json" if by_category else "v010-workloads-2026*.json")
    write_chart(stem, W, y + 34, title, desc, lines)


def main():
    data, wiki = wikipedia()
    bwt = load("bwt-compare")
    daemonless = load("daemonless")
    cuda_batch = load("cuda-batch")
    work_res = load("workloads-2026-resident")
    we = next(f for f in work_res["files"] if f["file"] == "enwik9" and f["codec"] == "cuda-high")
    warm_enwik9 = {
        "compressed_bytes": we["output"],
        "encode_s": we["compress_s"],
        "encode_mb_s": we["input"] / 1e6 / we["compress_s"],
        "decode_cpu_s": we["decompress_s"],
        "decode_cpu_mb_s": we["input"] / 1e6 / we["decompress_s"],
    }
    hold, n, cli_rows, sizes, hold_a, hold_b = corpus_pair(
        "holdout-cli", "holdout-resident", "real-general-v2-holdout"
    )
    work, m, prod_rows, prod_sizes, work_a, work_b = corpus_pair(
        "workloads-2026", "workloads-2026-resident", "real-workloads-2026"
    )
    host_n, host = sdk(False)
    dev_n, device = sdk(True)

    # 3 flagship README charts
    draw_frontier(data, wiki, bwt, warm_enwik9)
    draw_cli_hero(len(work), sum(sz for sz, _ in work.values()), work_a, work_b)
    draw_gpu_sdk(cuda_batch)

    # Detailed docs/performance.md charts
    draw_enwik9(data, wiki, bwt, warm_enwik9)
    draw_bwt(bwt)
    draw_silesia(load("silesia"))
    draw_cuda_batch(cuda_batch)
    draw_deltas("holdout", hold, sizes, True)
    draw_deltas("workloads-2026", work, prod_sizes, False)

    W = 1000
    host_title = f"Host buffers · {host_n} files · {host[0][1].raw/1e9:.2f} GB"
    dev_title = f"Device buffers · {dev_n} samples · {device[0][1].raw/1e6:.0f} MB"
    cli_title = f"Single-file CLI · {len(hold)}-file multi-category suite"
    sections = [
        ("host", "WARM HOST SDK", host_title, "PCIe transfers and synchronization included · initialization excluded",
         host, "SDK RESTORE", "GB/s"),
        ("device", "RESIDENT VRAM", dev_title, "Ready VRAM buffers to synchronized completion · PCIe excluded",
         device, "GPU DECODE", "GB/s"),
        ("cli", "CLI THROUGHPUT", cli_title, f"One process per file · tmpfs outputs · {n} rounds · CPU restore",
         cli_rows, "CPU RESTORE", "MB/s"),
    ]
    overview = header(W, "PERFORMANCE OVERVIEW", "Fulgur 0.1.0 across host, VRAM, and CLI boundaries",
                      "Ryzen 9 5900XT + RTX 4070 Ti SUPER · CUDA 13.5 · byte-verified outputs · independent speed scales per section")
    top = 114
    for stem, kicker, title, desc, rows, restore, unit in sections:
        lines = header(W, kicker, title, desc)
        y = 114
        for x, label in [(28, "ENCODER"), (512, f"ENCODE · {unit}"), (782, f"{restore} · {unit}"), (W - 28, "STORED")]:
            lines.append(T(x, y, label, "sec", "start" if x == 28 else "end"))
        lines.append(R(28, y + 9, W - 56, 1, "rule"))
        fmt = ",.0f" if unit == "MB/s" else ".2f"
        y += 37
        max_enc = max(v.enc.value for _, v in rows)
        max_dec = max(v.dec.value for _, v in rows)
        for label, r in rows:
            fg = label.startswith("Fulgur")
            lines.append(T(28, y, label, "lbl-hi" if fg else "lbl"))
            for end, value, peak, bcls in [
                (512, r.enc, max_enc, "bar-fg" if fg else "bar-peer"),
                (782, r.dec, max_dec, "bar-cyan" if fg else "bar-peer"),
                (W - 28, None, 100, "bar-fg" if fg else "bar-peer"),
            ]:
                number = value.value if value else r.stored
                bw = 136 if value else 76
                x = end - bw - 78
                lines += [
                    R(x, y - 10, bw, 8.5, "track", rx=2.5),
                    R(x, y - 10, bw * number / peak, 8.5, bcls, rx=2.5),
                    T(end, y, f"{number:{fmt}}" if value else f"{number:.2f}%", "val-hi" if fg else "val", "end"),
                ]
                if value:
                    lines.append(T(end, y + 16, f"{value.low:{fmt}}–{value.high:{fmt}}", "note", "end"))
            y += 49
        note = {
            "host": "SDK CPU fallback on luxembourg-261210.osm.pbf · ranges across rotated runs",
            "device": "Ranges across warm iterations · first call excluded",
            "cli": "Largest complete archive total · ranges across complete rounds",
        }[stem]
        if stem == "cli":
            y = table_section(lines, W, y + 26, f"Single-file CLI · {len(work)} production files",
                              f"One process per file · tmpfs outputs · {m} rounds · CPU restore",
                              prod_rows, restore, unit)
        source_ref = {
            "host": "v010-warm-host.json",
            "device": "v010-resident.json",
            "cli": "v010-holdout-*.json · v010-workloads-2026*.json",
        }[stem]
        lines += footer(W, y + 16, note, source_ref)
        write_chart(stem, W, y + 34, title, desc, lines)

        selected = [row for row in rows if row[0] in {
            "Fulgur High", "Fulgur Fast", "Fulgur LZ", "nvCOMP LZ4", "nvCOMP GDeflate 1",
            "Fulgur Fast (warm session)", "Fulgur High (warm session)", "Fulgur High (cold auto)",
            "Fulgur High (CPU)", "zstd -3 -T0", "lz4 -1 -T0",
        }]
        top = table_section(overview, W, top, title, desc, selected, restore, unit, compact=True) + 26
    overview += footer(W, top + 2, "Independent speed scales per column and section · stored as a share of input.", "bench/public/v010-*.json")
    write_chart("overview", W, top + 22, "Fulgur performance", "Host, device and CLI measurements use different boundaries.", overview)

    # 6-command realistic workflow
    mixed = daemonless["mixed6"]
    require(all(m["verified"] for m in mixed["modes"].values()), "mixed6 must verify every peer")
    title = f'Realistic 6-command CLI workflow · {mixed["raw_bytes"]/1e6:.1f} MB'
    desc = "Fresh CLI invocations on tmpfs · median of 3 full sequences · outputs SHA-256 verified on final round"
    lines = header(W, "SESSION WORKFLOW", title, desc)
    lines += [
        T(28, 114, "MODE", "sec"),
        T(620, 114, "TOTAL TIME", "sec", "end"),
        T(810, 114, "THROUGHPUT", "sec", "end"),
        T(972, 114, "STORED", "sec", "end"),
        R(28, 123, W - 56, 1, "rule"),
    ]
    m_rows = [
        ("default-warm", "Fulgur High (warm session, zero flags)"),
        ("default-cold-to-warm", "Fulgur High (cold → warm, zero flags)"),
        ("lz4", "lz4 -1"),
        ("zstd3", "zstd -3 -T0"),
        ("optout-cold", "Fulgur High (--no-gpu-session)"),
    ]
    max_ms = max(mixed["modes"][k]["encode_ms"] for k, _ in m_rows)
    y = 154
    for key, label in m_rows:
        m_item = mixed["modes"][key]
        fg = label.startswith("Fulgur")
        lo, hi = min(m_item["trials_s"]) * 1000, max(m_item["trials_s"]) * 1000
        lines += [
            T(28, y, label, "lbl-hi" if fg else "lbl"),
            R(378, y - 10, 148, 9, "track", rx=2.5),
            R(378, y - 10, 148 * m_item["encode_ms"] / max_ms, 9, "bar-fg" if fg else "bar-peer", rx=2.5),
            T(620, y, f'{m_item["encode_ms"]:.0f} ms', "val-hi" if fg else "val", "end"),
            T(620, y + 16, f"{lo:.0f}–{hi:.0f} ms", "note", "end"),
            T(810, y, f'{m_item["encode_mb_s"]:,.0f} MB/s', "val", "end"),
            T(972, y, f'{m_item["ratio_pct"]:.2f}%', "val-hi" if fg else "lbl", "end"),
        ]
        y += 46
    lines += footer(W, y + 12, "Sequence: go-8MB, go-217MB, go-40MB, whisper-151MB, cpython-110MB, go-2MB. Session trims at 5 s, exits at 60 s.", "v010-daemonless.json")
    write_chart("daemonless", W, y + 32, title, desc, lines)


if __name__ == "__main__":
    main()
