"""A self-contained HTML report (inline SVG, no dependencies)."""

from __future__ import annotations

import html
import json
import time
from pathlib import Path

from .runner import Result


def _svg_line(xs, ys, w=640, h=220, pad=36, color="#2b6cb0", y_fmt="{:.0f}") -> str:
    if len(xs) < 2:
        return "<p>not enough data</p>"
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    if y1 == y0:
        y1 = y0 + 1
    sx = lambda x: pad + (x - x0) / (x1 - x0 or 1) * (w - 2 * pad)
    sy = lambda y: h - pad - (y - y0) / (y1 - y0) * (h - 2 * pad)
    pts = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(xs, ys))
    ticks = "".join(
        f'<text x="{pad - 6}" y="{sy(v) + 4:.1f}" text-anchor="end" font-size="11" fill="#666">{y_fmt.format(v)}</text>'
        f'<line x1="{pad}" x2="{w - pad}" y1="{sy(v):.1f}" y2="{sy(v):.1f}" stroke="#eee"/>'
        for v in (y0, (y0 + y1) / 2, y1)
    )
    return f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}">{ticks}<polyline fill="none" stroke="{color}" stroke-width="2" points="{pts}"/></svg>'


def _svg_reliability(rows_by_name: dict[str, list], w=320, h=320, pad=36) -> str:
    colors = {"market": "#999", "model": "#2b6cb0", "bot": "#2b6cb0"}
    s = lambda v: pad + v * (w - 2 * pad)
    sy = lambda v: h - pad - v * (h - 2 * pad)
    parts = [f'<line x1="{s(0)}" y1="{sy(0)}" x2="{s(1)}" y2="{sy(1)}" stroke="#ccc" stroke-dasharray="4 4"/>']
    for name, rows in rows_by_name.items():
        c = colors.get(name, "#c05621")
        pts = " ".join(f"{s(p):.1f},{sy(y):.1f}" for p, y, n in rows)
        parts.append(f'<polyline fill="none" stroke="{c}" stroke-width="2" points="{pts}"/>')
        parts += [f'<circle cx="{s(p):.1f}" cy="{sy(y):.1f}" r="3" fill="{c}"/>' for p, y, n in rows]
    legend = "".join(f'<text x="{pad + 6}" y="{pad + 14 + 16 * i}" font-size="12" fill="{colors.get(n, "#c05621")}">{n}</text>' for i, n in enumerate(rows_by_name))
    axes = f'<text x="{w / 2}" y="{h - 6}" text-anchor="middle" font-size="11" fill="#666">predicted</text><text x="12" y="{h / 2}" font-size="11" fill="#666" transform="rotate(-90 12 {h / 2})" text-anchor="middle">observed</text>'
    return f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}">{"".join(parts)}{legend}{axes}</svg>'


def write_report(res: Result, path: str | Path, title: str = "backtest", config: dict | None = None) -> Path:
    st = res.stats
    fmt = lambda v: f"{v:.4f}" if isinstance(v, float) else (f"[{v[0]:.4f}, {v[1]:.4f}]" if isinstance(v, list) and len(v) == 2 and all(isinstance(x, float) for x in v) else str(v))
    rows = "".join(f"<tr><td>{html.escape(k)}</td><td>{html.escape(fmt(v))}</td></tr>" for k, v in st.items() if not k.startswith("reliability"))
    eq = _svg_line([t for t, _ in res.equity], [e for _, e in res.equity], y_fmt="${:.0f}")
    rel = _svg_reliability({"market": st.get("reliability_market", []), "bot": st.get("reliability_final", [])}) if "reliability_market" in st else ""
    trades = "".join(
        f"<tr><td>{time.strftime('%m-%d %H:%M', time.gmtime(t['ts']))}</td><td>{html.escape(t['ticker'])}</td><td>{t['side']}</td><td>{t['count']}</td>"
        f"<td>{t['price']:.2f}</td><td>{t['p']:.3f}</td><td>{t['tte_min']:.0f}m</td><td>{'won' if t['won'] else 'lost'}</td><td>{t['pnl']:+.2f}</td></tr>"
        for t in res.trades[-200:]
    )
    doc = f"""<!doctype html><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>body{{font:14px/1.5 system-ui,sans-serif;max-width:980px;margin:32px auto;padding:0 16px;color:#222}}
table{{border-collapse:collapse;font-size:13px}}td,th{{padding:3px 10px;border-bottom:1px solid #eee;text-align:left}}
.grid{{display:flex;gap:32px;flex-wrap:wrap;align-items:flex-start}}h2{{margin-top:32px}}</style>
<h1>{html.escape(title)}</h1>
<p>{res.n_events} events, {res.n_decisions} decisions, {len(res.trades)} fills. Pool: model {res.pool['w_model']:.2f}, market {res.pool['w_market']:.2f}, bias {res.pool['bias']:+.2f}. Basis {res.basis * 1e4:+.1f} bp.</p>
{"<p><b>Risk halts:</b> " + html.escape("; ".join(res.halted)) + "</p>" if res.halted else ""}
<h2>Equity</h2>{eq}
<div class="grid"><div><h2>Stats</h2><table>{rows}</table></div><div><h2>Calibration</h2>{rel}</div></div>
<h2>Last trades</h2><table><tr><th>time (UTC)</th><th>contract</th><th>side</th><th>qty</th><th>price</th><th>p</th><th>left</th><th></th><th>pnl</th></tr>{trades}</table>
{"<h2>Config</h2><pre>" + html.escape(json.dumps(config, indent=1)) + "</pre>" if config else ""}
"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(doc, encoding="utf-8")
    return p
