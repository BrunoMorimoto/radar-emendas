"""Warm-charcoal editorial cockpit theme, formatters, and HTML components."""

from __future__ import annotations

import html
from typing import Any

from radar_emendas.analytics import HeadlineFindings, HeroFundingSplit, PixUFGrowthRow

COCKPIT_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Faustina:wght@400;500;600&family=Inter:wght@400;500;600;700&display=swap');

:root {
  --bg: #0F0E0D;
  --panel: #151412;
  --panel-2: #1B1A17;
  --panel-3: #22201D;
  --border: rgba(250, 250, 249, 0.09);
  --border-strong: rgba(250, 250, 249, 0.18);
  --fg: #FAFAF9;
  --fg-2: #D6D4CF;
  --fg-3: #A6A39C;
  --fg-4: #85827C;
  --apur: #3DD68C;
  --pix: #E05A47;
  --cgu: #3B82F6;
  --amber: #F59E0B;
}

.stApp {
  background-color: var(--bg);
  color: var(--fg);
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

header[data-testid="stHeader"],
[data-testid="stDecoration"] {
  display: none !important;
}

.block-container {
  padding-top: 1.05rem !important;
  padding-bottom: 2.0rem !important;
  max-width: 1380px;
}

div[data-testid="stTextInput"] input {
  background-color: var(--panel-2) !important;
  border: 1px solid rgba(224, 90, 71, 0.40) !important;
  border-radius: 8px !important;
  color: var(--fg) !important;
}

div[data-testid="stTextInput"] input:focus {
  border-color: #E05A47 !important;
  box-shadow: 0 0 0 1px rgba(224, 90, 71, 0.35) !important;
}

[data-testid="stButtonGroup"] {
  flex-wrap: wrap !important;
  gap: 0.32rem !important;
}

[data-testid="stButtonGroup"] button {
  padding: 0.34rem 0.72rem !important;
  font-size: 0.84rem !important;
  white-space: nowrap !important;
}

.re-brand {
  font-family: 'Faustina', Georgia, serif;
  font-size: 1.65rem;
  font-weight: 500;
  letter-spacing: -0.02em;
  color: var(--fg);
  line-height: 1.1;
}

.re-sub {
  font-size: 0.78rem;
  color: var(--fg-3);
  margin-top: 0.15rem;
}

.re-serif {
  font-family: 'Faustina', Georgia, serif;
  font-weight: 400;
  letter-spacing: -0.015em;
  color: var(--fg);
}

.tn {
  font-variant-numeric: tabular-nums;
}

.re-card {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 0.9rem 1.05rem;
  margin-bottom: 0.65rem;
}

.re-card-subtle {
  background: var(--panel-2);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 0.7rem 0.85rem;
  margin-bottom: 0.5rem;
}

.re-hero-wrap {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 0.9rem 1.15rem 0.75rem 1.15rem;
  margin-bottom: 0.85rem;
}

.re-hero-top {
  display: flex;
  justify-content: space-between;
  align-items: flex-end;
  gap: 1rem;
  margin-bottom: 0.5rem;
  flex-wrap: wrap;
}

.re-hero-side {
  display: flex;
  flex-direction: column;
}

.re-hero-label {
  font-size: 0.72rem;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--fg-3);
  font-weight: 600;
}

.re-hero-pct {
  font-size: 1.85rem;
  font-weight: 600;
  line-height: 1.05;
  font-variant-numeric: tabular-nums;
}

.re-hero-brl {
  font-size: 0.84rem;
  color: var(--fg-2);
  font-variant-numeric: tabular-nums;
}

.re-duel-track {
  position: relative;
  height: 12px;
  background: var(--panel-3);
  border-radius: 999px;
  overflow: hidden;
  display: flex;
}

.re-duel-pix {
  background: linear-gradient(90deg, #C83E2B, #E05A47);
  height: 100%;
}

.re-duel-cgu {
  background: linear-gradient(90deg, #2563EB, #60A5FA);
  height: 100%;
}

.re-duel-mid {
  position: absolute;
  left: 50%;
  top: 0;
  bottom: 0;
  width: 2px;
  background: rgba(250, 250, 249, 0.75);
}

.re-apur-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.75rem;
  margin-top: 0.55rem;
  font-size: 0.76rem;
  color: var(--fg-3);
}

.re-apur-track {
  flex: 1;
  height: 4px;
  background: var(--panel-3);
  border-radius: 999px;
  overflow: hidden;
}

.re-apur-fill {
  height: 100%;
  background: var(--apur);
}

.re-growth-row {
  display: grid;
  grid-template-columns: 2.2rem 1fr 4.4rem;
  align-items: center;
  gap: 0.5rem;
  padding: 0.28rem 0;
  font-size: 0.8rem;
}

.re-growth-bar-bg {
  height: 7px;
  background: var(--panel-3);
  border-radius: 4px;
  overflow: hidden;
}

.re-growth-bar-fill {
  height: 100%;
  background: var(--pix);
  border-radius: 4px;
}

.re-badge {
  display: inline-block;
  padding: 0.14rem 0.5rem;
  border-radius: 999px;
  font-size: 0.72rem;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
}

.re-badge-pass {
  background: rgba(61, 214, 140, 0.16);
  color: #3DD68C;
  border: 1px solid rgba(61, 214, 140, 0.35);
}

.re-badge-warn {
  background: rgba(245, 158, 11, 0.16);
  color: #F59E0B;
  border: 1px solid rgba(245, 158, 11, 0.35);
}

.re-badge-risk {
  background: rgba(224, 90, 71, 0.16);
  color: #E05A47;
  border: 1px solid rgba(224, 90, 71, 0.35);
}

.re-disclaimer {
  border-left: 2px solid var(--amber);
  background: rgba(245, 158, 11, 0.08);
  padding: 0.55rem 0.8rem;
  border-radius: 0 6px 6px 0;
  font-size: 0.78rem;
  color: var(--fg-2);
}

.re-headline-box {
  background: linear-gradient(135deg, rgba(224, 90, 71, 0.09), rgba(21, 20, 18, 0.95));
  border: 1px solid var(--border);
  border-left: 3px solid var(--pix);
  border-radius: 10px;
  padding: 0.58rem 0.95rem;
  margin-bottom: 0.55rem;
}

.re-headline-title {
  font-family: 'Faustina', Georgia, serif;
  font-size: 1.08rem;
  font-weight: 500;
  line-height: 1.28;
  color: var(--fg);
  margin: 0;
}

.re-headline-sub {
  font-size: 0.80rem;
  color: var(--fg-2);
  margin-top: 0.18rem;
}

.re-quote {
  background: var(--panel-2);
  border: 1px solid var(--border);
  border-left: 2px solid rgba(250, 250, 249, 0.28);
  border-radius: 0 8px 8px 0;
  padding: 0.65rem 0.85rem;
  margin-bottom: 0.5rem;
}

.re-integrity-strip {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 999px;
  padding: 0.38rem 0.95rem;
  margin-bottom: 0.75rem;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.75rem;
  font-size: 0.76rem;
  color: var(--fg-3);
  flex-wrap: wrap;
}

.re-findings-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 0.65rem;
  margin-bottom: 0.55rem;
}

.re-findings-grid-3 {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 0.65rem;
  margin-bottom: 0.55rem;
}

@media (max-width: 980px) {
  .re-findings-grid,
  .re-findings-grid-3 {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}

@media (max-width: 640px) {
  .re-findings-grid,
  .re-findings-grid-3 {
    grid-template-columns: 1fr;
  }
}

.re-spotlight-card {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 0.72rem 0.85rem;
  min-height: 158px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  margin-bottom: 0.35rem;
}

.re-finding-card {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 0.72rem 0.9rem;
}

.re-finding-label {
  font-size: 0.69rem;
  text-transform: uppercase;
  letter-spacing: 0.055em;
  color: var(--fg-3);
  font-weight: 600;
}

.re-finding-value {
  font-size: 1.48rem;
  font-weight: 600;
  line-height: 1.15;
  margin-top: 0.22rem;
  font-variant-numeric: tabular-nums;
}

.re-finding-sub {
  font-size: 0.75rem;
  color: var(--fg-2);
  margin-top: 0.22rem;
  line-height: 1.3;
}

.re-section-header {
  margin: 1.25rem 0 0.7rem 0;
}

.re-section-title {
  font-family: 'Faustina', Georgia, serif;
  font-size: 1.45rem;
  font-weight: 500;
  color: var(--fg);
  line-height: 1.2;
}

.re-section-sub {
  font-size: 0.85rem;
  color: var(--fg-3);
  margin-top: 0.2rem;
}

.re-divider {
  border: none;
  border-top: 1px solid var(--border);
  margin: 1.35rem 0 1.0rem 0;
}

.re-city-card {
  background: var(--panel-2);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 0.78rem 0.95rem;
  margin-bottom: 0.55rem;
}

.re-footer {
  border-top: 1px solid var(--border);
  margin-top: 1.4rem;
  padding-top: 0.75rem;
  display: flex;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 0.6rem;
  font-size: 0.76rem;
  color: var(--fg-4);
}

.re-arch-flow {
  display: flex;
  align-items: stretch;
  justify-content: space-between;
  gap: 0.45rem;
  margin: 0.7rem 0 1.05rem 0;
  flex-wrap: wrap;
}

.re-arch-step {
  flex: 1 1 160px;
  background: linear-gradient(160deg, var(--panel), var(--panel-2));
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 0.75rem 0.85rem;
  position: relative;
}

.re-arch-step-num {
  font-size: 0.68rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  margin-bottom: 0.2rem;
}

.re-arch-step-title {
  font-size: 0.96rem;
  font-weight: 600;
  color: var(--fg);
}

.re-arch-step-sub {
  font-size: 0.75rem;
  color: var(--fg-3);
  margin-top: 0.18rem;
  line-height: 1.3;
}

.re-arch-arrow {
  display: flex;
  align-items: center;
  justify-content: center;
  color: var(--fg-4);
  font-size: 1.15rem;
  font-weight: 600;
  padding: 0 0.1rem;
}

.re-model-box {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 0.9rem 1.05rem;
  margin-bottom: 0.65rem;
}

.re-entity-flow {
  display: grid;
  grid-template-columns: minmax(0, 1fr) auto minmax(0, 1fr) auto minmax(0, 1fr) auto minmax(0, 1fr);
  align-items: stretch;
  gap: 0.35rem;
  background: var(--panel-2);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 0.75rem;
  margin-bottom: 0.75rem;
}

.re-entity-node {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 0.5rem 0.45rem;
  text-align: center;
}

.re-coverage-track {
  height: 12px;
  background: var(--panel-3);
  border-radius: 999px;
  overflow: hidden;
  margin: 0.45rem 0 0.35rem 0;
}

.re-coverage-fill {
  height: 100%;
  background: linear-gradient(90deg, #2563EB, #3DD68C);
  border-radius: 999px;
}
</style>
"""


def _ptbr_num(val: float, decimals: int = 2) -> str:
    return f"{val:,.{decimals}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def format_brl(value: float | None, *, compact: bool = False) -> str:
    """Format float BRL value in Brazilian notation or compact bi/mi scale."""
    if value is None:
        return "—"
    val = float(value)
    sign = "−" if val < 0 else ""
    abs_val = abs(val)
    if compact:
        if abs_val >= 1e9:
            return f"{sign}R$ {_ptbr_num(abs_val / 1e9, 2)} bi"
        if abs_val >= 1e6:
            return f"{sign}R$ {_ptbr_num(abs_val / 1e6, 1)} mi"
        if abs_val >= 1e3:
            return f"{sign}R$ {_ptbr_num(abs_val / 1e3, 1)} mil"
    return f"{sign}R$ {_ptbr_num(abs_val, 2)}"


def format_int(value: int | None) -> str:
    """Format integer with dot thousands separator."""
    if value is None:
        return "—"
    return f"{int(value):,}".replace(",", ".")


def render_kpi_card(
    label: str,
    value: str,
    sublabel: str = "",
    *,
    accent: str = "#3DD68C",
) -> str:
    """Build an HTML dark cockpit KPI card with escaped text."""
    esc_label = html.escape(label)
    esc_value = html.escape(value)
    esc_sub = html.escape(sublabel)
    esc_accent = html.escape(accent)
    sub_html = (
        f'<div style="font-size:0.74rem;color:#A6A39C;margin-top:0.2rem;">{esc_sub}</div>'
        if esc_sub
        else ""
    )
    return (
        '<div class="re-card">'
        f'<div style="font-size:0.72rem;text-transform:uppercase;letter-spacing:0.05em;'
        f'color:#A6A39C;font-weight:600;">{esc_label}</div>'
        f'<div class="tn" style="font-size:1.55rem;font-weight:600;color:{esc_accent};'
        f'line-height:1.15;margin-top:0.2rem;">{esc_value}</div>'
        f"{sub_html}</div>"
    )


def render_hero_duel_bar(
    split: HeroFundingSplit,
    *,
    quality_passed: int,
    quality_total: int,
    quality_status: str,
) -> str:
    """Build the Apuração-inspired bipartite duel bar (Pix vs. CGU) + validation bar."""
    pix_w = max(0.0, min(100.0, split.pix_share_pct))
    cgu_w = max(0.0, min(100.0, 100.0 - pix_w))
    qual_pct = (100.0 * quality_passed / quality_total) if quality_total > 0 else 0.0
    esc_year = html.escape(split.year_label)
    esc_status = html.escape(quality_status)
    pix_pct_str = f"{split.pix_share_pct:.1f}%".replace(".", ",")
    cgu_pct_str = f"{split.cgu_share_pct:.1f}%".replace(".", ",")

    return f"""
<div class="re-hero-wrap">
  <div class="re-hero-top">
    <div class="re-hero-side">
      <span class="re-hero-label" style="color:#E05A47;">Emendas Pix (repasse direto)</span>
      <span class="re-hero-pct">{pix_pct_str}</span>
      <span class="re-hero-brl">{html.escape(format_brl(split.pix_total_brl, compact=True))}</span>
    </div>
    <div style="text-align:center;">
      <div class="re-serif" style="font-size:1.25rem;">
        Dinheiro mapeado · {esc_year}
      </div>
      <div class="tn" style="font-size:0.78rem;color:#A6A39C;">
        {html.escape(format_brl(split.combined_total_brl, compact=True))} ·
        {html.escape(format_int(split.municipalities_covered))} municípios ·
        {html.escape(format_int(split.outliers_count))} casos fora da curva
      </div>
    </div>
    <div class="re-hero-side" style="text-align:right;align-items:flex-end;">
      <span class="re-hero-label" style="color:#60A5FA;">Emendas tradicionais (CGU)</span>
      <span class="re-hero-pct">{cgu_pct_str}</span>
      <span class="re-hero-brl">{html.escape(format_brl(split.cgu_total_brl, compact=True))}</span>
    </div>
  </div>
  <div class="re-duel-track">
    <div class="re-duel-pix" style="width:{pix_w:.2f}%;"></div>
    <div class="re-duel-cgu" style="width:{cgu_w:.2f}%;"></div>
    <div class="re-duel-mid" title="50%"></div>
  </div>
  <div class="re-apur-row">
    <span class="tn" style="color:#3DD68C;font-weight:600;">
      Dados verificados · {quality_passed}/{quality_total} checagens ({esc_status})
    </span>
    <div class="re-apur-track">
      <div class="re-apur-fill" style="width:{qual_pct:.1f}%;"></div>
    </div>
    <span class="tn">
      {html.escape(format_int(split.high_priority_count))} casos de atenção alta
    </span>
  </div>
</div>
"""


def render_integrity_strip(
    quality_passed: int,
    quality_total: int,
    quality_status: str,
    *,
    scope_text: str,
) -> str:
    """Render a slim global verification strip replacing the oversized hero duel banner."""
    qual_pct = (100.0 * quality_passed / quality_total) if quality_total > 0 else 0.0
    esc_status = html.escape(quality_status)
    esc_scope = html.escape(scope_text)
    badge_color = "#3DD68C" if quality_status == "PASS" else "#F59E0B"
    return (
        '<div class="re-integrity-strip">'
        f'<span class="tn" style="color:{badge_color};font-weight:600;">'
        f"Dados verificados · {quality_passed}/{quality_total} checagens ({esc_status})</span>"
        '<div class="re-apur-track">'
        f'<div class="re-apur-fill" style="width:{qual_pct:.1f}%;background:{badge_color};"></div>'
        "</div>"
        f'<span class="tn">Recorte ativo: <b style="color:#FAFAF9;">{esc_scope}</b></span>'
        "</div>"
    )


def render_findings_grid_html(findings: HeadlineFindings) -> str:
    """Render the 4 citizen-readable headline discovery cards inside Tab 1."""
    pix_growth_part = (
        f" · Pix subiu {_ptbr_num(findings.pix_growth_multiple, 1)}×"
        if findings.pix_growth_multiple and findings.pix_growth_multiple >= 1.2
        else f" · {findings.year_label}"
    )
    card1_sub = (
        f"{format_int(findings.municipalities_count)} cidades · "
        f"{pix_growth_part.lstrip(' ·')}"
    )
    if findings.vague_workplans_pct is not None and findings.workplans_evaluated > 0:
        card2_val = f"{_ptbr_num(findings.vague_workplans_pct, 1)}%"
        card2_sub = (
            f"{format_int(findings.vague_workplans_count)} de "
            f"{format_int(findings.workplans_evaluated)} sem meta clara"
        )
    else:
        card2_val = "—"
        card2_sub = "Sem planos avaliados"

    card3_val = format_brl(findings.zero_vote_total_brl, compact=True)
    if findings.zero_vote_total_brl > 0:
        card3_sub = (
            f"{format_int(findings.zero_vote_authors_count)} autores · "
            f"{format_int(findings.zero_vote_municipalities_count)} cidades"
        )
    else:
        card3_sub = "Sem repasses com 0 votos"

    cnt_out = findings.outlier_municipalities_count
    card4_val = f"{format_int(cnt_out)} {'cidade' if cnt_out == 1 else 'cidades'}"
    if findings.outlier_municipalities_count > 0:
        card4_sub = f"{format_brl(findings.outlier_total_brl, compact=True)} acima do padrão"
    else:
        card4_sub = "Nenhuma cidade fora do padrão"

    cards = [
        (
            "Dinheiro rastreado",
            format_brl(findings.total_tracked_brl, compact=True),
            card1_sub,
            "#60A5FA",
        ),
        ("Planos pouco detalhados", card2_val, card2_sub, "#F59E0B"),
        ("Enviado onde tiveram 0 votos", card3_val, card3_sub, "#E05A47"),
        ("Cidades fora da curva", card4_val, card4_sub, "#E05A47"),
    ]
    rendered = []
    for label, val, sub, color in cards:
        rendered.append(
            f'<div class="re-finding-card" style="border-top:2px solid {color};">'
            f'<div class="re-finding-label">{html.escape(label)}</div>'
            f'<div class="re-finding-value" style="color:{color};">{html.escape(val)}</div>'
            f'<div class="re-finding-sub">{html.escape(sub)}</div>'
            "</div>"
        )
    return f'<div class="re-findings-grid">{"".join(rendered)}</div>'


def render_growth_bars_html(rows: list[PixUFGrowthRow], max_rows: int = 10) -> str:
    """Render proportional horizontal growth bars with explicit `+`/`−` deltas."""
    subset = rows[:max_rows]
    if not subset:
        return '<div class="re-sub">Sem séries comparativas disponíveis.</div>'
    max_abs = max((abs(r.delta_brl) for r in subset), default=1.0) or 1.0
    parts: list[str] = []
    for row in subset:
        pct_width = min(100.0, 100.0 * abs(row.delta_brl) / max_abs)
        sign = "+" if row.delta_brl >= 0 else "−"
        delta_txt = f"{sign}{format_brl(abs(row.delta_brl), compact=True)}"
        color = "#E05A47" if row.delta_brl >= 0 else "#3B82F6"
        parts.append(
            '<div class="re-growth-row">'
            f'<span style="font-weight:600;color:#FAFAF9;">{html.escape(row.uf)}</span>'
            '<div class="re-growth-bar-bg">'
            f'<div class="re-growth-bar-fill" '
            f'style="width:{pct_width:.1f}%;background:{color};"></div>'
            "</div>"
            f'<span class="tn" style="text-align:right;color:#D6D4CF;font-size:0.74rem;">'
            f"{html.escape(delta_txt)}</span>"
            "</div>"
        )
    return "".join(parts)


def apply_cockpit_plotly_layout(fig: Any, *, height: int = 440, title: str | None = None) -> Any:
    """Apply consistent warm-charcoal editorial styling to a Plotly figure."""
    layout_kwargs: dict[str, Any] = {
        "height": height,
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(21,20,18,0.65)",
        "font": {"color": "#D6D4CF", "family": "Inter, sans-serif", "size": 12},
        "margin": {"l": 12, "r": 12, "t": 36 if title else 14, "b": 16},
        "legend": {
            "bgcolor": "rgba(21,20,18,0.85)",
            "bordercolor": "rgba(250,250,249,0.08)",
            "borderwidth": 1,
        },
        "hoverlabel": {
            "bgcolor": "#1B1A17",
            "bordercolor": "rgba(250,250,249,0.24)",
            "font": {"family": "Inter, sans-serif", "color": "#FAFAF9", "size": 12},
            "align": "left",
        },
    }
    if title:
        layout_kwargs["title"] = {
            "text": title,
            "font": {"family": "Faustina, Georgia, serif", "size": 17, "color": "#FAFAF9"},
            "x": 0.01,
        }
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(gridcolor="rgba(250,250,249,0.06)", zerolinecolor="rgba(250,250,249,0.14)")
    fig.update_yaxes(gridcolor="rgba(250,250,249,0.06)", zerolinecolor="rgba(250,250,249,0.14)")
    return fig
