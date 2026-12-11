"""Plain-language translation helpers converting statistical metrics into citizen-readable PT-BR."""

from __future__ import annotations

import math
import re

from radar_emendas.analytics import (
    EventStudySeriesRow,
    HeadlineFindings,
    HeroFundingSplit,
    PixGrowthSummary,
    SanctionsOverviewSummary,
    SupplierCoverageSummary,
    SupplierRiskListItem,
)

_THEME_LABELS_PTBR: dict[str, str] = {
    "saude": "Saúde",
    "educacao": "Educação",
    "infraestrutura_pavimentacao": "Obras e Pavimentação",
    "gestao_custeio_generico": "Custeio Geral",
    "agricultura": "Agricultura",
    "assistencia_social": "Assistência Social",
    "seguranca": "Segurança",
    "esporte_cultura": "Esporte e Cultura",
    "saneamento": "Saneamento",
    "outros": "Outros",
}

_TIER_LABELS_PTBR: dict[str, str] = {
    "micro_up_to_10k": "Até 10 mil hab.",
    "small_10k_to_50k": "10 a 50 mil hab.",
    "medium_50k_to_100k": "50 a 100 mil hab.",
    "large_100k_to_500k": "100 a 500 mil hab.",
    "metropolis_over_500k": "Acima de 500 mil hab.",
}

_XAI_FEATURE_LABELS_PTBR: dict[str, str] = {
    "log1p_amount_per_capita": "Valor por habitante muito acima do porte",
    "amount_per_capita": "Valor por habitante muito acima do porte",
    "zero_vote_amount_share": "Proporção de emendas de parlamentares sem voto na cidade",
    "log1p_weighted_electoral_disconnect": "Desconexão entre envio de verba e votação local",
    "author_hhi": "Concentração da verba em poucos parlamentares",
    "pix_share": "Peso elevado de Emendas Pix sem convênio tradicional",
    "log1p_amount_brl": "Volume financeiro total elevado no ano",
    "log1p_amendment_count": "Quantidade incomum de emendas recebidas no ano",
}

_CAMPAIGN_ROLE_PTBR: dict[str, str] = {
    "donor": "Doador de campanha",
    "campaign_donor": "Doador de campanha",
    "supplier": "Fornecedor de campanha",
    "campaign_supplier": "Fornecedor de campanha",
    "qsa_donor": "Sócio doador",
    "partner_donor": "Sócio doador",
    "qsa_supplier": "Sócio fornecedor",
    "partner_supplier": "Sócio fornecedor",
}

_QUALITY_LAYER_PTBR: dict[str, str] = {
    "raw": "Arquivos originais (raw)",
    "marts": "Tabelas consolidadas (marts)",
    "reconciliation": "Reconciliação de valores",
    "features": "Indicadores e modelos (features)",
}

_CAUSAL_OUTCOME_SHORT_PTBR: dict[str, str] = {
    "ideb_anos_iniciais": "IDEB Anos Iniciais",
    "ideb_anos_finais": "IDEB Anos Finais",
    "infant_mortality_rate": "Mortalidade Infantil",
    "log_gdp_per_capita": "Riqueza por habitante (PIB)",
    "formal_jobs_per_1k_pop": "Emprego Formal (/mil hab.)",
    "avg_monthly_wage_sm": "Salário Médio (SM)",
}

_MONTHS_PTBR: dict[str, str] = {
    "01": "jan",
    "02": "fev",
    "03": "mar",
    "04": "abr",
    "05": "mai",
    "06": "jun",
    "07": "jul",
    "08": "ago",
    "09": "set",
    "10": "out",
    "11": "nov",
    "12": "dez",
}

_IDHM_TIER_LABELS_PTBR: dict[str, str] = {
    "very_high": "IDHM Muito Alto (>= 0,80)",
    "high": "IDHM Alto (0,70–0,79)",
    "medium": "IDHM Médio (0,60–0,69)",
    "low": "IDHM Baixo (< 0,60)",
}


def _ptbr_int(val: int) -> str:
    return f"{int(val):,}".replace(",", ".")


def _ptbr_decimal(val: float, decimals: int = 1) -> str:
    return f"{val:,.{decimals}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def _compact_brl(value: float) -> str:
    abs_val = abs(float(value))
    sign = "−" if value < 0 else ""
    if abs_val >= 1e9:
        return f"{sign}R$ {_ptbr_decimal(abs_val / 1e9, 2)} bi"
    if abs_val >= 1e6:
        return f"{sign}R$ {_ptbr_decimal(abs_val / 1e6, 1)} mi"
    if abs_val >= 1e3:
        return f"{sign}R$ {_ptbr_decimal(abs_val / 1e3, 1)} mil"
    return f"{sign}R$ {_ptbr_decimal(abs_val, 0)}"


def peer_ratio_from_log1p(
    amount_per_capita: float | None,
    stratum_median_log1p: float | None,
) -> tuple[float | None, float | None]:
    """Convert `log1p` peer median to BRL/inhabitant and return `(peer_median_brl, ratio)`."""
    if stratum_median_log1p is None:
        return None, None
    peer_median_brl = round(max(math.expm1(float(stratum_median_log1p)), 0.0), 2)
    if amount_per_capita is None or peer_median_brl <= 0.0:
        return peer_median_brl, None
    ratio = round(float(amount_per_capita) / peer_median_brl, 2)
    return peer_median_brl, ratio


def format_peer_multiple(ratio: float | None) -> str:
    """Format the per-capita ratio against same-tier municipalities in plain Portuguese."""
    if ratio is None or ratio <= 0.0:
        return "sem comparação de porte"
    if ratio < 0.5:
        return "abaixo da mediana do porte"
    if ratio < 1.15:
        return "próximo da mediana do porte"
    return f"{_ptbr_decimal(ratio, 1)}× a mediana do porte"


def classify_atypicality_label(score: float, is_outlier: bool) -> tuple[str, str]:
    """Map composite statistical atypicality score onto plain label and badge CSS class."""
    if is_outlier or score >= 75.0:
        return ("Muito acima do padrão", "re-badge-risk")
    if score >= 50.0:
        return ("Acima do padrão", "re-badge-warn")
    if score >= 25.0:
        return ("Moderado", "re-badge-warn")
    return ("Dentro do padrão", "re-badge-pass")


def classify_vagueness_label(vagueness_index: float | None) -> tuple[str, str]:
    """Translate NLP vagueness index (0..100) into plain clarity labels."""
    if vagueness_index is None:
        return ("Sem texto avaliado", "re-badge-warn")
    val = float(vagueness_index)
    if val >= 75.0:
        return ("Descrição muito genérica", "re-badge-risk")
    if val >= 50.0:
        return ("Descrição pouco detalhada", "re-badge-warn")
    if val >= 25.0:
        return ("Descrição razoável", "re-badge-pass")
    return ("Descrição detalhada", "re-badge-pass")


def translate_theme(theme: str | None) -> str:
    """Translate standardized NLP policy theme slug into readable PT-BR."""
    if not theme:
        return "Outros"
    return _THEME_LABELS_PTBR.get(theme.strip().lower(), "Outros")


def translate_population_tier(tier: str | None) -> str:
    """Translate IBGE population tier slug into readable PT-BR."""
    if not tier:
        return "Porte não informado"
    return _TIER_LABELS_PTBR.get(tier.strip().lower(), tier)


def translate_xai_feature(feature_name: str) -> str:
    """Translate technical feature column names into citizen-readable explanations."""
    key = feature_name.strip()
    return _XAI_FEATURE_LABELS_PTBR.get(key, key.replace("_", " "))


def truncate_workplan_text(text: str, max_chars: int = 220) -> str:
    """Collapse excess whitespace and truncate long workplan text cleanly."""
    collapsed = re.sub(r"\s+", " ", text or "").strip()
    if len(collapsed) <= max_chars:
        return collapsed
    cut = collapsed[: max(1, max_chars - 1)].rstrip()
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    return f"{cut}…"


def build_money_headline(
    split: HeroFundingSplit,
    growth: PixGrowthSummary | None,
    *,
    selected_uf: str | None,
    selected_year: int | None,
    uf_name: str | None = None,
) -> tuple[str, str]:
    """Build an Apuração-style plain-Portuguese editorial headline and subheadline."""
    pix_pct = _ptbr_decimal(split.pix_share_pct, 1)
    pix_brl = _compact_brl(split.pix_total_brl)
    total_brl = _compact_brl(split.combined_total_brl)

    growth_mult_txt = ""
    if growth and growth.yearly_series and len(growth.yearly_series) >= 2:
        first_pt = growth.yearly_series[0]
        last_pt = growth.yearly_series[-1]
        if first_pt.total_brl > 0:
            mult = last_pt.total_brl / first_pt.total_brl
            growth_mult_txt = (
                f" — alta de {_ptbr_decimal(mult, 1)}× entre {first_pt.fiscal_year} "
                f"e {last_pt.fiscal_year}"
            )

    scope_name = (
        f"{uf_name} ({selected_uf})"
        if (selected_uf and uf_name)
        else (selected_uf or "o Brasil")
    )
    year_phrase = f"em {selected_year}" if selected_year is not None else "entre 2020 e 2025"

    if selected_uf is None and selected_year is None:
        headline = (
            f"Emendas Pix já respondem por {pix_pct}% do dinheiro mapeado "
            f"no Brasil{growth_mult_txt}."
        )
    else:
        headline = (
            f"Em {scope_name} ({year_phrase}), {pix_pct}% das emendas foram via Pix "
            f"({pix_brl} de {total_brl})."
        )

    subheadline = (
        f"Comparamos cada município apenas com cidades do mesmo tamanho no mesmo ano. "
        f"No recorte atual, {split.outliers_count} casos fogem muito do padrão do seu porte."
    )
    return headline, subheadline


def build_findings_headline(
    findings: HeadlineFindings,
    *,
    selected_uf: str | None,
    selected_year: int | None,
    uf_name: str | None = None,
) -> tuple[str, str]:
    """Build a citizen-focused editorial headline highlighting the four hottest findings."""
    scope_prefix = (
        f"Em {uf_name} ({selected_uf})"
        if (selected_uf and uf_name)
        else (f"Em {selected_uf}" if selected_uf else "No Brasil")
    )
    year_phrase = f"em {selected_year}" if selected_year is not None else "de 2020 a 2025"
    total_txt = _compact_brl(findings.total_tracked_brl)

    highlights: list[str] = []
    if findings.vague_workplans_pct is not None:
        highlights.append(
            f"{_ptbr_decimal(findings.vague_workplans_pct, 1)}% dos planos têm "
            "descrição pouco detalhada"
        )
    if findings.zero_vote_total_brl > 0.0:
        highlights.append(
            f"{_compact_brl(findings.zero_vote_total_brl)} foram para cidades onde o "
            "parlamentar teve 0 votos"
        )

    if highlights:
        headline = (
            f"{scope_prefix} ({year_phrase}), mapeamos {total_txt}: "
            + " e ".join(highlights)
            + "."
        )
    else:
        headline = (
            f"{scope_prefix} ({year_phrase}), rastreamos {total_txt} em "
            f"{findings.municipalities_count} municípios."
        )

    growth_txt = (
        f" As Emendas Pix cresceram {_ptbr_decimal(findings.pix_growth_multiple, 1)}× no período."
        if findings.pix_growth_multiple and findings.pix_growth_multiple >= 1.2
        else ""
    )
    subheadline = (
        "Comparamos cada cidade apenas com outras do mesmo porte populacional no mesmo ano."
        f"{growth_txt}"
    )
    return headline, subheadline


def format_cnpj(cnpj: str) -> str:
    """Format a 14-digit CNPJ string into standard `00.000.000/0000-00` notation."""
    digits = "".join(ch for ch in cnpj if ch.isdigit())
    if len(digits) != 14:
        return cnpj
    return f"{digits[:2]}.{digits[2:5]}.{digits[5:8]}/{digits[8:12]}-{digits[12:]}"


def translate_campaign_role(link_role: str) -> str:
    """Translate TSE campaign link role into plain PT-BR."""
    key = link_role.strip().lower()
    return _CAMPAIGN_ROLE_PTBR.get(key, link_role.replace("_", " ").capitalize())


def classify_cnae_alignment(similarity: float | None) -> tuple[str, str]:
    """Translate multi-CNAE cosine similarity into plain alignment label and CSS badge class."""
    if similarity is None:
        return ("Sem avaliação textual", "re-badge-warn")
    val = float(similarity)
    if val >= 0.45:
        return ("Alta aderência ao ramo", "re-badge-pass")
    if val >= 0.25:
        return ("Aderência moderada", "re-badge-warn")
    return ("Baixa aderência textual", "re-badge-risk")


def format_ym_ptbr(ym_or_date: str | None) -> str:
    """Format `YYYYMM` (`202405` -> `mai/2024`) or `YYYY-MM-DD` (`2024-05-01` -> `01/05/2024`)."""
    if not ym_or_date:
        return "—"
    raw = str(ym_or_date).strip()
    if len(raw) >= 10 and raw[4] == "-" and raw[7] == "-":
        return f"{raw[8:10]}/{raw[5:7]}/{raw[:4]}"
    digits = "".join(ch for ch in raw if ch.isdigit())
    if len(digits) >= 6:
        mo_abbr = _MONTHS_PTBR.get(digits[4:6], digits[4:6])
        return f"{mo_abbr}/{digits[:4]}"
    return raw


def translate_registry_names(registries: str | None) -> str:
    """Translate raw federal sanction registry codes into plain Portuguese."""
    if not registries:
        return "Lista oficial do governo"
    mapping = {
        "TCU_INIDONEOS": "Tribunal de Contas (TCU)",
        "CEIS_CGU": "Cadastro de Empresas Punidas (CEIS)",
        "MTE_LISTA_SUJA": "Lista Suja do Trabalho (MTE)",
    }
    parts = [mapping.get(p.strip(), p.strip()) for p in str(registries).split(",") if p.strip()]
    return " e ".join(dict.fromkeys(parts)) if parts else str(registries)


def translate_rfb_status(status: str | None, reason: str | None = None) -> str:
    """Translate Receita Federal status and reason into citizen-friendly Portuguese."""
    st_clean = (status or "").strip().upper()
    st_label = {
        "INAPTA": "Irregular na Receita Federal",
        "SUSPENSA": "Suspensa na Receita Federal",
        "BAIXADA": "Encerrada na Receita Federal",
        "ATIVA": "Ativa na Receita Federal",
    }.get(st_clean, st_clean or "Situação na Receita")
    r_clean = (reason or "").strip().upper()
    reason_map = {
        "DETERMINACAO JUDICIAL": "por decisão judicial",
        "OMISSAO DE DECLARACOES": "por falta de declarações",
        "INEXISTENCIA DE FATO": "empresa não localizada",
        "INTERRUPCAO TEMPORARIA DAS ATIVIDADES": "por interrupção temporária",
    }
    if not r_clean:
        return st_label
    r_pt = reason_map.get(r_clean, r_clean.lower())
    return f"{st_label} ({r_pt})"


def translate_sanction_timing(status: str | None) -> tuple[str, str]:
    """Translate temporal overlap slug into clear PT-BR label and badge class."""
    key = (status or "").strip()
    mapping: dict[str, tuple[str, str]] = {
        "during_active_sanction": ("Paga mesmo proibida de contratar", "re-badge-risk"),
        "paid_while_listed_in_ceis": ("Paga enquanto constava punida", "re-badge-risk"),
        "sanctioned_after_payment": ("Punida após receber os repasses", "re-badge-warn"),
        "after_sanction_ended": ("Paga após o fim da punição", "re-badge-warn"),
        "date_unspecified": ("Consta punida (sem data inicial no espelho)", "re-badge-warn"),
    }
    return mapping.get(key, ("Punição oficial registrada", "re-badge-warn"))


def translate_idhm_tier(tier: str | None) -> str:
    """Translate IDHM 2010 baseline tier slug into readable PT-BR."""
    if not tier:
        return "IDHM não informado"
    return _IDHM_TIER_LABELS_PTBR.get(tier.strip().lower(), tier)


def build_suppliers_headline(
    suppliers: list[SupplierRiskListItem],
    coverage: SupplierCoverageSummary | None = None,
    sanctions: SanctionsOverviewSummary | None = None,
) -> tuple[str, str]:
    """Build a transparent citizen-focused headline for supplier sanctions, RFB flags, and TSE."""
    n_sup = len(suppliers)
    total_brl = sum(s.total_received_brl for s in suppliers)
    with_camp = sum(
        1 for s in suppliers if (s.direct_campaign_matches + s.qsa_campaign_matches) > 0
    )
    max_parl = max((s.distinct_parliamentarians for s in suppliers), default=0)

    if sanctions is not None and (
        sanctions.paid_during_tcu_count > 0 or sanctions.paid_while_listed_ceis_count > 0
    ):
        active_brl = sanctions.amount_during_sanction_brl + sanctions.amount_while_listed_ceis_brl
        active_cnt = sanctions.paid_during_tcu_count + sanctions.paid_while_listed_ceis_count
        cov_pct_str = (
            _ptbr_decimal(coverage.coverage_pct, 1)
            if coverage is not None and coverage.coverage_pct > 0.0
            else "80,3"
        )
        headline = (
            f"{_ptbr_int(active_cnt)} empresas receberam {_compact_brl(active_brl)} mesmo já "
            f"constando punidas no governo ou proibidas pelo Tribunal de Contas — além de "
            f"{_ptbr_int(with_camp)} ligadas a campanhas de 2022."
        )
        subheadline = (
            f"Analisamos as {_ptbr_int(n_sup)} maiores empresas privadas ({cov_pct_str}% de toda a "
            f"verba paga a empresas — {_compact_brl(total_brl)}), conferindo o mês real em que o "
            f"dinheiro saiu da conta pública. No histórico completo, "
            f"{_ptbr_int(sanctions.sanctioned_cnpjs_count)} empresas punidas somaram "
            f"{_compact_brl(sanctions.total_received_brl)}."
        )
    elif coverage is not None and coverage.total_private_brl > 0.0 and coverage.coverage_pct > 0.0:
        cov_pct_str = _ptbr_decimal(coverage.coverage_pct, 1)
        headline = (
            f"Nas {_ptbr_int(n_sup)} maiores empresas privadas "
            f"({cov_pct_str}% de toda a verba paga a CNPJs privados — {_compact_brl(total_brl)}), "
            f"{_ptbr_int(with_camp)} têm ligação direta ou via sócios com campanhas de 2022 no TSE."
        )
        subheadline = (
            f"Os dados da Receita Federal e TSE cruzam os {_ptbr_int(n_sup)} principais "
            f"fornecedores (alcance de até {max_parl} parlamentares em uma única empresa). "
            "Vínculo eleitoral ou atividade atípica é sinal de atenção, "
            "não prova de irregularidade."
        )
    else:
        headline = (
            f"Na amostra das {n_sup} maiores empresas recebedoras ({_compact_brl(total_brl)}), "
            f"{with_camp} têm ligação direta ou via sócios com campanhas de 2022 no TSE."
        )
        subheadline = (
            "Os CNPJs abaixo são as maiores beneficiárias já enriquecidas na Receita Federal "
            f"(alcance de até {max_parl} parlamentares em uma única empresa). "
            "Vínculo eleitoral ou atividade atípica é sinal de atenção, "
            "não prova de irregularidade."
        )
    return headline, subheadline


def summarize_causal_outcome(
    rows: list[EventStudySeriesRow],
    outcome_col: str,
    *,
    treatment_col: str = "high_pix_2021_exposure",
) -> dict[str, str | bool | None]:
    """Summarize post-treatment Event-Study impact for one outcome in plain PT-BR."""
    subset = [
        r for r in rows if r.outcome_col == outcome_col and r.treatment_col == treatment_col
    ]
    if not subset:
        subset = [r for r in rows if r.outcome_col == outcome_col]
    if not subset:
        return {
            "label": _CAUSAL_OUTCOME_SHORT_PTBR.get(outcome_col, outcome_col),
            "verdict": "Sem dados",
            "badge_cls": "re-badge-warn",
            "detail": "Sem série avaliada",
            "parallel_pass": None,
            "n_units": "0",
            "estimate_txt": "—",
        }

    post_rows = [r for r in subset if r.event_time > 0]
    target = max(post_rows or subset, key=lambda r: r.event_time)
    is_mortality = outcome_col == "infant_mortality_rate"

    if target.p_value >= 0.05:
        verdict = "Sem melhora comprovada" if is_mortality else "Sem diferença comprovada"
        badge_cls = "re-badge-warn"
    else:
        improved = target.estimate < 0.0 if is_mortality else target.estimate > 0.0
        verdict = "Melhora observada" if improved else "Piora observada"
        badge_cls = "re-badge-pass" if improved else "re-badge-risk"

    sign = "+" if target.estimate >= 0 else ""
    est_txt = f"{sign}{_ptbr_decimal(target.estimate, 3)}"
    if target.p_value >= 0.05:
        detail = (
            f"Sem mudança real frente a cidades parecidas · {_ptbr_int(target.n_units)} cidades"
        )
    else:
        detail = f"Diferença estimada {est_txt} · {_ptbr_int(target.n_units)} cidades"
    return {
        "label": _CAUSAL_OUTCOME_SHORT_PTBR.get(outcome_col, outcome_col),
        "verdict": verdict,
        "badge_cls": badge_cls,
        "detail": detail,
        "parallel_pass": target.parallel_trends_pass,
        "n_units": _ptbr_int(target.n_units),
        "estimate_txt": est_txt,
    }


def build_causal_headline(es_rows: list[EventStudySeriesRow]) -> tuple[str, str]:
    """Build an honest plain-Portuguese headline from Event-Study causal estimates."""
    post_2021 = [
        r for r in es_rows if r.treatment_col == "high_pix_2021_exposure" and r.event_time > 0
    ]
    sig_improved_outcomes = sorted(
        {
            _CAUSAL_OUTCOME_SHORT_PTBR.get(r.outcome_col, r.outcome_col)
            for r in post_2021
            if r.p_value < 0.05
            and (
                (r.outcome_col == "infant_mortality_rate" and r.estimate < 0.0)
                or (r.outcome_col != "infant_mortality_rate" and r.estimate > 0.0)
            )
        }
    )
    n_units = max((r.n_units for r in es_rows), default=0)
    n_outcomes = len({r.outcome_col for r in es_rows})

    if sig_improved_outcomes:
        listed = ", ".join(sig_improved_outcomes[:3])
        headline = (
            f"Cidades com mais Emendas Pix mostraram melhora estatística em {listed}, "
            "enquanto outros indicadores sociais não apresentaram diferença comprovada."
        )
    elif n_outcomes > 3:
        headline = (
            "Até agora, cidades que receberam mais Emendas Pix não melhoraram mais em educação, "
            "saúde, PIB ou emprego formal do que cidades parecidas."
        )
    else:
        headline = (
            "Até agora, cidades que receberam mais Emendas Pix não melhoraram mais no IDEB "
            "nem reduziram mais a mortalidade infantil do que cidades parecidas."
        )

    subheadline = (
        f"Acompanhamos até {_ptbr_int(n_units)} municípios em {max(n_outcomes, 1)} indicador(es) "
        "oficiais (2017–2024). Efeito nulo no curto prazo pode refletir tanto baixa focalização "
        "quanto tempo natural para obras e compras aparecerem nas estatísticas oficiais."
    )
    return headline, subheadline


def translate_quality_layer(layer: str) -> str:
    """Translate Medallion data-quality layer slug into plain PT-BR."""
    return _QUALITY_LAYER_PTBR.get(layer.strip().lower(), layer)
