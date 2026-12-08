"""NLP utilities for workplan specificity, thematic classification, price dispersion & CNAE."""

from __future__ import annotations

import logging
import re
import unicodedata

import numpy as np
import polars as pl
from pydantic import BaseModel, Field

from radar_emendas.modeling.anomaly import MAD_CONSISTENCY_CONSTANT
from radar_emendas.processing.normalization import normalize_text, parse_brl_amount

logger = logging.getLogger(__name__)


class WorkplanSpecificityScore(BaseModel):
    """Structured rubric evaluating how concrete a Transferegov workplan is."""

    amendment_id: str
    has_measurable_target: bool
    has_specific_location: bool
    has_unit_cost_breakdown: bool
    has_timeline: bool
    generic_phrase_detected: bool
    specificity_score: float = Field(ge=0.0, le=5.0)
    inferred_theme: str


_THEME_TAXONOMY: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "saude",
        (
            "SAUDE",
            "UBS",
            "UPA",
            "HOSPITAL",
            "AMBULANCIA",
            "MEDICAMENTO",
            "ATENCAO BASICA",
            "SAMU",
            "SUS",
            "ODONTOLOG",
            "ENFERMAGEM",
            "MACA",
            "RAIO X",
            "TOMOGRAF",
        ),
    ),
    (
        "infraestrutura_pavimentacao",
        (
            "PAVIMENTACAO",
            "ASFALTO",
            "ASFALTICA",
            "RECAPEAMENTO",
            "DRENAGEM",
            "CALCAMENTO",
            "BLOQUETE",
            "PARALELEPIPEDO",
            "ESTRADA",
            "RODOVIA",
            "PONTE",
            "INFRAESTRUTURA",
            "INFRAINSTRUTURA",
            "OBRAS E INSTALACOES",
            "OBRAS DE INFRA",
            "CONSTRUCAO",
            "REFORMA",
            "AMPLIACAO",
            "MOBILIDADE",
            "ILUMINACAO PUBLICA",
            "SANEAMENTO",
            "REDE DE AGUA",
        ),
    ),
    (
        "educacao",
        (
            "EDUCACAO",
            "ESCOLA",
            "CRECHE",
            "ENSINO",
            "ONIBUS ESCOLAR",
            "MERENDA",
            "DIDATICO",
            "ALUNO",
            "PEDAGOG",
            "BIBLIOTECA",
        ),
    ),
    (
        "agricultura_maquinas",
        (
            "TRATOR",
            "RETROESCAVADEIRA",
            "PATRULHA MECANIZADA",
            "MOTONIVELADORA",
            "PA CARREGADEIRA",
            "CAMINHAO BASCULANTE",
            "CAMINHAO PIPA",
            "AGRICULTURA",
            "AGROPECUARIA",
            "IMPLEMENTO AGRICOLA",
            "ROCO",
            "CALCARIO",
        ),
    ),
    (
        "assistencia_social",
        (
            "ASSISTENCIA SOCIAL",
            "CRAS",
            "CREAS",
            "VULNERABILIDADE",
            "CESTA BASICA",
            "IDOSO",
            "ACOLHIMENTO",
            "SEGURANCA ALIMENTAR",
        ),
    ),
    (
        "esporte_lazer",
        (
            "ESPORTE",
            "QUADRA POLIESPORTIVA",
            "GINASIO",
            "CAMPO DE FUTEBOL",
            "ARENINHA",
            "PRACA",
            "PARQUE",
            "LAZER",
        ),
    ),
    (
        "turismo_cultura",
        (
            "TURISMO",
            "CULTURA",
            "EVENTO",
            "FESTIVAL",
            "PATRIMONIO",
            "MUSEU",
            "TEATRO",
        ),
    ),
    (
        "meio_ambiente_animal",
        (
            "MEIO AMBIENTE",
            "ESTERILIZACAO",
            "CAES E GATOS",
            "CASTRACAO",
            "RESIDUOS",
            "COLETA SELETIVA",
            "SUSTENTABILIDADE",
            "ARBORIZACAO",
        ),
    ),
    (
        "habitacao",
        (
            "HABITACAO",
            "MORADIA",
            "CASAS POPULARES",
            "REGULARIZACAO FUNDIARIA",
        ),
    ),
    (
        "equipamentos_veiculos",
        (
            "AQUISICAO DE VEICULO",
            "AQUISICAO DE EQUIPAMENTO",
            "MOBILIARIO",
            "MAQUINARIO",
        ),
    ),
    (
        "seguranca",
        (
            "SEGURANCA PUBLICA",
            "GUARDA MUNICIPAL",
            "VIATURA",
            "VIDEOMONITORAMENTO",
            "DEFESA CIVIL",
            "BOMBEIRO",
        ),
    ),
    (
        "gestao_custeio_generico",
        (
            "GESTAO MUNICIPAL",
            "CUSTEIO",
            "DESPESAS CORRENTES",
            "MANUTENCAO DAS ATIVIDADES",
            "SERVICOS DIVERSOS",
            "FOLHA DE PAGAMENTO",
            "ADMINISTRACAO",
        ),
    ),
)

_MEASURABLE_RE = re.compile(
    r"\b(\d+[.,]?\d*\s*(?:KM|M2|M3|METROS?|UNIDADES?|UND|UN|LEITOS?|SALAS?|LOTES?|"
    r"AMBULANCIAS?|TRATORES?|RETROESCAVADEIRAS?|CAMINHOES|ONIBUS|VEICULOS?|"
    r"COMPUTADORES?|TABLETS?|EQUIPAMENTOS?|KITS?)|"
    r"PAVIMENTACAO|RECAPEAMENTO|CONSTRUCAO|REFORMA|AMPLIACAO|PERFURA[CA]O|"
    r"AMBULANCIA|TRATOR|RETROESCAVADEIRA)\b"
)
_LOCATION_RE = re.compile(
    r"\b(RUA|AVENIDA|AV|ESTRADA|VICINAL|RODOVIA|BAIRRO|DISTRITO|POVOADO|VILA|"
    r"COMUNIDADE|ZONA RURAL|UBS|UPA|HOSPITAL|ESCOLA|CRECHE|PRACA|QUADRA|TRECHO|"
    r"LOTEAMENTO|ASSENTAMENTO|SEDE DO MUNICIPIO|CENTRO)\b"
)
_COST_BREAKDOWN_RE = re.compile(
    r"(R\$|VALOR UNITARIO|CUSTEIO|INVESTIMENTO|LOTE\s+\d+|ITEM\s+\d+|ETAPA\s+\d+|"
    r"META\s+\d+|PLANILHA|ORCAMENT|AQUISICAO DE|CONTRATACAO DE)"
)
_TIMELINE_RE = re.compile(
    r"\b(\d+\s*(?:MES|MESES|DIAS?|ANOS?)|PRAZO|CRONOGRAMA|EXERCICIO|202[0-9]|BIMESTRE|SEMESTRE)\b"
)
_PLACEHOLDER_TEXT_RE = re.compile(
    r"(POSSUI MAIS DE UM EXECUTOR E OBJETO|CONSULTE O TRANSFEREGOV)"
)
_GENERIC_PHRASE_RE = re.compile(
    r"(GESTAO MUNICIPAL|DESPESAS CORRENTES|MANUTENCAO DAS ATIVIDADES|"
    r"SERVICOS DIVERSOS|OUTROS SERVICOS|FORNECIMENTO DE MATERIAIS PARA GESTAO|"
    r"APOIO A GESTAO|CUSTEIO GERAL|DESPESAS DE CUSTEIO|ATENDIMENTO A POPULACAO|"
    r"DE ACORDO COM O PLANO DE TRABALHO PROPOSTO|"
    r"EXECUCAO DA EMENDA DE TRANSFERENCIA ESPECIAL|INVESTIMENTO AO MUNICIPIO)"
)

_UNIT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(\d+(?:[.,]\d+)?)\s*(?:KM|QUILOMETROS?)\b"), "km"),
    (re.compile(r"\b(\d+(?:[.,]\d+)?)\s*(?:M2|M²|METROS?\s+QUADRADOS?)\b"), "m2"),
    (re.compile(r"\b(\d+(?:[.,]\d+)?)\s*(?:M3|M³|METROS?\s+CUBICOS?)\b"), "m3"),
    (re.compile(r"\b(\d+(?:[.,]\d+)?)\s*(?:AMBULANCIAS?)\b"), "veiculo_ambulancia"),
    (
        re.compile(
            r"\b(\d+(?:[.,]\d+)?)\s*(?:TRATOR(?:ES)?|RETROESCAVADEIRAS?|MOTONIVELADORAS?|"
            r"PA\s+CARREGADEIRAS?|PATRULHAS?\s+MECANIZADAS?)\b"
        ),
        "maquina_pesada",
    ),
    (
        re.compile(r"\b(\d+(?:[.,]\d+)?)\s*(?:ONIBUS|MICROONIBUS|VANS?|VEICULOS?|VIATURAS?)\b"),
        "veiculo",
    ),
    (
        re.compile(
            r"\b(\d+(?:[.,]\d+)?)\s*(?:COMPUTADORES?|NOTEBOOKS?|TABLETS?|IMPRESSORAS?)\b"
        ),
        "equipamento_ti",
    ),
    (
        re.compile(
            r"\b(\d+(?:[.,]\d+)?)\s*(?:UNIDADES?|UND|UNID|UN|KITS?|EQUIPAMENTOS?|LEITOS?)\b"
        ),
        "unidade",
    ),
)


def classify_policy_theme(text: str | None) -> str:
    """Classify a PT-BR workplan or contract object into a standardized policy theme."""
    norm = normalize_text(text)
    if not norm:
        return "outros"
    for theme, keywords in _THEME_TAXONOMY:
        if any(keyword in norm for keyword in keywords):
            return theme
    return "outros"


def score_workplan_text(
    amendment_id: str,
    text: str | None,
    *,
    execution_months: int | None = None,
) -> WorkplanSpecificityScore:
    """Evaluate workplan specificity (0..5) and vagueness signals on PT-BR object text."""
    norm = normalize_text(text)
    has_measurable = bool(_MEASURABLE_RE.search(norm)) if norm else False
    has_location = bool(_LOCATION_RE.search(norm)) if norm else False
    has_cost = bool(_COST_BREAKDOWN_RE.search(norm)) if norm else False
    has_timeline = (bool(_TIMELINE_RE.search(norm)) if norm else False) or (
        execution_months is not None and execution_months > 0
    )
    is_short = len(norm) < 30
    generic_detected = is_short or bool(_GENERIC_PHRASE_RE.search(norm))

    raw_score = 1.25 * (
        int(has_measurable) + int(has_location) + int(has_cost) + int(has_timeline)
    )
    if generic_detected:
        raw_score -= 1.25
    score = round(min(max(raw_score, 0.0), 5.0), 2)

    return WorkplanSpecificityScore(
        amendment_id=amendment_id,
        has_measurable_target=has_measurable,
        has_specific_location=has_location,
        has_unit_cost_breakdown=has_cost,
        has_timeline=has_timeline,
        generic_phrase_detected=generic_detected,
        specificity_score=score,
        inferred_theme=classify_policy_theme(norm),
    )


def _strip_accents_upper(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).upper()


def extract_unit_quantity(text: str | None) -> tuple[float | None, str | None]:
    """Extract `(quantity, normalized_unit)` from a PT-BR workplan or procurement text."""
    if not text:
        return None, None
    upper = _strip_accents_upper(str(text))
    for pattern, unit_name in _UNIT_PATTERNS:
        match = pattern.search(upper)
        if match:
            qty = parse_brl_amount(match.group(1))
            if qty > 0.0:
                return qty, unit_name
    return None, None


def score_workplans_dataframe(
    df: pl.DataFrame,
    *,
    id_col: str = "workplan_key",
    text_col: str = "object_text",
    amount_col: str = "amount_brl",
    months_col: str = "execution_months",
) -> pl.DataFrame:
    """Score a Polars DataFrame of workplans/contracts with NLP specificity and unit metrics."""
    if df.is_empty():
        return df.with_columns(
            pl.lit(False).alias("has_measurable_target"),
            pl.lit(False).alias("has_specific_location"),
            pl.lit(False).alias("has_unit_cost_breakdown"),
            pl.lit(False).alias("has_timeline"),
            pl.lit(False).alias("is_placeholder_text"),
            pl.lit(True).alias("generic_phrase_detected"),
            pl.lit(0.0, dtype=pl.Float64).alias("specificity_score"),
            pl.lit(100.0, dtype=pl.Float64).alias("vagueness_index"),
            pl.lit("outros").alias("inferred_theme"),
            pl.lit(None, dtype=pl.Float64).alias("extracted_quantity"),
            pl.lit(None, dtype=pl.String).alias("extracted_unit"),
            pl.lit(None, dtype=pl.Float64).alias("implied_unit_price_brl"),
        )

    records: list[dict[str, object]] = []
    has_months = months_col in df.columns
    for row in df.iter_rows(named=True):
        item_id = str(row.get(id_col) or "")
        text = row.get(text_col)
        norm_text = normalize_text(text)
        is_placeholder = bool(_PLACEHOLDER_TEXT_RE.search(norm_text)) if norm_text else False
        months = row.get(months_col) if has_months else None
        scored = score_workplan_text(item_id, text, execution_months=months)
        qty, unit = extract_unit_quantity(text)
        amount = float(row.get(amount_col) or 0.0)
        implied_unit_price = (
            (amount / qty) if (qty is not None and qty > 0.0 and amount > 0.0) else None
        )
        generic_flag = False if is_placeholder else scored.generic_phrase_detected
        records.append(
            {
                "has_measurable_target": scored.has_measurable_target,
                "has_specific_location": scored.has_specific_location,
                "has_unit_cost_breakdown": scored.has_unit_cost_breakdown,
                "has_timeline": scored.has_timeline,
                "is_placeholder_text": is_placeholder,
                "generic_phrase_detected": generic_flag,
                "specificity_score": scored.specificity_score,
                "vagueness_index": round((5.0 - scored.specificity_score) / 5.0 * 100.0, 2),
                "inferred_theme": scored.inferred_theme,
                "extracted_quantity": qty,
                "extracted_unit": unit,
                "implied_unit_price_brl": implied_unit_price,
            }
        )

    metrics_df = pl.DataFrame(
        records,
        schema={
            "has_measurable_target": pl.Boolean,
            "has_specific_location": pl.Boolean,
            "has_unit_cost_breakdown": pl.Boolean,
            "has_timeline": pl.Boolean,
            "is_placeholder_text": pl.Boolean,
            "generic_phrase_detected": pl.Boolean,
            "specificity_score": pl.Float64,
            "vagueness_index": pl.Float64,
            "inferred_theme": pl.String,
            "extracted_quantity": pl.Float64,
            "extracted_unit": pl.String,
            "implied_unit_price_brl": pl.Float64,
        },
    )
    return pl.concat([df, metrics_df], how="horizontal")


def detect_unit_price_dispersion(
    df: pl.DataFrame,
    *,
    text_col: str = "object_text",
    price_col: str = "implied_unit_price_brl",
    year_col: str = "fiscal_year",
    unit_col: str = "extracted_unit",
    min_cluster_size: int = 5,
    zscore_threshold: float = 3.5,
) -> pl.DataFrame:
    """Cluster comparable unit items via TF-IDF + HDBSCAN and flag unit-price dispersion.

    Clustering and MAD dispersion are computed strictly inside `(fiscal_year, extracted_unit)`
    cohorts to respect fiscal-year temporal boundaries.
    """
    if df.is_empty():
        return df.with_columns(
            pl.lit(None, dtype=pl.Int32).alias("nlp_cluster_id"),
            pl.lit(None, dtype=pl.Float64).alias("unit_price_modified_z"),
            pl.lit(False).alias("is_unit_price_outlier"),
            pl.lit("normal", dtype=pl.String).alias("unit_price_tail"),
        )

    indexed = df.with_row_index("_nlp_row_idx")
    not_placeholder = (
        ~pl.col("is_placeholder_text").fill_null(False)
        if "is_placeholder_text" in df.columns
        else pl.lit(True)
    )
    eligible_cond = (
        pl.col(price_col).is_not_null()
        & (pl.col(price_col) > 0.0)
        & pl.col(unit_col).is_not_null()
        & pl.col(year_col).is_not_null()
        & not_placeholder
    )
    eligible = indexed.filter(eligible_cond)
    ineligible = indexed.filter(~eligible_cond).with_columns(
        pl.lit(None, dtype=pl.Int32).alias("nlp_cluster_id"),
        pl.lit(None, dtype=pl.Float64).alias("unit_price_modified_z"),
        pl.lit(False).alias("is_unit_price_outlier"),
        pl.lit("normal", dtype=pl.String).alias("unit_price_tail"),
    )

    if eligible.is_empty():
        return indexed.with_columns(
            pl.lit(None, dtype=pl.Int32).alias("nlp_cluster_id"),
            pl.lit(None, dtype=pl.Float64).alias("unit_price_modified_z"),
            pl.lit(False).alias("is_unit_price_outlier"),
            pl.lit("normal", dtype=pl.String).alias("unit_price_tail"),
        ).drop("_nlp_row_idx")

    try:
        from sklearn.cluster import HDBSCAN
        from sklearn.feature_extraction.text import TfidfVectorizer

        has_sklearn = True
    except ImportError:  # pragma: no cover
        has_sklearn = False

    clustered_parts: list[pl.DataFrame] = []
    for part in eligible.partition_by([year_col, unit_col], maintain_order=True):
        n_rows = part.height
        if has_sklearn and n_rows >= max(min_cluster_size * 2, 10):
            texts = [normalize_text(t) for t in part[text_col].to_list()]
            try:
                matrix = TfidfVectorizer(max_features=300, min_df=1).fit_transform(texts)
                labels = HDBSCAN(
                    min_cluster_size=min_cluster_size,
                    copy=True,
                ).fit_predict(matrix.toarray())
                cluster_ids = [int(lbl) if int(lbl) >= 0 else 0 for lbl in labels]
            except Exception as exc:  # pragma: no cover
                logger.debug("HDBSCAN fallback to single cohort cluster: %s", exc)
                cluster_ids = [0] * n_rows
        else:
            cluster_ids = [0] * n_rows

        prices = np.log1p(part[price_col].to_numpy())
        cluster_arr = np.asarray(cluster_ids, dtype=np.int32)
        z_scores = np.zeros(n_rows, dtype=float)
        for cid in np.unique(cluster_arr):
            mask = cluster_arr == cid
            subset = prices[mask]
            if subset.size < min_cluster_size:
                continue
            med = float(np.median(subset))
            mad = float(np.median(np.abs(subset - med)))
            effective_mad = max(mad, 0.05)
            z_scores[mask] = MAD_CONSISTENCY_CONSTANT * (subset - med) / effective_mad

        outliers = z_scores >= zscore_threshold
        tails = [
            "high" if z >= zscore_threshold else ("low" if z <= -zscore_threshold else "normal")
            for z in z_scores.tolist()
        ]
        clustered_parts.append(
            part.with_columns(
                pl.Series("nlp_cluster_id", cluster_arr, dtype=pl.Int32),
                pl.Series("unit_price_modified_z", np.round(z_scores, 4), dtype=pl.Float64),
                pl.Series("is_unit_price_outlier", outliers, dtype=pl.Boolean),
                pl.Series("unit_price_tail", tails, dtype=pl.String),
            )
        )

    combined = pl.concat([*clustered_parts, ineligible], how="vertical").sort("_nlp_row_idx")
    return combined.drop("_nlp_row_idx")


def max_cnae_cosine_similarity(
    contract_embedding: np.ndarray,
    cnae_embeddings: list[np.ndarray],
) -> float:
    """Return the highest cosine similarity across primary and all secondary CNAEs.

    Evaluating all registered CNAEs prevents false positives when a supplier
    executes a legitimate contract under a secondary economic activity.
    """
    if not cnae_embeddings:
        raise ValueError("cnae_embeddings must contain at least one embedding vector.")

    contract_norm = float(np.linalg.norm(contract_embedding))
    if contract_norm == 0.0:
        return 0.0

    best_similarity = -1.0
    for cnae_vec in cnae_embeddings:
        cnae_norm = float(np.linalg.norm(cnae_vec))
        if cnae_norm == 0.0:
            similarity = 0.0
        else:
            similarity = float(np.dot(contract_embedding, cnae_vec) / (contract_norm * cnae_norm))
        best_similarity = max(best_similarity, similarity)
    return best_similarity


def compute_cnae_text_alignment(
    object_texts: list[str],
    cnae_descriptions: list[str],
) -> float:
    """Compute max cosine similarity between object descriptions and all CNAE descriptions.

    Evaluates primary and all secondary CNAEs via character n-gram TF-IDF vectors so
    legitimate secondary-CNAE executions are never misclassified as mismatches.
    """
    cleaned_objects = [normalize_text(text) for text in object_texts if normalize_text(text)]
    cleaned_cnaes = [normalize_text(desc) for desc in cnae_descriptions if normalize_text(desc)]
    if not cleaned_objects or not cleaned_cnaes:
        return 0.0

    from sklearn.feature_extraction.text import TfidfVectorizer

    combined_obj = " ".join(cleaned_objects)
    corpus = [combined_obj, *cleaned_cnaes]
    try:
        matrix = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit_transform(corpus)
    except ValueError:
        return 0.0

    dense = matrix.toarray()
    obj_vec = dense[0]
    cnae_vecs = [dense[i] for i in range(1, dense.shape[0])]
    return round(max_cnae_cosine_similarity(obj_vec, cnae_vecs), 4)
