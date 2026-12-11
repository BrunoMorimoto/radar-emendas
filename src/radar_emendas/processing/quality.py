"""Data quality, input/output reconciliation, and reliability controls for Wave 1."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from radar_emendas.config import Settings
from radar_emendas.ingestion.base import compute_sha256
from radar_emendas.processing.database import DuckDBManager

logger = logging.getLogger(__name__)


class CheckStatus(StrEnum):
    """Severity outcome of an automated data quality control."""

    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"


class QualityCheckResult(BaseModel):
    """Single auditable data-quality assertion across input, staging, mart, or output layers."""

    check_id: str
    layer: str
    name: str
    status: CheckStatus
    metric_value: float | None = None
    threshold: str | None = None
    details: str


class DataQualityReport(BaseModel):
    """Consolidated reliability report persisted to DuckDB and exposed via CLI/Dashboard."""

    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    overall_status: CheckStatus
    passed_count: int
    warned_count: int
    failed_count: int
    checks: list[QualityCheckResult]


def _table_exists(db_manager: DuckDBManager, schema_name: str, table_name: str) -> bool:
    rows = db_manager.query_fetchall(
        """
        SELECT 1
        FROM information_schema.tables
        WHERE table_schema = ? AND table_name = ?
        """,
        [schema_name, table_name],
    )
    return bool(rows)


def _scalar(
    db_manager: DuckDBManager,
    sql: str,
    params: list[Any] | None = None,
) -> Any:
    rows = db_manager.query_fetchall(sql, params)
    return rows[0][0] if rows else None


def _check_raw_integrity(db_manager: DuckDBManager) -> list[QualityCheckResult]:
    checks: list[QualityCheckResult] = []
    if not _table_exists(db_manager, "raw", "ingestion_audit"):
        return [
            QualityCheckResult(
                check_id="raw_audit_table",
                layer="raw",
                name="Tabela de auditoria raw.ingestion_audit",
                status=CheckStatus.FAIL,
                details="Tabela raw.ingestion_audit não encontrada. Execute `init-db` e `ingest`.",
            )
        ]

    rows = db_manager.query_fetchall(
        """
        SELECT source_name, local_path, sha256, size_bytes
        FROM (
            SELECT
                source_name,
                local_path,
                sha256,
                size_bytes,
                ROW_NUMBER() OVER (PARTITION BY local_path ORDER BY fetched_at DESC) AS rn
            FROM raw.ingestion_audit
        )
        WHERE rn = 1
        """
    )
    if not rows:
        checks.append(
            QualityCheckResult(
                check_id="raw_artifacts_present",
                layer="raw",
                name="Artefatos raw registrados",
                status=CheckStatus.WARN,
                metric_value=0.0,
                threshold=">= 1",
                details="Nenhum artefato registrado em raw.ingestion_audit ainda.",
            )
        )
        return checks

    missing = 0
    mismatched = 0
    for _source, local_path_str, expected_sha, expected_size in rows:
        path = Path(local_path_str)
        if not path.exists() or (int(expected_size or 0) > 0 and path.stat().st_size == 0):
            missing += 1
            continue
        actual_sha = compute_sha256(path)
        if actual_sha != expected_sha:
            mismatched += 1

    total = len(rows)
    if missing == 0 and mismatched == 0:
        status = CheckStatus.PASS
        details = f"Todos os {total} arquivos raw existem e batem 100% com o SHA-256 auditado."
    else:
        status = CheckStatus.FAIL
        details = (
            f"De {total} artefatos auditados: {missing} ausente(s)/vazio(s), "
            f"{mismatched} com divergência de SHA-256."
        )
    checks.append(
        QualityCheckResult(
            check_id="raw_sha256_integrity",
            layer="raw",
            name="Integridade SHA-256 dos arquivos raw",
            status=status,
            metric_value=float(total - missing - mismatched),
            threshold=f"== {total}",
            details=details,
        )
    )
    return checks


def _check_dimensions_and_keys(db_manager: DuckDBManager) -> list[QualityCheckResult]:
    checks: list[QualityCheckResult] = []
    if not _table_exists(db_manager, "marts", "dim_municipalities"):
        checks.append(
            QualityCheckResult(
                check_id="dim_municipalities_exists",
                layer="marts",
                name="Dimensão de municípios IBGE",
                status=CheckStatus.FAIL,
                details="Tabela marts.dim_municipalities ausente.",
            )
        )
        return checks

    total_muni = int(_scalar(db_manager, "SELECT COUNT(*) FROM marts.dim_municipalities") or 0)
    distinct_ibge = int(
        _scalar(db_manager, "SELECT COUNT(DISTINCT ibge_code) FROM marts.dim_municipalities") or 0
    )
    null_pop = int(
        _scalar(
            db_manager,
            "SELECT COUNT(*) FROM marts.dim_municipalities "
            "WHERE population_reference IS NULL OR population_reference <= 0",
        )
        or 0
    )

    pk_ok = total_muni == distinct_ibge and total_muni > 0
    checks.append(
        QualityCheckResult(
            check_id="dim_municipalities_pk",
            layer="marts",
            name="Unicidade de códigos IBGE (7 dígitos)",
            status=CheckStatus.PASS if pk_ok else CheckStatus.FAIL,
            metric_value=float(distinct_ibge),
            threshold=f"== {total_muni}",
            details=f"{distinct_ibge} códigos IBGE distintos para {total_muni} registros.",
        )
    )
    checks.append(
        QualityCheckResult(
            check_id="dim_municipalities_population",
            layer="marts",
            name="Cobertura populacional IBGE",
            status=CheckStatus.PASS if null_pop == 0 else CheckStatus.WARN,
            metric_value=float(total_muni - null_pop),
            threshold="0 nulos/<=0",
            details=f"{null_pop} município(s) sem população válida em marts.dim_municipalities.",
        )
    )

    if _table_exists(db_manager, "marts", "fct_municipality_year_funding"):
        total_rows = int(
            _scalar(db_manager, "SELECT COUNT(*) FROM marts.fct_municipality_year_funding") or 0
        )
        distinct_keys = int(
            _scalar(
                db_manager,
                "SELECT COUNT(*) FROM ("
                "SELECT DISTINCT source_system, fiscal_year, ibge_code "
                "FROM marts.fct_municipality_year_funding)",
            )
            or 0
        )
        neg_amounts = int(
            _scalar(
                db_manager,
                "SELECT COUNT(*) FROM marts.fct_municipality_year_funding WHERE amount_brl <= 0",
            )
            or 0
        )
        checks.append(
            QualityCheckResult(
                check_id="fct_funding_grain_uniqueness",
                layer="marts",
                name="Unicidade do grão (fonte × ano × município)",
                status=CheckStatus.PASS if total_rows == distinct_keys else CheckStatus.FAIL,
                metric_value=float(distinct_keys),
                threshold=f"== {total_rows}",
                details=f"{distinct_keys} chaves únicas em {total_rows} linhas.",
            )
        )
        checks.append(
            QualityCheckResult(
                check_id="fct_funding_positive_amounts",
                layer="marts",
                name="Valores monetários estritamente positivos",
                status=CheckStatus.PASS if neg_amounts == 0 else CheckStatus.FAIL,
                metric_value=float(neg_amounts),
                threshold="== 0",
                details=f"{neg_amounts} linha(s) com amount_brl <= 0 no mart municipal.",
            )
        )
    return checks


def _check_reconciliation_and_match_rates(db_manager: DuckDBManager) -> list[QualityCheckResult]:
    checks: list[QualityCheckResult] = []

    if _table_exists(db_manager, "staging", "emendas_pix") and _table_exists(
        db_manager, "marts", "fct_municipality_year_funding"
    ):
        row = db_manager.query_fetchall(
            """
            SELECT
                COUNT(*),
                SUM(CASE WHEN ibge_code IS NOT NULL THEN 1 ELSE 0 END),
                COALESCE(SUM(amount_total_brl), 0.0),
                COALESCE(
                    SUM(CASE WHEN ibge_code IS NOT NULL THEN amount_total_brl ELSE 0.0 END),
                    0.0
                )
            FROM staging.emendas_pix
            WHERE fiscal_year IS NOT NULL AND amount_total_brl > 0
            """
        )[0]
        total_cnt, matched_cnt, total_brl, matched_brl = (
            int(row[0] or 0),
            int(row[1] or 0),
            float(row[2] or 0.0),
            float(row[3] or 0.0),
        )
        match_rate = (100.0 * matched_cnt / total_cnt) if total_cnt else 0.0
        mart_brl = float(
            _scalar(
                db_manager,
                "SELECT COALESCE(SUM(amount_brl), 0.0) "
                "FROM marts.fct_municipality_year_funding "
                "WHERE source_system = 'transferegov_pix'",
            )
            or 0.0
        )
        diff_brl = abs(matched_brl - mart_brl)

        tfe_status = (
            CheckStatus.PASS
            if match_rate >= 85.0
            else (CheckStatus.WARN if match_rate >= 50.0 else CheckStatus.FAIL)
        )
        checks.append(
            QualityCheckResult(
                check_id="transferegov_ibge_match_rate",
                layer="reconciliation",
                name="Taxa de vinculação IBGE — Transferegov Emendas Pix",
                status=tfe_status,
                metric_value=round(match_rate, 2),
                threshold=">= 85% (restante pode ser ente estadual/DF)",
                details=(
                    f"{matched_cnt}/{total_cnt} planos ({match_rate:.2f}%) vinculados a municípios "
                    f"IBGE (R$ {matched_brl:,.2f} de R$ {total_brl:,.2f})."
                ),
            )
        )
        checks.append(
            QualityCheckResult(
                check_id="transferegov_financial_conservation",
                layer="reconciliation",
                name="Reconciliação financeira Staging vs. Mart (Transferegov)",
                status=CheckStatus.PASS if diff_brl <= 1.0 else CheckStatus.FAIL,
                metric_value=round(diff_brl, 4),
                threshold="<= R$ 1,00",
                details=(
                    f"Diferença Staging municipal (R$ {matched_brl:,.2f}) vs. Mart "
                    f"(R$ {mart_brl:,.2f}): R$ {diff_brl:,.4f}."
                ),
            )
        )

    if _table_exists(db_manager, "staging", "cgu_amendments") and _table_exists(
        db_manager, "marts", "fct_municipality_year_funding"
    ):
        row = db_manager.query_fetchall(
            """
            SELECT
                COUNT(*),
                SUM(CASE WHEN ibge_code IS NOT NULL THEN 1 ELSE 0 END),
                COALESCE(SUM(GREATEST(amount_committed_brl, amount_paid_brl)), 0.0),
                COALESCE(
                    SUM(
                        CASE
                            WHEN ibge_code IS NOT NULL
                            THEN GREATEST(amount_committed_brl, amount_paid_brl)
                            ELSE 0.0
                        END
                    ),
                    0.0
                )
            FROM staging.cgu_amendments
            WHERE fiscal_year IS NOT NULL AND GREATEST(amount_committed_brl, amount_paid_brl) > 0
            """
        )[0]
        total_cnt, matched_cnt, total_brl, matched_brl = (
            int(row[0] or 0),
            int(row[1] or 0),
            float(row[2] or 0.0),
            float(row[3] or 0.0),
        )
        match_rate = (100.0 * matched_cnt / total_cnt) if total_cnt else 0.0
        mart_brl = float(
            _scalar(
                db_manager,
                "SELECT COALESCE(SUM(amount_brl), 0.0) "
                "FROM marts.fct_municipality_year_funding "
                "WHERE source_system = 'cgu_amendments'",
            )
            or 0.0
        )
        diff_brl = abs(matched_brl - mart_brl)

        cgu_status = (
            CheckStatus.PASS
            if match_rate >= 15.0
            else (CheckStatus.WARN if match_rate > 0.0 else CheckStatus.FAIL)
        )
        checks.append(
            QualityCheckResult(
                check_id="cgu_municipal_coverage",
                layer="reconciliation",
                name="Cobertura municipal IBGE — CGU Emendas",
                status=cgu_status,
                metric_value=round(match_rate, 2),
                threshold=">= 15% (restante no consolidado é Múltiplo / Sem informação)",
                details=(
                    f"{matched_cnt}/{total_cnt} emendas ({match_rate:.2f}%) com município IBGE "
                    f"(R$ {matched_brl:,.2f} de R$ {total_brl:,.2f})."
                ),
            )
        )
        checks.append(
            QualityCheckResult(
                check_id="cgu_financial_conservation",
                layer="reconciliation",
                name="Reconciliação financeira Staging vs. Mart (CGU)",
                status=CheckStatus.PASS if diff_brl <= 1.0 else CheckStatus.FAIL,
                metric_value=round(diff_brl, 4),
                threshold="<= R$ 1,00",
                details=(
                    f"Diferença Staging municipal (R$ {matched_brl:,.2f}) vs. Mart "
                    f"(R$ {mart_brl:,.2f}): R$ {diff_brl:,.4f}."
                ),
            )
        )

    if _table_exists(db_manager, "staging", "tse_votes_municipality"):
        row = db_manager.query_fetchall(
            """
            SELECT
                COUNT(*),
                SUM(CASE WHEN ibge_code IS NOT NULL THEN 1 ELSE 0 END)
            FROM staging.tse_votes_municipality
            """
        )[0]
        total_cnt, matched_cnt = int(row[0] or 0), int(row[1] or 0)
        match_rate = (100.0 * matched_cnt / total_cnt) if total_cnt else 0.0
        tse_status = (
            CheckStatus.PASS
            if match_rate >= 98.0
            else (CheckStatus.WARN if match_rate >= 90.0 else CheckStatus.FAIL)
        )
        checks.append(
            QualityCheckResult(
                check_id="tse_ibge_match_rate",
                layer="reconciliation",
                name="Taxa de vinculação IBGE — TSE Votação Municipal",
                status=tse_status,
                metric_value=round(match_rate, 2),
                threshold=">= 98%",
                details=(
                    f"{matched_cnt}/{total_cnt} registros TSE ({match_rate:.2f}%) "
                    "vinculados ao IBGE."
                ),
            )
        )

    if _table_exists(db_manager, "marts", "dim_author_electoral_map"):
        row = db_manager.query_fetchall(
            """
            SELECT
                SUM(CASE WHEN author_type = 'individual' THEN 1 ELSE 0 END),
                SUM(
                    CASE
                        WHEN author_type = 'individual' AND author_matched_tse
                        THEN 1 ELSE 0
                    END
                ),
                SUM(CASE WHEN author_type = 'collective' THEN 1 ELSE 0 END)
            FROM marts.dim_author_electoral_map
            """
        )[0]
        indiv_cnt, matched_indiv, coll_cnt = int(row[0] or 0), int(row[1] or 0), int(row[2] or 0)
        indiv_rate = (100.0 * matched_indiv / indiv_cnt) if indiv_cnt else 0.0
        auth_status = (
            CheckStatus.PASS
            if indiv_rate >= 75.0
            else (CheckStatus.WARN if indiv_rate >= 50.0 else CheckStatus.FAIL)
        )
        checks.append(
            QualityCheckResult(
                check_id="author_tse_resolution_rate",
                layer="reconciliation",
                name="Resolução de autores individuais no TSE",
                status=auth_status,
                metric_value=round(indiv_rate, 2),
                threshold=">= 75% dos autores individuais",
                details=(
                    f"{matched_indiv}/{indiv_cnt} autores individuais ({indiv_rate:.2f}%) "
                    f"resolvidos no TSE ({coll_cnt} autores coletivos isolados)."
                ),
            )
        )

    if _table_exists(db_manager, "staging", "cgu_favorecidos"):
        row = db_manager.query_fetchall(
            """
            SELECT
                COUNT(*),
                SUM(CASE WHEN ibge_code IS NOT NULL THEN 1 ELSE 0 END)
            FROM staging.cgu_favorecidos
            """
        )[0]
        fav_total, fav_matched = int(row[0] or 0), int(row[1] or 0)
        fav_rate = (100.0 * fav_matched / fav_total) if fav_total else 0.0
        fav_status = (
            CheckStatus.PASS
            if fav_rate >= 90.0
            else (CheckStatus.WARN if fav_rate >= 70.0 else CheckStatus.FAIL)
        )
        checks.append(
            QualityCheckResult(
                check_id="cgu_favorecidos_ibge_coverage",
                layer="reconciliation",
                name="Taxa de vinculação IBGE — CGU PorFavorecido",
                status=fav_status,
                metric_value=round(fav_rate, 2),
                threshold=">= 90%",
                details=(
                    f"{fav_matched}/{fav_total} pagamentos a favorecidos ({fav_rate:.2f}%) "
                    "vinculados ao IBGE."
                ),
            )
        )

    return checks


def _check_output_model_reliability(db_manager: DuckDBManager) -> list[QualityCheckResult]:
    checks: list[QualityCheckResult] = []
    if not _table_exists(db_manager, "features", "municipality_year_scored"):
        checks.append(
            QualityCheckResult(
                check_id="features_scored_exists",
                layer="features",
                name="Tabela de saída features.municipality_year_scored",
                status=CheckStatus.WARN,
                details="Tabela ainda não materializada. Execute `uv run radar-emendas score`.",
            )
        )
        return checks

    row = db_manager.query_fetchall(
        """
        SELECT
            COUNT(*),
            SUM(CASE WHEN atypicality_score IS NULL OR isnan(atypicality_score)
                     OR atypicality_score < 0 OR atypicality_score > 100 THEN 1 ELSE 0 END),
            SUM(CASE WHEN modified_z_score IS NULL OR isnan(modified_z_score)
                     OR isinf(modified_z_score) THEN 1 ELSE 0 END),
            SUM(CASE WHEN pix_share < 0 OR pix_share > 1.0001 THEN 1 ELSE 0 END),
            SUM(CASE WHEN author_hhi < 0 OR author_hhi > 1.0001 THEN 1 ELSE 0 END),
            SUM(CASE WHEN is_statistical_outlier THEN 1 ELSE 0 END)
        FROM features.municipality_year_scored
        """
    )[0]
    total, bad_score, bad_z, bad_pix, bad_hhi, outliers = (int(x or 0) for x in row)
    outlier_rate = (100.0 * outliers / total) if total else 0.0

    domain_ok = bad_score == 0 and bad_z == 0 and total > 0
    checks.append(
        QualityCheckResult(
            check_id="output_score_domain",
            layer="features",
            name="Domínio válido de atypicality_score (0..100) e Modified Z-Score",
            status=CheckStatus.PASS if domain_ok else CheckStatus.FAIL,
            metric_value=float(bad_score + bad_z),
            threshold="== 0 inválidos",
            details=(
                f"{total} coortes município×ano pontuadas; "
                f"{bad_score} scores fora de [0,100]/NaN e {bad_z} z-scores inválidos."
            ),
        )
    )
    checks.append(
        QualityCheckResult(
            check_id="output_bounded_ratios",
            layer="features",
            name="Limites matemáticos de pix_share e author_hhi em [0, 1]",
            status=CheckStatus.PASS if (bad_pix == 0 and bad_hhi == 0) else CheckStatus.FAIL,
            metric_value=float(bad_pix + bad_hhi),
            threshold="== 0 violações",
            details=f"{bad_pix} violações em pix_share e {bad_hhi} em author_hhi.",
        )
    )
    sanity_status = (
        CheckStatus.PASS
        if outlier_rate <= 15.0
        else (CheckStatus.WARN if outlier_rate <= 30.0 else CheckStatus.FAIL)
    )
    checks.append(
        QualityCheckResult(
            check_id="output_outlier_rate_sanity",
            layer="features",
            name="Sanidade da taxa de outliers estatísticos",
            status=sanity_status,
            metric_value=round(outlier_rate, 2),
            threshold="<= 15%",
            details=(
                f"{outliers}/{total} registros ({outlier_rate:.2f}%) "
                "marcados como outliers estatísticos."
            ),
        )
    )
    return checks


def _check_wave2_nlp_quality(db_manager: DuckDBManager) -> list[QualityCheckResult]:
    checks: list[QualityCheckResult] = []
    if _table_exists(db_manager, "marts", "fct_workplans_unified"):
        bad_uf_cnt = int(
            _scalar(
                db_manager,
                "SELECT COUNT(*) FROM marts.fct_workplans_unified "
                "WHERE uf IS NOT NULL AND LENGTH(TRIM(uf)) <> 2",
            )
            or 0
        )
        checks.append(
            QualityCheckResult(
                check_id="workplan_uf_validity",
                layer="marts",
                name="Validade da sigla UF (2 caracteres) nos planos de trabalho",
                status=CheckStatus.PASS if bad_uf_cnt == 0 else CheckStatus.FAIL,
                metric_value=float(bad_uf_cnt),
                threshold="== 0 UFs inválidas",
                details=f"{bad_uf_cnt} registro(s) com UF diferente de 2 caracteres.",
            )
        )

    if _table_exists(db_manager, "features", "workplan_nlp_scored"):
        row = db_manager.query_fetchall(
            """
            SELECT
                COUNT(*),
                SUM(
                    CASE
                        WHEN object_text IS NOT NULL AND TRIM(object_text) <> ''
                        THEN 1 ELSE 0
                    END
                ),
                SUM(
                    CASE
                        WHEN specificity_score IS NULL OR isnan(specificity_score)
                             OR specificity_score < 0 OR specificity_score > 5
                             OR vagueness_index IS NULL OR isnan(vagueness_index)
                             OR vagueness_index < 0 OR vagueness_index > 100
                        THEN 1 ELSE 0
                    END
                )
            FROM features.workplan_nlp_scored
            """
        )[0]
        total, with_text, bad_scores = int(row[0] or 0), int(row[1] or 0), int(row[2] or 0)
        text_rate = (100.0 * with_text / total) if total else 0.0
        cov_status = (
            CheckStatus.PASS
            if text_rate >= 80.0
            else (CheckStatus.WARN if text_rate >= 50.0 else CheckStatus.FAIL)
        )
        checks.append(
            QualityCheckResult(
                check_id="workplan_text_coverage",
                layer="features",
                name="Cobertura textual dos planos de trabalho (Onda 2)",
                status=cov_status,
                metric_value=round(text_rate, 2),
                threshold=">= 80%",
                details=f"{with_text}/{total} planos de trabalho ({text_rate:.2f}%) com texto.",
            )
        )
        checks.append(
            QualityCheckResult(
                check_id="workplan_nlp_score_domain",
                layer="features",
                name="Domínio válido de specificity_score [0,5] e vagueness_index [0,100]",
                status=CheckStatus.PASS if (bad_scores == 0 and total > 0) else CheckStatus.FAIL,
                metric_value=float(bad_scores),
                threshold="== 0 inválidos",
                details=f"{bad_scores} registro(s) com score NLP inválido em {total} linhas.",
            )
        )

    if _table_exists(db_manager, "marts", "fct_pncp_contracts"):
        row = db_manager.query_fetchall(
            """
            SELECT
                COUNT(*),
                SUM(CASE WHEN contract_value_brl < 0 THEN 1 ELSE 0 END)
            FROM marts.fct_pncp_contracts
            """
        )[0]
        pncp_cnt, neg_cnt = int(row[0] or 0), int(row[1] or 0)
        if neg_cnt > 0:
            pncp_status = CheckStatus.FAIL
        elif pncp_cnt > 0:
            pncp_status = CheckStatus.PASS
        else:
            pncp_status = CheckStatus.WARN
        checks.append(
            QualityCheckResult(
                check_id="pncp_contracts_loaded",
                layer="marts",
                name="Integridade dos contratos PNCP carregados (Onda 2)",
                status=pncp_status,
                metric_value=float(pncp_cnt),
                threshold="> 0 contratos e 0 valores negativos",
                details=f"{pncp_cnt} contratos PNCP carregados; {neg_cnt} valor(es) negativo(s).",
            )
        )

    return checks


def _check_wave3_graph_quality(db_manager: DuckDBManager) -> list[QualityCheckResult]:
    checks: list[QualityCheckResult] = []
    if _table_exists(db_manager, "marts", "dim_companies") and _table_exists(
        db_manager, "marts", "dim_company_cnaes"
    ):
        total_comp = int(_scalar(db_manager, "SELECT COUNT(*) FROM marts.dim_companies") or 0)
        with_cnae = int(
            _scalar(
                db_manager,
                """
                SELECT COUNT(DISTINCT c.cnpj)
                FROM marts.dim_companies AS c
                INNER JOIN marts.dim_company_cnaes AS n
                    ON c.cnpj = n.cnpj
                """,
            )
            or 0
        )
        cov_rate = (100.0 * with_cnae / total_comp) if total_comp else 0.0
        cnae_status = (
            CheckStatus.PASS
            if cov_rate == 100.0 and total_comp > 0
            else (CheckStatus.WARN if cov_rate >= 90.0 else CheckStatus.FAIL)
        )
        checks.append(
            QualityCheckResult(
                check_id="rfb_cnaes_coverage",
                layer="marts",
                name="Cobertura completa de CNAEs (primário + secundários) nas empresas RFB",
                status=cnae_status,
                metric_value=round(cov_rate, 2),
                threshold="== 100%",
                details=f"{with_cnae}/{total_comp} empresas ({cov_rate:.2f}%) com CNAEs.",
            )
        )

    if _table_exists(db_manager, "marts", "dim_companies") and _table_exists(
        db_manager, "marts", "fct_amendments_favorecidos"
    ):
        vol_row = db_manager.query_fetchall(
            """
            WITH priv AS (
                SELECT
                    favorecido_cnpj AS cnpj,
                    SUM(amount_received_brl) AS total_brl
                FROM marts.fct_amendments_favorecidos
                WHERE favorecido_cnpj IS NOT NULL
                    AND legal_nature IS NOT NULL
                    AND legal_nature NOT LIKE '%Público%'
                    AND legal_nature NOT LIKE '%Autarquia%'
                    AND legal_nature NOT IN (
                        'Município',
                        'Estado ou Distrito Federal',
                        'Sociedade de Economia Mista',
                        'Empresa Pública'
                    )
                GROUP BY favorecido_cnpj
            )
            SELECT
                COUNT(*),
                COALESCE(SUM(p.total_brl), 0.0),
                COUNT(c.cnpj),
                COALESCE(SUM(CASE WHEN c.cnpj IS NOT NULL THEN p.total_brl ELSE 0.0 END), 0.0)
            FROM priv AS p
            LEFT JOIN marts.dim_companies AS c ON p.cnpj = c.cnpj
            """
        )[0]
        priv_cnt, priv_brl, enr_cnt, enr_brl = (
            int(vol_row[0] or 0),
            float(vol_row[1] or 0.0),
            int(vol_row[2] or 0),
            float(vol_row[3] or 0.0),
        )
        if priv_brl > 0.0:
            vol_pct = 100.0 * enr_brl / priv_brl
            vol_status = (
                CheckStatus.PASS
                if vol_pct >= 75.0
                else (CheckStatus.WARN if vol_pct >= 40.0 else CheckStatus.FAIL)
            )
            checks.append(
                QualityCheckResult(
                    check_id="rfb_private_volume_coverage",
                    layer="marts",
                    name="Cobertura do volume financeiro privado enriquecido na RFB",
                    status=vol_status,
                    metric_value=round(vol_pct, 2),
                    threshold=">= 75% do volume privado",
                    details=(
                        f"{enr_cnt}/{priv_cnt} CNPJs privados enriquecidos "
                        f"({vol_pct:.2f}% de R$ {priv_brl / 1e9:.2f} bi)."
                    ),
                )
            )

    if _table_exists(db_manager, "features", "network_edges"):
        bad_conf = int(
            _scalar(
                db_manager,
                """
                SELECT COUNT(*)
                FROM features.network_edges
                WHERE match_confidence IS NULL
                    OR match_confidence < 0.0
                    OR match_confidence > 1.0
                """,
            )
            or 0
        )
        checks.append(
            QualityCheckResult(
                check_id="network_edges_confidence_domain",
                layer="features",
                name="Domínio válido de match_confidence [0,1] nas arestas do grafo",
                status=CheckStatus.PASS if bad_conf == 0 else CheckStatus.FAIL,
                metric_value=float(bad_conf),
                threshold="== 0 inválidos",
                details=f"{bad_conf} aresta(s) com match_confidence fora de [0, 1].",
            )
        )

    if _table_exists(db_manager, "features", "supplier_network_risk"):
        row = db_manager.query_fetchall(
            """
            SELECT
                COUNT(*),
                SUM(
                    CASE
                        WHEN pagerank IS NULL OR isnan(pagerank) OR pagerank < 0.0
                             OR max_cnae_similarity IS NULL OR isnan(max_cnae_similarity)
                             OR max_cnae_similarity < -1.0 OR max_cnae_similarity > 1.0001
                        THEN 1 ELSE 0
                    END
                )
            FROM features.supplier_network_risk
            """
        )[0]
        net_total, bad_net = int(row[0] or 0), int(row[1] or 0)
        checks.append(
            QualityCheckResult(
                check_id="supplier_network_risk_domain",
                layer="features",
                name="Domínio válido de PageRank e similaridade multi-CNAE",
                status=CheckStatus.PASS if (bad_net == 0 and net_total > 0) else CheckStatus.FAIL,
                metric_value=float(bad_net),
                threshold="== 0 inválidos",
                details=f"{bad_net} registro(s) inválido(s) em {net_total} empresas do grafo.",
            )
        )

    return checks


def _check_wave4_causal_quality(db_manager: DuckDBManager) -> list[QualityCheckResult]:
    checks: list[QualityCheckResult] = []

    if _table_exists(db_manager, "marts", "fct_municipal_outcomes") and _table_exists(
        db_manager, "marts", "dim_municipalities"
    ):
        total_munis = int(
            _scalar(db_manager, "SELECT COUNT(*) FROM marts.dim_municipalities") or 0
        )
        covered_munis = int(
            _scalar(
                db_manager,
                """
                SELECT COUNT(DISTINCT o.ibge_code)
                FROM marts.fct_municipal_outcomes AS o
                INNER JOIN marts.dim_municipalities AS m
                    ON o.ibge_code = m.ibge_code
                """,
            )
            or 0
        )
        cov_rate = (100.0 * covered_munis / total_munis) if total_munis else 0.0
        cov_status = (
            CheckStatus.PASS
            if cov_rate >= 80.0 and covered_munis > 0
            else (CheckStatus.WARN if cov_rate >= 50.0 else CheckStatus.FAIL)
        )
        checks.append(
            QualityCheckResult(
                check_id="outcomes_municipal_coverage",
                layer="marts",
                name="Cobertura municipal dos desfechos sociais (IDEB / DATASUS)",
                status=cov_status,
                metric_value=round(cov_rate, 2),
                threshold=">= 80%",
                details=(
                    f"{covered_munis}/{total_munis} municípios ({cov_rate:.2f}%) "
                    "com séries de desfecho."
                ),
            )
        )

    if _table_exists(db_manager, "features", "causal_event_study"):
        row = db_manager.query_fetchall(
            """
            SELECT
                COUNT(*),
                SUM(
                    CASE
                        WHEN estimate IS NULL OR isnan(estimate)
                             OR std_error IS NULL OR isnan(std_error) OR std_error < 0.0
                             OR ci_lower > estimate + 1e-9 OR ci_upper < estimate - 1e-9
                             OR p_value < 0.0 OR p_value > 1.0
                        THEN 1 ELSE 0
                    END
                )
            FROM features.causal_event_study
            """
        )[0]
        es_cnt, bad_es = int(row[0] or 0), int(row[1] or 0)
        checks.append(
            QualityCheckResult(
                check_id="causal_event_study_validity",
                layer="features",
                name="Integridade matemática dos coeficientes e ICs do Event-Study",
                status=CheckStatus.PASS if (es_cnt > 0 and bad_es == 0) else CheckStatus.FAIL,
                metric_value=float(bad_es),
                threshold="> 0 linhas e 0 inválidos",
                details=f"{es_cnt} estimativa(s) Event-Study; {bad_es} registro(s) inválido(s).",
            )
        )

    if _table_exists(db_manager, "features", "counterfactual_reallocation"):
        row = db_manager.query_fetchall(
            """
            SELECT
                COUNT(*),
                SUM(CASE WHEN simulated_brl < -1e-6 THEN 1 ELSE 0 END),
                ABS(COALESCE(SUM(simulated_brl), 0.0) - COALESCE(SUM(baseline_brl), 0.0))
            FROM features.counterfactual_reallocation
            """
        )[0]
        sim_cnt = int(row[0] or 0)
        neg_cnt = int(row[1] or 0)
        diff_brl = float(row[2] or 0.0)
        ok = sim_cnt > 0 and neg_cnt == 0 and diff_brl <= 1.0
        checks.append(
            QualityCheckResult(
                check_id="counterfactual_budget_conservation",
                layer="features",
                name="Conservação orçamentária da simulação contrafactual",
                status=CheckStatus.PASS if ok else CheckStatus.FAIL,
                metric_value=round(diff_brl, 4),
                threshold="<= R$ 1,00 de diferença total",
                details=(
                    f"{sim_cnt} municípios simulados; {neg_cnt} valor(es) negativo(s); "
                    f"diferença orçamentária total: R$ {diff_brl:.4f}."
                ),
            )
        )

    if _table_exists(db_manager, "features", "causal_rdd_results"):
        row = db_manager.query_fetchall(
            """
            SELECT
                COUNT(*),
                SUM(
                    CASE
                        WHEN local_ate IS NULL OR isnan(local_ate)
                             OR std_error IS NULL OR isnan(std_error) OR std_error < 0.0
                             OR ci_lower > local_ate + 1e-9 OR ci_upper < local_ate - 1e-9
                             OR p_value < 0.0 OR p_value > 1.0
                        THEN 1 ELSE 0
                    END
                )
            FROM features.causal_rdd_results
            """
        )[0]
        rdd_cnt, bad_rdd = int(row[0] or 0), int(row[1] or 0)
        checks.append(
            QualityCheckResult(
                check_id="causal_rdd_validity",
                layer="features",
                name="Integridade matemática das estimativas de Close-Elections RDD",
                status=CheckStatus.PASS if (rdd_cnt > 0 and bad_rdd == 0) else CheckStatus.FAIL,
                metric_value=float(bad_rdd),
                threshold="> 0 linhas e 0 inválidos",
                details=f"{rdd_cnt} estimativa(s) RDD; {bad_rdd} registro(s) inválido(s).",
            )
        )

    return checks


def _check_wave5_investigation_quality(db_manager: DuckDBManager) -> list[QualityCheckResult]:
    checks: list[QualityCheckResult] = []

    if _table_exists(db_manager, "features", "supplier_sanctions_summary"):
        s_cols = {
            str(r[0])
            for r in db_manager.query_fetchall(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_schema = 'features' AND table_name = 'supplier_sanctions_summary'"
            )
        }
        ceis_expr = (
            "COALESCE(amount_while_listed_ceis_brl, 0.0)"
            if "amount_while_listed_ceis_brl" in s_cols
            else "0.0"
        )
        row = db_manager.query_fetchall(
            f"""
            SELECT
                COUNT(*),
                SUM(
                    CASE
                        WHEN cnpj IS NULL OR LENGTH(cnpj) != 14
                             OR total_received_brl < 0.0
                             OR ABS(
                                (
                                    COALESCE(amount_during_sanction_brl, 0.0)
                                    + {ceis_expr}
                                    + COALESCE(amount_before_sanction_brl, 0.0)
                                    + COALESCE(amount_after_sanction_brl, 0.0)
                                    + COALESCE(amount_unspecified_period_brl, 0.0)
                                ) - total_received_brl
                             ) > 1.0
                        THEN 1 ELSE 0
                    END
                )
            FROM features.supplier_sanctions_summary
            """
        )[0]
        s_cnt, bad_s = int(row[0] or 0), int(row[1] or 0)
        checks.append(
            QualityCheckResult(
                check_id="sanctions_summary_integrity",
                layer="features",
                name="Integridade do cruzamento de sanções oficiais (CEIS/TCU/MTE)",
                status=CheckStatus.PASS if bad_s == 0 else CheckStatus.FAIL,
                metric_value=float(s_cnt),
                threshold="0 violações de CNPJ/valor",
                details=(
                    f"{s_cnt} empresa(s) sancionada(s) cruzadas; "
                    f"{bad_s} registro(s) inválidos."
                ),
            )
        )

    if _table_exists(db_manager, "features", "shared_partner_clusters"):
        row = db_manager.query_fetchall(
            """
            SELECT
                COUNT(*),
                SUM(
                    CASE
                        WHEN match_confidence IS NULL OR match_confidence < 0.0
                             OR match_confidence > 1.0 OR cnpjs_count < 2
                        THEN 1 ELSE 0
                    END
                )
            FROM features.shared_partner_clusters
            """
        )[0]
        c_cnt, bad_c = int(row[0] or 0), int(row[1] or 0)
        checks.append(
            QualityCheckResult(
                check_id="shared_partner_clusters_hygiene",
                layer="features",
                name="Higiene de confiança nos sócios compartilhados (CPF mascarado QSA)",
                status=CheckStatus.PASS if bad_c == 0 else CheckStatus.FAIL,
                metric_value=float(c_cnt),
                threshold="match_confidence em [0,1] e >=2 CNPJs",
                details=f"{c_cnt} sócio(s) em comum mapeados; {bad_c} violação(ões).",
            )
        )

    if _table_exists(db_manager, "features", "municipality_efficiency_matrix"):
        row = db_manager.query_fetchall(
            """
            SELECT
                COUNT(*),
                SUM(
                    CASE
                        WHEN efficiency_quadrant IS NULL
                             OR efficiency_quadrant NOT IN (
                                'alta_conversao',
                                'baixa_conversao_alerta',
                                'alto_pix_estavel',
                                'baixo_medio_pix',
                                'sem_dados_suficientes'
                             )
                        THEN 1 ELSE 0
                    END
                )
            FROM features.municipality_efficiency_matrix
            """
        )[0]
        e_cnt, bad_e = int(row[0] or 0), int(row[1] or 0)
        checks.append(
            QualityCheckResult(
                check_id="efficiency_matrix_validity",
                layer="features",
                name="Integridade da matriz municipal de eficiência (Onda 5A)",
                status=CheckStatus.PASS if (e_cnt > 0 and bad_e == 0) else CheckStatus.FAIL,
                metric_value=float(e_cnt),
                threshold="> 0 municípios e 0 quadrantes inválidos",
                details=f"{e_cnt} municípios na matriz de eficiência; {bad_e} inválido(s).",
            )
        )

    if _table_exists(db_manager, "marts", "fct_osint_media_mentions"):
        row = db_manager.query_fetchall(
            """
            SELECT
                COUNT(*),
                SUM(
                    CASE
                        WHEN match_confidence IS NULL OR match_confidence < 0.0
                             OR match_confidence > 1.0
                             OR url IS NULL OR url NOT LIKE 'http%'
                        THEN 1 ELSE 0
                    END
                )
            FROM marts.fct_osint_media_mentions
            """
        )[0]
        m_cnt, bad_m = int(row[0] or 0), int(row[1] or 0)
        checks.append(
            QualityCheckResult(
                check_id="osint_media_mentions_integrity",
                layer="marts",
                name="Higiene de fontes e confiança nas menções OSINT (Onda 5B)",
                status=CheckStatus.PASS if bad_m == 0 else CheckStatus.FAIL,
                metric_value=float(m_cnt),
                threshold="match_confidence em [0,1] e URL válida",
                details=f"{m_cnt} menção(ões) verificada(s); {bad_m} inválido(s).",
            )
        )

    return checks


def persist_quality_report(db_manager: DuckDBManager, report: DataQualityReport) -> None:
    """Persist data quality check results into `marts.data_quality_checks`."""
    db_manager.initialize()
    with db_manager.connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS marts.data_quality_checks (
                run_at TIMESTAMPTZ NOT NULL,
                check_id VARCHAR NOT NULL,
                layer VARCHAR NOT NULL,
                name VARCHAR NOT NULL,
                status VARCHAR NOT NULL,
                metric_value DOUBLE,
                threshold VARCHAR,
                details VARCHAR NOT NULL
            )
            """
        )
        conn.execute("DELETE FROM marts.data_quality_checks")
        for check in report.checks:
            conn.execute(
                """
                INSERT INTO marts.data_quality_checks (
                    run_at, check_id, layer, name, status, metric_value, threshold, details
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    report.generated_at,
                    check.check_id,
                    check.layer,
                    check.name,
                    check.status.value,
                    check.metric_value,
                    check.threshold,
                    check.details,
                ],
            )


def run_data_quality_checks(settings: Settings, *, persist: bool = True) -> DataQualityReport:
    """Run all input, reconciliation, and output reliability controls across the Medallion DB."""
    db_manager = DuckDBManager(settings.duckdb_path)
    if not settings.duckdb_path.exists():
        return DataQualityReport(
            overall_status=CheckStatus.FAIL,
            passed_count=0,
            warned_count=0,
            failed_count=1,
            checks=[
                QualityCheckResult(
                    check_id="duckdb_exists",
                    layer="raw",
                    name="Existência do banco DuckDB",
                    status=CheckStatus.FAIL,
                    details=f"Banco não encontrado em {settings.duckdb_path}.",
                )
            ],
        )

    checks: list[QualityCheckResult] = []
    checks.extend(_check_raw_integrity(db_manager))
    checks.extend(_check_dimensions_and_keys(db_manager))
    checks.extend(_check_reconciliation_and_match_rates(db_manager))
    checks.extend(_check_output_model_reliability(db_manager))
    checks.extend(_check_wave2_nlp_quality(db_manager))
    checks.extend(_check_wave3_graph_quality(db_manager))
    checks.extend(_check_wave4_causal_quality(db_manager))
    checks.extend(_check_wave5_investigation_quality(db_manager))

    passed = sum(1 for c in checks if c.status == CheckStatus.PASS)
    warned = sum(1 for c in checks if c.status == CheckStatus.WARN)
    failed = sum(1 for c in checks if c.status == CheckStatus.FAIL)
    if failed > 0:
        overall = CheckStatus.FAIL
    elif warned > 0:
        overall = CheckStatus.WARN
    else:
        overall = CheckStatus.PASS

    report = DataQualityReport(
        overall_status=overall,
        passed_count=passed,
        warned_count=warned,
        failed_count=failed,
        checks=checks,
    )
    if persist:
        persist_quality_report(db_manager, report)
    logger.info(
        "Data quality validation finished: status=%s (pass=%d, warn=%d, fail=%d)",
        overall.value,
        passed,
        warned,
        failed,
    )
    return report
