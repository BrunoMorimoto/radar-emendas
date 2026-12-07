"""Deterministic normalization helpers for Brazilian public-budget identifiers."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

_NON_ALNUM_RE = re.compile(r"[^A-Z0-9\s]")
_WHITESPACE_RE = re.compile(r"\s+")
_DIGITS_RE = re.compile(r"\D+")

# Common municipality prefix artifacts found in Transferegov/CGU beneficiary names.
_MUNICIPALITY_PREFIXES: tuple[str, ...] = (
    "PREFEITURA MUNICIPAL DE ",
    "PREFEITURA MUNICIPAL DA ",
    "PREFEITURA MUNICIPAL DO ",
    "PREFEITURA MUNICIPAL DOS ",
    "PREFEITURA MUNICIPAL DAS ",
    "PREFEITURA DE ",
    "MUNICIPIO DE ",
    "MUNICIPIO DA ",
    "MUNICIPIO DO ",
    "MUNICIPIO DOS ",
    "MUNICIPIO DAS ",
    "GOVERNO MUNICIPAL DE ",
    "CAMARA MUNICIPAL DE ",
)

# Known spelling divergences between TSE/CGU and official IBGE municipality names.
_MUNICIPALITY_ALIASES: dict[tuple[str, str], str] = {
    ("SP", "MOJI MIRIM"): "MOGI MIRIM",
    ("SP", "EMBU"): "EMBU DAS ARTES",
    ("SP", "SAO LUIS DO PARAITINGA"): "SAO LUIZ DO PARAITINGA",
    ("SP", "BRODOSQUI"): "BRODOWSKI",
    ("SP", "FLORINIA"): "FLORINEA",
    ("MT", "POXOREO"): "POXOREU",
    ("PA", "ELDORADO DOS CARAJAS"): "ELDORADO DO CARAJAS",
    ("PA", "SANTA ISABEL DO PARA"): "SANTA IZABEL DO PARA",
    ("PB", "SERIDO"): "SAO VICENTE DO SERIDO",
    ("PB", "SANTAREM"): "JOCA CLAUDINO",
    ("PB", "CAMPO DE SANTANA"): "TACIMA",
    ("MG", "BRASOPOLIS"): "BRAZOPOLIS",
    ("MG", "DONA EUSEBIA"): "DONA EUZEBIA",
    ("MG", "PASSA VINTE"): "PASSA-VINTE",
    ("BA", "MUQUEM DE SAO FRANCISCO"): "MUQUEM DO SAO FRANCISCO",
    ("RN", "AUGUSTO SEVERO"): "CAMPO GRANDE",
    ("RN", "ASSU"): "ACU",
    ("RN", "JANUARIO CICCO"): "BOA SAUDE",
    ("TO", "COUTO DE MAGALHAES"): "COUTO MAGALHAES",
    ("TO", "SAO VALERIO DA NATIVIDADE"): "SAO VALERIO",
    ("SC", "PICARRAS"): "BALNEARIO PICARRAS",
    ("SC", "PRESIDENTE CASTELO BRANCO"): "PRESIDENTE CASTELLO BRANCO",
    ("RS", "SANTANA DO LIVRAMENTO"): "SANT ANA DO LIVRAMENTO",
    ("RO", "ALVORADA DO OESTE"): "ALVORADA D OESTE",
    ("RO", "ALTA FLORESTA DO OESTE"): "ALTA FLORESTA D OESTE",
    ("RO", "ESPIGAO DO OESTE"): "ESPIGAO D OESTE",
    ("RO", "MACHADINHO DO OESTE"): "MACHADINHO D OESTE",
    ("RO", "NOVA BRASILANDIA DO OESTE"): "NOVA BRASILANDIA D OESTE",
    ("RO", "SANTA LUZIA DO OESTE"): "SANTA LUZIA D OESTE",
    ("RO", "SAO FELIPE DO OESTE"): "SAO FELIPE D OESTE",
    ("BA", "CAMACA"): "CAMACAN",
    ("MG", "BARAO DE MONTE ALTO"): "BARAO DO MONTE ALTO",
    ("MG", "SAO THOME DAS LETRAS"): "SAO TOME DAS LETRAS",
    ("MT", "SANTO ANTONIO DO LEVERGER"): "SANTO ANTONIO DE LEVERGER",
    ("RR", "SAO LUIZ"): "SAO LUIZ DO ANAUA",
    ("SE", "AMPARO DE SAO FRANCISCO"): "AMPARO DO SAO FRANCISCO",
    ("MA", "GOVERNADOR EDISON LOBAO"): "RIBEIRAOZINHO DO MARANHAO",
}

_HONORIFIC_TITLES: frozenset[str] = frozenset(
    {
        "DR",
        "DRA",
        "DOUTOR",
        "DOUTORA",
        "PROF",
        "PROFESSOR",
        "PROFESSORA",
        "PR",
        "PASTOR",
        "PASTORA",
        "DEL",
        "DELEGADO",
        "DELEGADA",
        "CORONEL",
        "CAPITAO",
        "SARGENTO",
        "CABO",
        "MAJOR",
        "GENERAL",
        "SUBTENENTE",
        "PADRE",
        "BISPO",
        "IRMAO",
        "IRMA",
        "DEP",
        "DEPUTADO",
        "SEN",
        "SENADOR",
        "VEREADOR",
        "MISSIONARIO",
        "MISSIONARIA",
        "APOSTOLO",
    }
)

_COLLECTIVE_KEYWORDS: tuple[str, ...] = (
    "BANCADA",
    "COMISSAO",
    "RELATOR",
    "MESA DIRETORA",
    "SEM INFORMACAO",
    "LIDERANCA",
)


def normalize_text(value: str | None) -> str:
    """Strip diacritics, uppercase, remove punctuation, and collapse whitespace."""
    if value is None:
        return ""
    decomposed = unicodedata.normalize("NFKD", str(value))
    ascii_text = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    cleaned = _NON_ALNUM_RE.sub(" ", ascii_text.upper())
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def clean_municipality_name(name: str | None, uf: str | None = None) -> str:
    """Normalize a Brazilian municipality name and strip common institutional prefixes."""
    normalized = normalize_text(name)
    if not normalized:
        return ""
    for prefix in _MUNICIPALITY_PREFIXES:
        if normalized.startswith(prefix):
            normalized = normalized[len(prefix) :].strip()
            break
    uf_norm = normalize_text(uf)
    if uf_norm and normalized.endswith(f" {uf_norm}"):
        normalized = normalized[: -(len(uf_norm) + 1)].strip()
    if uf_norm and (uf_norm, normalized) in _MUNICIPALITY_ALIASES:
        return _MUNICIPALITY_ALIASES[(uf_norm, normalized)]
    return normalized


def build_municipality_key(name: str | None, uf: str | None) -> str | None:
    """Build deterministic `UF|MUNICIPALITY_NORM` join key for cross-source linking."""
    uf_norm = normalize_text(uf)
    name_norm = clean_municipality_name(name, uf_norm)
    if not uf_norm or not name_norm:
        return None
    return f"{uf_norm}|{name_norm}"


def normalize_cnpj(value: str | int | None) -> str | None:
    """Return a zero-padded 14-digit CNPJ string or `None` when empty/invalid."""
    if value is None:
        return None
    digits = _DIGITS_RE.sub("", str(value))
    if not digits or len(digits) > 14:
        return None
    return digits.zfill(14)


def normalize_ibge_code(value: str | int | None) -> str | None:
    """Return a canonical 7-digit IBGE municipality code string or `None`."""
    if value is None:
        return None
    digits = _DIGITS_RE.sub("", str(value))
    if len(digits) != 7:
        return None
    return digits


def parse_brl_amount(value: Any) -> float:
    """Parse Brazilian (`1.234,56`) or standard numeric strings into `float` BRL."""
    if value is None:
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text or text in {"-", "N/A", "null", "None"}:
        return 0.0
    cleaned = text.replace("R$", "").replace(" ", "")
    if "," in cleaned and "." in cleaned:
        if cleaned.rfind(",") > cleaned.rfind("."):
            cleaned = cleaned.replace(".", "").replace(",", ".")
        else:
            cleaned = cleaned.replace(",", "")
    elif "," in cleaned:
        cleaned = cleaned.replace(",", ".")
    try:
        return float(cleaned)
    except ValueError:
        return 0.0


def strip_honorific_titles(name_norm: str | None) -> str:
    """Remove leading honorific or occupational prefixes from a normalized name."""
    if not name_norm:
        return ""
    tokens = normalize_text(name_norm).split()
    while len(tokens) > 1 and tokens[0] in _HONORIFIC_TITLES:
        tokens.pop(0)
    return " ".join(tokens)


def classify_author_type(name_norm: str | None) -> str:
    """Classify an amendment author as `collective` (bancada/comissao) or `individual`."""
    norm = normalize_text(name_norm)
    if not norm:
        return "collective"
    if any(keyword in norm for keyword in _COLLECTIVE_KEYWORDS):
        return "collective"
    return "individual"
