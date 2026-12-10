"""IBGE GeoJSON boundary loader and UF code mappings for interactive maps."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import httpx

from radar_emendas.config import Settings

logger = logging.getLogger(__name__)

IBGE_BR_UF_URL = (
    "https://servicodados.ibge.gov.br/api/v3/malhas/paises/BR"
    "?formato=application/vnd.geo+json&qualidade=minima&intrarregiao=UF"
)
IBGE_UF_MUNI_URL_TEMPLATE = (
    "https://servicodados.ibge.gov.br/api/v3/malhas/estados/{uf_code}"
    "?formato=application/vnd.geo+json&qualidade=minima&intrarregiao=municipio"
)

UF_SIGLA_TO_CODE: dict[str, str] = {
    "RO": "11",
    "AC": "12",
    "AM": "13",
    "RR": "14",
    "PA": "15",
    "AP": "16",
    "TO": "17",
    "MA": "21",
    "PI": "22",
    "CE": "23",
    "RN": "24",
    "PB": "25",
    "PE": "26",
    "AL": "27",
    "SE": "28",
    "BA": "29",
    "MG": "31",
    "ES": "32",
    "RJ": "33",
    "SP": "35",
    "PR": "41",
    "SC": "42",
    "RS": "43",
    "MS": "50",
    "MT": "51",
    "GO": "52",
    "DF": "53",
}
UF_CODE_TO_SIGLA: dict[str, str] = {code: sigla for sigla, code in UF_SIGLA_TO_CODE.items()}

UF_NAMES: dict[str, str] = {
    "AC": "Acre",
    "AL": "Alagoas",
    "AM": "Amazonas",
    "AP": "Amapá",
    "BA": "Bahia",
    "CE": "Ceará",
    "DF": "Distrito Federal",
    "ES": "Espírito Santo",
    "GO": "Goiás",
    "MA": "Maranhão",
    "MG": "Minas Gerais",
    "MS": "Mato Grosso do Sul",
    "MT": "Mato Grosso",
    "PA": "Pará",
    "PB": "Paraíba",
    "PE": "Pernambuco",
    "PI": "Piauí",
    "PR": "Paraná",
    "RJ": "Rio de Janeiro",
    "RN": "Rio Grande do Norte",
    "RO": "Rondônia",
    "RR": "Roraima",
    "RS": "Rio Grande do Sul",
    "SC": "Santa Catarina",
    "SE": "Sergipe",
    "SP": "São Paulo",
    "TO": "Tocantins",
}

# Approximate visual centroids `(lat, lon)` for 27 Brazilian UFs with small coastal offsets
UF_CENTROIDS: dict[str, tuple[float, float]] = {
    "AC": (-9.0, -70.5),
    "AL": (-9.65, -36.6),
    "AM": (-4.1, -64.5),
    "AP": (1.4, -51.8),
    "BA": (-12.5, -41.7),
    "CE": (-5.3, -39.5),
    "DF": (-15.75, -47.15),
    "ES": (-19.6, -40.3),
    "GO": (-15.95, -50.25),
    "MA": (-5.1, -45.3),
    "MG": (-18.4, -44.6),
    "MS": (-20.4, -54.8),
    "MT": (-12.9, -55.9),
    "PA": (-4.0, -52.9),
    "PB": (-7.15, -36.5),
    "PE": (-8.35, -37.8),
    "PI": (-7.5, -42.8),
    "PR": (-24.6, -51.5),
    "RJ": (-22.3, -42.5),
    "RN": (-5.75, -36.6),
    "RO": (-10.9, -62.8),
    "RR": (2.1, -61.4),
    "RS": (-29.8, -53.4),
    "SC": (-27.3, -50.5),
    "SE": (-10.6, -37.35),
    "SP": (-22.2, -48.7),
    "TO": (-10.1, -48.3),
}


def _fetch_or_load_geojson(
    url: str,
    cache_path: Path,
    *,
    fallback_cache_path: Path | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    for candidate in (cache_path, fallback_cache_path):
        if candidate is not None and candidate.exists() and candidate.stat().st_size > 0:
            return json.loads(candidate.read_text(encoding="utf-8"))  # type: ignore[no-any-return]

    own_client = client is None
    http_client = client or httpx.Client(
        timeout=30.0,
        follow_redirects=True,
        headers={"User-Agent": "radar-emendas/0.1", "Accept": "application/vnd.geo+json"},
    )
    try:
        response = http_client.get(url)
        response.raise_for_status()
        payload = response.json()
    finally:
        if own_client:
            http_client.close()

    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(payload), encoding="utf-8")
    except OSError as exc:
        logger.debug("Skipping local GeoJSON write at %s: %s", cache_path, exc)
    return payload  # type: ignore[no-any-return]


def _ring_signed_area(ring: list[list[float]]) -> float:
    """Compute shoelace signed area (>0 counter-clockwise, <0 clockwise)."""
    if len(ring) < 3:
        return 0.0
    total = 0.0
    n = len(ring)
    for idx in range(n):
        x1, y1 = ring[idx][0], ring[idx][1]
        x2, y2 = ring[(idx + 1) % n][0], ring[(idx + 1) % n][1]
        total += x1 * y2 - x2 * y1
    return 0.5 * total


def _rewind_polygon_rings(rings: list[list[list[float]]]) -> list[list[list[float]]]:
    """Enforce clockwise exterior (D3/Plotly) and counter-clockwise interior holes."""
    rewound: list[list[list[float]]] = []
    for idx, ring in enumerate(rings):
        area = _ring_signed_area(ring)
        if (idx == 0 and area > 0) or (idx > 0 and area < 0):
            rewound.append(list(reversed(ring)))
        else:
            rewound.append(ring)
    return rewound


def rewind_geojson_for_plotly(geojson: dict[str, Any]) -> dict[str, Any]:
    """Normalize GeoJSON polygon ring winding order for Plotly's D3 spherical projection."""
    for feat in geojson.get("features", []):
        geom = feat.get("geometry")
        if not isinstance(geom, dict):
            continue
        gtype = geom.get("type")
        coords = geom.get("coordinates")
        if not coords:
            continue
        if gtype == "Polygon":
            geom["coordinates"] = _rewind_polygon_rings(coords)
        elif gtype == "MultiPolygon":
            geom["coordinates"] = [_rewind_polygon_rings(poly) for poly in coords]
    return geojson


def load_br_uf_geojson(
    settings: Settings,
    *,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Load or fetch simplified GeoJSON for Brazil's 27 federative units (UFs)."""
    cache_path = settings.raw_dir / "ibge_geo" / "uf_br.geojson"
    fallback_path = settings.published_dir / "ibge_geo" / "uf_br.geojson"
    payload = _fetch_or_load_geojson(
        IBGE_BR_UF_URL,
        cache_path,
        fallback_cache_path=fallback_path,
        client=client,
    )
    for feat in payload.get("features", []):
        props = feat.setdefault("properties", {})
        codarea = str(props.get("codarea") or "")
        if "uf" not in props and codarea in UF_CODE_TO_SIGLA:
            props["uf"] = UF_CODE_TO_SIGLA[codarea]
    return rewind_geojson_for_plotly(payload)


def load_uf_municipalities_geojson(
    settings: Settings,
    uf: str,
    *,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Load or fetch simplified GeoJSON for all municipalities inside `uf`."""
    uf_clean = uf.strip().upper()
    uf_code = UF_SIGLA_TO_CODE.get(uf_clean)
    if uf_code is None:
        raise ValueError(f"Unknown Brazilian UF sigla: {uf!r}.")
    cache_path = settings.raw_dir / "ibge_geo" / f"muni_{uf_code}.geojson"
    fallback_path = settings.published_dir / "ibge_geo" / f"muni_{uf_code}.geojson"
    url = IBGE_UF_MUNI_URL_TEMPLATE.format(uf_code=uf_code)
    payload = _fetch_or_load_geojson(
        url,
        cache_path,
        fallback_cache_path=fallback_path,
        client=client,
    )
    return rewind_geojson_for_plotly(payload)
