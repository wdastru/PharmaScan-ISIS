"""
cache.py
Caching delle analisi con joblib.
"""

import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from joblib import dump, load
from termcolor import colored

from config import METABOLITE_REGIONS
from constants import CACHE_DIR, CACHE_VERSION
from export import dedup_x


def _cache_path(config_name: str, config: dict[str, Any]) -> Path:
    # Se il nome è vuoto (nessuna configurazione salvata), usa un hash
    if not config_name:
        key_str = json.dumps(_build_cache_key(config), sort_keys=True)
        name = hashlib.md5(key_str.encode()).hexdigest()[:8]
    else:
        # Pulisci il nome per evitare caratteri problematici
        name = "".join(c for c in config_name if c.isalnum() or c in " _-").rstrip()
    return CACHE_DIR / f"analysis_{name}.joblib"

def _build_cache_key(config: dict[str, Any]) -> str:
    groups = config.get("groups", [])

    # Dati delle cartelle/file: percorso e timestamp dell'ultima modifica.
    # Copre sia Bruker (folders, topspin_folders) sia file txt (files).
    folder_info = []
    for grp in groups:
        for key in ("folders", "topspin_folders", "files"):
            for f in grp.get(key, []):
                try:
                    mtime = os.path.getmtime(f)
                except OSError:
                    mtime = 0
                folder_info.append((str(f), mtime))

    key_data = {
        "cache_version": CACHE_VERSION,
        # BF1 e' per-gruppo (lista allineata ai file txt). Includerlo qui
        # cattura il caso in cui l'utente cambia la frequenza di lavoro
        # senza toccare nessun file di input.
        "groups": [
            {
                "label": g["label"],
                "is_reference": g.get("is_reference", False),
                "BF1": list(g.get("BF1", [])),
            }
            for g in groups
        ],
        "start_ppm": config.get("start_ppm"),
        "end_ppm": config.get("end_ppm"),
        # lb_Hz cambia l'apodizzazione FFT -> spettri -> massimi -> fit.
        # Senza questo campo, modificare lb_Hz non invalidava la cache.
        "lb_Hz": config.get("lb_Hz"),
        "folders_info": folder_info,
        "metabolite_regions": METABOLITE_REGIONS,
    }
    key_str = json.dumps(key_data, sort_keys=True, default=str)
    return hashlib.sha256(key_str.encode()).hexdigest()

def load_cache(
    config_name: str,
    config: dict[str, Any],
) -> dict[str, Any] | None:
    """
    Load cached analysis results if the cache exists and is valid.

    Returns
    -------
    dict[str, Any] | None
        Cached analysis results if available and valid, otherwise None.
    """
    cache_path = _cache_path(config_name, config)

    if not cache_path.exists():
        return None

    try:
        payload = load(cache_path)
    except (OSError, EOFError, ValueError) as e:
        print(
            colored(
                f"Errore cache per '{config_name}': {e}",
                "red",
                attrs=["bold"],
            )
        )
        return None

    # The cache must contain a dictionary payload.
    if not isinstance(payload, dict):
        print(
            colored(
                f"Formato cache non valido per '{config_name}'.",
                "red",
                attrs=["bold"],
            )
        )
        return None

    # Check whether the cache still matches the current configuration.
    if payload.get("key") != _build_cache_key(config):
        print(f"Cache obsoleta per '{config_name}'.")
        return None

    # Validate the cached analysis-results structure.
    analysis_results = payload.get("analysis_results")

    if not isinstance(analysis_results, dict):
        print(
            colored(
                f"Risultati cache non validi per '{config_name}'.",
                "red",
                attrs=["bold"],
            )
        )
        return None

    return analysis_results

def save_cache(config_name: str, config: dict[str, Any], analysis_results: dict) -> None:
    cache_path = _cache_path(config_name, config)
    # Deduplicate before writing so the cache has the same schema as
    # save_analysis_results (fit_x present, "x"/"x_fit"/"diff_x" removed).
    # Work on a copy: analysis_results in memory is still needed by the
    # live branch and must stay un-deduplicated.
    payload_ar = copy.deepcopy(analysis_results)
    dedup_x(payload_ar)
    payload = {"key": _build_cache_key(config), "analysis_results": payload_ar}
    dump(payload, cache_path, compress=3)
    print(f"Cache salvata per '{config_name}' in {cache_path.name}")