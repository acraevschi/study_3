"""Canonical MGN living-language inventory, extinct blacklist, and ISO 639-3 mapping.

Extracted from the retired `morph_ldl` vendor module for Track 2 frequency
corpus discovery (`fetch_frequencies.py`).
"""

from __future__ import annotations

from typing import Dict, Set

# 64 living synchronic MGN languages (codes as they appear in the MGN result files)
MGN_LIVING_LANGS_64: Set[str] = {
    "ady", "ara", "aze", "bak", "bel", "bul", "cat", "ces", "ckb", "crh",
    "cym", "dan", "deu", "dsb", "ell", "eng", "est", "fao", "fas", "fin",
    "fre", "fur", "gal", "gle", "hbs", "heb", "hin", "hun", "hye", "isl",
    "ita", "kan", "kat", "kbd", "klr", "kmr", "lav", "lit", "lld", "mkd",
    "nav", "nld", "nob", "oci", "pol", "por", "pus", "ron", "rus", "slv",
    "sme", "spa", "sqi", "swe", "tat", "tel", "tur", "ukr", "urd", "vec",
    "yai", "yid", "zen", "zul",
}

# 9 ancient/extinct MGN languages, excluded from synchronic demographic modelling
MGN_EXTINCT_LANGS_9: Set[str] = {
    "ang", "fro", "frm", "osx", "lat", "grc", "san", "syc", "xcl",
}

# Comprehensive extinct & historical blacklist for the global registry
EXTINCT_BLACKLIST: Set[str] = MGN_EXTINCT_LANGS_9 | {
    "got", "chu", "non", "goh", "ave", "orv", "akk", "hbo", "pal", "peo",
    "sux", "hit", "cop", "egy", "dum", "mga", "gmh", "pro", "osp",
    "odt", "ofs", "gml", "xve", "ett", "uga", "arc", "xcr",
    "xum", "olt", "xvo", "xpg", "xfa", "xib", "xct", "sga", "owl", "wlm",
    "oge",
}

# MGN code -> canonical ISO 639-3
MGN_TO_ISO: Dict[str, str] = {
    "yai": "ctp",   # Yaitepec / San Juan Quiahije -> Western Highland Chatino
    "zen": "czn",   # Zenzontepec Chatino (zenz1235)
    "gal": "glg",   # Galician
    "fre": "fra",   # French
    "est": "ekk",   # Standard Estonian
    "fas": "pes",   # Western (Iranian) Persian
    "ara": "arb",   # Standard Arabic
    "aze": "azj",   # North Azerbaijani
    "yid": "ydd",   # Eastern Yiddish
    "nob": "nor",   # Norwegian Bokmal -> Norwegian (norw1258)
    "pus": "pbt",   # Southern Pashto
    "sqi": "als",   # Albanian -> Tosk
}


def canonical_iso(mgn_code: str) -> str:
    """Map an MGN language code onto its canonical ISO 639-3 code."""
    code = str(mgn_code).strip().lower()
    return MGN_TO_ISO.get(code, code)
