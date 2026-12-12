"""Diagnosis normalisation for the Ouargla label ontology."""

from __future__ import annotations

import html
import re
import unicodedata

LABELS = {
    "glaucoma",
    "glaucoma_suspect",
    "dr",
    "dr_pdr",
    "dr_npdr",
    "dme",
    "amd",
    "cataract",
    "other_retinal",
    "normal",
}


def normalize_text(value: str) -> str:
    """Lowercase, strip accents and collapse whitespace."""
    value = html.unescape(value or "")
    value = unicodedata.normalize("NFKD", value)
    value = "".join(char for char in value if not unicodedata.combining(char))
    value = value.lower()
    return re.sub(r"\s+", " ", value).strip()


def _has_code(text: str, code: str) -> bool:
    """Match a short clinical code as a whole token."""
    return re.search(rf"(?<![a-z0-9]){re.escape(code)}(?![a-z0-9])", text) is not None


def map_diagnosis(raw: str) -> list[str]:
    """Map one free-text diagnosis to normalised labels."""
    text = normalize_text(raw)
    if not text:
        return []

    labels: list[str] = []

    suspect = any(
        term in text
        for term in ("sospecha", "sospech", "suspicion", "hipertension ocular")
    ) or _has_code(text, "oht") or _has_code(text, "hto")

    if "glaucoma" in text or "glaucom" in text:
        labels.append("glaucoma_suspect" if suspect else "glaucoma")
    elif suspect:
        labels.append("glaucoma_suspect")

    is_dr = (
        "retinopatia diabet" in text
        or "diabetic retinopathy" in text
        or _has_code(text, "rdp")
        or _has_code(text, "rdnp")
    )
    if is_dr:
        labels.append("dr")
        if _has_code(text, "rdp") or "proliferativ" in text:
            labels.append("dr_pdr")
        elif (
            _has_code(text, "rdnp")
            or "no proliferativ" in text
            or "non proliferativ" in text
        ):
            labels.append("dr_npdr")

    is_dme = (
        "edema macular diabetic" in text
        or "macular diabetic" in text
        or "maculopathie diabetique" in text
        or "maculopatia diabet" in text
        or _has_code(text, "emd")
        or _has_code(text, "dme")
    )
    if is_dme:
        labels.append("dme")
        if "diabet" in text and "dr" not in labels:
            labels.append("dr")

    if (
        "dmae" in text
        or "dmla" in text
        or "degeneracion macular" in text
        or "age-related macular" in text
        or _has_code(text, "amd")
    ):
        labels.append("amd")

    if "catarat" in text or "cataract" in text:
        labels.append("cataract")

    if "sano" in text or "sin patologia" in text or "no pathology" in text:
        labels.append("normal")

    retinal_terms = (
        "retina otros",
        "retinopatia",
        "miopia",
        "myopie",
        "desprendimiento",
        "oclusion",
        "ovcr",
        "hemovitreo",
        "maculopath",
        "retinal",
    )
    if any(term in text for term in retinal_terms) and not (
        {"dr", "dme", "amd"} & set(labels)
    ):
        labels.append("other_retinal")

    return list(dict.fromkeys(labels))
