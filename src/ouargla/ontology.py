"""Diagnosis normalisation for the Ouargla label ontology."""

from __future__ import annotations

import html
import re
import unicodedata

LABELS = {
    "glaucoma",
    "glaucoma_suspect",
    "ocular_hypertension",
    "dr",
    "dr_pdr",
    "dr_npdr",
    "dme",
    "amd",
    "cataract",
    "other_retinal",
    "normal",
}

_CLAUSE_BREAK = re.compile(
    r"[.,;:()\[\]\n]|\b(?:y|e|o|and|or|pero|mais|but)\b"
)
_NEGATION_PREFIX = re.compile(
    r"\b(?:no|sin|without|sans|ningun|ninguna|aucun|aucune)\b"
    r"(?:\s+\w+){0,3}\s*$"
)
_NPDR_PROLIF = re.compile(r"\b(?:no|non)[-\s]*(?:proliferat\w*|proliferant\w*)")
_PROLIF = re.compile(r"\b(?:proliferat\w*|proliferant\w*)")


def normalize_text(value: str) -> str:
    """Lowercase, strip accents and collapse whitespace."""
    value = html.unescape(value or "")
    value = unicodedata.normalize("NFKD", value)
    value = "".join(char for char in value if not unicodedata.combining(char))
    value = value.lower()
    return re.sub(r"\s+", " ", value).strip()


def _is_negated(text: str, index: int) -> bool:
    prefix = text[:index]
    breaks = list(_CLAUSE_BREAK.finditer(prefix))
    if breaks:
        prefix = prefix[breaks[-1].end() :]
    prefix = _NPDR_PROLIF.sub(" ", prefix)
    return _NEGATION_PREFIX.search(prefix) is not None


def _find_terms(text: str, terms: tuple[str, ...]) -> bool:
    for term in terms:
        start = 0
        while True:
            index = text.find(term, start)
            if index == -1:
                break
            if not _is_negated(text, index):
                return True
            start = index + len(term)
    return False


def _has_unnegated_code(text: str, code: str) -> bool:
    pattern = rf"(?<![a-z0-9]){re.escape(code)}(?![a-z0-9])"
    return any(
        not _is_negated(text, match.start()) for match in re.finditer(pattern, text)
    )


def map_diagnosis(raw: str) -> list[str]:
    """Map one free-text diagnosis to normalised labels."""
    text = normalize_text(raw)
    if not text:
        return []

    labels: list[str] = []

    suspect = _find_terms(text, ("sospecha", "sospech", "suspicion"))
    has_glaucoma = _find_terms(text, ("glaucom",))
    has_ocular_hypertension = (
        _find_terms(
            text,
            ("hipertension ocular", "ocular hypertension", "hypertension oculaire"),
        )
        or _has_unnegated_code(text, "oht")
        or _has_unnegated_code(text, "hto")
    )

    if has_glaucoma:
        labels.append("glaucoma_suspect" if suspect else "glaucoma")
    elif suspect:
        labels.append("glaucoma_suspect")
    if has_ocular_hypertension:
        labels.append("ocular_hypertension")

    is_dr = (
        _find_terms(
            text,
            ("retinopatia diabet", "retinopathie diabet", "diabetic retinopathy"),
        )
        or _has_unnegated_code(text, "rdp")
        or _has_unnegated_code(text, "rdnp")
    )
    if is_dr:
        labels.append("dr")
        is_npdr = (
            _has_unnegated_code(text, "rdnp")
            or _NPDR_PROLIF.search(text) is not None
        )
        if is_npdr:
            labels.append("dr_npdr")
        elif (
            _has_unnegated_code(text, "rdp")
            or _PROLIF.search(_NPDR_PROLIF.sub(" ", text)) is not None
        ):
            labels.append("dr_pdr")

    is_dme = (
        _find_terms(
            text,
            (
                "edema macular diabetic",
                "edeme maculaire diabetique",
                "oedeme maculaire diabetique",
                "macular diabetic",
                "maculopathie diabetique",
                "maculopatia diabet",
            ),
        )
        or _has_unnegated_code(text, "emd")
        or _has_unnegated_code(text, "dme")
    )
    if is_dme:
        labels.append("dme")
        if "diabet" in text and "dr" not in labels:
            labels.append("dr")

    if (
        _find_terms(
            text,
            (
                "dmae",
                "dmla",
                "degeneracion macular",
                "degenerescence maculaire",
                "age-related macular",
            ),
        )
        or _has_unnegated_code(text, "amd")
    ):
        labels.append("amd")

    if _find_terms(text, ("catarat", "cataract")):
        labels.append("cataract")

    if _find_terms(text, ("sano", "sin patologia", "no pathology")):
        labels.append("normal")

    retinal_terms = (
        "retina otros",
        "retinopatia",
        "desprendimiento",
        "oclusion",
        "ovcr",
        "hemovitreo",
        "maculopath",
        "maculopatia miopica",
        "myopic maculopathy",
        "maculopathie myopique",
        "retinopatia miopica",
        "myopic retinopathy",
        "retinopathie myopique",
        "retinal",
    )
    if _find_terms(text, retinal_terms) and not (
        {"dr", "dme", "amd"} & set(labels)
    ):
        labels.append("other_retinal")

    return list(dict.fromkeys(labels))
