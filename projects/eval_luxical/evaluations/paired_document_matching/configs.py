"""Paired document matching instance configs."""

from __future__ import annotations

from evaluations.common import (
    CODEPARROT_PARQUET_REVISION,
    CODEPARROT_RAW_REVISION,
    FINEPDFS_REVISION,
    FINEWEB2_REVISION,
    FINEWEB_REVISION,
    FINEWIKI_REVISION,
    PES2O_REVISION,
)
from evaluations.paired_document_matching.prepare import PairedDocumentMatchingConfig


def _finepdfs_filter(row: dict) -> bool:
    return str(row.get("full_doc_lid", "")) == "eng_Latn"


# The C config also contains headers. Go and Rust are absent from the
# converted Parquet revision, so they are read from the mixed export and
# kept only when the path matches these suffixes.
CODEPARROT_PATH_SUFFIXES: dict[str, tuple[str, ...]] = {
    "C": (".c",),
    "Go": (".go",),
    "Rust": (".rs",),
}

# Configs present under refs/convert/parquet. The dataset script cannot load.
_CONVERTED_PARQUET_CONFIGS = frozenset(
    {
        "Python-all",
        "JavaScript-all",
        "TypeScript-all",
        "Java-all",
        "C++-all",
        "C#-all",
        "C-all",
        "PHP-all",
    }
)


def _codeparrot_map(language_display: str):
    required_suffixes = CODEPARROT_PATH_SUFFIXES.get(language_display)

    def _map(row: dict) -> dict | None:
        code = str(row.get("code") or row.get("content") or "")
        path = str(row.get("path") or "")
        if required_suffixes is not None and not path.endswith(required_suffixes):
            return None
        # Strip shebang
        if code.startswith("#!"):
            nl = code.find("\n")
            code = code[nl + 1 :] if nl >= 0 else ""
        repo = str(row.get("repo_name") or row.get("repo") or "unknown")
        file_path = path or "file"
        return {
            "text": code,
            "id": f"{repo}/{file_path}",
        }

    return _map


ENGLISH_PROSE: list[PairedDocumentMatchingConfig] = [
    PairedDocumentMatchingConfig(
        task_id="split_fineweb_en",
        source_dataset="HuggingFaceFW/fineweb",
        source_config="sample-10BT",
        source_revision=FINEWEB_REVISION,
        source_split="train",
        source_license="odc-by",
        split_mode="natural_language",
        id_field="id",
    ),
    PairedDocumentMatchingConfig(
        task_id="split_finepdfs_eng",
        source_dataset="HuggingFaceFW/finepdfs",
        source_config="eng_Latn",
        source_revision=FINEPDFS_REVISION,
        source_split="train",
        source_license="odc-by",
        split_mode="natural_language",
        id_field="id",
        filter_fn=_finepdfs_filter,
    ),
    PairedDocumentMatchingConfig(
        task_id="split_wikipedia_en",
        source_dataset="HuggingFaceFW/finewiki",
        source_config="en",
        source_revision=FINEWIKI_REVISION,
        source_split="train",
        source_license="cc-by-sa-4.0",
        split_mode="natural_language",
        id_field="id",
    ),
    PairedDocumentMatchingConfig(
        task_id="split_pes2o",
        source_dataset="allenai/peS2o",
        source_config="v2",
        source_revision=PES2O_REVISION,
        source_split="train",
        source_license="odc-by",
        split_mode="natural_language",
        id_field="id",
        text_field="text",
    ),
]

FINEWEB2_LATIN_CONFIGS = ["deu_Latn", "spa_Latn", "fra_Latn", "por_Latn"]
FINEWEB2_OTHER_CONFIGS = ["rus_Cyrl", "cmn_Hani", "jpn_Jpan", "arb_Arab", "hin_Deva"]


def fineweb2_config(lang_script: str) -> PairedDocumentMatchingConfig:
    slug = lang_script.lower().replace("_", "-")
    return PairedDocumentMatchingConfig(
        task_id=f"split_fineweb2_{slug}",
        source_dataset="HuggingFaceFW/fineweb-2",
        source_config=lang_script,
        source_revision=FINEWEB2_REVISION,
        source_split="train",
        source_license="odc-by",
        split_mode="natural_language",
        id_field="id",
    )


CODEPARROT_LANGS = [
    ("Python", "Python-all"),
    ("JavaScript", "JavaScript-all"),
    ("TypeScript", "TypeScript-all"),
    ("Java", "Java-all"),
    ("C++", "C++-all"),
    ("C#", "C#-all"),
    ("C", "C-all"),
    ("Go", "GO-all"),
    ("Rust", "Rust-all"),
    ("PHP", "PHP-all"),
]


CODEPARROT_MAX_DOCS_PER_REPO_BASENAME = 25


def codeparrot_config(display: str, hf_config: str) -> PairedDocumentMatchingConfig:
    slug = display.lower().replace("++", "pp").replace("#", "sharp").replace(" ", "-")
    converted = hf_config in _CONVERTED_PARQUET_CONFIGS
    return PairedDocumentMatchingConfig(
        task_id=f"split_codeparrot_{slug}",
        source_dataset="codeparrot/github-code",
        source_config=hf_config,
        source_revision=(
            CODEPARROT_PARQUET_REVISION if converted else CODEPARROT_RAW_REVISION
        ),
        source_split="partial-train" if converted else "train",
        source_license="multiple-open-source",
        split_mode="code",
        text_field="text",
        id_field="id",
        map_row=_codeparrot_map(display),
        parquet_prefix=(f"{hf_config}/partial-train/" if converted else "data/"),
        path_suffixes=CODEPARROT_PATH_SUFFIXES.get(display),
        max_docs_per_repo_basename=CODEPARROT_MAX_DOCS_PER_REPO_BASENAME,
    )


def all_configs() -> list[PairedDocumentMatchingConfig]:
    configs = list(ENGLISH_PROSE)
    configs.extend(fineweb2_config(c) for c in FINEWEB2_LATIN_CONFIGS)
    configs.extend(fineweb2_config(c) for c in FINEWEB2_OTHER_CONFIGS)
    configs.extend(codeparrot_config(d, h) for d, h in CODEPARROT_LANGS)
    return configs
