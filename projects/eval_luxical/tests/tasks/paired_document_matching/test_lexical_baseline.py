"""Tests for the hashed character n-gram TF-IDF paired document matching baseline."""

import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from embeval.tasks.paired_document_matching.lexical_baseline import (
    evaluate_paired_document_matching_lexical,
)

# Repeated stems are unique to each pair, so the partner is the obvious
# lexical match. Code and Chinese halves share that signal without relying
# on whitespace word breaks.
_PAIRS: tuple[tuple[str, str, str], ...] = (
    (
        "doc_finance",
        " ".join(
            [
                "quarterly revenue report showed strong growth in cloud services "
                "enterprise subscriptions and international markets during the fiscal year"
            ]
            * 8
        )
        + " primary marker",
        " ".join(
            [
                "quarterly revenue report showed strong growth in cloud services "
                "enterprise subscriptions and international markets during the fiscal year"
            ]
            * 8
        )
        + " domestic marker",
    ),
    (
        "doc_biology",
        " ".join(
            [
                "photosynthesis converts sunlight into chemical energy inside chloroplasts "
                "using chlorophyll water and carbon dioxide to produce glucose"
            ]
            * 8
        )
        + " primary marker",
        " ".join(
            [
                "photosynthesis converts sunlight into chemical energy inside chloroplasts "
                "using chlorophyll water and carbon dioxide to produce glucose"
            ]
            * 8
        )
        + " oxygen marker",
    ),
    (
        "doc_fluxcap",
        "def fluxcap_coil_regulator():\n"
        "    fluxcap_coil_regulator_state = {'fluxcap_coil_regulator': 1}\n"
        "    return fluxcap_coil_regulator_state\n",
        "def run_fluxcap_coil_regulator():\n"
        "    state = fluxcap_coil_regulator()\n"
        "    state['fluxcap_coil_regulator'] += 1\n"
        "    return state\n",
    ),
    (
        "doc_photon",
        "量子纠缠光子对实验记录了量子纠缠光子对的关联。量子纠缠光子对测量在上午保持稳定。",
        "补充记录再次确认量子纠缠光子对的关联。傍晚的量子纠缠光子对测量与量子纠缠光子对实验一致。",
    ),
)


def test_obvious_lexical_partners_have_high_recall_at_1() -> None:
    rows: list[tuple[str, str, str]] = []
    for original_id, left, right in _PAIRS:
        rows.append((original_id, f"{original_id}_first_half", left))
        rows.append((original_id, f"{original_id}_second_half", right))
    # Keep partners apart so a neighbor heuristic cannot pass the test.
    order = [0, 3, 4, 7, 2, 5, 6, 1]
    rows = [rows[index] for index in order]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "halves.parquet"
        table = pa.table(
            {
                "original_document_id": [row[0] for row in rows],
                "document_id": [row[1] for row in rows],
                "text": [row[2] for row in rows],
            }
        )
        pq.write_table(table, path)
        n_docs = len(rows)
        df = evaluate_paired_document_matching_lexical(
            path,
            matching_depths=(1, 10),
            show_progress=False,
        )

    assert df.columns.tolist() == [
        "matching_depth",
        "matched_doc_counts",
        "error_rate",
    ]
    assert df["matched_doc_counts"].tolist() == [1]
    assert df["matching_depth"].iloc[0] == pytest.approx(1 / (n_docs - 1))
    depth_one_error_rate = float(df["error_rate"].iloc[0])
    assert depth_one_error_rate == pytest.approx(0.0)
    assert 1.0 - depth_one_error_rate == pytest.approx(1.0)
