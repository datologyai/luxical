# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "luxical>=1.1.2,<2.0.0",
#     "transformers[torch]>=4.51.0",
#     "safetensors>=0.5.0",
#     "torch",
#     "numpy",
#     "packaging>=23.0",
# ]
# ///
"""Exercise `luxical_hf_wrapper` against a **Luxical One** legacy ``.npz`` checkpoint.

Use the **same** Luxical One ``.npz`` path in both environments so the lorem-ipsum line
is comparable. The script compares your run’s embedding to a **frozen reference row**
(``_LOREM_IPSUM_EMBEDDING_REF_LUXICAL_ONE_V1``): the lorem-ipsum vector produced by
**Luxical 1.1.2 on PyPI** via ``Embedder.load`` on the Luxical One artifact
``luxical_one_rc4.npz``. Regenerate that constant if you change the reference Luxical One
checkpoint or Luxical 1.x inference.

Luxical **1.x** (PEP 723 env; PyPI ``luxical<2``)::

   uv run --no-project projects/huggingface_integration/hf_dual_version_check_against_luxical_one.py --npz PATH_TO_LUXICAL_ONE.npz

Luxical **2.x** (workspace env)::

   uv run python projects/huggingface_integration/hf_dual_version_check_against_luxical_one.py --npz PATH_TO_LUXICAL_ONE.npz

A stray ``--`` before flags (some copy-pasted commands) is ignored once.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

LOREM_IPSUM = (
    "Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod "
    "tempor incididunt ut labore et dolore magna aliqua."
)

# Luxical One + Luxical 1.1.2 (PyPI): `Embedder.load(luxical_one_rc4.npz)`,
# then `embedder([LOREM_IPSUM], ...)`. Refresh if the Luxical One reference file changes.
_LOREM_IPSUM_EMBEDDING_REF_LUXICAL_ONE_V1 = np.array(
    [
        -0.06846319139003754,
        -0.015912849456071854,
        -0.022390736266970634,
        -0.036168716847896576,
        0.07411051541566849,
        -0.09714033454656601,
        0.03291569650173187,
        -0.12882296741008759,
        -0.10265961289405823,
        -0.09300068020820618,
        0.031123965978622437,
        -0.09791593998670578,
        -0.03725895658135414,
        0.06562572717666626,
        0.04916897788643837,
        -0.11832089722156525,
        0.028566399589180946,
        -0.03603611886501312,
        0.02367965318262577,
        0.034351762384176254,
        -0.004877682309597731,
        -0.00445490563288331,
        0.008390501141548157,
        0.08762696385383606,
        -0.0053461468778550625,
        -0.06514275819063187,
        0.08188680559396744,
        -0.09101688861846924,
        0.0871366634964943,
        -0.026561375707387924,
        -0.18703892827033997,
        0.06965025514364243,
        0.0021471690852195024,
        -0.0613250806927681,
        0.09701412916183472,
        -0.055608753114938736,
        -0.061042770743370056,
        0.05717978999018669,
        0.0343238040804863,
        -0.06306686252355576,
        -0.007004909683018923,
        0.03978682681918144,
        0.005198671482503414,
        0.004408277105540037,
        0.08364340662956238,
        -0.09144702553749084,
        0.05649692937731743,
        0.013381130062043667,
        -0.05674275383353233,
        0.0007231808267533779,
        0.013671179302036762,
        -0.05060698464512825,
        0.07077480852603912,
        0.006912513170391321,
        -0.3276824653148651,
        0.003215803997591138,
        0.04990691319108009,
        -0.05028444901108742,
        0.02246970683336258,
        -0.22670583426952362,
        0.01396520622074604,
        0.03648309409618378,
        0.015012575313448906,
        0.060581158846616745,
        0.03800244629383087,
        -0.030106356367468834,
        0.08449946343898773,
        -0.020998843014240265,
        0.004862373229116201,
        0.019350191578269005,
        0.062253739684820175,
        -0.009205144830048084,
        0.07335171103477478,
        -0.08871043473482132,
        -0.08479485660791397,
        -0.003924720920622349,
        0.10253264009952545,
        0.4828588664531708,
        -0.062113918364048004,
        0.07364813983440399,
        -0.00649393443018198,
        0.0008388925343751907,
        -0.0210742000490427,
        -0.1296575963497162,
        0.04107588529586792,
        0.06272927671670914,
        0.05938524007797241,
        -0.013989608734846115,
        0.006415409967303276,
        0.10201986879110336,
        0.06930262595415115,
        -0.036469921469688416,
        0.0748319923877716,
        -0.0015202468493953347,
        -0.06950841099023819,
        0.047542329877614975,
        0.03674407675862312,
        0.04812471568584442,
        0.011571184732019901,
        0.09675262123346329,
        -0.03650287538766861,
        -0.02626880817115307,
        0.015561957843601704,
        -0.04221987724304199,
        -0.04658502712845802,
        -0.021941084414720535,
        -0.018455592915415764,
        0.060516197234392166,
        -0.01274995505809784,
        0.07548058032989502,
        -0.03529975190758705,
        0.0033301329240202904,
        0.08575373142957687,
        0.05029842630028725,
        0.01543054822832346,
        -0.032137431204319,
        -0.012388423085212708,
        0.0006979292957112193,
        0.041461702436208725,
        -0.036906030029058456,
        0.012820541858673096,
        0.022152084857225418,
        -0.005450840573757887,
        -0.009989284910261631,
        0.023065993562340736,
        -0.010001389309763908,
        0.01149611547589302,
        0.08437477052211761,
        -0.09039122611284256,
        0.06387051194906235,
        0.08873507380485535,
        -0.0010495552560314536,
        -0.05674140527844429,
        -0.015355422161519527,
        -0.003227899083867669,
        -0.056901875883340836,
        0.0335145927965641,
        -0.04027571529150009,
        -0.010480554774403572,
        0.03885398432612419,
        -0.07635486125946045,
        0.07664239406585693,
        -0.06730416417121887,
        0.04700563848018646,
        -0.01940847933292389,
        -0.006451758556067944,
        0.029587522149086,
        0.07249032706022263,
        0.07544681429862976,
        0.018769031390547752,
        -0.003908506594598293,
        0.004056944046169519,
        0.07140176743268967,
        0.01683344878256321,
        -0.09785567969083786,
        -0.028335971757769585,
        -0.003502077888697386,
        -0.056914493441581726,
        -0.011865022592246532,
        -0.034402135759592056,
        -0.03190242126584053,
        -0.0004957671626470983,
        -0.03310036659240723,
        -0.01730714924633503,
        0.05694567784667015,
        0.10099586099386215,
        0.07051827758550644,
        -0.07751492410898209,
        -0.041560087352991104,
        0.016847915947437286,
        0.048590291291475296,
        -0.003583586076274514,
        -0.04680611193180084,
        -0.05364667624235153,
        -0.12484893947839737,
        -0.055248308926820755,
        0.07405810058116913,
        -0.07198572903871536,
        -0.056329790502786636,
        0.044081639498472214,
        0.13954049348831177,
        0.03284326195716858,
        -0.06599108129739761,
        0.023952646180987358,
        0.10267805308103561,
        -0.03852576017379761,
        0.013036869466304779,
        -0.04416576027870178,
        0.03600206971168518,
        -0.010413052514195442,
        -0.08479360491037369,
        -0.031307514756917953,
    ],
    dtype=np.float64,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run luxical_hf_wrapper checks for Luxical 1.x vs 2.x using a Luxical One "
            "legacy .npz (see module docstring)."
        ),
    )
    parser.add_argument(
        "--npz",
        type=Path,
        required=True,
        help=(
            "Luxical One legacy single-file .npz. Reports cosine similarity of the "
            "lorem-ipsum row to _LOREM_IPSUM_EMBEDDING_REF_LUXICAL_ONE_V1 (frozen "
            "Luxical One / PyPI 1.1.2 reference)."
        ),
    )
    argv = sys.argv[1:]
    if argv and argv[0] == "--":
        argv = argv[1:]
    return parser.parse_args(argv)


def _require_npz_path(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise SystemExit(f"Not a file: {resolved}")
    return resolved


def _lorem_embedding_vector(model: object, text: str) -> np.ndarray:
    batch = getattr(model, "batch_embed_texts", None)
    if batch is not None:
        emb = batch([text], batch_size=4096, progress_bars=False)
    else:
        emb = model([text], batch_size=4096, progress_bars=False)  # type: ignore[operator]
    return np.asarray(emb[0], dtype=np.float64).ravel()


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.shape != b.shape:
        raise SystemExit(
            f"Embedding dim mismatch vs Luxical One reference: got {a.shape[0]}, "
            f"expected {b.shape[0]}"
        )
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return float("nan")
    return float(np.dot(a, b) / (na * nb))


def _load_model_from_legacy_npz(path: Path, *, luxical_major: int) -> object:
    if luxical_major >= 2:
        from luxical.checkpoints import load_model

        return load_model(path)
    from luxical.embedder import Embedder

    return Embedder.load(path)


def main() -> None:
    args = _parse_args()
    from packaging.version import Version

    import luxical

    v = Version(luxical.__version__)
    print(f"luxical {luxical.__version__} (major={v.major})")

    spec = importlib.util.spec_from_file_location(
        "luxical_hf_wrapper",
        _REPO_ROOT / "projects" / "huggingface_integration" / "luxical_hf_wrapper.py",
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["luxical_hf_wrapper"] = mod
    spec.loader.exec_module(mod)

    w_v2 = mod._LUXICAL_AT_LEAST_V2
    expect_v2 = v.major >= 2
    if w_v2 != expect_v2:
        raise SystemExit(
            f"Wrapper version gate mismatch: _LUXICAL_AT_LEAST_V2={w_v2}, "
            f"expected {expect_v2} for luxical {luxical.__version__}."
        )
    print(f"luxical_hf_wrapper._LUXICAL_AT_LEAST_V2 -> {w_v2}")

    npz_path = _require_npz_path(args.npz)
    native = _load_model_from_legacy_npz(npz_path, luxical_major=v.major)
    lorem_vec = _lorem_embedding_vector(native, LOREM_IPSUM)
    cos_ref = _cosine_similarity(lorem_vec, _LOREM_IPSUM_EMBEDDING_REF_LUXICAL_ONE_V1)
    print(
        "lorem_ipsum_cosine_vs_luxical_one_reference_embedding"
        f"(npz={npz_path}): {cos_ref:.10f}",
    )

    if expect_v2:
        from luxical.checkpoints import (
            model_from_weight_state_dict as native_deser,
            model_to_tensor_state_dict as native_ser,
        )

        if mod.model_from_weight_state_dict is not native_deser:
            raise SystemExit(
                "Wrapper should re-export luxical 2 model_from_weight_state_dict."
            )
        if mod.model_to_tensor_state_dict is not native_ser:
            raise SystemExit("Wrapper should re-export model_to_tensor_state_dict.")
        print("Luxical 2 re-exports match native checkpoints module.")

        from tests.testing_utils import create_test_model

        model = create_test_model()
        texts = ["luxical sparse runtime", "dense model"]
        ref = model.batch_embed_texts(texts)

        out_dir = _REPO_ROOT / ".tmp_hf_luxical_one_version_check" / "export_v2"
        out_dir.mkdir(parents=True, exist_ok=True)
        mod.export_to_huggingface(model, out_dir)
        loaded = mod.load_from_huggingface(out_dir)
        cmp = loaded.batch_embed_texts(texts)

        np.testing.assert_allclose(cmp, ref, rtol=1e-5, atol=1e-6)
        print(f"Luxical 2 HF round-trip OK -> {out_dir}")
    else:
        if mod.model_from_weight_state_dict is not None:
            raise SystemExit(
                "Luxical 1 wrapper should not set model_from_weight_state_dict."
            )
        if mod.model_from_tensor_state_dict is None:
            print(
                "Luxical 1 PyPI: no checkpoints module — HF safetensors load/export needs "
                "a 1.x build that includes `luxical.checkpoints` or upgrade to luxical>=2."
            )
        else:
            print(
                "Luxical 1.x: `model_from_tensor_state_dict` is available from checkpoints."
            )
        print(
            "Luxical 1 smoke check finished (no full HF round-trip on bare PyPI 1.1.x)."
        )


if __name__ == "__main__":
    main()
