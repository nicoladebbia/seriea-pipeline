"""torch is an optional extra: its absence must be harmless, and so must its presence.

Until 2026-12-04 `models/deep_learning.py` raised NameError without torch (a class
outside the `if TORCH_AVAILABLE:` guard) and the prediction engine, which only caught
ImportError, could not be imported at all. With torch installed the engine imported it
into every process for a method whose ensemble weight is 0, and torch's bundled libomp
next to the one xgboost / lightgbm load segfaulted the test suite.

Every check runs in a CHILD interpreter, never in the pytest process:
- blocking an import and reloading the engine in-process would leave every other test
  holding stale classes;
- importing the real torch into the pytest process is the crash this file guards
  against, so nothing here may import `models.deep_learning` at module level.
"""

import importlib.util
import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

# find_spec locates torch without importing it into this process.
TORCH_INSTALLED = importlib.util.find_spec("torch") is not None

# A finder that refuses torch. NOT `sys.modules["torch"] = None`: scipy's array-API
# helper reads sys.modules["torch"] when the key exists and dies on the None.
BLOCK_TORCH = """
import importlib.abc
import sys


class _NoTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "torch" or fullname.startswith("torch."):
            raise ModuleNotFoundError("No module named 'torch'", name="torch")
        return None


sys.meta_path.insert(0, _NoTorch())
"""


def _child(code: str, *, block_torch: bool) -> dict:
    """Run `code` in a fresh interpreter at the repo root; it prints one JSON line last.

    `block_torch` installs the finder only where torch exists. In a default install
    (no torch) the child therefore takes the real "not installed" path, not the
    simulated one.
    """
    blocked = block_torch and TORCH_INSTALLED
    script = (BLOCK_TORCH if blocked else "import sys\n") + textwrap.dedent(code)
    proc = subprocess.run([sys.executable, "-c", script], cwd=REPO, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, f"child exited {proc.returncode}:\n{proc.stderr[-3000:]}"
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_deep_learning_imports_without_torch_and_names_the_reason_once():
    out = _child(
        """
        import json

        import models.deep_learning as dl

        errors = {}
        for name in dl._TORCH_ONLY:
            try:
                getattr(dl, name)
                errors[name] = "no error"
            except ImportError as e:
                errors[name] = str(e)
        try:
            from models.deep_learning import DeepModelTrainer  # noqa: F401
            from_import = "no error"
        except ImportError as e:
            from_import = str(e)
        try:
            dl.no_such_name
            unknown = "no error"
        except AttributeError:
            unknown = "AttributeError"
        print(json.dumps({
            "torch_available": dl.TORCH_AVAILABLE,
            "predictor_loaded": dl.DeepPredictor().load(),
            "errors": errors,
            "from_import": from_import,
            "unknown": unknown,
        }))
        """,
        block_torch=True,
    )
    assert out["torch_available"] is False
    # the serving-side predictor degrades instead of raising
    assert out["predictor_loaded"] is False
    # every torch-backed class answers with the same single, actionable error
    assert len(out["errors"]) == 6
    messages = set(out["errors"].values()) | {out["from_import"]}
    assert len(messages) == 1, messages
    (message,) = messages
    assert "PyTorch" in message and ".[deep]" in message
    # ...and the module hook does not swallow genuine typos
    assert out["unknown"] == "AttributeError"


def test_engine_imports_without_torch_and_reports_deep_unavailable():
    out = _child(
        """
        import json
        import logging

        import scripts.prediction.ensemble_prediction_engine as eng

        warnings = []


        class _Capture(logging.Handler):
            def emit(self, record):
                if record.levelno >= logging.WARNING:
                    warnings.append(record.getMessage())


        eng.log.addHandler(_Capture())
        # a weight source that DOES give the deep method weight: the worst case
        predictor = eng.EnsemblePredictor(
            weights={**eng.ENSEMBLE_WEIGHTS_WITH_DEEP, "deep": 0.05}, live_mode=False
        )
        joined = predictor._init_deep()
        print(json.dumps({
            "flag": eng.DEEP_LEARNING_AVAILABLE,
            "joined": joined,
            "methods": predictor.available_methods,
            "predictor_is_none": predictor.deep_predictor is None,
            "warnings": warnings,
        }))
        """,
        block_torch=True,
    )
    assert out["flag"] is False
    assert out["joined"] is False
    assert "deep" not in out["methods"]
    assert out["predictor_is_none"] is True
    assert any("PyTorch is not installed" in w and "deep" in w.lower() for w in out["warnings"]), out["warnings"]


def test_production_weights_never_import_torch():
    """The premise that took torch out of the default install: the deep method has no
    weight, so the engine must not load torch at all — installed or not. If this fails
    because the deep method was given weight, torch is a real dependency again: move it
    back out of the optional `deep` extra in pyproject.toml."""
    out = _child(
        """
        import json

        import scripts.prediction.ensemble_prediction_engine as eng

        predictor = eng.EnsemblePredictor(weights=dict(eng.ENSEMBLE_WEIGHTS), live_mode=False)
        joined = predictor._init_deep()
        print(json.dumps({
            "deep_weight": eng.ENSEMBLE_WEIGHTS.get("deep", 0),
            "deep_weight_six_methods": eng.ENSEMBLE_WEIGHTS_WITH_DEEP["deep"],
            "joined": joined,
            "torch_loaded": "torch" in sys.modules,
            "deep_module_loaded": "models.deep_learning" in sys.modules,
        }))
        """,
        block_torch=False,
    )
    assert out["deep_weight"] == 0
    assert out["deep_weight_six_methods"] == 0
    assert out["joined"] is False
    assert out["torch_loaded"] is False
    assert out["deep_module_loaded"] is False


@pytest.mark.skipif(not TORCH_INSTALLED, reason="torch (the optional `deep` extra) is not installed")
def test_with_torch_every_guarded_class_is_defined_and_runs():
    out = _child(
        """
        import json

        import torch

        import models.deep_learning as dl

        shape = list(dl.LSTMFormModel()(torch.randn(2, 10, 10)).shape)
        print(json.dumps({
            "torch_available": dl.TORCH_AVAILABLE,
            "defined": [name for name in dl._TORCH_ONLY if name in vars(dl)],
            "dataset_is_torch_dataset": issubclass(dl.MatchSequenceDataset, torch.utils.data.Dataset),
            "lstm_output_shape": shape,
        }))
        """,
        block_torch=False,
    )
    assert out["torch_available"] is True
    assert len(out["defined"]) == 6
    assert out["dataset_is_torch_dataset"] is True
    assert out["lstm_output_shape"] == [2, 3]
