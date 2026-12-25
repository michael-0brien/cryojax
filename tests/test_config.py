import importlib

import cryojax._config as config
import pytest


@pytest.mark.parametrize("value, expected", [("1", True), ("0", False)])
def test_enable_pallas_warns_and_still_applies(monkeypatch, value, expected):
    monkeypatch.delenv("CRYOJAX_ENABLE_TRITON", raising=False)
    monkeypatch.setenv("CRYOJAX_ENABLE_PALLAS", value)
    try:
        with pytest.warns(FutureWarning, match="CRYOJAX_ENABLE_TRITON"):
            importlib.reload(config)
        assert config.CRYOJAX_ENABLE_TRITON is expected
    finally:
        monkeypatch.undo()
        importlib.reload(config)


@pytest.mark.parametrize(
    "value, expected",
    [
        (None, "auto"),
        ("", "auto"),
        ("auto", "auto"),
        ("nupts-driven", "nupts-driven"),
        ("subproblem-driven", "subproblem-driven"),
        ("output-driven", "output-driven"),
        ("0", "auto"),
        ("1", "nupts-driven"),
        ("2", "subproblem-driven"),
        ("3", "output-driven"),
    ],
)
def test_scatter_method(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("CRYOJAX_SCATTER_METHOD", raising=False)
    else:
        monkeypatch.setenv("CRYOJAX_SCATTER_METHOD", value)
    try:
        importlib.reload(config)
        assert config.CRYOJAX_SCATTER_METHOD == expected
    finally:
        monkeypatch.undo()
        importlib.reload(config)


@pytest.mark.parametrize("value", ["block-gather", "4", "subprob", "footprint-driven"])
def test_scatter_method_rejects_unknown(monkeypatch, value):
    monkeypatch.setenv("CRYOJAX_SCATTER_METHOD", value)
    try:
        with pytest.raises(ValueError, match="CRYOJAX_SCATTER_METHOD"):
            importlib.reload(config)
    finally:
        monkeypatch.undo()
        importlib.reload(config)


@pytest.mark.parametrize(
    "value, expected",
    [
        (None, "auto"),
        ("", "auto"),
        ("auto", "auto"),
        ("nupts-driven", "nupts-driven"),
        ("footprint-driven", "footprint-driven"),
    ],
)
def test_gather_method(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("CRYOJAX_GATHER_METHOD", raising=False)
    else:
        monkeypatch.setenv("CRYOJAX_GATHER_METHOD", value)
    try:
        importlib.reload(config)
        assert config.CRYOJAX_GATHER_METHOD == expected
    finally:
        monkeypatch.undo()
        importlib.reload(config)


@pytest.mark.parametrize("value", ["subproblem-driven", "output-driven", "1"])
def test_gather_method_rejects_unknown(monkeypatch, value):
    monkeypatch.setenv("CRYOJAX_GATHER_METHOD", value)
    try:
        with pytest.raises(ValueError, match="CRYOJAX_GATHER_METHOD"):
            importlib.reload(config)
    finally:
        monkeypatch.undo()
        importlib.reload(config)
