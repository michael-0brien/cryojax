import importlib

import cryojax._config as config
import pytest


@pytest.mark.parametrize("value, expected", [("1", True), ("0", False)])
def test_enable_pallas_warns_and_still_applies(monkeypatch, value, expected):
    monkeypatch.delenv("CRYOJAX_ENABLE_GPU_KERNELS", raising=False)
    monkeypatch.setenv("CRYOJAX_ENABLE_PALLAS", value)
    try:
        with pytest.warns(FutureWarning, match="CRYOJAX_ENABLE_GPU_KERNELS"):
            importlib.reload(config)
        assert config.CRYOJAX_ENABLE_GPU_KERNELS is expected
    finally:
        monkeypatch.undo()
        importlib.reload(config)
