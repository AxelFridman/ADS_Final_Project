import logging
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from spindlebench import cli, pipeline

OTHERS = (
    "run_expert_benchmark",
    "run_threshold_sweeps",
    "run_temazepam",
    "temazepam_multiverse",
    "run_cassette",
    "cassette_reliability",
    "run_simulation_benchmark",
    "run_virtual_trials",
)


@pytest.fixture
def calls(monkeypatch):
    calls = []
    board = pd.DataFrame(
        {
            "model": ["image_pretrained", "image_pretrained"],
            "gold": ["union", "expert1"],
            "precision": [0.5, 0.5],
            "recall": [0.5, 0.5],
            "f1": [0.5, 0.4],
        }
    )
    fake = SimpleNamespace(
        run_vision=lambda refresh: calls.append(("vision", refresh)) or {"leaderboard": board}
    )
    monkeypatch.setitem(sys.modules, "spindlebench.vision.pipeline", fake)
    nights = pd.DataFrame({"record": ["a"]})
    tables = {
        "pooled": pd.DataFrame({"variant": ["a7"], "precision": [1], "recall": [1], "f1": [1]}),
        "tuning": pd.DataFrame({"detector": ["a7"], "f1_default": [1], "f1_tuned": [1]}),
        "nights": nights,
    }
    for name in OTHERS:
        monkeypatch.setattr(
            pipeline, name, lambda *args, name=name, **kwargs: calls.append((name,)) or tables
        )
    return calls


def installed(monkeypatch, *missing):
    monkeypatch.setattr(cli, "_missing_vision_packages", lambda: list(missing))


def test_run_vision_dispatches_with_refresh(calls, monkeypatch, capsys):
    installed(monkeypatch)
    assert cli.main(["run", "vision", "--refresh"]) == 0
    assert calls == [("vision", True)]
    out = capsys.readouterr().out
    assert "image_pretrained" in out
    assert "vision tables written to" in out


def test_run_all_ends_with_vision_after_dreams(calls, monkeypatch):
    installed(monkeypatch)
    assert cli.main(["run"]) == 0
    assert calls[0] == ("run_expert_benchmark",)
    assert calls[-1] == ("vision", False)


def test_run_vision_without_torch_fails_and_names_the_extra(calls, monkeypatch, capsys):
    installed(monkeypatch, "torch", "torchvision")
    assert cli.main(["run", "vision"]) == 1
    assert calls == []
    message = capsys.readouterr().err
    assert "torch and torchvision" in message
    assert ".[vision]" in message


def test_run_all_without_torch_skips_vision_with_a_warning(calls, monkeypatch, caplog):
    installed(monkeypatch, "torch")
    with caplog.at_level(logging.WARNING):
        assert cli.main(["run"]) == 0
    assert ("run_virtual_trials",) in calls
    assert not any(call[0] == "vision" for call in calls)
    assert "skipping vision" in caplog.text
    assert ".[vision]" in caplog.text


def test_missing_vision_packages_lists_what_cannot_be_found(monkeypatch):
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    assert cli._missing_vision_packages() == ["torch", "torchvision"]
