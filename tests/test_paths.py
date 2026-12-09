from pathlib import Path

from spindlebench import paths


def test_project_root_contains_pyproject():
    assert (paths.project_root() / "pyproject.toml").is_file()


def test_default_locations_live_under_project_root(monkeypatch):
    monkeypatch.delenv(paths.DATA_ENV, raising=False)
    monkeypatch.delenv(paths.RESULTS_ENV, raising=False)
    root = paths.project_root()
    assert paths.data_dir() == root / "data" / "raw"
    assert paths.dreams_dir() == root / "data" / "raw" / "dreams"
    assert paths.sleep_edf_dir() == root / "data" / "raw" / "sleep-edfx"
    assert paths.a7_example_dir() == root / "data" / "raw" / "a7-example"
    assert paths.results_dir() == root / "results"
    assert paths.figures_dir() == root / "results" / "figures"


def test_environment_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.DATA_ENV, str(tmp_path / "raw"))
    monkeypatch.setenv(paths.RESULTS_ENV, str(tmp_path / "out"))
    assert paths.data_dir() == (tmp_path / "raw").resolve()
    assert paths.cache_dir() == (tmp_path / "out").resolve() / "cache"


def test_ensure_dir_creates_nested_folders(tmp_path):
    target = tmp_path / "a" / "b"
    assert paths.ensure_dir(target) == target
    assert Path(target).is_dir()
