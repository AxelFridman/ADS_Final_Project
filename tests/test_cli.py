import pytest

from spindlebench import cli


def test_parser_requires_a_command():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args([])


def test_download_defaults_to_all_datasets():
    args = cli.build_parser().parse_args(["download"])
    assert args.dataset == "all"
    assert args.root is None


def test_download_dispatches_to_the_selected_dataset(tmp_path, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(
        "spindlebench.datasets.download.download_dreams",
        lambda root, workers: calls.append(("dreams", root, workers)) or root / "extracted",
    )
    monkeypatch.setattr(
        "spindlebench.datasets.download.download_sleep_edf",
        lambda root, workers: calls.append(("sleep-edf", root, workers)) or root,
    )
    assert cli.main(["download", "dreams", "--root", str(tmp_path), "--workers", "2"]) == 0
    assert calls == [("dreams", tmp_path / "dreams", 2)]
    assert "DREAMS" in capsys.readouterr().out


def test_download_all_fetches_every_dataset(tmp_path, monkeypatch):
    calls = []
    names = (
        "download_dreams",
        "download_sleep_edf",
        "download_sleep_cassette",
        "download_a7_example",
    )
    for name in names:
        monkeypatch.setattr(
            f"spindlebench.datasets.download.{name}",
            lambda root, workers, name=name: calls.append(name) or root,
        )
    assert cli.main(["download", "--root", str(tmp_path)]) == 0
    assert calls == list(names)


def test_download_sleep_cassette_fetches_only_the_cassette(tmp_path, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(
        "spindlebench.datasets.download.download_sleep_cassette",
        lambda root, workers: calls.append((root, workers)) or root / "sleep-cassette",
    )
    assert cli.main(["download", "sleep-cassette", "--root", str(tmp_path)]) == 0
    assert calls == [(tmp_path / "sleep-edfx", 6)]
    assert "cassette" in capsys.readouterr().out
