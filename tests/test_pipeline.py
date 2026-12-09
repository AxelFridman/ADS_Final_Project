import numpy as np
import pandas as pd
import pytest

from spindlebench import cli, paths
from spindlebench.detectors import DETECTORS, PRIMARY
from spindlebench.events import empty_events, make_events
from spindlebench.ml import FilteredDetector, build_dataset, feature_columns, truth_target
from spindlebench.pipeline import (
    BASE,
    FACTORS,
    cassette_reliability,
    collect_cassette,
    collect_temazepam,
    derive,
    detection_plan,
    read_table,
    run_threshold_sweeps,
    scaled_name,
    slug,
    split_variant,
    temazepam_multiverse,
    write_table,
)
from spindlebench.pipeline.expert import sweep_path
from spindlebench.pipeline.simulated import benchmark_recording, trial_effects
from spindlebench.pipeline.store import read_object, results_path, write_object
from spindlebench.pipeline.temazepam import channel_dir
from spindlebench.pipeline.variants import run_plan
from spindlebench.simulation import SimulationConfig, TrialDesign, simulate


@pytest.fixture
def results(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.RESULTS_ENV, str(tmp_path / "results"))
    return tmp_path / "results"


def test_slug_makes_file_names():
    assert slug("EEG Fpz-Cz") == "eeg-fpz-cz"
    assert slug("rms@0.8") == "rms@0.8"
    assert slug("rms:k=2.0") == "rms-k-2.0"


def test_tables_and_objects_round_trip_under_the_results_folder(results):
    events = make_events([1.0, 2.0], [1.5, 2.7], peak=[1.2, 2.3])
    path = write_table(events, results_path("a", "events.csv.gz"))
    assert path.is_relative_to(results)
    assert read_table(path).equals(events)
    model = {"threshold": 0.4}
    assert read_object(write_object(model, results_path("models", "m.pkl"))) == model


def test_tables_keep_labels_that_look_like_missing_values(results):
    frame = pd.DataFrame(
        {"design": ["null", "NA", "None", "n/a"], "value": [1.0, np.nan, 3.0, np.nan]}
    )
    restored = read_table(write_table(frame, results_path("labels.csv")))
    pd.testing.assert_frame_equal(restored, frame)


def test_variant_names_round_trip():
    assert scaled_name("rms", 0.8) == "rms@0.8"
    assert split_variant("rms@0.8") == ("rms", 0.8)
    assert split_variant("a7_context") == ("a7_context", 1.0)


def test_detection_plan_scales_every_primary_detector():
    plan = detection_plan()
    assert set(BASE) <= set(plan)
    for name in PRIMARY:
        for factor in FACTORS:
            scaled = plan[scaled_name(name, factor)]
            for field in DETECTORS[name].threshold_fields:
                expected = getattr(DETECTORS[name], field) * factor
                if field in DETECTORS[name].capped_fields:
                    expected = min(expected, 0.99)
                assert getattr(scaled, field) == pytest.approx(expected)
    assert set(detection_plan(factors=())) == set(BASE)


@pytest.fixture(scope="module")
def simulated_night():
    recording = simulate(SimulationConfig(duration=300.0), seed=21)
    detections = run_plan(recording, detection_plan(base=(*PRIMARY, "rms_warby"), factors=()))
    return recording, detections


def as_pairs(table):
    return set(map(tuple, table[["start", "end"]].to_numpy()))


def test_derived_variants_follow_their_definitions(simulated_night):
    recording, detections = simulated_night
    derived = derive(detections, recording)
    assert set(derived) == {"a7_context", "consensus", "rms_a7"}
    assert as_pairs(derived["a7_context"]) <= as_pairs(detections["a7"])
    assert as_pairs(derived["rms_a7"]) <= as_pairs(detections["rms"])
    direct = DETECTORS["rms_a7"].detect_recording(recording)
    assert as_pairs(derived["rms_a7"]) == as_pairs(direct)
    assert len(derived["consensus"]) <= max(len(detections[name]) for name in PRIMARY)


@pytest.fixture(scope="module")
def trained_filter():
    others = [simulate(SimulationConfig(duration=300.0), seed=s) for s in (22, 23)]
    tables = {r.id: run_plan(r, detection_plan(base=PRIMARY, factors=())) for r in others}
    frame, missed = build_dataset(others, tables, {r.id: truth_target(r) for r in others})
    return FilteredDetector.train(frame, feature_columns(PRIMARY), "logistic", missed)


def test_derive_survives_a_night_in_which_a7_finds_nothing(simulated_night, trained_filter):
    recording, detections = simulated_night
    silent = {**detections, "a7": empty_events()}
    derived = derive(silent, recording, trained_filter)
    assert set(derived) == {"a7_context", "consensus", "rms_a7", "filtered"}
    assert derived["a7_context"].empty
    assert derived["rms_a7"].empty


def test_derive_adds_the_filter_when_a_model_is_given(simulated_night, trained_filter):
    recording, detections = simulated_night
    model = trained_filter
    derived = derive(detections, recording, model)
    assert "filtered" in derived
    assert (derived["filtered"]["probability"] >= model.threshold).all()


def test_benchmark_recording_scores_every_variant_and_attributes_false_positives():
    rows = benchmark_recording(27.0, "all", seed=5, duration=180.0)
    expected = set(BASE) | {"a7_context", "consensus", "rms_a7"}
    assert set(rows["detector"]) == expected
    assert {"fp_alpha", "fp_muscle", "fp_k_complex", "f1", "onset_error"} <= set(rows.columns)
    assert (rows["tp"] <= rows["n_gold"]).all()
    assert (rows[["fp_alpha", "fp_muscle", "fp_k_complex"]].sum(axis=1) >= 0).all()
    assert (rows["amplitude"] == 27.0).all()


def test_trial_effects_report_each_detector_and_the_truth():
    design = TrialDesign(n_subjects=3, duration=60.0, density_effect=0.5)
    effects = trial_effects("tiny", design, trial=1, detectors=("rms",))
    assert set(effects["detector"]) == {"rms", "truth"}
    assert (effects["design"] == "tiny").all()
    assert (effects["trial"] == 1).all()
    assert (effects["n_subjects"] == 3).all()


def fake_records():
    rows = []
    for subject in (1, 2, 4):
        for night, condition in ((1, "placebo"), (2, "temazepam")):
            rows.append(
                {
                    "record": f"ST7{subject:02d}{night}",
                    "subject": subject,
                    "night": night,
                    "condition": condition,
                    "age": 30 + subject,
                    "sex": "F",
                }
            )
    return pd.DataFrame(rows)


def cache_fake_night(folder, record, channel):
    nights = pd.DataFrame(
        {
            "record": record,
            "channel": channel,
            "variant": ["rms", "rms@0.8"],
            "detector": ["rms", "rms"],
            "factor": [1.0, 0.8],
            "stage_set": "N2",
            "minutes": 200.0,
            "count": [400, 500],
            "density": [2.0, 2.5],
        }
    )
    write_table(nights, folder / "nights" / f"{record}.csv")
    spectral = pd.DataFrame([{"record": record, "channel": channel, "rel_sigma": 0.1}])
    write_table(spectral, folder / "spectral" / f"{record}.csv")
    write_table(
        pd.DataFrame([{"record": record, "N2": 200.0}]), folder / "hypnograms" / f"{record}.csv"
    )
    spectrum = pd.DataFrame({"frequency": [1.0, 2.0], "psd": [3.0, 1.0]})
    write_table(spectrum, folder / "spectra" / f"{record}.csv")


def test_collect_temazepam_joins_cached_nights_with_subjects(results):
    records = fake_records()
    channels = ("EEG Fpz-Cz", "EEG Pz-Oz")
    for channel in channels:
        for record in records["record"]:
            cache_fake_night(channel_dir(channel), record, channel)
    tables = collect_temazepam(channels, records)
    assert len(tables["nights"]) == 6 * 2 * 2
    assert {"subject", "condition", "age"} <= set(tables["nights"].columns)
    assert len(tables["hypnograms"]) == 6
    assert len(tables["spectra"]) == 6 * 2 * 2
    assert (results / "sleep-edf" / "nights.csv").exists()


def test_each_sleep_edf_study_is_cached_in_its_own_folder(results):
    assert channel_dir("EEG Fpz-Cz") == results / "sleep-edf" / "fpz-cz"
    assert channel_dir("EEG Pz-Oz", "cassette") == results / "sleep-edf-cassette" / "pz-oz"
    assert channel_dir("EEG Pz-Oz", artifacts="rejected") == results / "sleep-edf" / "pz-oz-clean"
    with pytest.raises(ValueError, match="artifacts"):
        channel_dir("EEG Pz-Oz", artifacts="ignored")


def test_collect_temazepam_keeps_both_artifact_arms_apart(results):
    records = fake_records()
    channel = "EEG Pz-Oz"
    for record in records["record"]:
        cache_fake_night(channel_dir(channel), record, channel)
        clean = channel_dir(channel, artifacts="rejected")
        cache_fake_night(clean, record, channel)
        rejected = pd.DataFrame({"record": record, "stage": ["N2"], "epochs": [3]})
        write_table(rejected, clean / "rejected" / f"{record}.csv")
    tables = collect_temazepam((channel,), records)
    nights = tables["nights"]
    assert nights.groupby("artifacts").size().to_dict() == {"kept": 12, "rejected": 12}
    assert set(tables["spectral"]["artifacts"]) == {"kept", "rejected"}
    assert len(tables["hypnograms"]) == 6
    assert "artifacts" not in tables["hypnograms"]
    assert tables["rejected"]["epochs"].sum() == 18
    only_kept = collect_temazepam((channel,), records, artifacts=("kept",))
    assert set(only_kept["nights"]["artifacts"]) == {"kept"}
    assert "rejected" not in only_kept


def test_collect_cassette_reads_only_cassette_nights(results):
    channel = "EEG Fpz-Cz"
    records = pd.DataFrame(
        {
            "record": ["SC4001", "SC4002"],
            "subject": 0,
            "night": [1, 2],
            "condition": "baseline",
            "age": 33,
            "sex": "F",
        }
    )
    for record in records["record"]:
        cache_fake_night(channel_dir(channel, "cassette", "rejected"), record, channel)
    cache_fake_night(channel_dir(channel, artifacts="rejected"), "ST7011", channel)
    tables = collect_cassette((channel,), records)
    assert set(tables["nights"]["record"]) == {"SC4001", "SC4002"}
    assert set(tables["nights"]["artifacts"]) == {"rejected"}
    assert {"age", "sex", "night"} <= set(tables["nights"].columns)
    assert (results / "sleep-edf-cassette" / "nights.csv").exists()
    assert not (results / "sleep-edf" / "nights.csv").exists()


def test_cassette_reliability_ranks_steady_variants_above_noisy_ones(results):
    rng = np.random.default_rng(0)
    rows = []
    for subject in range(30):
        age = 25 + 2.5 * subject
        level = 3.0 * 0.85 ** ((age - 25.0) / 10.0)
        for night in (1, 2):
            for variant, noise in (("rms", 0.03), ("a7", 0.3)):
                rows.append(
                    {
                        "record": f"SC4{subject:02d}{night}",
                        "subject": subject,
                        "night": night,
                        "age": age,
                        "sex": "FM"[subject % 2],
                        "variant": variant,
                        "detector": variant,
                        "factor": 1.0,
                        "channel": "EEG Fpz-Cz",
                        "stage_set": "N2",
                        "density": level * np.exp(noise * rng.standard_normal()),
                    }
                )
    tables = cassette_reliability(pd.DataFrame(rows))
    reliability = tables["reliability"].set_index("variant")
    assert reliability.loc["rms", "n"] == 30
    assert reliability.loc["rms", "icc_consistency"] > reliability.loc["a7", "icc_consistency"]
    assert reliability.loc["rms", "sdc"] < reliability.loc["a7", "sdc"]
    trend = tables["age_trend"].set_index("variant")
    assert trend.loc["rms", "pct_per_decade"] == pytest.approx(-15.0, abs=2.0)
    assert (results / "sleep-edf-cassette" / "reliability_density.csv").exists()
    assert (results / "sleep-edf-cassette" / "age_trend_density.csv").exists()


def test_temazepam_multiverse_covers_every_specification(results):
    records = fake_records()
    rng = np.random.default_rng(0)
    rows = []
    for row in records.itertuples():
        for detector, effect in (("rms", 1.3), ("a7", 1.0)):
            density = (
                2.0 * (effect if row.condition == "temazepam" else 1.0) * rng.uniform(0.9, 1.1)
            )
            rows.append(
                {
                    "record": row.record,
                    "subject": row.subject,
                    "condition": row.condition,
                    "detector": detector,
                    "factor": 1.0,
                    "channel": "EEG Fpz-Cz",
                    "stage_set": "N2",
                    "minutes": 200.0,
                    "count": round(density * 200),
                    "density": density,
                }
            )
    results_table = temazepam_multiverse(pd.DataFrame(rows), records, n_boot=200)
    assert len(results_table) == 2 * 2
    assert set(results_table["subjects"]) == {"pilot", "all"}
    assert (results / "sleep-edf" / "multiverse_density.csv").exists()


@pytest.fixture
def sweep_excerpts(monkeypatch):
    recordings = [simulate(SimulationConfig(duration=240.0), seed=seed) for seed in (3, 4, 5)]
    monkeypatch.setattr("spindlebench.pipeline.expert.dreams.load_all", lambda: recordings)
    monkeypatch.setattr(
        "spindlebench.pipeline.expert.gold_standards",
        lambda found, kind: {r.id: truth_target(r) for r in found},
    )
    return recordings


def test_threshold_sweeps_count_every_factor_and_tune_out_of_sample(results, sweep_excerpts):
    factors = (0.8, 1.0, 1.2)
    tables = run_threshold_sweeps(names=("dual_threshold",), factors=factors, workers=1)
    counts, curves, tuning = tables["sweep_counts"], tables["sweep_curves"], tables["tuning"]
    assert len(counts) == len(sweep_excerpts) * len(factors)
    assert set(counts["detector"]) == {"dual_threshold"}
    assert counts.groupby("recording")["n_gold"].nunique().eq(1).all()
    assert sorted(curves["factor"]) == list(factors)
    assert curves["tp"].sum() == counts["tp"].sum()
    assert len(tuning) == len(sweep_excerpts)
    assert set(tuning["chosen"]) <= set(factors)
    assert (tuning["f1_oracle"] >= tuning["f1_tuned"]).all()
    for name in ("sweep_counts", "sweep_curves", "tuning"):
        assert (results / "dreams" / f"{name}.csv").exists()


def test_threshold_sweeps_reuse_cached_counts(results, sweep_excerpts, monkeypatch):
    first = run_threshold_sweeps(names=("dual_threshold",), factors=(1.0,), workers=1)
    assert sweep_path("dual_threshold", sweep_excerpts[0].id).exists()

    def fail(*args, **kwargs):
        raise AssertionError("cached counts should not be recomputed")

    monkeypatch.setattr("spindlebench.pipeline.expert.sweep_counts", fail)
    second = run_threshold_sweeps(names=("dual_threshold",), factors=(1.0,), workers=1)
    pd.testing.assert_frame_equal(first["sweep_counts"], second["sweep_counts"])


def test_run_command_parses_targets_and_channels():
    args = cli.build_parser().parse_args(
        ["run", "sleep-edf", "--channel", "EEG Pz-Oz", "--workers", "2", "--refresh"]
    )
    assert (args.target, args.channel, args.workers, args.refresh, args.artifacts) == (
        "sleep-edf",
        ["EEG Pz-Oz"],
        2,
        True,
        None,
    )
    args = cli.build_parser().parse_args(["run", "cassette", "--artifacts", "kept"])
    assert args.artifacts == ["kept"]
    assert cli.build_parser().parse_args(["run"]).target == "all"


def test_run_dreams_benchmarks_then_sweeps_thresholds(monkeypatch, capsys):
    calls = []
    pooled = pd.DataFrame(
        {"variant": ["a7", "rms"], "precision": [0.8, 0.7], "recall": [0.6, 0.5], "f1": [0.7, 0.6]}
    )
    tuning = pd.DataFrame(
        {"detector": ["a7", "a7"], "f1_default": [0.6, 0.7], "f1_tuned": [0.7, 0.7]}
    )

    def benchmark(refresh):
        calls.append(("benchmark", refresh))
        return {"pooled": pooled}

    def sweeps(workers, refresh):
        calls.append(("sweeps", workers, refresh))
        return {"tuning": tuning}

    monkeypatch.setattr("spindlebench.pipeline.run_expert_benchmark", benchmark)
    monkeypatch.setattr("spindlebench.pipeline.run_threshold_sweeps", sweeps)
    assert cli.main(["run", "dreams", "--workers", "3"]) == 0
    assert calls == [("benchmark", False), ("sweeps", 3, False)]
    assert "f1_tuned" in capsys.readouterr().out


def test_run_cassette_processes_nights_then_reliability(monkeypatch, capsys):
    calls = []
    nights = pd.DataFrame({"record": ["SC4001", "SC4002", "SC4011"]})

    def run(channels, workers, refresh, artifacts):
        calls.append(("run", channels, workers, refresh, artifacts))
        return {"nights": nights}

    monkeypatch.setattr("spindlebench.pipeline.run_cassette", run)
    monkeypatch.setattr(
        "spindlebench.pipeline.cassette_reliability",
        lambda frame: calls.append(("reliability", len(frame))),
    )
    assert cli.main(["run", "cassette", "--workers", "3"]) == 0
    assert calls == [("run", ("EEG Fpz-Cz",), 3, False, ("rejected",)), ("reliability", 3)]
    assert "3 cassette nights" in capsys.readouterr().out


def test_run_simulation_dispatches_to_both_simulation_runs(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(
        "spindlebench.pipeline.run_simulation_benchmark",
        lambda seeds, workers: calls.append(("benchmark", seeds, workers)),
    )
    monkeypatch.setattr(
        "spindlebench.pipeline.run_virtual_trials",
        lambda n_trials, workers: calls.append(("trials", n_trials, workers)),
    )
    assert cli.main(["run", "simulation", "--seeds", "2", "--trials", "5", "--workers", "3"]) == 0
    assert calls == [("benchmark", (0, 1), 3), ("trials", 5, 3)]
    assert "simulations written" in capsys.readouterr().out
