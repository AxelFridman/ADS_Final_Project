"""Statistics of the Sleep-EDF analyses: paired tests, count models, nights, multiverse, reliability."""

from spindlebench.analysis.cohort import PILOT_SIZE, complete_subjects, pilot_subjects, subject_sets
from spindlebench.analysis.multiverse import (
    effect_variance,
    multiverse_summary,
    run_multiverse,
    specification_curve,
)
from spindlebench.analysis.nights import (
    SPECTRAL_BANDS,
    STAGE_SETS,
    describe_events,
    event_stages,
    night_summary,
    spectral_summary,
    stage_spectrum,
)
from spindlebench.analysis.paired import (
    DRUG,
    PLACEBO,
    bootstrap_interval,
    compare,
    hodges_lehmann,
    paired_summary,
    paired_table,
    sign_flip_pvalue,
    signed_rank_null,
    subject_changes,
)
from spindlebench.analysis.regression import rate_ratio
from spindlebench.analysis.reliability import (
    age_trend,
    intraclass_correlation,
    night_pairs,
    reliability_summary,
    reliability_table,
)

__all__ = [
    "DRUG",
    "PILOT_SIZE",
    "PLACEBO",
    "SPECTRAL_BANDS",
    "STAGE_SETS",
    "age_trend",
    "bootstrap_interval",
    "compare",
    "complete_subjects",
    "describe_events",
    "effect_variance",
    "event_stages",
    "hodges_lehmann",
    "intraclass_correlation",
    "multiverse_summary",
    "night_pairs",
    "night_summary",
    "paired_summary",
    "paired_table",
    "pilot_subjects",
    "rate_ratio",
    "reliability_summary",
    "reliability_table",
    "run_multiverse",
    "sign_flip_pvalue",
    "signed_rank_null",
    "specification_curve",
    "spectral_summary",
    "stage_spectrum",
    "subject_changes",
    "subject_sets",
]
