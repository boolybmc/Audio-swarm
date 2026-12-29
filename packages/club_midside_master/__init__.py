"""Club mid/side mastering chain, Rubber Band R3 grid lock, and hard-gate verification."""

from packages.club_midside_master.club_finisher import (
    ClubHumanizerConfig,
    ClubHumanizerResult,
    apply_analog_console_warmth,
    apply_kick_sidechain_ducking,
    attenuate_diffusion_shimmer,
    carve_low_mid_mud,
    humanize_club_mix_2bus,
    humanize_club_stems_mixdown,
    measure_hf_shimmer_and_mud,
    polish_vocal_stem,
    shape_drum_transients,
)
from packages.club_midside_master.dj_extended_mix import (
    DJExtendedMixResult,
    build_dj_extended_club_mix,
)
from packages.club_midside_master.grid_lock import (
    GridLockError,
    GridLockResult,
    SubprocessRunner,
    grid_lock_stem,
)
from packages.club_midside_master.mastering import (
    MasteringConfig,
    apply_lr4_highpass,
    apply_midside_sub_mono,
    apply_true_peak_brickwall_limiter,
    run_club_mastering_chain,
)
from packages.club_midside_master.pipeline import (
    DEFAULT_COMPUTE_POLICY_PATH,
    ClubMasterResult,
    DSPHardGatePolicy,
    MasteringGateCheck,
    evaluate_mastering_gates,
    load_dsp_hard_gates,
    master_for_club,
)

__all__ = [
    "DEFAULT_COMPUTE_POLICY_PATH",
    "ClubHumanizerConfig",
    "ClubHumanizerResult",
    "ClubMasterResult",
    "DJExtendedMixResult",
    "DSPHardGatePolicy",
    "GridLockError",
    "GridLockResult",
    "MasteringConfig",
    "MasteringGateCheck",
    "SubprocessRunner",
    "apply_analog_console_warmth",
    "apply_kick_sidechain_ducking",
    "apply_lr4_highpass",
    "apply_midside_sub_mono",
    "apply_true_peak_brickwall_limiter",
    "attenuate_diffusion_shimmer",
    "build_dj_extended_club_mix",
    "carve_low_mid_mud",
    "evaluate_mastering_gates",
    "grid_lock_stem",
    "humanize_club_mix_2bus",
    "humanize_club_stems_mixdown",
    "load_dsp_hard_gates",
    "master_for_club",
    "measure_hf_shimmer_and_mud",
    "polish_vocal_stem",
    "run_club_mastering_chain",
    "shape_drum_transients",
]
