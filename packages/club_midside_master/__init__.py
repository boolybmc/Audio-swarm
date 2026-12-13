"""Club mid/side mastering chain, Rubber Band R3 grid lock, and hard-gate verification."""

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
    "ClubMasterResult",
    "DSPHardGatePolicy",
    "GridLockError",
    "GridLockResult",
    "MasteringConfig",
    "MasteringGateCheck",
    "SubprocessRunner",
    "apply_lr4_highpass",
    "apply_midside_sub_mono",
    "apply_true_peak_brickwall_limiter",
    "evaluate_mastering_gates",
    "grid_lock_stem",
    "load_dsp_hard_gates",
    "master_for_club",
    "run_club_mastering_chain",
]
