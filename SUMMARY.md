# SUMMARY.md — Audio-swarm Latest Job Status

- **Updated (UTC):** `2026-12-29T15:35:35Z`
- **Job ID:** `f1d37427-f9a7-4b5f-95e7-5aa4fc0f8749`
- **Track ID:** `76f8fbf0-fdbf-4b76-a23c-bac2fadac482`
- **Status:** `failed`
- **Compute Tier:** `modal_l4`
- **Retries:** `0`
- **Estimated Spend:** `$0.00` ($0/month guardrail)
- **Engine:** `ace_step_15_xl_sft`
- **Execution Mode:** `live`
- **Live Readiness:** `drive=set, b2=set, neon=set, gemini=set, modal=set`
- **Routing Reason:** Selected Modal Starter L4 (spend $0.00/$28.00, active 0/2).
- **Neural Synthesis:** completed (modal_l4)
- **Neural Execution Mode:** `neural` (is_fallback=`False`, remix_strength=`0.65`)
- **Neural Checkpoint:** `ACE-Music/acestep-v15-xl-sft`

## Failure Diagnostics
- **Error:** `RefreshError: ('invalid_client: The provided client secret is invalid.', {'error': 'invalid_client', 'error_description': 'The provided client secret is invalid.'})`

## Track Manifest
- **Filename:** `original_uk_garage.wav`
- **Target Genre:** `uk_garage`
- **Rights Attestation Confirmed:** `True`
- **Private / Unreleased:** `False`

## DSP Physics
- **BPM / Key:** `125.00 BPM` / `2B` (`F# major`)
- **Swing Ratio:** `62.0%`
- **Sub Mono Correlation (<120 Hz):** `0.9998`
- **Integrated LUFS:** `-8.61 LUFS`
- **True Peak:** `-1.05 dBTP`
- **Crest Factor:** `12.22 dB`

## Calibrated 3-Gate Critic
- **Accepted:** `False`
- **DSP Hard Pass:** `False`
- **CLAP2 Anchor / Text Sim:** `0.8500` / `0.9000`
- **Gemini Structure Score:** `0.5`
- **Composite Score:** `0.7725`
- **Feedback:** DSP gate failures: bpm_drift (0.0530, got 125.00 vs 132.00) > 0.05 | Gemini audio critic: The mix maintains a consistent garage aesthetic with solid energy, though the atmospheric elements could be tighter to avoid minor harmonic clashes.

## Serato Auto Hotcues
- **Cues (5):** `Intro 0:00` (bar 0), `Drop 1 0:14` (bar 8), `Breakdown 0:28` (bar 16), `Drop 2 0:36` (bar 20), `Outro 0:43` (bar 24)

## Output Artifacts
- _None yet_
