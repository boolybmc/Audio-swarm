# SUMMARY.md — Audio-swarm Latest Job Status

- **Updated (UTC):** `2026-12-30T03:24:40Z`
- **Job ID:** `8a8890ab-f0b0-433f-8ffc-1af123f87c40`
- **Track ID:** `a5239182-3d6b-45d1-b84d-d543df5321e1`
- **Status:** `failed`
- **Compute Tier:** `modal_l4`
- **Retries:** `0`
- **Estimated Spend:** `$0.00` ($0/month guardrail)
- **Engine:** `ace_step_15_xl_sft`
- **Execution Mode:** `live`
- **Live Readiness:** `drive=set, b2=set, neon=set, gemini=set, modal=set`
- **Routing Reason:** Selected Modal Starter L4 (spend $0.00/$28.00, active 0/2).
- **Neural Synthesis:** fallback (Modal timed out: TimeoutError: Modal remote call 'audio-swarm-synth.synthesize_remix' timed out after 560s; continued with live DSP mastering and Serato DJ tagging)
- **Neural Execution Mode:** `fallback` (is_fallback=`True`, remix_strength=`0.68`)
- **Neural Fallback Reason:** `TimeoutError: Modal remote call 'audio-swarm-synth.synthesize_remix' timed out after 560s`
- **Retake At (sec):** `156.57s`

## Failure Diagnostics
- **Error:** `TimeoutError: Modal remote call 'audio-swarm-synth.synthesize_remix' timed out after 560s`

## Track Manifest
- **Filename:** `Diffrent - A Little Closer (Extended).mp3`
- **Target Genre:** `uk_garage`
- **Rights Attestation Confirmed:** `True`
- **Private / Unreleased:** `False`

## DSP Physics
- **BPM / Key:** `144.23 BPM` / `6A` (`G minor`)
- **Swing Ratio:** `52.6%`
- **Sub Mono Correlation (<120 Hz):** `0.9595`
- **Integrated LUFS:** `-8.18 LUFS`
- **True Peak:** `0.67 dBTP`
- **Crest Factor:** `9.32 dB`

## Sound Cluster (Mimic Palette)
- **References (2):** `Sammy Virji - Hackney Pigeon MASTER.mp3` (50%), `03_juiced 2 (new flavours) - conducta & sammy virji_whippet (jeftuz remix).flac` (50%)
- **Target BPM / Key / Swing:** `134.0` BPM / `12A` / `61.48%`
- **Target Loudness:** `-9.07 LUFS`
- **Matchering 2.0 Applied:** `False`
- **Cluster Match Score:** `pending`
- **Blueprint:** [GLOBAL_METADATA] 134.0 BPM, C# minor (12A), UK Garage, crisp high-transient percussive snaps and metallic rim clicks, warm undulating sub-bass with tight mid-range harmonic buzz, modern club master (-9.07 LUFS, 10.89 dB crest factor, 0.9994 mono sub-summing below 120Hz).

[VOCAL_DETAILS] Center-panned upfront placement, hyper-dry close-mic processing, pitch-shifted rhythmic vocal chops with aggressive gate slicing, zero-bleed isolated stem treatment.

[SECTION_ARRANGEMENT_EVOLUTION] 16-bar intro with filtered rhythms and vocal snippets -> Drop 1 with bouncy 2-step swing groove and sub-bass movements -> atmospheric breakdown with filtered chords -> Drop 2 with full percussive complexity and modulated bass lines -> minimalist outro.

## Quality & Producer Taste Brain
- **Quality Mode:** `studio`

## Stage Timings
- `setup_and_ingest=5.1s` · `dsp_and_prompt=35.7s` · `total_sec=1231.7s`

## Output Artifacts
- _None yet_
