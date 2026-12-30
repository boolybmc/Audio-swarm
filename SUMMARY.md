# SUMMARY.md — Audio-swarm Latest Job Status

- **Updated (UTC):** `2026-12-30T01:38:02Z`
- **Job ID:** `d9b1ddea-d77a-485d-901a-c4b8637d03ab`
- **Track ID:** `ec761613-d18f-41c3-8d92-aefbee85fabc`
- **Status:** `failed`
- **Compute Tier:** `modal_l4`
- **Retries:** `0`
- **Estimated Spend:** `$0.00` ($0/month guardrail)
- **Engine:** `ace_music_v1_flash`
- **Execution Mode:** `live`
- **Live Readiness:** `drive=set, b2=set, neon=set, gemini=set, modal=set`
- **Routing Reason:** Selected Modal Starter L4 (spend $0.00/$28.00, active 0/2).
- **Neural Synthesis:** fallback (Modal timed out: TimeoutError: Modal remote call 'audio-swarm-synth.synthesize_remix' timed out after 480s; continued with live DSP mastering and Serato DJ tagging)
- **Neural Execution Mode:** `fallback` (is_fallback=`True`, remix_strength=`0.66`)
- **Neural Fallback Reason:** `TimeoutError: Modal remote call 'audio-swarm-synth.synthesize_remix' timed out after 480s`

## Failure Diagnostics
- **Error:** `TimeoutError: Modal remote call 'audio-swarm-synth.synthesize_remix' timed out after 480s`

## Track Manifest
- **Filename:** `original_uk_garage.wav`
- **Target Genre:** `uk_garage`
- **Rights Attestation Confirmed:** `True`
- **Private / Unreleased:** `False`

## DSP Physics
- **BPM / Key:** `132.00 BPM` / `8A` (`A minor`)
- **Swing Ratio:** `58.0%`
- **Sub Mono Correlation (<120 Hz):** `0.9900`
- **Integrated LUFS:** `-9.00 LUFS`
- **True Peak:** `-1.00 dBTP`
- **Crest Factor:** `8.00 dB`

## Sound Cluster (Mimic Palette)
- **References (2):** `Sammy Virji - Hackney Pigeon MASTER.mp3` (50%), `03_juiced 2 (new flavours) - conducta & sammy virji_whippet (jeftuz remix).flac` (50%)
- **Target BPM / Key / Swing:** `134.0` BPM / `12A` / `61.48%`
- **Target Loudness:** `-9.07 LUFS`
- **Matchering 2.0 Applied:** `False`
- **Cluster Match Score:** `pending`
- **Blueprint:** [GLOBAL_METADATA] 134.0 BPM, C# minor (12A), UK Garage, crisp high-transient percussive snaps, deep mono-summed sub-bass (0.9994 ratio below 120Hz), polished commercial loudness (-9.07 LUFS, 10.89 dB crest factor) with balanced spectral translation and heavy shuffle.

[VOCAL_DETAILS] Center-stage rhythmic vocal placement, bone-dry processing with zero artificial reverb tails, intricate micro-pitched stutter chops, pristine gate isolation ensuring absolute zero bleed during silent intervals.

[SECTION_ARRANGEMENT_EVOLUTION] 16-bar syncopated intro with filtered rhythmic elements -> Drop 1 featuring classic 2-step garage swing and bouncing sub -> atmospheric filtered breakdown with tension-building risers -> Drop 2 introducing secondary percussive counter-rhythms -> rhythmic outro fading cleanly.

## Quality & Producer Taste Brain
- **Quality Mode:** `master`

## Stage Timings
- `setup_and_ingest=4.5s` · `crate_dna_calibrate=96.0s` · `dsp_and_prompt=26.9s` · `total_sec=692.5s`

## Output Artifacts
- _None yet_
