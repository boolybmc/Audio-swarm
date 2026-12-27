# SUMMARY.md — Audio-swarm Latest Job Status

- **Updated (UTC):** `2026-12-27T22:51:11Z`
- **Job ID:** `14107aec-f7f3-4b47-9e74-31e6f2f9221c`
- **Track ID:** `f5b2344c-4190-447a-9081-7b571aebcd6f`
- **Status:** `failed`
- **Compute Tier:** `modal_l4`
- **Retries:** `0`
- **Estimated Spend:** `$0.00` ($0/month guardrail)
- **Engine:** `ace_step_15_xl`
- **Execution Mode:** `live`
- **Live Readiness:** `drive=set, b2=set, neon=set, gemini=set, modal=set`
- **Routing Reason:** Selected Modal Starter L4 (spend $0.00/$28.00, active 0/2).
- **Neural Synthesis:** fallback (Modal unreachable: ExecutionError: Could not deserialize remote exception due to local error: Deserialization failed because the 'modal_worker' module is not available in the local environment. This can happen if your local environment does not have the remote exception definitions. Here is the remote traceback: Traceback (most recent call last): File "/pkg/modal/_runtime/container_io_manager.py", line 1000, in handle_input_exception yield File "/pkg/modal/_container_entrypoint.py", line 189, in run_input_sync values = io_context.call_function_sync() ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ File "/pkg/modal/_runtime/c...; continued with live DSP mastering and Serato DJ tagging)
- **Neural Execution Mode:** `fallback` (is_fallback=`True`, remix_strength=`0.65`)
- **Neural Fallback Reason:** `ExecutionError: Could not deserialize remote exception due to local error: Deserialization failed because the 'modal_worker' module is not available in the local environment. This can happen if your local environment does not have the remote exception definitions. Here is the remote traceback: Traceback (most recent call last): File "/pkg/modal/_runtime/container_io_manager.py", line 1000, in handle_input_exception yield File "/pkg/modal/_container_entrypoint.py", line 189, in run_input_sync values = io_context.call_function_sync() ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ File "/pkg/modal/_runtime/c...`

## Failure Diagnostics
- **Error:** `ExecutionError: Could not deserialize remote exception due to local error: Deserialization failed because the 'modal_worker' module is not available in the local environment. This can happen if your local environment does not have the remote exception definitions. Here is the remote traceback: Traceback (most recent call last): File "/pkg/modal/_runtime/container_io_manager.py", line 1000, in handle_input_exception yield File "/pkg/modal/_container_entrypoint.py", line 189, in run_input_sync values = io_context.call_function_sync() ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ File "/pkg/modal/_runtime/c...`

## Track Manifest
- **Filename:** `test_track.mp3`
- **Target Genre:** `uk_garage`
- **Rights Attestation Confirmed:** `True`
- **Private / Unreleased:** `False`

## DSP Physics
- **BPM / Key:** `130.81 BPM` / `3A` (`Bb minor`)
- **Swing Ratio:** `50.0%`
- **Sub Mono Correlation (<120 Hz):** `0.9988`
- **Integrated LUFS:** `-8.69 LUFS`
- **True Peak:** `1.34 dBTP`
- **Crest Factor:** `10.22 dB`

## Output Artifacts
- _None yet_
