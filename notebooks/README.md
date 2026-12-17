# Audio-Swarm Notebooks — Free Kaggle T4 x2 LoRA Training ($0/month)

## `train_ace_step_lora_kaggle.ipynb`
Train a custom sound-signature LoRA adapter targeting `ACE-Music/acestep-v15-xl-turbo` (rank 16, fp16/bf16, gradient checkpointing) using **Kaggle's free GPU T4 x2 quota (`30 hrs/week`)**.

### Quickstart
1. Import [`train_ace_step_lora_kaggle.ipynb`](train_ace_step_lora_kaggle.ipynb) into Kaggle Notebooks.
2. Under **Settings**, enable **Accelerator: GPU T4 x2** and **Internet: On**.
3. Attach a private Kaggle Dataset containing **5–15 reference tracks** (`.wav`, `.mp3`, `.aiff`, `.flac`) owned or licensed by you.
4. Under **Add-ons → Secrets**, add your `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` (optional: `HF_TOKEN`). **Never paste secrets directly into notebook cells.**
5. Set `STYLE_NAME` and `TARGET_GENRE` in Cell 2 and click **Run All**.
6. Cell 4 uploads `<STYLE_NAME>.safetensors` directly to Modal Volume `audio-swarm-models-cache` at `/loras/<STYLE_NAME>.safetensors` (mounted as `/models_cache/loras/<STYLE_NAME>.safetensors`).
7. Run the **Warmup Modal Model Weights** GitHub Action to refresh `docs/model_cache_status.json`, then select your custom LoRA adapter inside **Audio-Swarm Studio** (`docs/index.html`).
