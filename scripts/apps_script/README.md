# Google Apps Script Drive `/Input` Watcher ($0/Month)

Replaces GitHub Actions `schedule:` cron polling (which burns Actions minutes) with a free Google Apps Script time-driven trigger that fires a `repository_dispatch` (`event_type: "new_track_ingest"`) only when a rights-attested audio file appears in Google Drive `/Input`.

## Setup Steps

1. Open [script.google.com](https://script.google.com) and create a new Apps Script project.
2. Paste [drive_watcher.gs](./drive_watcher.gs) into `Code.gs`.
3. In **Project Settings -> Script Properties**, add:
   - `GITHUB_REPO`: `<owner>/Audio-swarm`
   - `GITHUB_PAT`: Fine-grained GitHub PAT with `Contents: Read` and `Actions: Write` (never commit tokens).
   - `INPUT_FOLDER_ID`: Google Drive folder ID for your `/Input` directory.
   - `DEFAULT_TARGET_GENRE`: `uk_garage` (or `speed_garage`, `bassline`, `tech_house`).
4. In **Triggers**, create a time-driven trigger for `watchDriveInputFolder` (e.g., every 5 or 10 minutes).
5. On any audio track dropped into `/Input`, set its Drive **Description** to confirm rights attestation:
   ```json
   {"rights_attestation_confirmed": true, "target_genre": "uk_garage", "is_private_unreleased": true}
   ```
   Files without `rights_attestation_confirmed: true` are skipped automatically.
