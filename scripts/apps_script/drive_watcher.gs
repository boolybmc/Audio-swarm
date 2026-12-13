/**
 * Audio-swarm Google Apps Script — Drive `/Input` Watcher ($0/month, zero Actions cron).
 *
 * Configure Script Properties in Apps Script Editor (Project Settings -> Script Properties):
 *   - GITHUB_REPO: "owner/Audio-swarm"
 *   - GITHUB_PAT: Fine-grained PAT with `contents:read` and `actions:write`
 *   - INPUT_FOLDER_ID: Google Drive folder ID for `/Input`
 *   - DEFAULT_TARGET_GENRE: "uk_garage" | "speed_garage" | "bassline" | "tech_house"
 *
 * Attach `watchDriveInputFolder()` to a Google Apps Script time-driven trigger (e.g., every 5 min).
 * NEVER stores secrets in code and NEVER creates `.lock` files in Google Drive.
 */

var PROCESSED_IDS_KEY = "AUDIO_SWARM_PROCESSED_FILE_IDS";
var ALLOWED_GENRES = ["uk_garage", "speed_garage", "bassline", "tech_house"];
var SUPPORTED_AUDIO_EXTENSIONS = [".wav", ".aiff", ".aif", ".flac", ".mp3"];

function watchDriveInputFolder() {
  var props = PropertiesService.getScriptProperties();
  var repo = props.getProperty("GITHUB_REPO");
  var pat = props.getProperty("GITHUB_PAT");
  var folderId = props.getProperty("INPUT_FOLDER_ID");
  var defaultGenre = props.getProperty("DEFAULT_TARGET_GENRE") || "uk_garage";

  if (!repo || !pat || !folderId) {
    throw new Error("Missing Script Properties: GITHUB_REPO, GITHUB_PAT, and INPUT_FOLDER_ID are required.");
  }

  var processedSet = loadProcessedIds_(props);
  var folder = DriveApp.getFolderById(folderId);
  var files = folder.getFiles();

  while (files.hasNext()) {
    var file = files.next();
    var fileId = file.getId();
    var fileName = file.getName();

    if (file.isTrashed() || processedSet[fileId]) {
      continue;
    }
    if (!isSupportedAudioFile_(fileName)) {
      continue;
    }

    var meta = parseRightsMetadata_(file, defaultGenre);
    if (meta.rights_attestation_confirmed !== true) {
      Logger.log("Skipping %s (%s): rights_attestation_confirmed is not true.", fileName, fileId);
      continue;
    }

    dispatchToGitHub_(repo, pat, {
      source_drive_file_id: fileId,
      original_filename: fileName,
      target_genre: meta.target_genre,
      rights_attestation_confirmed: true,
      is_private_unreleased: meta.is_private_unreleased,
      tutorial_youtube_url: meta.tutorial_youtube_url || "",
      source: "google_apps_script_watcher"
    });

    processedSet[fileId] = new Date().toISOString();
    saveProcessedIds_(props, processedSet);
    Logger.log("Dispatched new_track_ingest for %s (%s).", fileName, fileId);
  }
}

function isSupportedAudioFile_(fileName) {
  var lower = fileName.toLowerCase();
  if (lower.endsWith(".lock")) {
    return false;
  }
  for (var i = 0; i < SUPPORTED_AUDIO_EXTENSIONS.length; i++) {
    if (lower.endsWith(SUPPORTED_AUDIO_EXTENSIONS[i])) {
      return true;
    }
  }
  return false;
}

function parseRightsMetadata_(file, defaultGenre) {
  var desc = (file.getDescription() || "").trim();
  var result = {
    rights_attestation_confirmed: false,
    is_private_unreleased: true,
    target_genre: defaultGenre,
    tutorial_youtube_url: ""
  };

  if (desc.indexOf("{") === 0) {
    try {
      var parsed = JSON.parse(desc);
      result.rights_attestation_confirmed = parsed.rights_attestation_confirmed === true;
      if (typeof parsed.is_private_unreleased === "boolean") {
        result.is_private_unreleased = parsed.is_private_unreleased;
      }
      if (ALLOWED_GENRES.indexOf(parsed.target_genre) !== -1) {
        result.target_genre = parsed.target_genre;
      }
      if (typeof parsed.tutorial_youtube_url === "string") {
        result.tutorial_youtube_url = parsed.tutorial_youtube_url.trim();
      }
      return result;
    } catch (err) {
      Logger.log("Malformed JSON description on %s: %s", file.getName(), err);
    }
  }

  // Fallback key=value description format (e.g. "rights_attestation_confirmed=true genre=uk_garage")
  if (/rights_attestation_confirmed\s*=\s*true/i.test(desc)) {
    result.rights_attestation_confirmed = true;
  }
  if (/is_private_unreleased\s*=\s*false/i.test(desc)) {
    result.is_private_unreleased = false;
  }
  var genreMatch = desc.match(/target_genre\s*=\s*([a-z_]+)/i);
  if (genreMatch && ALLOWED_GENRES.indexOf(genreMatch[1].toLowerCase()) !== -1) {
    result.target_genre = genreMatch[1].toLowerCase();
  }
  return result;
}

function dispatchToGitHub_(repo, pat, clientPayload) {
  var url = "https://api.github.com/repos/" + repo + "/dispatches";
  var response = UrlFetchApp.fetch(url, {
    method: "post",
    contentType: "application/json",
    headers: {
      Authorization: "Bearer " + pat,
      Accept: "application/vnd.github+json",
      "X-GitHub-Api-Version": "2022-11-28"
    },
    payload: JSON.stringify({
      event_type: "new_track_ingest",
      client_payload: clientPayload
    }),
    muteHttpExceptions: true
  });

  var code = response.getResponseCode();
  if (code < 200 || code >= 300) {
    throw new Error("GitHub repository_dispatch failed (" + code + "): " + response.getContentText());
  }
}

function loadProcessedIds_(props) {
  var raw = props.getProperty(PROCESSED_IDS_KEY);
  if (!raw) {
    return {};
  }
  try {
    return JSON.parse(raw);
  } catch (err) {
    return {};
  }
}

function saveProcessedIds_(props, processedSet) {
  props.setProperty(PROCESSED_IDS_KEY, JSON.stringify(processedSet));
}
