import {
  applyLiveLoopPatch,
  resolveDirectorPatch,
  type LiveDirectorModel,
} from "../ai/patchEngine";
import { LiveTransport, type QuantizeMode, type TransportPhase } from "../audio/transport";
import {
  buildStudioBridgeUrl,
  buildSuggestedFilename,
  downloadBinaryFile,
  exportLoopToMidiBytes,
  generateScapsBlueprint,
  renderLoopToWav48k,
} from "../export/swarmBridge";
import { connectLiveWebMidi } from "../midi/webMidi";
import {
  TRACK_IDS,
  cloneLoopState,
  createPresetGroove,
  isTrackAudible,
  type PresetGrooveId,
  type SymbolicLoopState,
  type TrackId,
} from "../state/loopState";
import { LiveSessionHistory, SCENE_SLOTS } from "../state/sessionController";
import { keyRootPitchClass, keyToCamelot, pitchLabel } from "../theory/musicTheory";
import { SilentVoiceDirector, type VoiceMode } from "../voice/voiceDirector";

const STORAGE_GEMINI_KEY = "audio_swarm_gemini_api_key";
const STORAGE_DIRECTOR_MODEL = "audio_swarm_live_director_model";
const STORAGE_QUANTIZE_MODE = "audio_swarm_live_quantize_mode";

function readStorage(key: string): string {
  try {
    return localStorage.getItem(key) || "";
  } catch {
    return "";
  }
}

function writeStorage(key: string, value: string): void {
  try {
    if (value) {
      localStorage.setItem(key, value);
    } else {
      localStorage.removeItem(key);
    }
  } catch {
    // Ignore storage quota errors
  }
}

function logSliderToHz(norm: number, minHz: number, maxHz: number): number {
  const clamped = Math.max(0, Math.min(1, norm));
  return Math.round(minHz * (maxHz / minHz) ** clamped);
}

function hzToLogSlider(hz: number, minHz: number, maxHz: number): number {
  const safeHz = Math.max(minHz, Math.min(maxHz, hz));
  return Math.log(safeHz / minHz) / Math.log(maxHz / minHz);
}

function formatHz(hz: number): string {
  return hz >= 1000 ? `${(hz / 1000).toFixed(1)} kHz` : `${Math.round(hz)} Hz`;
}

const TRACK_LABELS: Record<TrackId, string> = {
  drums: "Drums",
  bass: "Bass",
  chords: "Chords",
  lead: "Lead / Arp",
};

const PRESET_BUTTONS: Array<{ id: PresetGrooveId; label: string }> = [
  { id: "ukg_2step", label: "2-Step UKG" },
  { id: "ukg_4x4", label: "4x4 UKG" },
  { id: "speed_garage", label: "Speed Garage" },
  { id: "tech_house", label: "128 Tech House" },
  { id: "bassline_niche", label: "UK Bassline" },
];

export function mountLiveStudioApp(root: HTMLElement): () => void {
  const initialState = createPresetGroove("ukg_2step");
  const history = new LiveSessionHistory(initialState, true);

  let directorModel: LiveDirectorModel =
    readStorage(STORAGE_DIRECTOR_MODEL) === "gemini-4-neon"
      ? "gemini-4-neon"
      : "gemini-3.5-flash-lite";
  let quantizeMode: QuantizeMode =
    readStorage(STORAGE_QUANTIZE_MODE) === "next_bar" ? "next_bar" : "loop_boundary";
  let displayedBarInLoop = 0;
  let lastPlayheadStep = -1;
  let settingsOpen = false;
  let isDirecting = false;
  let midiDispose: (() => void) | null = null;
  let midiStatusText = "Web MIDI idle — click Scan MIDI or connect a controller";

  const transport = new LiveTransport(history.getCurrent(), {
    onPhase: (phase) => updatePlayheadUi(phase),
    onStateQueued: (targetBar1Based, label) => {
      setHudTicker(`Queued Bar ${targetBar1Based} → ${label}`, "queued");
    },
    onStateSwapped: (applied, bar1Based, label) => {
      setHudTicker(`Landed Bar ${bar1Based} → ${label}`, "ok");
      syncAllControlsFromState(applied);
    },
  });

  const voiceDirector = new SilentVoiceDirector({
    onTranscript: (transcript, isFinal) => {
      if (!isFinal) {
        setHudTicker(`Hearing: "${transcript}"...`, "queued");
      }
    },
    onCommand: (cmd) => {
      void handleDirectorCommand(cmd);
    },
    onStatusChange: (status) => {
      updateVoiceUi(status.mode, status.listening, status.message);
    },
  });

  // Build static performance DOM skeleton once (zero full-page innerHTML thrash while playing)
  root.innerHTML = `
    <div class="studio-shell">
      <header class="topbar">
        <div class="brand-cluster">
          <span class="brand-mark">AS</span>
          <div>
            <div class="brand-title">LIVE STUDIO</div>
          </div>
          <a class="back-link" href="../">← Audio-Swarm Studio</a>
        </div>

        <div class="transport-cluster">
          <button type="button" id="playToggleBtn" class="btn btn-play">▶ START</button>

          <div class="phase-box" aria-live="off">
            <span id="phaseReadout">BAR 1.1</span>
            <span class="beat-leds" id="beatLeds">
              <span class="beat-led downbeat" data-beat="0"></span>
              <span class="beat-led" data-beat="1"></span>
              <span class="beat-led" data-beat="2"></span>
              <span class="beat-led" data-beat="3"></span>
            </span>
          </div>

          <label class="param-pill">
            <span>BPM</span>
            <input id="bpmRange" type="range" min="90" max="160" step="1" />
            <strong id="bpmVal">132</strong>
          </label>

          <label class="param-pill">
            <span>SWING</span>
            <input id="swingRange" type="range" min="50" max="72" step="1" />
            <strong id="swingVal">60%</strong>
          </label>

          <span id="keyBadge" class="key-badge">F minor · 4A</span>

          <label class="param-pill">
            <span>BARS</span>
            <select id="loopBarsSelect" aria-label="Loop Length Bars">
              <option value="1">1</option>
              <option value="2">2</option>
              <option value="4" selected>4</option>
              <option value="8">8</option>
            </select>
          </label>
        </div>

        <div class="session-actions">
          <button type="button" id="undoBtn" class="btn btn-sm" disabled title="Undo last patch">↶ Undo</button>
          <button type="button" id="redoBtn" class="btn btn-sm" disabled title="Redo patch">↷ Redo</button>
          <button type="button" id="settingsBtn" class="btn btn-sm btn-cyan">⚙ Settings</button>
        </div>
      </header>

      <section id="settingsDrawer" class="panel settings-drawer" aria-label="Live Studio Settings">
        <div class="panel-header">
          <h2 class="panel-title">Settings (100% Browser LocalStorage · $0/mo Static Host)</h2>
          <button type="button" id="closeSettingsBtn" class="btn btn-sm">Close</button>
        </div>
        <div class="settings-grid">
          <div>
            <label class="field-label" for="geminiKeyInput">BYO GEMINI_API_KEY (localStorage only)</label>
            <div class="inline-row">
              <input id="geminiKeyInput" class="text-input" type="password" autocomplete="off"
                placeholder="Paste Gemini API key (optional — offline presets work immediately)" />
              <button type="button" id="clearKeyBtn" class="btn btn-sm">Clear</button>
            </div>
          </div>

          <div>
            <label class="field-label" for="modelSelect">Director Model</label>
            <select id="modelSelect" class="select-input">
              <option value="gemini-3.5-flash-lite">gemini-3.5-flash-lite (Default · Lowest Latency)</option>
              <option value="gemini-4-neon">gemini-4-neon (thinking_level: low)</option>
            </select>
          </div>

          <div>
            <label class="field-label" for="quantizeSelect">Pattern Swap Quantization</label>
            <select id="quantizeSelect" class="select-input">
              <option value="loop_boundary">Loop Boundary (bar % loopBars === 0)</option>
              <option value="next_bar">Next Bar Downbeat</option>
            </select>
          </div>

          <div>
            <label class="field-label">Web MIDI Controller (Optional)</label>
            <div class="inline-row">
              <button type="button" id="scanMidiBtn" class="btn btn-sm btn-emerald">Scan MIDI</button>
              <span id="midiStatusLabel" class="midi-hint" style="margin:0;"></span>
            </div>
          </div>
        </div>
      </section>

      <section class="panel director-panel" aria-label="Hands-Free Silent Voice Director">
        <div class="director-top">
          <div class="voice-mode-group" role="group" aria-label="Voice Input Mode">
            <button type="button" class="btn btn-sm btn-active" data-voice-mode="off">Mic Off</button>
            <button type="button" class="btn btn-sm" data-voice-mode="hands_free">🎙 Hands-Free Live</button>
            <button type="button" class="btn btn-sm" data-voice-mode="push_to_talk">Space Push-to-Talk</button>
          </div>

          <div id="hudTicker" class="hud-ticker" role="status" aria-live="polite">
            <span id="micDot" class="mic-dot"></span>
            <span id="hudText">Ready · 2-Step UK Garage (132 BPM · F minor · Swing 60%) — zero chatbot interruptions</span>
          </div>
        </div>

        <form id="commandForm" class="command-form">
          <input
            id="commandInput"
            class="text-input"
            type="text"
            placeholder='Speak or type a live direction: "4x4 traditional UKG", "add UKG Reese bass in F minor", "swing 58%", "mute drums", "dub chords"...'
          />
          <button type="submit" id="directSubmitBtn" class="btn btn-emerald">Direct →</button>
        </form>

        <div class="preset-strip" id="presetStrip">
          <span class="preset-label">Instant Offline Grooves:</span>
        </div>
      </section>

      <section class="panel" aria-label="4-Track 16-Step Visualizer & Mixer">
        <div class="panel-header">
          <h2 class="panel-title">4-Track Sequencer &amp; Live Synth Rack</h2>
          <div class="bar-tabs" id="barTabs"></div>
        </div>
        <div class="tracks-stack" id="tracksStack"></div>
      </section>

      <div class="bottom-deck">
        <section class="panel" aria-label="Master FX Bus and Scene Slots">
          <div class="panel-header">
            <h2 class="panel-title">Master FX Bus &amp; Bar-Quantized Scenes</h2>
            <div class="inline-row">
              <button type="button" id="lpfModeBtn" class="btn btn-sm btn-active">LPF</button>
              <button type="button" id="hpfModeBtn" class="btn btn-sm">HPF</button>
            </div>
          </div>

          <div class="fx-grid">
            <div class="fx-knob">
              <div class="fx-knob-head"><span>Master Filter</span><strong id="masterHzVal">19.5 kHz</strong></div>
              <input id="masterHzRange" type="range" min="0" max="1" step="0.005" />
            </div>
            <div class="fx-knob">
              <div class="fx-knob-head"><span>Resonance Q</span><strong id="masterQVal">1.0</strong></div>
              <input id="masterQRange" type="range" min="0.5" max="12" step="0.1" />
            </div>
            <div class="fx-knob">
              <div class="fx-knob-head"><span>Stereo Delay</span><strong id="delayVal">20%</strong></div>
              <input id="delayRange" type="range" min="0" max="0.75" step="0.01" />
            </div>
            <div class="fx-knob">
              <div class="fx-knob-head"><span>Reverb Send</span><strong id="reverbVal">18%</strong></div>
              <input id="reverbRange" type="range" min="0" max="0.75" step="0.01" />
            </div>
          </div>

          <div class="scenes-grid" id="scenesGrid"></div>
        </section>

        <section class="panel" aria-label="Audio-Swarm Batch Pipeline Bridge">
          <div class="panel-header">
            <h2 class="panel-title">Bridge → Audio-Swarm Pipeline</h2>
            <span class="midi-hint" style="margin:0;">48 kHz Stereo WAV · SMF MIDI · Pass 7 SCAPs</span>
          </div>

          <div class="bridge-actions">
            <button type="button" id="sendToStudioBtn" class="btn btn-emerald">🚀 Send to Cloud Master →</button>
            <button type="button" id="bounce4Btn" class="btn btn-emerald">⬇ Bounce 48 kHz WAV (4-Bar)</button>
            <button type="button" id="bounce8Btn" class="btn btn-emerald">⬇ Bounce 48 kHz WAV (8-Bar)</button>
            <button type="button" id="exportMidiBtn" class="btn btn-cyan">⬇ Export MIDI (.mid)</button>
            <button type="button" id="copyScapsBtn" class="btn btn-amber">📋 Copy SCAPs Blueprint</button>
          </div>

          <details class="scaps-details" open>
            <summary>Live 3-Block SCAPs Blueprint Preview (ACE-Step 1.5 XL Turbo / SubRoformer / StemFX)</summary>
            <pre id="scapsPreview" class="scaps-preview"></pre>
          </details>
        </section>
      </div>
    </div>
  `;

  // DOM References
  const playToggleBtn = root.querySelector<HTMLButtonElement>("#playToggleBtn")!;
  const phaseReadout = root.querySelector<HTMLElement>("#phaseReadout")!;
  const beatLeds = Array.from(root.querySelectorAll<HTMLElement>(".beat-led"));
  const bpmRange = root.querySelector<HTMLInputElement>("#bpmRange")!;
  const bpmVal = root.querySelector<HTMLElement>("#bpmVal")!;
  const swingRange = root.querySelector<HTMLInputElement>("#swingRange")!;
  const swingVal = root.querySelector<HTMLElement>("#swingVal")!;
  const keyBadge = root.querySelector<HTMLElement>("#keyBadge")!;
  const loopBarsSelect = root.querySelector<HTMLSelectElement>("#loopBarsSelect")!;
  const undoBtn = root.querySelector<HTMLButtonElement>("#undoBtn")!;
  const redoBtn = root.querySelector<HTMLButtonElement>("#redoBtn")!;
  const settingsBtn = root.querySelector<HTMLButtonElement>("#settingsBtn")!;
  const closeSettingsBtn = root.querySelector<HTMLButtonElement>("#closeSettingsBtn")!;
  const settingsDrawer = root.querySelector<HTMLElement>("#settingsDrawer")!;
  const geminiKeyInput = root.querySelector<HTMLInputElement>("#geminiKeyInput")!;
  const clearKeyBtn = root.querySelector<HTMLButtonElement>("#clearKeyBtn")!;
  const modelSelect = root.querySelector<HTMLSelectElement>("#modelSelect")!;
  const quantizeSelect = root.querySelector<HTMLSelectElement>("#quantizeSelect")!;
  const scanMidiBtn = root.querySelector<HTMLButtonElement>("#scanMidiBtn")!;
  const midiStatusLabel = root.querySelector<HTMLElement>("#midiStatusLabel")!;
  const hudTicker = root.querySelector<HTMLElement>("#hudTicker")!;
  const hudText = root.querySelector<HTMLElement>("#hudText")!;
  const micDot = root.querySelector<HTMLElement>("#micDot")!;
  const voiceModeBtns = Array.from(root.querySelectorAll<HTMLButtonElement>("[data-voice-mode]"));
  const commandForm = root.querySelector<HTMLFormElement>("#commandForm")!;
  const commandInput = root.querySelector<HTMLInputElement>("#commandInput")!;
  const directSubmitBtn = root.querySelector<HTMLButtonElement>("#directSubmitBtn")!;
  const presetStrip = root.querySelector<HTMLElement>("#presetStrip")!;
  const barTabs = root.querySelector<HTMLElement>("#barTabs")!;
  const tracksStack = root.querySelector<HTMLElement>("#tracksStack")!;
  const lpfModeBtn = root.querySelector<HTMLButtonElement>("#lpfModeBtn")!;
  const hpfModeBtn = root.querySelector<HTMLButtonElement>("#hpfModeBtn")!;
  const masterHzRange = root.querySelector<HTMLInputElement>("#masterHzRange")!;
  const masterHzVal = root.querySelector<HTMLElement>("#masterHzVal")!;
  const masterQRange = root.querySelector<HTMLInputElement>("#masterQRange")!;
  const masterQVal = root.querySelector<HTMLElement>("#masterQVal")!;
  const delayRange = root.querySelector<HTMLInputElement>("#delayRange")!;
  const delayVal = root.querySelector<HTMLElement>("#delayVal")!;
  const reverbRange = root.querySelector<HTMLInputElement>("#reverbRange")!;
  const reverbVal = root.querySelector<HTMLElement>("#reverbVal")!;
  const scenesGrid = root.querySelector<HTMLElement>("#scenesGrid")!;
  const sendToStudioBtn = root.querySelector<HTMLButtonElement>("#sendToStudioBtn")!;
  const bounce4Btn = root.querySelector<HTMLButtonElement>("#bounce4Btn")!;
  const bounce8Btn = root.querySelector<HTMLButtonElement>("#bounce8Btn")!;
  const exportMidiBtn = root.querySelector<HTMLButtonElement>("#exportMidiBtn")!;
  const copyScapsBtn = root.querySelector<HTMLButtonElement>("#copyScapsBtn")!;
  const scapsPreview = root.querySelector<HTMLElement>("#scapsPreview")!;

  // Hydrate Settings controls
  geminiKeyInput.value = readStorage(STORAGE_GEMINI_KEY);
  modelSelect.value = directorModel;
  quantizeSelect.value = quantizeMode;
  midiStatusLabel.textContent = midiStatusText;

  // Render Preset Chips
  for (const preset of PRESET_BUTTONS) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "btn btn-sm";
    btn.textContent = preset.label;
    btn.addEventListener("click", () => {
      const next = createPresetGroove(preset.id);
      history.pushState(next);
      const res = transport.queueStateSwap(next, `${next.name} (${next.bpm} BPM)`, quantizeMode);
      if (res.appliedImmediately) {
        syncAllControlsFromState(next);
      } else {
        updateUndoRedoUi();
      }
    });
    presetStrip.appendChild(btn);
  }

  function setHudTicker(message: string, variant: "ok" | "queued" | "error"): void {
    hudText.textContent = message;
    hudTicker.classList.remove("queued", "error");
    if (variant === "queued") hudTicker.classList.add("queued");
    if (variant === "error") hudTicker.classList.add("error");
  }

  function updateVoiceUi(mode: VoiceMode, listening: boolean, message?: string): void {
    for (const btn of voiceModeBtns) {
      btn.classList.toggle("btn-active", btn.dataset.voiceMode === mode);
    }
    micDot.classList.remove("live", "busy");
    if (isDirecting) {
      micDot.classList.add("busy");
    } else if (listening) {
      micDot.classList.add("live");
    }
    if (message) {
      setHudTicker(message, listening ? "ok" : "queued");
    }
  }

  function updateUndoRedoUi(): void {
    undoBtn.disabled = !history.canUndo();
    redoBtn.disabled = !history.canRedo();
    undoBtn.textContent = history.canUndo() ? `↶ Undo (${history.getUndoDepth()})` : "↶ Undo";
    redoBtn.textContent = history.canRedo() ? `↷ Redo (${history.getRedoDepth()})` : "↷ Redo";
  }

  function commitImmediateMutation(
    mutator: (draft: SymbolicLoopState) => void,
    pushHistory = false
  ): void {
    const draft = cloneLoopState(transport.getState());
    mutator(draft);
    if (pushHistory) {
      history.pushState(draft);
    } else {
      history.replaceCurrentWithoutHistory(draft);
    }
    transport.applyImmediate(draft);
    syncAllControlsFromState(draft);
  }

  function toggleStepCell(trackId: TrackId, stepInBar: number): void {
    const state = cloneLoopState(transport.getState());
    const globalStep = displayedBarInLoop * 16 + stepInBar;
    const targetBeat = Number((globalStep * 0.25).toFixed(4));

    if (trackId === "drums") {
      const existingIdx = state.tracks.drums.hits.findIndex(
        (h) => h.step === globalStep && h.voice === "kick"
      );
      if (existingIdx >= 0) {
        state.tracks.drums.hits = state.tracks.drums.hits.filter((h) => h.step !== globalStep);
      } else {
        const voice = stepInBar % 4 === 0 ? "kick" : stepInBar % 4 === 2 ? "openHat" : "closedHat";
        state.tracks.drums.hits.push({
          id: `d-usr-${Date.now()}-${stepInBar}`,
          voice,
          step: globalStep,
          velocity: 112,
        });
      }
    } else {
      const notes = state.tracks[trackId].notes;
      const existing = notes.filter((n) => Math.abs(n.startBeat - targetBeat) < 0.12);
      if (existing.length > 0) {
        state.tracks[trackId].notes = notes.filter((n) => Math.abs(n.startBeat - targetBeat) >= 0.12);
      } else {
        const { tonicPc } = keyRootPitchClass(state.key);
        const pitch =
          trackId === "bass" ? 36 + tonicPc : trackId === "chords" ? 48 + tonicPc : 60 + tonicPc;
        state.tracks[trackId].notes.push({
          id: `${trackId}-usr-${Date.now()}-${stepInBar}`,
          pitch,
          velocity: 104,
          startBeat: targetBeat,
          durationBeats: trackId === "bass" ? 0.5 : 0.25,
        });
      }
    }

    history.pushState(state);
    transport.applyImmediate(state);
    syncAllControlsFromState(state);
  }

  function renderBarTabs(state: SymbolicLoopState): void {
    barTabs.innerHTML = "";
    for (let b = 0; b < state.loopBars; b += 1) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `btn btn-sm${b === displayedBarInLoop ? " btn-active" : ""}`;
      btn.textContent = `Bar ${b + 1}`;
      btn.addEventListener("click", () => {
        displayedBarInLoop = b;
        renderTracksGrid(transport.getState());
        renderBarTabs(transport.getState());
      });
      barTabs.appendChild(btn);
    }
  }

  function renderTracksGrid(state: SymbolicLoopState): void {
    tracksStack.innerHTML = "";
    const barStartStep = displayedBarInLoop * 16;
    const barEndStep = barStartStep + 16;

    for (const trackId of TRACK_IDS) {
      const track = state.tracks[trackId];
      const audible = isTrackAudible(state, trackId);
      const row = document.createElement("div");
      row.className = `track-row${audible ? "" : " muted"}`;

      const controls = document.createElement("div");
      controls.className = "track-controls";

      const head = document.createElement("div");
      head.className = "track-head";
      head.innerHTML = `
        <span class="track-name">
          <span class="track-swatch swatch-${trackId}"></span>
          <span>${TRACK_LABELS[trackId]}</span>
        </span>
        <div class="ms-group">
          <button type="button" class="ms-btn${track.muted ? " mute-on" : ""}" data-mute="${trackId}" title="Mute ${TRACK_LABELS[trackId]}">M</button>
          <button type="button" class="ms-btn${track.solo ? " solo-on" : ""}" data-solo="${trackId}" title="Solo ${TRACK_LABELS[trackId]}">S</button>
        </div>
      `;

      head.querySelector<HTMLButtonElement>("[data-mute]")!.addEventListener("click", () => {
        commitImmediateMutation((draft) => {
          draft.tracks[trackId].muted = !draft.tracks[trackId].muted;
        }, true);
      });
      head.querySelector<HTMLButtonElement>("[data-solo]")!.addEventListener("click", () => {
        commitImmediateMutation((draft) => {
          draft.tracks[trackId].solo = !draft.tracks[trackId].solo;
        }, true);
      });

      const sliders = document.createElement("div");
      sliders.className = "track-sliders";

      // Volume slider
      const volWrap = document.createElement("label");
      volWrap.className = "mini-ctrl";
      volWrap.innerHTML = `<span>Vol</span><input type="range" min="0" max="1" step="0.02" value="${track.volume}" />`;
      volWrap.querySelector("input")!.addEventListener("input", (ev) => {
        const val = Number.parseFloat((ev.target as HTMLInputElement).value);
        commitImmediateMutation((draft) => {
          draft.tracks[trackId].volume = val;
        }, false);
      });
      sliders.appendChild(volWrap);

      // Track-specific filter/voice control
      if (trackId === "drums") {
        const fWrap = document.createElement("label");
        fWrap.className = "mini-ctrl";
        fWrap.innerHTML = `<span>Tone</span><input type="range" min="0" max="1" step="0.01" value="${hzToLogSlider(
          state.tracks.drums.filterCutoffHz,
          200,
          20000
        )}" />`;
        fWrap.querySelector("input")!.addEventListener("input", (ev) => {
          const hz = logSliderToHz(Number.parseFloat((ev.target as HTMLInputElement).value), 200, 20000);
          commitImmediateMutation((draft) => {
            draft.tracks.drums.filterCutoffHz = hz;
          }, false);
        });
        sliders.appendChild(fWrap);
      } else if (trackId === "bass") {
        const cWrap = document.createElement("label");
        cWrap.className = "mini-ctrl";
        cWrap.innerHTML = `<span>Cut</span><input type="range" min="0" max="1" step="0.01" value="${hzToLogSlider(
          state.tracks.bass.synth.cutoffHz,
          80,
          4000
        )}" />`;
        cWrap.querySelector("input")!.addEventListener("input", (ev) => {
          const hz = logSliderToHz(Number.parseFloat((ev.target as HTMLInputElement).value), 80, 4000);
          commitImmediateMutation((draft) => {
            draft.tracks.bass.synth.cutoffHz = hz;
          }, false);
        });
        sliders.appendChild(cWrap);
      } else if (trackId === "chords") {
        const vWrap = document.createElement("label");
        vWrap.className = "mini-ctrl";
        vWrap.innerHTML = `
          <select aria-label="Chord Voice">
            <option value="m1_organ"${state.tracks.chords.synth.voice === "m1_organ" ? " selected" : ""}>M1 Organ</option>
            <option value="ep_stab"${state.tracks.chords.synth.voice === "ep_stab" ? " selected" : ""}>EP Stab</option>
            <option value="dub_chord"${state.tracks.chords.synth.voice === "dub_chord" ? " selected" : ""}>Dub Chord</option>
          </select>
        `;
        vWrap.querySelector("select")!.addEventListener("change", (ev) => {
          const val = (ev.target as HTMLSelectElement).value as "m1_organ" | "ep_stab" | "dub_chord";
          commitImmediateMutation((draft) => {
            draft.tracks.chords.synth.voice = val;
          }, true);
        });
        sliders.appendChild(vWrap);
      } else if (trackId === "lead") {
        const wWrap = document.createElement("label");
        wWrap.className = "mini-ctrl";
        wWrap.innerHTML = `
          <select aria-label="Lead Waveform">
            <option value="sawtooth"${state.tracks.lead.synth.waveform === "sawtooth" ? " selected" : ""}>Saw</option>
            <option value="square"${state.tracks.lead.synth.waveform === "square" ? " selected" : ""}>Square</option>
            <option value="triangle"${state.tracks.lead.synth.waveform === "triangle" ? " selected" : ""}>Tri</option>
          </select>
        `;
        wWrap.querySelector("select")!.addEventListener("change", (ev) => {
          const val = (ev.target as HTMLSelectElement).value as "sawtooth" | "square" | "triangle";
          commitImmediateMutation((draft) => {
            draft.tracks.lead.synth.waveform = val;
          }, true);
        });
        sliders.appendChild(wWrap);
      }

      controls.appendChild(head);
      controls.appendChild(sliders);

      // 16-Step DOM Grid for displayed bar
      const grid = document.createElement("div");
      grid.className = "step-grid";

      for (let s = 0; s < 16; s += 1) {
        const cell = document.createElement("button");
        cell.type = "button";
        const absStep = barStartStep + s;
        let isActive = false;
        let cellText = s % 4 === 0 ? `${s / 4 + 1}` : "·";

        if (trackId === "drums") {
          const hitsAtStep = state.tracks.drums.hits.filter(
            (h) => h.step >= barStartStep && h.step < barEndStep && h.step === absStep
          );
          if (hitsAtStep.length > 0) {
            isActive = true;
            const voices = hitsAtStep.map((h) => h.voice);
            cellText = voices.includes("kick")
              ? "K"
              : voices.includes("snare")
                ? "S"
                : voices.includes("clap")
                  ? "C"
                  : voices.includes("openHat")
                    ? "OH"
                    : "H";
          }
        } else {
          const beatStart = absStep * 0.25;
          const beatEnd = beatStart + 0.25;
          const notesAtStep = state.tracks[trackId].notes.filter(
            (n) => n.startBeat >= beatStart - 1e-3 && n.startBeat < beatEnd - 1e-3
          );
          if (notesAtStep.length > 0) {
            isActive = true;
            const topNote = notesAtStep[0]!;
            cellText =
              notesAtStep.length > 1
                ? `${pitchLabel(topNote.pitch, state.key).replace(/\d+$/, "")}+`
                : pitchLabel(topNote.pitch, state.key);
          }
        }

        cell.className = `step-cell track-${trackId}${s % 4 === 0 ? " beat-start" : ""}${
          isActive ? " active" : ""
        }${s === lastPlayheadStep ? " playhead" : ""}`;
        cell.dataset.step = String(s);
        cell.textContent = cellText;
        cell.title = `${TRACK_LABELS[trackId]} · Bar ${displayedBarInLoop + 1} Step ${s + 1}`;
        cell.addEventListener("click", () => toggleStepCell(trackId, s));
        grid.appendChild(cell);
      }

      row.appendChild(controls);
      row.appendChild(grid);
      tracksStack.appendChild(row);
    }
  }

  function renderScenes(): void {
    scenesGrid.innerHTML = "";
    const all = history.getAllScenes();
    const activeSlot = history.getActiveScene();

    for (const slot of SCENE_SLOTS) {
      const saved = all[slot];
      const card = document.createElement("div");
      card.className = `scene-card${activeSlot === slot ? " active" : ""}`;

      const recallBtn = document.createElement("button");
      recallBtn.type = "button";
      recallBtn.className = "scene-pad-btn";
      recallBtn.disabled = !saved;
      recallBtn.innerHTML = `
        <span class="scene-slot-id">SCENE ${slot}</span>
        <span class="scene-slot-label">${saved ? saved.label : "Empty Slot"}</span>
      `;
      recallBtn.addEventListener("click", () => {
        const recalled = history.recallScene(slot);
        if (!recalled) return;
        const res = transport.queueStateSwap(
          recalled,
          `Scene ${slot} (${recalled.name})`,
          quantizeMode
        );
        if (res.appliedImmediately) {
          syncAllControlsFromState(recalled);
        } else {
          renderScenes();
          updateUndoRedoUi();
        }
      });

      const saveBtn = document.createElement("button");
      saveBtn.type = "button";
      saveBtn.className = "btn btn-sm";
      saveBtn.textContent = saved ? `Overwrite ${slot}` : `Save to ${slot}`;
      saveBtn.addEventListener("click", () => {
        history.replaceCurrentWithoutHistory(transport.getState());
        const savedSlot = history.saveScene(slot);
        renderScenes();
        setHudTicker(`Saved Scene ${slot} · ${savedSlot.label}`, "ok");
      });

      card.appendChild(recallBtn);
      card.appendChild(saveBtn);
      scenesGrid.appendChild(card);
    }
  }

  function syncAllControlsFromState(state: SymbolicLoopState): void {
    if (displayedBarInLoop >= state.loopBars) {
      displayedBarInLoop = 0;
    }
    bpmRange.value = String(state.bpm);
    bpmVal.textContent = String(state.bpm);
    swingRange.value = String(state.swing);
    swingVal.textContent = `${state.swing}%`;
    keyBadge.textContent = `${state.key} · ${keyToCamelot(state.key)}`;
    loopBarsSelect.value = String(state.loopBars);

    lpfModeBtn.classList.toggle("btn-active", state.fx.masterFilterType === "lowpass");
    hpfModeBtn.classList.toggle("btn-active", state.fx.masterFilterType === "highpass");
    masterHzRange.value = String(hzToLogSlider(state.fx.masterFilterHz, 80, 20000));
    masterHzVal.textContent = formatHz(state.fx.masterFilterHz);
    masterQRange.value = String(state.fx.masterResonance);
    masterQVal.textContent = state.fx.masterResonance.toFixed(1);
    delayRange.value = String(state.fx.delaySend);
    delayVal.textContent = `${Math.round(state.fx.delaySend * 100)}%`;
    reverbRange.value = String(state.fx.reverbSend);
    reverbVal.textContent = `${Math.round(state.fx.reverbSend * 100)}%`;

    scapsPreview.textContent = generateScapsBlueprint(state);
    renderBarTabs(state);
    renderTracksGrid(state);
    renderScenes();
    updateUndoRedoUi();
  }

  function updatePlayheadUi(phase: TransportPhase): void {
    const barDisplay = phase.barInLoop + 1;
    const beatDisplay = phase.beatInBar + 1;
    phaseReadout.textContent = phase.playing
      ? `BAR ${phase.barIndex + 1} (${barDisplay}.${beatDisplay})`
      : "BAR 1.1";

    for (let i = 0; i < beatLeds.length; i += 1) {
      beatLeds[i]?.classList.toggle("active", phase.playing && phase.beatInBar === i);
    }

    if (phase.playing && phase.barInLoop !== displayedBarInLoop) {
      displayedBarInLoop = phase.barInLoop;
      renderBarTabs(transport.getState());
      renderTracksGrid(transport.getState());
    }

    const nextStep = phase.playing ? phase.stepInBar : -1;
    if (nextStep !== lastPlayheadStep) {
      const cells = tracksStack.querySelectorAll<HTMLElement>(".step-cell");
      cells.forEach((cell) => {
        cell.classList.toggle("playhead", Number(cell.dataset.step) === nextStep);
      });
      lastPlayheadStep = nextStep;
    }
  }

  async function handleDirectorCommand(rawCmd: string): Promise<void> {
    const clean = rawCmd.trim();
    if (!clean || isDirecting) return;
    isDirecting = true;
    directSubmitBtn.disabled = true;
    micDot.classList.add("busy");
    setHudTicker(`Directing: "${clean}"...`, "queued");

    try {
      const currentState = transport.getState();
      const outcome = await resolveDirectorPatch(clean, currentState, {
        apiKey: geminiKeyInput.value.trim(),
        model: directorModel,
      });

      const applied = applyLiveLoopPatch(currentState, outcome.patch);
      history.pushState(applied.nextState);

      if (applied.timing === "immediate") {
        transport.applyImmediate(applied.nextState);
        syncAllControlsFromState(applied.nextState);
        setHudTicker(`Applied Live → ${applied.hudSummary}`, "ok");
      } else {
        const swapMode: QuantizeMode =
          applied.timing === "next_bar" ? "next_bar" : quantizeMode;
        const swapRes = transport.queueStateSwap(
          applied.nextState,
          applied.hudSummary,
          swapMode
        );
        if (swapRes.appliedImmediately) {
          syncAllControlsFromState(applied.nextState);
          setHudTicker(`Applied → ${applied.hudSummary}`, "ok");
        } else {
          updateUndoRedoUi();
        }
      }
    } catch (err) {
      setHudTicker(
        err instanceof Error ? err.message : "Could not apply live direction",
        "error"
      );
    } finally {
      isDirecting = false;
      directSubmitBtn.disabled = false;
      micDot.classList.remove("busy");
      if (voiceDirector.isListening()) {
        micDot.classList.add("live");
      }
    }
  }

  // Transport & Header Handlers
  playToggleBtn.addEventListener("click", async () => {
    if (transport.isRunning()) {
      transport.stop();
      playToggleBtn.textContent = "▶ START";
      playToggleBtn.classList.remove("is-playing");
      setHudTicker("Transport stopped", "ok");
    } else {
      await transport.start();
      playToggleBtn.textContent = "■ STOP";
      playToggleBtn.classList.add("is-playing");
      const st = transport.getState();
      setHudTicker(`Playing · ${st.name} (${st.bpm} BPM · ${st.key} · Swing ${st.swing}%)`, "ok");
    }
  });

  bpmRange.addEventListener("input", () => {
    const val = Number.parseInt(bpmRange.value, 10);
    commitImmediateMutation((draft) => {
      draft.bpm = val;
    }, false);
  });

  swingRange.addEventListener("input", () => {
    const val = Number.parseInt(swingRange.value, 10);
    commitImmediateMutation((draft) => {
      draft.swing = val;
    }, false);
  });

  loopBarsSelect.addEventListener("change", () => {
    const bars = Number.parseInt(loopBarsSelect.value, 10);
    const next = cloneLoopState(transport.getState());
    next.loopBars = bars;
    history.pushState(next);
    const res = transport.queueStateSwap(next, `Loop Length → ${bars} Bars`, quantizeMode);
    if (res.appliedImmediately) syncAllControlsFromState(next);
  });

  undoBtn.addEventListener("click", () => {
    const prev = history.undo();
    if (!prev) return;
    transport.applyImmediate(prev);
    syncAllControlsFromState(prev);
    setHudTicker(`Undo → ${prev.name} (${prev.bpm} BPM · ${prev.key})`, "ok");
  });

  redoBtn.addEventListener("click", () => {
    const next = history.redo();
    if (!next) return;
    transport.applyImmediate(next);
    syncAllControlsFromState(next);
    setHudTicker(`Redo → ${next.name} (${next.bpm} BPM · ${next.key})`, "ok");
  });

  // Settings Drawer
  const toggleSettings = (open: boolean) => {
    settingsOpen = open;
    settingsDrawer.classList.toggle("open", open);
  };
  settingsBtn.addEventListener("click", () => toggleSettings(!settingsOpen));
  closeSettingsBtn.addEventListener("click", () => toggleSettings(false));

  geminiKeyInput.addEventListener("change", () => {
    writeStorage(STORAGE_GEMINI_KEY, geminiKeyInput.value.trim());
    setHudTicker(
      geminiKeyInput.value.trim()
        ? "Saved BYO GEMINI_API_KEY in localStorage"
        : "Cleared GEMINI_API_KEY (offline director active)",
      "ok"
    );
  });
  clearKeyBtn.addEventListener("click", () => {
    geminiKeyInput.value = "";
    writeStorage(STORAGE_GEMINI_KEY, "");
    setHudTicker("Cleared GEMINI_API_KEY from localStorage", "ok");
  });

  modelSelect.addEventListener("change", () => {
    directorModel = modelSelect.value as LiveDirectorModel;
    writeStorage(STORAGE_DIRECTOR_MODEL, directorModel);
    setHudTicker(`Director Model → ${directorModel}`, "ok");
  });

  quantizeSelect.addEventListener("change", () => {
    quantizeMode = quantizeSelect.value as QuantizeMode;
    writeStorage(STORAGE_QUANTIZE_MODE, quantizeMode);
    setHudTicker(`Swap Quantize → ${quantizeMode}`, "ok");
  });

  // Voice Mode & Text Command
  for (const btn of voiceModeBtns) {
    btn.addEventListener("click", () => {
      const mode = btn.dataset.voiceMode as VoiceMode;
      voiceDirector.setMode(mode);
    });
  }

  commandForm.addEventListener("submit", (ev) => {
    ev.preventDefault();
    const text = commandInput.value.trim();
    if (!text) return;
    commandInput.value = "";
    voiceDirector.submitTextCommand(text);
  });

  // Master FX Handlers
  lpfModeBtn.addEventListener("click", () => {
    commitImmediateMutation((draft) => {
      draft.fx.masterFilterType = "lowpass";
    }, true);
  });
  hpfModeBtn.addEventListener("click", () => {
    commitImmediateMutation((draft) => {
      draft.fx.masterFilterType = "highpass";
    }, true);
  });
  masterHzRange.addEventListener("input", () => {
    const hz = logSliderToHz(Number.parseFloat(masterHzRange.value), 80, 20000);
    commitImmediateMutation((draft) => {
      draft.fx.masterFilterHz = hz;
    }, false);
  });
  masterQRange.addEventListener("input", () => {
    const q = Number.parseFloat(masterQRange.value);
    commitImmediateMutation((draft) => {
      draft.fx.masterResonance = q;
    }, false);
  });
  delayRange.addEventListener("input", () => {
    const val = Number.parseFloat(delayRange.value);
    commitImmediateMutation((draft) => {
      draft.fx.delaySend = val;
    }, false);
  });
  reverbRange.addEventListener("input", () => {
    const val = Number.parseFloat(reverbRange.value);
    commitImmediateMutation((draft) => {
      draft.fx.reverbSend = val;
    }, false);
  });

  // Audio-Swarm Pipeline Bridge Actions
  const handleWavBounce = async (bars: 4 | 8) => {
    const st = transport.getState();
    bounce4Btn.disabled = true;
    bounce8Btn.disabled = true;
    setHudTicker(`Rendering 48 kHz Stereo WAV (${bars} bars)...`, "queued");
    try {
      const wavBytes = await renderLoopToWav48k(st, bars);
      const filename = buildSuggestedFilename(st, "wav", bars);
      downloadBinaryFile(wavBytes, filename, "audio/wav");
      setHudTicker(
        `Bounced ${filename} (${(wavBytes.byteLength / (1024 * 1024)).toFixed(2)} MB · 48 kHz)`,
        "ok"
      );
    } catch (err) {
      setHudTicker(
        `WAV bounce failed: ${err instanceof Error ? err.message : "unsupported"}`,
        "error"
      );
    } finally {
      bounce4Btn.disabled = false;
      bounce8Btn.disabled = false;
    }
  };

  sendToStudioBtn.addEventListener("click", () => {
    const st = transport.getState();
    const url = buildStudioBridgeUrl(st, "../");
    window.open(url, "_blank", "noopener,noreferrer");
    setHudTicker(`Sent "${st.name}" (${st.bpm} BPM · ${st.key}) → Booly Audio Studio`, "ok");
  });

  bounce4Btn.addEventListener("click", () => void handleWavBounce(4));
  bounce8Btn.addEventListener("click", () => void handleWavBounce(8));

  exportMidiBtn.addEventListener("click", () => {
    const st = transport.getState();
    const midiBytes = exportLoopToMidiBytes(st, st.loopBars);
    const filename = buildSuggestedFilename(st, "mid", st.loopBars);
    downloadBinaryFile(midiBytes, filename, "audio/midi");
    setHudTicker(`Exported ${filename} (${midiBytes.byteLength} bytes SMF Format 1)`, "ok");
  });

  copyScapsBtn.addEventListener("click", async () => {
    const scaps = generateScapsBlueprint(transport.getState());
    try {
      await navigator.clipboard.writeText(scaps);
      setHudTicker("Copied 3-block SCAPs Blueprint to clipboard", "ok");
    } catch {
      scapsPreview.textContent = scaps;
      setHudTicker("SCAPs Blueprint ready in preview box below", "ok");
    }
  });

  // Web MIDI Setup
  const initWebMidi = async () => {
    if (midiDispose) {
      midiDispose();
      midiDispose = null;
    }
    midiDispose = await connectLiveWebMidi({
      onMasterFilterHz: (hz) => {
        commitImmediateMutation((draft) => {
          draft.fx.masterFilterHz = hz;
        }, false);
      },
      onMasterResonance: (q) => {
        commitImmediateMutation((draft) => {
          draft.fx.masterResonance = q;
        }, false);
      },
      onDelaySend: (send) => {
        commitImmediateMutation((draft) => {
          draft.fx.delaySend = send;
        }, false);
      },
      onReverbSend: (send) => {
        commitImmediateMutation((draft) => {
          draft.fx.reverbSend = send;
        }, false);
      },
      onToggleTrackMute: (trackId) => {
        commitImmediateMutation((draft) => {
          draft.tracks[trackId].muted = !draft.tracks[trackId].muted;
        }, true);
      },
      onStatusChange: (status) => {
        midiStatusText = status.detail;
        midiStatusLabel.textContent = midiStatusText;
      },
    });
  };
  scanMidiBtn.addEventListener("click", () => void initWebMidi());
  void initWebMidi();

  // Escape closes settings drawer cleanly
  const onKeyDown = (ev: KeyboardEvent) => {
    if (ev.key === "Escape" && settingsOpen) {
      toggleSettings(false);
    }
  };
  window.addEventListener("keydown", onKeyDown);

  // Initial UI render
  syncAllControlsFromState(history.getCurrent());

  return () => {
    window.removeEventListener("keydown", onKeyDown);
    if (midiDispose) midiDispose();
    voiceDirector.dispose();
    transport.dispose();
  };
}
