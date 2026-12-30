import { createSynthGraph } from "../audio/synthEngine";
import { scheduleStepIntoGraph, sixteenthStepDurationSec } from "../audio/transport";
import {
  DRUM_MIDI_NOTES,
  isTrackAudible,
  type SymbolicLoopState,
} from "../state/loopState";
import { keyToCamelot, stepToSwungBeats, type SymbolicNote } from "../theory/musicTheory";

export const BOUNCE_SAMPLE_RATE = 48000;
export const MIDI_PPQ = 480;

function writeAscii(view: DataView, offset: number, text: string): void {
  for (let i = 0; i < text.length; i += 1) {
    view.setUint8(offset + i, text.charCodeAt(i) & 0xff);
  }
}

/**
 * Pure 16-bit PCM Stereo RIFF/WAVE encoder (defaults to 48,000 Hz for Audio-swarm/Input).
 */
export function encodeWavStereo16(
  left: Float32Array,
  right: Float32Array,
  sampleRate = BOUNCE_SAMPLE_RATE
): Uint8Array {
  const numFrames = Math.min(left.length, right.length);
  const numChannels = 2;
  const bitsPerSample = 16;
  const blockAlign = numChannels * (bitsPerSample / 8);
  const byteRate = sampleRate * blockAlign;
  const dataBytes = numFrames * blockAlign;

  const buffer = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buffer);

  // RIFF chunk descriptor
  writeAscii(view, 0, "RIFF");
  view.setUint32(4, 36 + dataBytes, true);
  writeAscii(view, 8, "WAVE");

  // fmt sub-chunk
  writeAscii(view, 12, "fmt ");
  view.setUint32(16, 16, true); // PCM sub-chunk size
  view.setUint16(20, 1, true); // AudioFormat = 1 (PCM)
  view.setUint16(22, numChannels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, byteRate, true);
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, bitsPerSample, true);

  // data sub-chunk
  writeAscii(view, 36, "data");
  view.setUint32(40, dataBytes, true);

  let pos = 44;
  for (let i = 0; i < numFrames; i += 1) {
    const l = Math.max(-1, Math.min(1, left[i] ?? 0));
    const r = Math.max(-1, Math.min(1, right[i] ?? 0));
    view.setInt16(pos, l < 0 ? Math.round(l * 0x8000) : Math.round(l * 0x7fff), true);
    pos += 2;
    view.setInt16(pos, r < 0 ? Math.round(r * 0x8000) : Math.round(r * 0x7fff), true);
    pos += 2;
  }

  return new Uint8Array(buffer);
}

/**
 * Offline-renders the current loop (4-bar or 8-bar) via `OfflineAudioContext`
 * at exact 48 kHz stereo PCM ready to drop straight into `Audio-swarm/Input`.
 */
export async function renderLoopToWav48k(
  state: SymbolicLoopState,
  bars: 4 | 8 = 4
): Promise<Uint8Array> {
  const OfflineCtor =
    typeof OfflineAudioContext !== "undefined"
      ? OfflineAudioContext
      : (window as unknown as { webkitOfflineAudioContext?: typeof OfflineAudioContext })
          .webkitOfflineAudioContext;

  if (!OfflineCtor) {
    throw new Error("OfflineAudioContext is not supported in this environment.");
  }

  const stepSec = sixteenthStepDurationSec(state.bpm);
  const totalSteps = bars * 16;
  const durationSec = totalSteps * stepSec;
  const totalFrames = Math.max(1, Math.round(durationSec * BOUNCE_SAMPLE_RATE));

  const offlineCtx = new OfflineCtor(2, totalFrames, BOUNCE_SAMPLE_RATE);
  const graph = createSynthGraph(offlineCtx, state);
  graph.applyContinuousParams(state, 0);

  const lastBassPitchRef: { current: number | null } = { current: null };
  for (let step = 0; step < totalSteps; step += 1) {
    scheduleStepIntoGraph(graph, state, step, step * stepSec, lastBassPitchRef);
  }

  const rendered = await offlineCtx.startRendering();
  graph.dispose();

  const left = rendered.getChannelData(0);
  const right = rendered.numberOfChannels > 1 ? rendered.getChannelData(1) : left;
  return encodeWavStereo16(left, right, BOUNCE_SAMPLE_RATE);
}

// ============================================================================
// Standard MIDI File (SMF Format 1) Binary Exporter
// ============================================================================

function encodeVlq(value: number): number[] {
  let v = Math.max(0, Math.floor(value));
  const bytes: number[] = [v & 0x7f];
  v >>= 7;
  while (v > 0) {
    bytes.unshift((v & 0x7f) | 0x80);
    v >>= 7;
  }
  return bytes;
}

function uint16Be(value: number): number[] {
  return [(value >> 8) & 0xff, value & 0xff];
}

function uint32Be(value: number): number[] {
  return [(value >>> 24) & 0xff, (value >>> 16) & 0xff, (value >>> 8) & 0xff, value & 0xff];
}

function asciiBytes(text: string): number[] {
  const out: number[] = [];
  for (let i = 0; i < text.length; i += 1) {
    out.push(text.charCodeAt(i) & 0x7f);
  }
  return out;
}

interface RawMidiEvent {
  tick: number;
  order: number; // 0 = meta, 1 = noteOff, 2 = noteOn (ensures clean re-triggers at same tick)
  bytes: number[];
}

function buildTrackChunk(trackName: string, events: RawMidiEvent[]): Uint8Array {
  const nameBytes = asciiBytes(trackName);
  const allEvents: RawMidiEvent[] = [
    {
      tick: 0,
      order: 0,
      bytes: [0xff, 0x03, ...encodeVlq(nameBytes.length), ...nameBytes],
    },
    ...events,
  ];

  allEvents.sort((a, b) => (a.tick !== b.tick ? a.tick - b.tick : a.order - b.order));

  const body: number[] = [];
  let prevTick = 0;
  for (const ev of allEvents) {
    const safeTick = Math.max(prevTick, Math.round(ev.tick));
    body.push(...encodeVlq(safeTick - prevTick));
    body.push(...ev.bytes);
    prevTick = safeTick;
  }

  // End of Track meta event (FF 2F 00)
  body.push(0x00, 0xff, 0x2f, 0x00);

  return new Uint8Array([...asciiBytes("MTrk"), ...uint32Be(body.length), ...body]);
}

function applyOddStepSwingBeat(startBeat: number, swingPct: number): number {
  const stepFloat = startBeat * 4;
  const nearestStep = Math.round(stepFloat);
  if (Math.abs(stepFloat - nearestStep) < 1e-3 && nearestStep % 2 === 1) {
    return stepToSwungBeats(nearestStep, swingPct);
  }
  return startBeat;
}

function buildMelodicTrackEvents(
  notes: SymbolicNote[],
  channel: number,
  loopBars: number,
  targetBars: number,
  swingPct: number
): RawMidiEvent[] {
  const loopBeats = loopBars * 4;
  const maxTick = targetBars * 4 * MIDI_PPQ;
  const reps = Math.ceil(targetBars / loopBars);
  const statusOn = 0x90 | (channel & 0x0f);
  const statusOff = 0x80 | (channel & 0x0f);
  const events: RawMidiEvent[] = [];

  for (let rep = 0; rep < reps; rep += 1) {
    const beatOffset = rep * loopBeats;
    for (const note of notes) {
      const baseStart = beatOffset + note.startBeat;
      if (baseStart >= targetBars * 4 - 1e-4) continue;
      const swungStart = applyOddStepSwingBeat(baseStart, swingPct);
      const startTick = Math.max(0, Math.min(maxTick - 1, Math.round(swungStart * MIDI_PPQ)));
      const durTicks = Math.max(30, Math.round(note.durationBeats * MIDI_PPQ));
      const endTick = Math.min(maxTick, startTick + durTicks);
      const pitch = Math.max(0, Math.min(127, Math.round(note.pitch)));
      const vel = Math.max(1, Math.min(127, Math.round(note.velocity)));

      events.push({ tick: startTick, order: 2, bytes: [statusOn, pitch, vel] });
      events.push({ tick: endTick, order: 1, bytes: [statusOff, pitch, 0] });
    }
  }
  return events;
}

/**
 * Exports all symbolic tracks (Meta + Drums Ch10 + Bass + Chords + Lead) to a valid
 * Standard MIDI File (SMF Format 1, 480 PPQ) with exact tempo, time signature, and swing.
 */
export function exportLoopToMidiBytes(
  state: SymbolicLoopState,
  bars?: number,
  includeMuted = false
): Uint8Array {
  const targetBars = Math.max(1, Math.min(16, Math.round(bars ?? state.loopBars)));
  const safeBpm = Math.max(90, Math.min(160, state.bpm));
  const usPerQuarter = Math.round(60_000_000 / safeBpm);

  // Track 0: Conductor (Tempo + Time Signature)
  const [tsNum, tsDen] = state.timeSignature;
  const tsDenPow = Math.max(0, Math.round(Math.log2(Math.max(1, tsDen))));
  const metaTrack = buildTrackChunk(`${state.name} (${state.key})`, [
    {
      tick: 0,
      order: 0,
      bytes: [
        0xff,
        0x51,
        0x03,
        (usPerQuarter >> 16) & 0xff,
        (usPerQuarter >> 8) & 0xff,
        usPerQuarter & 0xff,
      ],
    },
    {
      tick: 0,
      order: 0,
      bytes: [0xff, 0x58, 0x04, tsNum & 0xff, tsDenPow & 0xff, 24, 8],
    },
  ]);

  // Track 1: Drums on MIDI Channel 9 (GM Ch 10)
  const drumEvents: RawMidiEvent[] = [];
  if (includeMuted || isTrackAudible(state, "drums")) {
    const loopSteps = state.loopBars * 16;
    const totalSteps = targetBars * 16;
    const maxTick = targetBars * 4 * MIDI_PPQ;
    for (let step = 0; step < totalSteps; step += 1) {
      const stepInLoop = step % loopSteps;
      for (const hit of state.tracks.drums.hits) {
        if (hit.step % loopSteps !== stepInLoop) continue;
        const beat = stepToSwungBeats(step, state.swing);
        const startTick = Math.max(0, Math.min(maxTick - 1, Math.round(beat * MIDI_PPQ)));
        const endTick = Math.min(maxTick, startTick + Math.round(MIDI_PPQ * 0.25));
        const pitch = DRUM_MIDI_NOTES[hit.voice] ?? 36;
        const vel = Math.max(1, Math.min(127, Math.round(hit.velocity)));
        drumEvents.push({ tick: startTick, order: 2, bytes: [0x99, pitch, vel] });
        drumEvents.push({ tick: endTick, order: 1, bytes: [0x89, pitch, 0] });
      }
    }
  }
  const drumsTrack = buildTrackChunk("Drums (Ch10)", drumEvents);

  // Track 2: Bass (Ch 0)
  const bassTrack = buildTrackChunk(
    "Bass (Sub/Reese)",
    includeMuted || isTrackAudible(state, "bass")
      ? buildMelodicTrackEvents(state.tracks.bass.notes, 0, state.loopBars, targetBars, state.swing)
      : []
  );

  // Track 3: Chords (Ch 1)
  const chordsTrack = buildTrackChunk(
    `Chords (${state.tracks.chords.synth.voice})`,
    includeMuted || isTrackAudible(state, "chords")
      ? buildMelodicTrackEvents(
          state.tracks.chords.notes,
          1,
          state.loopBars,
          targetBars,
          state.swing
        )
      : []
  );

  // Track 4: Lead / Arp (Ch 2)
  const leadTrack = buildTrackChunk(
    `Lead (${state.tracks.lead.synth.waveform})`,
    includeMuted || isTrackAudible(state, "lead")
      ? buildMelodicTrackEvents(state.tracks.lead.notes, 2, state.loopBars, targetBars, state.swing)
      : []
  );

  const orderedTracks = [metaTrack, drumsTrack, bassTrack, chordsTrack, leadTrack];
  const header = new Uint8Array([
    ...asciiBytes("MThd"),
    ...uint32Be(6),
    ...uint16Be(1), // SMF Format 1 (multi-track synchronous)
    ...uint16Be(orderedTracks.length),
    ...uint16Be(MIDI_PPQ),
  ]);

  const totalBytes =
    header.length + orderedTracks.reduce((sum, chunk) => sum + chunk.length, 0);
  const out = new Uint8Array(totalBytes);
  let cursor = 0;
  out.set(header, cursor);
  cursor += header.length;
  for (const chunk of orderedTracks) {
    out.set(chunk, cursor);
    cursor += chunk.length;
  }
  return out;
}

/**
 * Generates a Pass-7 compatible 3-block SCAPs structured blueprint ready to paste
 * straight into Audio-swarm (`ACE-Step 1.5 XL Turbo` / `SubRoformer 48k` / `StemFX`).
 */
export function generateScapsBlueprint(state: SymbolicLoopState): string {
  const camelot = keyToCamelot(state.key);
  const genreLabel = state.genre.replace("_", " ");
  const grooveFeel =
    state.swing >= 58
      ? `shuffled ${state.swing}% UK pocket with pronounced offbeat hat lift`
      : state.swing >= 53
        ? `tight micro-swung ${state.swing}% club propulsion`
        : `locked straight-grid (${state.swing}%) peak-hour club momentum`;

  const activeStems: string[] = [];
  if (isTrackAudible(state, "drums")) activeStems.push("909/UKG drums");
  if (isTrackAudible(state, "bass")) {
    activeStems.push(
      `mono-locked sub/Reese bass (cutoff ${Math.round(state.tracks.bass.synth.cutoffHz)} Hz, drive ${Math.round(state.tracks.bass.synth.drive * 100)}%)`
    );
  }
  if (isTrackAudible(state, "chords")) {
    activeStems.push(`${state.tracks.chords.synth.voice.replace("_", " ")} chord stabs`);
  }
  if (isTrackAudible(state, "lead")) {
    activeStems.push(`${state.tracks.lead.synth.waveform} modulated synth lead`);
  }

  const globalBlock =
    `Original ${genreLabel} club groove sketched in Audio-Swarm Live Studio ("${state.name}"): ` +
    `${state.bpm} BPM in ${state.key} (${camelot}), ${state.loopBars}-bar loop, ${grooveFeel}; ` +
    `active stems: ${activeStems.join(", ") || "drums + sub bass"}; ` +
    `FX bus: ${state.fx.masterFilterType} @ ${Math.round(state.fx.masterFilterHz)} Hz, ` +
    `tempo-synced ${state.fx.delayDivision} delay (${Math.round(state.fx.delaySend * 100)}%), ` +
    `reverb (${Math.round(state.fx.reverbSend * 100)}%); ` +
    `engineered for ACE-Step 1.5 XL Turbo repaint/extend, SubRoformer 48k stem separation, and StemFX per-stem mix polish with mono sub below 130 Hz.`;

  const vocalBlock =
    "Instrumental live-studio seed; leave clean foreground pocket above 220 Hz for optional " +
    "rhythmic UKG vocal chops or LavaSR v2 restored acapella hooks with zero reverb bleed into sub/kick lanes.";

  const arrangementBlock =
    `Expand this ${state.loopBars}-bar ${state.bpm} BPM ${state.key} (${camelot}) seed into a full club arrangement: ` +
    "16-bar DJ-friendly drum & hat intro -> 8-bar resonant filter tension build -> " +
    "high-impact Drop 1 anchoring the mono Reese/sub bass & chord stabs -> " +
    "stripped 16-bar vocal/dub-chord breakdown -> elevated Drop 2 rhythmic switch-up -> " +
    "clean 16-bar mix-out outro locked to the DJ beatgrid.";

  return (
    `[GLOBAL_METADATA] ${globalBlock}\n` +
    `[VOCAL_DETAILS] ${vocalBlock}\n` +
    `[SECTION_ARRANGEMENT_EVOLUTION] ${arrangementBlock}`
  );
}

const VALID_STUDIO_GENRES = new Set(["uk_garage", "speed_garage", "bassline", "tech_house"]);

/**
 * Generates a concise, natural producer prompt from the active Live Studio groove
 * ready to drop straight into Booly Audio Studio's Describe Your Track field.
 */
export function buildStudioCloudPrompt(state: SymbolicLoopState): string {
  const camelot = keyToCamelot(state.key);
  const genreLabel = state.genre.replace(/_/g, " ");
  const parts: string[] = [];
  if (isTrackAudible(state, "drums")) {
    const swingFeel =
      state.swing >= 58
        ? `shuffled ${state.swing}% UK 2-step swing`
        : state.swing >= 53
          ? `micro-swung ${state.swing}% pocket`
          : "tight straight 4x4 club grid";
    parts.push(`punchy 909/UKG drums with ${swingFeel}`);
  }
  if (isTrackAudible(state, "bass")) {
    const bassTone =
      state.tracks.bass.synth.drive >= 0.45
        ? "warped Reese/sub bass"
        : "warm mono-locked sub bass";
    parts.push(`${bassTone} (LPF ${Math.round(state.tracks.bass.synth.cutoffHz)} Hz)`);
  }
  if (isTrackAudible(state, "chords")) {
    parts.push(`${state.tracks.chords.synth.voice.replace(/_/g, " ")} chord stabs`);
  }
  if (isTrackAudible(state, "lead")) {
    parts.push(`expressive ${state.tracks.lead.synth.waveform} synth hook`);
  }
  const elements = parts.length > 0 ? parts.join(", ") : "punchy club drums and mono sub bass";
  return (
    `Underground ${genreLabel} club record (${state.bpm} BPM, ${state.key} / ${camelot}) inspired by Live Studio sketch "${state.name}". ` +
    `Features ${elements}, sparse dry underground vocal chops, clean 16-bar DJ beat-match intro and outro, tight mono sub below 120 Hz.`
  );
}

/**
 * Builds a zero-backend deep-link URL into Booly Audio Studio that pre-fills Create Original mode,
 * matching genre, and the sketched producer prompt.
 */
export function buildStudioBridgeUrl(state: SymbolicLoopState, studioBaseUrl = "../"): string {
  const safeGenre = VALID_STUDIO_GENRES.has(state.genre) ? state.genre : "uk_garage";
  const prompt = buildStudioCloudPrompt(state);
  const params = new URLSearchParams({
    mode: "create",
    genre: safeGenre,
    bpm: String(Math.round(state.bpm)),
    source: "live_studio",
    prompt,
  });
  const base = studioBaseUrl.split("#")[0] || "../";
  const joiner = base.includes("?") ? "&" : "?";
  return `${base}${joiner}${params.toString()}#studio`;
}

export function buildSuggestedFilename(
  state: SymbolicLoopState,
  ext: "wav" | "mid",
  bars?: number
): string {
  const slug = state.name
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "_")
    .replace(/^_+|_+$/g, "")
    .slice(0, 32) || "live_loop";
  const camelot = keyToCamelot(state.key);
  const barTag = bars ? `_${bars}bar` : `_${state.loopBars}bar`;
  return `audioswarm_${slug}_${state.bpm}bpm_${camelot}${barTag}.${ext}`;
}

export function downloadBinaryFile(
  bytes: Uint8Array,
  filename: string,
  mimeType: string
): void {
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  const blob = new Blob([copy.buffer], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  setTimeout(() => URL.revokeObjectURL(url), 1500);
}
