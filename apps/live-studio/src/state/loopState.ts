import {
  keyRootPitchClass,
  pitchLabel,
  sortNotesByStart,
  type SymbolicNote,
} from "../theory/musicTheory";

export const TRACK_IDS = ["drums", "bass", "chords", "lead"] as const;
export type TrackId = (typeof TRACK_IDS)[number];

export const DRUM_VOICES = [
  "kick",
  "snare",
  "clap",
  "closedHat",
  "openHat",
  "rim",
  "shaker",
] as const;
export type DrumVoice = (typeof DRUM_VOICES)[number];

export const DRUM_MIDI_NOTES: Record<DrumVoice, number> = {
  kick: 36,
  snare: 38,
  clap: 39,
  closedHat: 42,
  openHat: 46,
  rim: 37,
  shaker: 70,
};

export type GrooveGenre = "uk_garage" | "speed_garage" | "bassline" | "tech_house";

export type PresetGrooveId =
  | "ukg_2step"
  | "ukg_4x4"
  | "speed_garage"
  | "tech_house"
  | "bassline_niche";

export interface DrumHit {
  id: string;
  voice: DrumVoice;
  step: number; // 0 .. (loopBars * 16 - 1)
  velocity: number; // 1..127
}

export interface DrumsTrackState {
  muted: boolean;
  solo: boolean;
  volume: number; // 0..1
  filterCutoffHz: number; // 200..20000
  hits: DrumHit[];
}

export interface BassSynthParams {
  cutoffHz: number; // 80..4000
  resonance: number; // 0.5..16
  glideSec: number; // 0..0.25
  drive: number; // 0..1
  subMix: number; // 0..1
  attackSec: number;
  releaseSec: number;
}

export interface BassTrackState {
  muted: boolean;
  solo: boolean;
  volume: number;
  synth: BassSynthParams;
  notes: SymbolicNote[];
}

export interface ChordsSynthParams {
  voice: "m1_organ" | "ep_stab" | "dub_chord";
  cutoffHz: number; // 300..16000
  resonance: number; // 0.5..10
  detuneCents: number; // 0..25
  attackSec: number;
  releaseSec: number;
}

export interface ChordsTrackState {
  muted: boolean;
  solo: boolean;
  volume: number;
  synth: ChordsSynthParams;
  notes: SymbolicNote[];
}

export interface LeadSynthParams {
  waveform: "sawtooth" | "square" | "triangle";
  cutoffHz: number; // 300..18000
  resonance: number; // 0.5..14
  envDepthHz: number; // 0..6000
  lfoRateHz: number; // 0.1..12
  lfoDepth: number; // 0..1
  attackSec: number;
  releaseSec: number;
}

export interface LeadTrackState {
  muted: boolean;
  solo: boolean;
  volume: number;
  synth: LeadSynthParams;
  notes: SymbolicNote[];
}

export interface MasterFxState {
  masterFilterType: "lowpass" | "highpass";
  masterFilterHz: number; // 80..20000
  masterResonance: number; // 0.5..12
  delaySend: number; // 0..0.75
  delayFeedback: number; // 0..0.75
  delayDivision: "3/16" | "1/8" | "1/4";
  reverbSend: number; // 0..0.75
  reverbDecaySec: number; // 0.4..4.0
  masterVolume: number; // 0..1
}

export interface SymbolicLoopState {
  id: string;
  name: string;
  genre: GrooveGenre;
  bpm: number; // 90..160
  swing: number; // 50..72
  key: string; // e.g. "F minor"
  timeSignature: [number, number];
  loopBars: number; // 1..8
  tracks: {
    drums: DrumsTrackState;
    bass: BassTrackState;
    chords: ChordsTrackState;
    lead: LeadTrackState;
  };
  fx: MasterFxState;
}

export function cloneLoopState(state: SymbolicLoopState): SymbolicLoopState {
  return structuredClone(state);
}

export function isTrackAudible(state: SymbolicLoopState, trackId: TrackId): boolean {
  const anySolo = TRACK_IDS.some((id) => state.tracks[id].solo);
  if (anySolo) {
    return state.tracks[trackId].solo;
  }
  return !state.tracks[trackId].muted;
}

/**
 * Helper to expand a 1-bar or 2-bar drum pattern across `loopBars` with subtle bar-4 fill accents.
 */
function buildDrumPattern(
  loopBars: number,
  barHits: Array<{ voice: DrumVoice; stepInBar: number; velocity: number }>,
  fillHits: Array<{ voice: DrumVoice; stepInBar: number; velocity: number }> = []
): DrumHit[] {
  const hits: DrumHit[] = [];
  let seq = 1;
  for (let bar = 0; bar < loopBars; bar += 1) {
    const isLastBar = bar === loopBars - 1;
    for (const h of barHits) {
      hits.push({
        id: `d-${seq++}`,
        voice: h.voice,
        step: bar * 16 + h.stepInBar,
        velocity: h.velocity,
      });
    }
    if (isLastBar) {
      for (const fh of fillHits) {
        hits.push({
          id: `df-${seq++}`,
          voice: fh.voice,
          step: bar * 16 + fh.stepInBar,
          velocity: fh.velocity,
        });
      }
    }
  }
  return hits;
}

/**
 * Generates a minor-9th / minor-7th chord voicing anchored around a key tonic.
 */
function buildClubChords(
  keyStr: string,
  loopBars: number,
  style: "ukg_2step" | "ukg_4x4" | "speed_garage" | "tech_house" | "bassline_niche"
): SymbolicNote[] {
  const { tonicPc } = keyRootPitchClass(keyStr);
  const rootMidi = 48 + tonicPc; // C3..B3 range
  const chords = [
    [rootMidi, rootMidi + 3, rootMidi + 7, rootMidi + 10, rootMidi + 14], // i9
    [rootMidi + 5, rootMidi + 8, rootMidi + 12, rootMidi + 15], // iv7
    [rootMidi + 3, rootMidi + 7, rootMidi + 10, rootMidi + 14], // bIII maj7
    [rootMidi + 7, rootMidi + 10, rootMidi + 14, rootMidi + 17], // v7
  ];

  const stabBeats =
    style === "tech_house"
      ? [0.75, 2.5]
      : style === "speed_garage"
        ? [0.5, 2.25, 3.5]
        : style === "bassline_niche"
          ? [0, 1.5, 3.0]
          : [0, 1.5, 2.75];

  const notes: SymbolicNote[] = [];
  let idx = 1;
  for (let bar = 0; bar < loopBars; bar += 1) {
    const voicing = chords[bar % chords.length] ?? chords[0]!;
    for (const beatInBar of stabBeats) {
      const startBeat = bar * 4 + beatInBar;
      const dur = style === "tech_house" ? 0.35 : 0.6;
      for (const pitch of voicing) {
        notes.push({
          id: `ch-${idx++}`,
          pitch,
          velocity: beatInBar === 0 ? 94 : 80,
          startBeat,
          durationBeats: dur,
          channel: 1,
        });
      }
    }
  }
  return sortNotesByStart(notes);
}

/**
 * Generates an authentic sub/Reese bassline for the requested club groove.
 */
export function buildClubBassPattern(
  keyStr: string,
  loopBars: number,
  style: PresetGrooveId
): SymbolicNote[] {
  const { tonicPc } = keyRootPitchClass(keyStr);
  const root = 24 + tonicPc + (tonicPc < 5 ? 12 : 0); // Sub sweet spot: 29..40 (~43-82 Hz)
  const scaleOffsets = [0, 3, 5, 7, 10, 12];

  const phrase: Array<{ beat: number; deg: number; dur: number; vel: number }> =
    style === "ukg_2step"
      ? [
          { beat: 0, deg: 0, dur: 1.25, vel: 118 },
          { beat: 1.5, deg: 0, dur: 0.75, vel: 108 },
          { beat: 2.5, deg: 3, dur: 0.75, vel: 112 },
          { beat: 3.5, deg: 4, dur: 0.5, vel: 104 },
        ]
      : style === "ukg_4x4"
        ? [
            { beat: 0, deg: 0, dur: 0.75, vel: 118 },
            { beat: 1.0, deg: 2, dur: 0.5, vel: 108 },
            { beat: 1.75, deg: 3, dur: 0.75, vel: 114 },
            { beat: 2.75, deg: 1, dur: 0.5, vel: 106 },
            { beat: 3.5, deg: 4, dur: 0.5, vel: 110 },
          ]
        : style === "speed_garage"
          ? [
              { beat: 0, deg: 0, dur: 1.5, vel: 122 },
              { beat: 1.5, deg: 3, dur: 1.0, vel: 114 },
              { beat: 2.75, deg: 2, dur: 0.75, vel: 116 },
              { beat: 3.5, deg: 1, dur: 0.5, vel: 110 },
            ]
          : style === "tech_house"
            ? [
                { beat: 0.5, deg: 0, dur: 0.5, vel: 116 },
                { beat: 1.5, deg: 0, dur: 0.45, vel: 112 },
                { beat: 2.25, deg: 1, dur: 0.5, vel: 108 },
                { beat: 3.0, deg: 0, dur: 0.5, vel: 115 },
                { beat: 3.75, deg: 4, dur: 0.25, vel: 102 },
              ]
            : [
                // bassline_niche
                { beat: 0, deg: 0, dur: 0.5, vel: 124 },
                { beat: 0.75, deg: 5, dur: 0.5, vel: 114 },
                { beat: 1.5, deg: 3, dur: 0.5, vel: 118 },
                { beat: 2.0, deg: 0, dur: 0.75, vel: 122 },
                { beat: 3.0, deg: 4, dur: 0.5, vel: 116 },
                { beat: 3.5, deg: 1, dur: 0.5, vel: 110 },
              ];

  const barTranspose = [0, 0, 5, 3]; // i -> i -> iv -> bIII
  const notes: SymbolicNote[] = [];
  let idx = 1;
  for (let bar = 0; bar < loopBars; bar += 1) {
    const barShift = barTranspose[bar % barTranspose.length] ?? 0;
    for (const p of phrase) {
      const pitch = Math.max(28, Math.min(55, root + (scaleOffsets[p.deg] ?? 0) + (bar === 2 ? barShift - 12 : 0)));
      notes.push({
        id: `bs-${idx++}`,
        pitch: pitch < 31 ? pitch + 12 : pitch,
        velocity: p.vel,
        startBeat: bar * 4 + p.beat,
        durationBeats: p.dur,
        channel: 0,
      });
    }
  }
  return sortNotesByStart(notes);
}

function buildLeadPattern(keyStr: string, loopBars: number, style: PresetGrooveId): SymbolicNote[] {
  const { tonicPc } = keyRootPitchClass(keyStr);
  const root = 60 + tonicPc; // C4..B4
  const motif =
    style === "tech_house"
      ? [
          { beat: 1.75, off: 0, dur: 0.25, vel: 84 },
          { beat: 3.25, off: 3, dur: 0.25, vel: 78 },
        ]
      : [
          { beat: 0.75, off: 7, dur: 0.5, vel: 88 },
          { beat: 1.75, off: 10, dur: 0.5, vel: 82 },
          { beat: 2.5, off: 12, dur: 0.5, vel: 92 },
          { beat: 3.5, off: 7, dur: 0.45, vel: 80 },
        ];

  const notes: SymbolicNote[] = [];
  let idx = 1;
  for (let bar = 0; bar < loopBars; bar += 1) {
    if (style === "tech_house" && bar % 2 === 0) continue;
    for (const m of motif) {
      notes.push({
        id: `ld-${idx++}`,
        pitch: Math.min(96, root + m.off + (bar === loopBars - 1 ? 2 : 0)),
        velocity: m.vel,
        startBeat: bar * 4 + m.beat,
        durationBeats: m.dur,
        channel: 2,
      });
    }
  }
  return sortNotesByStart(notes);
}

export function createPresetGroove(presetId: PresetGrooveId, keyOverride?: string): SymbolicLoopState {
  const loopBars = 4;

  if (presetId === "ukg_4x4") {
    const key = keyOverride || "Bb minor";
    return {
      id: "preset-ukg-4x4",
      name: "4x4 Traditional UKG",
      genre: "uk_garage",
      bpm: 134,
      swing: 58,
      key,
      timeSignature: [4, 4],
      loopBars,
      tracks: {
        drums: {
          muted: false,
          solo: false,
          volume: 0.9,
          filterCutoffHz: 18500,
          hits: buildDrumPattern(
            loopBars,
            [
              { voice: "kick", stepInBar: 0, velocity: 124 },
              { voice: "kick", stepInBar: 4, velocity: 118 },
              { voice: "kick", stepInBar: 8, velocity: 122 },
              { voice: "kick", stepInBar: 12, velocity: 118 },
              { voice: "snare", stepInBar: 4, velocity: 112 },
              { voice: "clap", stepInBar: 4, velocity: 96 },
              { voice: "snare", stepInBar: 12, velocity: 115 },
              { voice: "clap", stepInBar: 12, velocity: 100 },
              { voice: "closedHat", stepInBar: 1, velocity: 62 },
              { voice: "openHat", stepInBar: 2, velocity: 92 },
              { voice: "closedHat", stepInBar: 5, velocity: 65 },
              { voice: "openHat", stepInBar: 6, velocity: 94 },
              { voice: "closedHat", stepInBar: 9, velocity: 64 },
              { voice: "openHat", stepInBar: 10, velocity: 92 },
              { voice: "closedHat", stepInBar: 13, velocity: 68 },
              { voice: "openHat", stepInBar: 14, velocity: 96 },
              { voice: "rim", stepInBar: 7, velocity: 78 },
              { voice: "shaker", stepInBar: 3, velocity: 66 },
              { voice: "shaker", stepInBar: 11, velocity: 68 },
            ],
            [
              { voice: "snare", stepInBar: 14, velocity: 86 },
              { voice: "snare", stepInBar: 15, velocity: 104 },
            ]
          ),
        },
        bass: {
          muted: false,
          solo: false,
          volume: 0.86,
          synth: {
            cutoffHz: 520,
            resonance: 4.2,
            glideSec: 0.045,
            drive: 0.28,
            subMix: 0.72,
            attackSec: 0.008,
            releaseSec: 0.14,
          },
          notes: buildClubBassPattern(key, loopBars, "ukg_4x4"),
        },
        chords: {
          muted: false,
          solo: false,
          volume: 0.66,
          synth: {
            voice: "m1_organ",
            cutoffHz: 4800,
            resonance: 1.8,
            detuneCents: 6,
            attackSec: 0.006,
            releaseSec: 0.22,
          },
          notes: buildClubChords(key, loopBars, "ukg_4x4"),
        },
        lead: {
          muted: true,
          solo: false,
          volume: 0.52,
          synth: {
            waveform: "sawtooth",
            cutoffHz: 3200,
            resonance: 3.4,
            envDepthHz: 2400,
            lfoRateHz: 4.5,
            lfoDepth: 0.18,
            attackSec: 0.01,
            releaseSec: 0.2,
          },
          notes: buildLeadPattern(key, loopBars, "ukg_4x4"),
        },
      },
      fx: {
        masterFilterType: "lowpass",
        masterFilterHz: 19500,
        masterResonance: 1.0,
        delaySend: 0.22,
        delayFeedback: 0.34,
        delayDivision: "3/16",
        reverbSend: 0.18,
        reverbDecaySec: 1.6,
        masterVolume: 0.88,
      },
    };
  }

  if (presetId === "speed_garage") {
    const key = keyOverride || "A minor";
    return {
      id: "preset-speed-garage",
      name: "Speed Garage Warper",
      genre: "speed_garage",
      bpm: 136,
      swing: 58,
      key,
      timeSignature: [4, 4],
      loopBars,
      tracks: {
        drums: {
          muted: false,
          solo: false,
          volume: 0.92,
          filterCutoffHz: 19000,
          hits: buildDrumPattern(
            loopBars,
            [
              { voice: "kick", stepInBar: 0, velocity: 127 },
              { voice: "kick", stepInBar: 4, velocity: 120 },
              { voice: "kick", stepInBar: 8, velocity: 125 },
              { voice: "kick", stepInBar: 12, velocity: 120 },
              { voice: "clap", stepInBar: 4, velocity: 112 },
              { voice: "snare", stepInBar: 12, velocity: 118 },
              { voice: "openHat", stepInBar: 2, velocity: 96 },
              { voice: "openHat", stepInBar: 6, velocity: 98 },
              { voice: "openHat", stepInBar: 10, velocity: 96 },
              { voice: "openHat", stepInBar: 14, velocity: 100 },
              { voice: "closedHat", stepInBar: 3, velocity: 72 },
              { voice: "closedHat", stepInBar: 7, velocity: 76 },
              { voice: "closedHat", stepInBar: 11, velocity: 72 },
              { voice: "rim", stepInBar: 15, velocity: 84 },
            ],
            [{ voice: "kick", stepInBar: 14, velocity: 106 }]
          ),
        },
        bass: {
          muted: false,
          solo: false,
          volume: 0.9,
          synth: {
            cutoffHz: 680,
            resonance: 7.5,
            glideSec: 0.08,
            drive: 0.55,
            subMix: 0.78,
            attackSec: 0.012,
            releaseSec: 0.18,
          },
          notes: buildClubBassPattern(key, loopBars, "speed_garage"),
        },
        chords: {
          muted: false,
          solo: false,
          volume: 0.62,
          synth: {
            voice: "dub_chord",
            cutoffHz: 2800,
            resonance: 3.5,
            detuneCents: 10,
            attackSec: 0.008,
            releaseSec: 0.3,
          },
          notes: buildClubChords(key, loopBars, "speed_garage"),
        },
        lead: {
          muted: false,
          solo: false,
          volume: 0.45,
          synth: {
            waveform: "square",
            cutoffHz: 2600,
            resonance: 4.5,
            envDepthHz: 2800,
            lfoRateHz: 6.0,
            lfoDepth: 0.25,
            attackSec: 0.008,
            releaseSec: 0.18,
          },
          notes: buildLeadPattern(key, loopBars, "speed_garage"),
        },
      },
      fx: {
        masterFilterType: "lowpass",
        masterFilterHz: 19500,
        masterResonance: 1.2,
        delaySend: 0.3,
        delayFeedback: 0.42,
        delayDivision: "3/16",
        reverbSend: 0.22,
        reverbDecaySec: 2.0,
        masterVolume: 0.88,
      },
    };
  }

  if (presetId === "tech_house") {
    const key = keyOverride || "C minor";
    return {
      id: "preset-tech-house",
      name: "128 BPM Tech House",
      genre: "tech_house",
      bpm: 128,
      swing: 52,
      key,
      timeSignature: [4, 4],
      loopBars,
      tracks: {
        drums: {
          muted: false,
          solo: false,
          volume: 0.92,
          filterCutoffHz: 19500,
          hits: buildDrumPattern(
            loopBars,
            [
              { voice: "kick", stepInBar: 0, velocity: 126 },
              { voice: "kick", stepInBar: 4, velocity: 124 },
              { voice: "kick", stepInBar: 8, velocity: 126 },
              { voice: "kick", stepInBar: 12, velocity: 124 },
              { voice: "clap", stepInBar: 4, velocity: 108 },
              { voice: "clap", stepInBar: 12, velocity: 112 },
              { voice: "openHat", stepInBar: 2, velocity: 92 },
              { voice: "openHat", stepInBar: 6, velocity: 92 },
              { voice: "openHat", stepInBar: 10, velocity: 94 },
              { voice: "openHat", stepInBar: 14, velocity: 96 },
              { voice: "closedHat", stepInBar: 1, velocity: 54 },
              { voice: "closedHat", stepInBar: 5, velocity: 58 },
              { voice: "closedHat", stepInBar: 9, velocity: 54 },
              { voice: "closedHat", stepInBar: 13, velocity: 60 },
              { voice: "shaker", stepInBar: 3, velocity: 62 },
              { voice: "shaker", stepInBar: 7, velocity: 66 },
              { voice: "shaker", stepInBar: 11, velocity: 62 },
              { voice: "shaker", stepInBar: 15, velocity: 70 },
              { voice: "rim", stepInBar: 6, velocity: 74 },
              { voice: "rim", stepInBar: 11, velocity: 78 },
            ],
            [{ voice: "clap", stepInBar: 15, velocity: 82 }]
          ),
        },
        bass: {
          muted: false,
          solo: false,
          volume: 0.88,
          synth: {
            cutoffHz: 360,
            resonance: 2.4,
            glideSec: 0.03,
            drive: 0.22,
            subMix: 0.85,
            attackSec: 0.005,
            releaseSec: 0.12,
          },
          notes: buildClubBassPattern(key, loopBars, "tech_house"),
        },
        chords: {
          muted: false,
          solo: false,
          volume: 0.56,
          synth: {
            voice: "ep_stab",
            cutoffHz: 3400,
            resonance: 2.2,
            detuneCents: 5,
            attackSec: 0.006,
            releaseSec: 0.16,
          },
          notes: buildClubChords(key, loopBars, "tech_house"),
        },
        lead: {
          muted: false,
          solo: false,
          volume: 0.48,
          synth: {
            waveform: "triangle",
            cutoffHz: 2400,
            resonance: 2.6,
            envDepthHz: 1800,
            lfoRateHz: 3.0,
            lfoDepth: 0.12,
            attackSec: 0.006,
            releaseSec: 0.14,
          },
          notes: buildLeadPattern(key, loopBars, "tech_house"),
        },
      },
      fx: {
        masterFilterType: "lowpass",
        masterFilterHz: 19500,
        masterResonance: 1.0,
        delaySend: 0.2,
        delayFeedback: 0.3,
        delayDivision: "3/16",
        reverbSend: 0.14,
        reverbDecaySec: 1.3,
        masterVolume: 0.88,
      },
    };
  }

  if (presetId === "bassline_niche") {
    const key = keyOverride || "G minor";
    return {
      id: "preset-bassline-niche",
      name: "UK Bassline (138 BPM)",
      genre: "bassline",
      bpm: 138,
      swing: 55,
      key,
      timeSignature: [4, 4],
      loopBars,
      tracks: {
        drums: {
          muted: false,
          solo: false,
          volume: 0.92,
          filterCutoffHz: 19500,
          hits: buildDrumPattern(
            loopBars,
            [
              { voice: "kick", stepInBar: 0, velocity: 127 },
              { voice: "kick", stepInBar: 4, velocity: 122 },
              { voice: "kick", stepInBar: 8, velocity: 126 },
              { voice: "kick", stepInBar: 12, velocity: 122 },
              { voice: "snare", stepInBar: 4, velocity: 118 },
              { voice: "clap", stepInBar: 4, velocity: 108 },
              { voice: "snare", stepInBar: 12, velocity: 122 },
              { voice: "clap", stepInBar: 12, velocity: 112 },
              { voice: "closedHat", stepInBar: 2, velocity: 94 },
              { voice: "closedHat", stepInBar: 6, velocity: 94 },
              { voice: "closedHat", stepInBar: 10, velocity: 94 },
              { voice: "openHat", stepInBar: 14, velocity: 102 },
              { voice: "shaker", stepInBar: 1, velocity: 68 },
              { voice: "shaker", stepInBar: 9, velocity: 68 },
            ],
            [
              { voice: "snare", stepInBar: 13, velocity: 82 },
              { voice: "snare", stepInBar: 15, velocity: 114 },
            ]
          ),
        },
        bass: {
          muted: false,
          solo: false,
          volume: 0.92,
          synth: {
            cutoffHz: 840,
            resonance: 8.8,
            glideSec: 0.06,
            drive: 0.65,
            subMix: 0.72,
            attackSec: 0.005,
            releaseSec: 0.14,
          },
          notes: buildClubBassPattern(key, loopBars, "bassline_niche"),
        },
        chords: {
          muted: false,
          solo: false,
          volume: 0.62,
          synth: {
            voice: "m1_organ",
            cutoffHz: 5600,
            resonance: 2.0,
            detuneCents: 8,
            attackSec: 0.005,
            releaseSec: 0.2,
          },
          notes: buildClubChords(key, loopBars, "bassline_niche"),
        },
        lead: {
          muted: false,
          solo: false,
          volume: 0.5,
          synth: {
            waveform: "square",
            cutoffHz: 3800,
            resonance: 4.0,
            envDepthHz: 3200,
            lfoRateHz: 7.0,
            lfoDepth: 0.22,
            attackSec: 0.006,
            releaseSec: 0.16,
          },
          notes: buildLeadPattern(key, loopBars, "bassline_niche"),
        },
      },
      fx: {
        masterFilterType: "lowpass",
        masterFilterHz: 19500,
        masterResonance: 1.0,
        delaySend: 0.24,
        delayFeedback: 0.35,
        delayDivision: "3/16",
        reverbSend: 0.16,
        reverbDecaySec: 1.4,
        masterVolume: 0.88,
      },
    };
  }

  // Default: ukg_2step ("2-Step Garage" — 132 BPM, 60% swing, F minor)
  const key = keyOverride || "F minor";
  return {
    id: "preset-ukg-2step",
    name: "2-Step UK Garage",
    genre: "uk_garage",
    bpm: 132,
    swing: 60,
    key,
    timeSignature: [4, 4],
    loopBars,
    tracks: {
      drums: {
        muted: false,
        solo: false,
        volume: 0.9,
        filterCutoffHz: 18500,
        hits: buildDrumPattern(
          loopBars,
          [
            // Classic 2-step skippy kick placement (steps 0 and 10)
            { voice: "kick", stepInBar: 0, velocity: 126 },
            { voice: "kick", stepInBar: 10, velocity: 118 },
            { voice: "snare", stepInBar: 4, velocity: 116 },
            { voice: "clap", stepInBar: 4, velocity: 92 },
            { voice: "snare", stepInBar: 12, velocity: 120 },
            { voice: "snare", stepInBar: 15, velocity: 74 }, // ghost snare
            { voice: "closedHat", stepInBar: 2, velocity: 88 },
            { voice: "closedHat", stepInBar: 3, velocity: 62 },
            { voice: "openHat", stepInBar: 6, velocity: 92 },
            { voice: "closedHat", stepInBar: 8, velocity: 78 },
            { voice: "closedHat", stepInBar: 9, velocity: 60 },
            { voice: "openHat", stepInBar: 14, velocity: 94 },
            { voice: "rim", stepInBar: 7, velocity: 84 },
            { voice: "shaker", stepInBar: 1, velocity: 58 },
            { voice: "shaker", stepInBar: 5, velocity: 64 },
            { voice: "shaker", stepInBar: 11, velocity: 66 },
            { voice: "shaker", stepInBar: 13, velocity: 62 },
          ],
          [
            { voice: "kick", stepInBar: 14, velocity: 98 },
            { voice: "rim", stepInBar: 15, velocity: 92 },
          ]
        ),
      },
      bass: {
        muted: false,
        solo: false,
        volume: 0.88,
        synth: {
          cutoffHz: 460,
          resonance: 4.6,
          glideSec: 0.055,
          drive: 0.34,
          subMix: 0.78,
          attackSec: 0.008,
          releaseSec: 0.16,
        },
        notes: buildClubBassPattern(key, loopBars, "ukg_2step"),
      },
      chords: {
        muted: false,
        solo: false,
        volume: 0.68,
        synth: {
          voice: "m1_organ",
          cutoffHz: 4400,
          resonance: 1.6,
          detuneCents: 6,
          attackSec: 0.006,
          releaseSec: 0.24,
        },
        notes: buildClubChords(key, loopBars, "ukg_2step"),
      },
      lead: {
        muted: false,
        solo: false,
        volume: 0.5,
        synth: {
          waveform: "sawtooth",
          cutoffHz: 3000,
          resonance: 3.2,
          envDepthHz: 2200,
          lfoRateHz: 4.0,
          lfoDepth: 0.16,
          attackSec: 0.01,
          releaseSec: 0.22,
        },
        notes: buildLeadPattern(key, loopBars, "ukg_2step"),
      },
    },
    fx: {
      masterFilterType: "lowpass",
      masterFilterHz: 19500,
      masterResonance: 1.0,
      delaySend: 0.24,
      delayFeedback: 0.36,
      delayDivision: "3/16",
      reverbSend: 0.2,
      reverbDecaySec: 1.7,
      masterVolume: 0.88,
    },
  };
}

/**
 * Compact token-efficient symbolic serializer for Gemini voice-director prompts
 * (follows `gemjam` `symbolic-midi-and-theory` `formatClipCompact` convention).
 */
export function formatLoopStateCompact(state: SymbolicLoopState): string {
  const formatNotes = (notes: SymbolicNote[]): string =>
    sortNotesByStart(notes)
      .slice(0, 32)
      .map((n) => `${pitchLabel(n.pitch, state.key)}@${n.startBeat}:${n.durationBeats}v${n.velocity}`)
      .join(",");

  const drumBar0 = state.tracks.drums.hits
    .filter((h) => h.step < 16)
    .map((h) => `${h.voice}@${h.step}`)
    .join(",");

  return JSON.stringify({
    name: state.name,
    genre: state.genre,
    bpm: state.bpm,
    swing: state.swing,
    key: state.key,
    loopBars: state.loopBars,
    fx: state.fx,
    tracks: {
      drums: {
        muted: state.tracks.drums.muted,
        solo: state.tracks.drums.solo,
        bar0: drumBar0,
      },
      bass: {
        muted: state.tracks.bass.muted,
        solo: state.tracks.bass.solo,
        synth: state.tracks.bass.synth,
        notes: formatNotes(state.tracks.bass.notes),
      },
      chords: {
        muted: state.tracks.chords.muted,
        solo: state.tracks.chords.solo,
        synth: state.tracks.chords.synth,
        notes: formatNotes(state.tracks.chords.notes),
      },
      lead: {
        muted: state.tracks.lead.muted,
        solo: state.tracks.lead.solo,
        synth: state.tracks.lead.synth,
        notes: formatNotes(state.tracks.lead.notes),
      },
    },
  });
}
