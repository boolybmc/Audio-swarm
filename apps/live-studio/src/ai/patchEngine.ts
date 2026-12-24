import { z } from "zod";
import {
  DRUM_VOICES,
  buildClubBassPattern,
  cloneLoopState,
  createPresetGroove,
  formatLoopStateCompact,
  type PresetGrooveId,
  type SymbolicLoopState,
} from "../state/loopState";
import {
  detectKey,
  parseKeySignature,
  sortNotesByStart,
  transposeNotesToKey,
  type SymbolicNote,
} from "../theory/musicTheory";

export const GEMINI_INTERACTIONS_URL =
  "https://generativelanguage.googleapis.com/v1beta/interactions";
export const GEMINI_API_REVISION = "2026-05-20";

export type LiveDirectorModel = "gemini-3.5-flash-lite" | "gemini-4-neon";

export const DrumHitPatchSchema = z.object({
  id: z.string().min(1).optional(),
  voice: z.enum(DRUM_VOICES),
  step: z.number().int().min(0).max(127),
  velocity: z.number().int().min(1).max(127).default(105),
});

export const SymbolicNotePatchSchema = z.object({
  id: z.string().min(1).optional(),
  pitch: z.number().int().min(0).max(127),
  velocity: z.number().int().min(1).max(127).default(96),
  startBeat: z.number().finite().min(0).max(32),
  durationBeats: z.number().finite().gt(0).max(16),
});

export const LiveLoopPatchSchema = z
  .object({
    summary: z.string().min(1).max(140),
    apply_timing: z.enum(["immediate", "next_bar", "loop_boundary"]).optional(),
    set_bpm: z.number().min(90).max(160).optional(),
    set_swing: z.number().min(50).max(72).optional(),
    set_key: z.string().min(1).max(24).optional(),
    set_loop_bars: z.number().int().min(1).max(8).optional(),
    load_preset_groove: z
      .enum(["ukg_2step", "ukg_4x4", "speed_garage", "tech_house", "bassline_niche"])
      .optional(),
    mute_tracks: z
      .object({
        drums: z.boolean().optional(),
        bass: z.boolean().optional(),
        chords: z.boolean().optional(),
        lead: z.boolean().optional(),
      })
      .optional(),
    solo_tracks: z
      .object({
        drums: z.boolean().optional(),
        bass: z.boolean().optional(),
        chords: z.boolean().optional(),
        lead: z.boolean().optional(),
      })
      .optional(),
    tweak_synth_param: z
      .object({
        drums_filter_hz: z.number().min(200).max(20000).optional(),
        drums_volume: z.number().min(0).max(1).optional(),
        bass_cutoff_hz: z.number().min(80).max(4000).optional(),
        bass_resonance: z.number().min(0.5).max(16).optional(),
        bass_glide_sec: z.number().min(0).max(0.25).optional(),
        bass_drive: z.number().min(0).max(1).optional(),
        bass_sub_mix: z.number().min(0).max(1).optional(),
        bass_volume: z.number().min(0).max(1).optional(),
        chords_voice: z.enum(["m1_organ", "ep_stab", "dub_chord"]).optional(),
        chords_cutoff_hz: z.number().min(300).max(16000).optional(),
        chords_resonance: z.number().min(0.5).max(10).optional(),
        chords_volume: z.number().min(0).max(1).optional(),
        lead_waveform: z.enum(["sawtooth", "square", "triangle"]).optional(),
        lead_cutoff_hz: z.number().min(300).max(18000).optional(),
        lead_resonance: z.number().min(0.5).max(14).optional(),
        lead_env_depth_hz: z.number().min(0).max(6000).optional(),
        lead_volume: z.number().min(0).max(1).optional(),
      })
      .optional(),
    set_fx: z
      .object({
        masterFilterType: z.enum(["lowpass", "highpass"]).optional(),
        masterFilterHz: z.number().min(80).max(20000).optional(),
        masterResonance: z.number().min(0.5).max(12).optional(),
        delaySend: z.number().min(0).max(0.75).optional(),
        delayFeedback: z.number().min(0).max(0.75).optional(),
        delayDivision: z.enum(["3/16", "1/8", "1/4"]).optional(),
        reverbSend: z.number().min(0).max(0.75).optional(),
        reverbDecaySec: z.number().min(0.4).max(4.0).optional(),
        masterVolume: z.number().min(0).max(1).optional(),
      })
      .optional(),
    update_track_pattern: z
      .object({
        drums: z.array(DrumHitPatchSchema).max(256).optional(),
        bass: z.array(SymbolicNotePatchSchema).max(256).optional(),
        chords: z.array(SymbolicNotePatchSchema).max(512).optional(),
        lead: z.array(SymbolicNotePatchSchema).max(256).optional(),
      })
      .optional(),
  })
  .strict();

export type LiveLoopPatch = z.infer<typeof LiveLoopPatchSchema>;

export const LIVE_LOOP_PATCH_JSON_SCHEMA = {
  type: "object",
  additionalProperties: false,
  required: ["summary"],
  properties: {
    summary: { type: "string" },
    apply_timing: { type: "string", enum: ["immediate", "next_bar", "loop_boundary"] },
    set_bpm: { type: "number", minimum: 90, maximum: 160 },
    set_swing: { type: "number", minimum: 50, maximum: 72 },
    set_key: { type: "string" },
    set_loop_bars: { type: "integer", minimum: 1, maximum: 8 },
    load_preset_groove: {
      type: "string",
      enum: ["ukg_2step", "ukg_4x4", "speed_garage", "tech_house", "bassline_niche"],
    },
    mute_tracks: {
      type: "object",
      additionalProperties: false,
      properties: {
        drums: { type: "boolean" },
        bass: { type: "boolean" },
        chords: { type: "boolean" },
        lead: { type: "boolean" },
      },
    },
    solo_tracks: {
      type: "object",
      additionalProperties: false,
      properties: {
        drums: { type: "boolean" },
        bass: { type: "boolean" },
        chords: { type: "boolean" },
        lead: { type: "boolean" },
      },
    },
    tweak_synth_param: {
      type: "object",
      additionalProperties: false,
      properties: {
        drums_filter_hz: { type: "number", minimum: 200, maximum: 20000 },
        drums_volume: { type: "number", minimum: 0, maximum: 1 },
        bass_cutoff_hz: { type: "number", minimum: 80, maximum: 4000 },
        bass_resonance: { type: "number", minimum: 0.5, maximum: 16 },
        bass_glide_sec: { type: "number", minimum: 0, maximum: 0.25 },
        bass_drive: { type: "number", minimum: 0, maximum: 1 },
        bass_sub_mix: { type: "number", minimum: 0, maximum: 1 },
        bass_volume: { type: "number", minimum: 0, maximum: 1 },
        chords_voice: { type: "string", enum: ["m1_organ", "ep_stab", "dub_chord"] },
        chords_cutoff_hz: { type: "number", minimum: 300, maximum: 16000 },
        chords_resonance: { type: "number", minimum: 0.5, maximum: 10 },
        chords_volume: { type: "number", minimum: 0, maximum: 1 },
        lead_waveform: { type: "string", enum: ["sawtooth", "square", "triangle"] },
        lead_cutoff_hz: { type: "number", minimum: 300, maximum: 18000 },
        lead_resonance: { type: "number", minimum: 0.5, maximum: 14 },
        lead_env_depth_hz: { type: "number", minimum: 0, maximum: 6000 },
        lead_volume: { type: "number", minimum: 0, maximum: 1 },
      },
    },
    set_fx: {
      type: "object",
      additionalProperties: false,
      properties: {
        masterFilterType: { type: "string", enum: ["lowpass", "highpass"] },
        masterFilterHz: { type: "number", minimum: 80, maximum: 20000 },
        masterResonance: { type: "number", minimum: 0.5, maximum: 12 },
        delaySend: { type: "number", minimum: 0, maximum: 0.75 },
        delayFeedback: { type: "number", minimum: 0, maximum: 0.75 },
        delayDivision: { type: "string", enum: ["3/16", "1/8", "1/4"] },
        reverbSend: { type: "number", minimum: 0, maximum: 0.75 },
        reverbDecaySec: { type: "number", minimum: 0.4, maximum: 4.0 },
        masterVolume: { type: "number", minimum: 0, maximum: 1 },
      },
    },
    update_track_pattern: {
      type: "object",
      additionalProperties: false,
      properties: {
        drums: {
          type: "array",
          items: {
            type: "object",
            additionalProperties: false,
            required: ["voice", "step", "velocity"],
            properties: {
              id: { type: "string" },
              voice: { type: "string", enum: [...DRUM_VOICES] },
              step: { type: "integer", minimum: 0, maximum: 127 },
              velocity: { type: "integer", minimum: 1, maximum: 127 },
            },
          },
        },
        bass: {
          type: "array",
          items: {
            type: "object",
            additionalProperties: false,
            required: ["pitch", "velocity", "startBeat", "durationBeats"],
            properties: {
              id: { type: "string" },
              pitch: { type: "integer", minimum: 0, maximum: 127 },
              velocity: { type: "integer", minimum: 1, maximum: 127 },
              startBeat: { type: "number", minimum: 0, maximum: 32 },
              durationBeats: { type: "number", minimum: 0.05, maximum: 16 },
            },
          },
        },
        chords: {
          type: "array",
          items: {
            type: "object",
            additionalProperties: false,
            required: ["pitch", "velocity", "startBeat", "durationBeats"],
            properties: {
              id: { type: "string" },
              pitch: { type: "integer", minimum: 0, maximum: 127 },
              velocity: { type: "integer", minimum: 1, maximum: 127 },
              startBeat: { type: "number", minimum: 0, maximum: 32 },
              durationBeats: { type: "number", minimum: 0.05, maximum: 16 },
            },
          },
        },
        lead: {
          type: "array",
          items: {
            type: "object",
            additionalProperties: false,
            required: ["pitch", "velocity", "startBeat", "durationBeats"],
            properties: {
              id: { type: "string" },
              pitch: { type: "integer", minimum: 0, maximum: 127 },
              velocity: { type: "integer", minimum: 1, maximum: 127 },
              startBeat: { type: "number", minimum: 0, maximum: 32 },
              durationBeats: { type: "number", minimum: 0.05, maximum: 16 },
            },
          },
        },
      },
    },
  },
} as const;

export interface PatchApplicationResult {
  nextState: SymbolicLoopState;
  isStructural: boolean;
  timing: "immediate" | "next_bar" | "loop_boundary";
  hudSummary: string;
}

export function isStructuralPatch(patch: LiveLoopPatch): boolean {
  return Boolean(
    patch.load_preset_groove ||
      patch.update_track_pattern ||
      patch.set_key ||
      patch.set_loop_bars !== undefined
  );
}

/**
 * Pure immutable partial-state patch applier:
 * Modifies ONLY the fields/tracks explicitly requested in `patch` so untouched
 * tracks continue grooving cleanly.
 */
export function applyLiveLoopPatch(
  currentState: SymbolicLoopState,
  rawPatch: LiveLoopPatch
): PatchApplicationResult {
  const patch = LiveLoopPatchSchema.parse(rawPatch);
  let next = patch.load_preset_groove
    ? createPresetGroove(patch.load_preset_groove, patch.set_key)
    : cloneLoopState(currentState);

  if (patch.set_bpm !== undefined) {
    next.bpm = Math.round(Math.max(90, Math.min(160, patch.set_bpm)));
  }
  if (patch.set_swing !== undefined) {
    next.swing = Math.round(Math.max(50, Math.min(72, patch.set_swing)));
  }
  if (patch.set_loop_bars !== undefined) {
    next.loopBars = Math.max(1, Math.min(8, Math.round(patch.set_loop_bars)));
  }

  // Key transposition applies to melodic tracks ONLY when a preset wasn't freshly built in that key
  // and explicit replacement notes aren't provided for a track
  if (patch.set_key && !patch.load_preset_groove) {
    const prevKey = next.key;
    next.key = patch.set_key.trim();
    if (parseKeySignature(prevKey) !== parseKeySignature(next.key)) {
      if (!patch.update_track_pattern?.bass) {
        next.tracks.bass.notes = transposeNotesToKey(next.tracks.bass.notes, prevKey, next.key);
      }
      if (!patch.update_track_pattern?.chords) {
        next.tracks.chords.notes = transposeNotesToKey(next.tracks.chords.notes, prevKey, next.key);
      }
      if (!patch.update_track_pattern?.lead) {
        next.tracks.lead.notes = transposeNotesToKey(next.tracks.lead.notes, prevKey, next.key);
      }
    }
  }

  if (patch.mute_tracks) {
    if (patch.mute_tracks.drums !== undefined) next.tracks.drums.muted = patch.mute_tracks.drums;
    if (patch.mute_tracks.bass !== undefined) next.tracks.bass.muted = patch.mute_tracks.bass;
    if (patch.mute_tracks.chords !== undefined) next.tracks.chords.muted = patch.mute_tracks.chords;
    if (patch.mute_tracks.lead !== undefined) next.tracks.lead.muted = patch.mute_tracks.lead;
  }

  if (patch.solo_tracks) {
    if (patch.solo_tracks.drums !== undefined) next.tracks.drums.solo = patch.solo_tracks.drums;
    if (patch.solo_tracks.bass !== undefined) next.tracks.bass.solo = patch.solo_tracks.bass;
    if (patch.solo_tracks.chords !== undefined) next.tracks.chords.solo = patch.solo_tracks.chords;
    if (patch.solo_tracks.lead !== undefined) next.tracks.lead.solo = patch.solo_tracks.lead;
  }

  if (patch.tweak_synth_param) {
    const t = patch.tweak_synth_param;
    if (t.drums_filter_hz !== undefined) next.tracks.drums.filterCutoffHz = t.drums_filter_hz;
    if (t.drums_volume !== undefined) next.tracks.drums.volume = t.drums_volume;
    if (t.bass_cutoff_hz !== undefined) next.tracks.bass.synth.cutoffHz = t.bass_cutoff_hz;
    if (t.bass_resonance !== undefined) next.tracks.bass.synth.resonance = t.bass_resonance;
    if (t.bass_glide_sec !== undefined) next.tracks.bass.synth.glideSec = t.bass_glide_sec;
    if (t.bass_drive !== undefined) next.tracks.bass.synth.drive = t.bass_drive;
    if (t.bass_sub_mix !== undefined) next.tracks.bass.synth.subMix = t.bass_sub_mix;
    if (t.bass_volume !== undefined) next.tracks.bass.volume = t.bass_volume;
    if (t.chords_voice !== undefined) next.tracks.chords.synth.voice = t.chords_voice;
    if (t.chords_cutoff_hz !== undefined) next.tracks.chords.synth.cutoffHz = t.chords_cutoff_hz;
    if (t.chords_resonance !== undefined) next.tracks.chords.synth.resonance = t.chords_resonance;
    if (t.chords_volume !== undefined) next.tracks.chords.volume = t.chords_volume;
    if (t.lead_waveform !== undefined) next.tracks.lead.synth.waveform = t.lead_waveform;
    if (t.lead_cutoff_hz !== undefined) next.tracks.lead.synth.cutoffHz = t.lead_cutoff_hz;
    if (t.lead_resonance !== undefined) next.tracks.lead.synth.resonance = t.lead_resonance;
    if (t.lead_env_depth_hz !== undefined) next.tracks.lead.synth.envDepthHz = t.lead_env_depth_hz;
    if (t.lead_volume !== undefined) next.tracks.lead.volume = t.lead_volume;
  }

  if (patch.set_fx) {
    next.fx = { ...next.fx, ...patch.set_fx };
  }

  if (patch.update_track_pattern) {
    const up = patch.update_track_pattern;
    const maxSteps = next.loopBars * 16;
    const maxBeats = next.loopBars * 4;

    if (up.drums) {
      next.tracks.drums.hits = up.drums.map((h, i) => ({
        id: h.id || `d-p-${i + 1}`,
        voice: h.voice,
        step: h.step % maxSteps,
        velocity: h.velocity,
      }));
    }
    const normalizeNotes = (
      arr: Array<{ id?: string; pitch: number; velocity: number; startBeat: number; durationBeats: number }>,
      prefix: string,
      channel: number
    ): SymbolicNote[] =>
      sortNotesByStart(
        arr.map((n, i) => ({
          id: n.id || `${prefix}-p-${i + 1}`,
          pitch: n.pitch,
          velocity: n.velocity,
          startBeat: Number((n.startBeat % maxBeats).toFixed(4)),
          durationBeats: Math.max(0.125, Math.min(maxBeats, n.durationBeats)),
          channel,
        }))
      );

    if (up.bass) {
      next.tracks.bass.notes = normalizeNotes(up.bass, "bs", 0);
      next.tracks.bass.muted = false;
    }
    if (up.chords) {
      next.tracks.chords.notes = normalizeNotes(up.chords, "ch", 1);
      next.tracks.chords.muted = false;
    }
    if (up.lead) {
      next.tracks.lead.notes = normalizeNotes(up.lead, "ld", 2);
      next.tracks.lead.muted = false;
    }

    // gemjam symbolic-midi-and-theory rule: backfill detected key if omitted
    if (!patch.set_key && (up.chords || up.bass)) {
      const detected = detectKey([...next.tracks.chords.notes, ...next.tracks.bass.notes]);
      if (detected && !next.key) {
        next.key = detected;
      }
    }
  }

  const structural = isStructuralPatch(patch);
  const timing = patch.apply_timing ?? (structural ? "loop_boundary" : "immediate");

  return {
    nextState: next,
    isStructural: structural,
    timing,
    hudSummary: patch.summary,
  };
}

function extractKeyFromText(text: string): string | undefined {
  const match = /\b(?:in\s+)?([A-Ga-g](?:#|b)?)\s*(minor|min|m|major|maj)\b/i.exec(text);
  if (!match || !match[1] || !match[2]) return undefined;
  const note = match[1][0]!.toUpperCase() + (match[1][1] ?? "");
  const isMin = match[2].toLowerCase().startsWith("m") && !match[2].toLowerCase().startsWith("maj");
  return `${note} ${isMin ? "minor" : "major"}`;
}

/**
 * Deterministic offline groove director: resolves common club studio voice/text
 * commands instantaneously with zero network or API key required.
 */
export function parseOfflineDirectorCommand(
  rawCommand: string,
  currentState: SymbolicLoopState
): LiveLoopPatch | null {
  const text = rawCommand.trim();
  if (!text) return null;
  const lower = text.toLowerCase();

  const patch: LiveLoopPatch = { summary: "" };
  const parts: string[] = [];

  // 1. Preset groove commands
  let preset: PresetGrooveId | undefined;
  if (/\b4\s*x\s*4\b|\btraditional\s+ukg\b|\bfour\s+by\s+four\b/.test(lower)) {
    preset = "ukg_4x4";
    parts.push("4x4 Traditional UKG");
  } else if (/\b2[\s-]*step\b|\btwo[\s-]*step\b|\b2\s*step\s*garage\b/.test(lower)) {
    preset = "ukg_2step";
    parts.push("2-Step UKG");
  } else if (/\bspeed\s*garage\b/.test(lower)) {
    preset = "speed_garage";
    parts.push("Speed Garage");
  } else if (/\btech\s*house\b/.test(lower)) {
    preset = "tech_house";
    parts.push("Tech House");
  } else if (/\bbassline\b|\bniche\b/.test(lower) && !/\b(reese|sub|add|mute|drop)\b/.test(lower)) {
    preset = "bassline_niche";
    parts.push("UK Bassline");
  }
  if (preset) {
    patch.load_preset_groove = preset;
  }

  // 2. Explicit BPM
  const bpmMatch = /\b(\d{2,3})\s*bpm\b|\bbpm\s*(?:to\s*)?(\d{2,3})\b|\btempo\s*(?:to\s*)?(\d{2,3})\b/i.exec(
    lower
  );
  if (bpmMatch) {
    const rawBpm = Number.parseInt(bpmMatch[1] || bpmMatch[2] || bpmMatch[3] || "", 10);
    if (Number.isFinite(rawBpm)) {
      patch.set_bpm = Math.max(90, Math.min(160, rawBpm));
      parts.push(`${patch.set_bpm} BPM`);
    }
  } else if (/\bfaster\b|\bspeed\s*up\b/.test(lower)) {
    patch.set_bpm = Math.min(160, currentState.bpm + 4);
    parts.push(`${patch.set_bpm} BPM`);
  } else if (/\bslower\b|\bslow\s*down\b/.test(lower)) {
    patch.set_bpm = Math.max(90, currentState.bpm - 4);
    parts.push(`${patch.set_bpm} BPM`);
  }

  // 3. Swing %
  const swingMatch = /\bswing\s*(?:to\s*)?(\d{2})\s*%?/i.exec(lower);
  if (swingMatch && swingMatch[1]) {
    patch.set_swing = Math.max(50, Math.min(72, Number.parseInt(swingMatch[1], 10)));
    parts.push(`Swing ${patch.set_swing}%`);
  } else if (/\bmore\s+swing\b|\bswingier\b|\bshuffle\b/.test(lower)) {
    patch.set_swing = Math.min(68, currentState.swing + 4);
    parts.push(`Swing ${patch.set_swing}%`);
  } else if (/\bstraight\b|\bless\s+swing\b/.test(lower)) {
    patch.set_swing = 50;
    parts.push("Straight 50%");
  }

  // 4. Key
  const parsedKey = extractKeyFromText(text);
  if (parsedKey) {
    patch.set_key = parsedKey;
    parts.push(parsedKey);
  }

  // 5. Reese / Sub Bass injection
  if (/\breese\b|\bsub\s*bass\b|\bwarp\s*bass\b/.test(lower) && !preset) {
    const targetKey = parsedKey || currentState.key;
    patch.update_track_pattern = {
      ...(patch.update_track_pattern ?? {}),
      bass: buildClubBassPattern(targetKey, currentState.loopBars, "speed_garage"),
    };
    patch.tweak_synth_param = {
      ...(patch.tweak_synth_param ?? {}),
      bass_cutoff_hz: 620,
      bass_resonance: 6.4,
      bass_glide_sec: 0.075,
      bass_drive: 0.52,
    };
    parts.push(`+UKG Reese Bass (${targetKey})`);
  }

  // 6. Organ / Dub chords voice switch
  if (/\bm1\s*organ\b|\borgan\s*chords?\b/.test(lower)) {
    patch.tweak_synth_param = { ...(patch.tweak_synth_param ?? {}), chords_voice: "m1_organ" };
    patch.mute_tracks = { ...(patch.mute_tracks ?? {}), chords: false };
    parts.push("M1 Organ Chords");
  } else if (/\bdub\s*chords?\b|\bdub\s*stabs?\b/.test(lower)) {
    patch.tweak_synth_param = { ...(patch.tweak_synth_param ?? {}), chords_voice: "dub_chord" };
    patch.set_fx = { ...(patch.set_fx ?? {}), delaySend: 0.42 };
    parts.push("Dub Chord Stabs");
  }

  // 7. Track mute / unmute / drop / solo
  const trackKeywords: Array<["drums" | "bass" | "chords" | "lead", RegExp]> = [
    ["drums", /\b(drums?|beats?|kick|percussion)\b/],
    ["bass", /\b(bass|sub|low\s*end)\b/],
    ["chords", /\b(chords?|organ|stabs?)\b/],
    ["lead", /\b(lead|arp|melody|synth)\b/],
  ];
  for (const [trackId, re] of trackKeywords) {
    if (!re.test(lower)) continue;
    if (/\b(mute|cut|drop|kill|remove|silence)\b/.test(lower)) {
      patch.mute_tracks = { ...(patch.mute_tracks ?? {}), [trackId]: true };
      parts.push(`Mute ${trackId}`);
    } else if (/\b(unmute|bring\s*(?:back|in)|enable|restore)\b/.test(lower)) {
      patch.mute_tracks = { ...(patch.mute_tracks ?? {}), [trackId]: false };
      parts.push(`Unmute ${trackId}`);
    } else if (/\bsolo\b/.test(lower)) {
      patch.solo_tracks = { drums: false, bass: false, chords: false, lead: false, [trackId]: true };
      parts.push(`Solo ${trackId}`);
    }
  }
  if (/\bunsolo\b|\ball\s+tracks\b|\bfull\s+mix\b/.test(lower)) {
    patch.solo_tracks = { drums: false, bass: false, chords: false, lead: false };
    patch.mute_tracks = { drums: false, bass: false, chords: false, lead: false };
    parts.push("Full Mix");
  }

  // 8. Master Filter / FX sweeps
  if (/\b(close|darken|low\s*pass|filter\s*down|muffle)\b/.test(lower)) {
    patch.set_fx = {
      ...(patch.set_fx ?? {}),
      masterFilterType: "lowpass",
      masterFilterHz: 1100,
      masterResonance: 3.4,
    };
    parts.push("LPF 1.1 kHz");
  } else if (/\b(open\s*filter|bright|full\s*open|filter\s*up)\b/.test(lower)) {
    patch.set_fx = {
      ...(patch.set_fx ?? {}),
      masterFilterType: "lowpass",
      masterFilterHz: 19500,
      masterResonance: 1.0,
    };
    parts.push("Filter Open");
  } else if (/\bhigh\s*pass|build\s*up\s*sweep|hp\s*sweep\b/.test(lower)) {
    patch.set_fx = {
      ...(patch.set_fx ?? {}),
      masterFilterType: "highpass",
      masterFilterHz: 520,
      masterResonance: 2.8,
    };
    parts.push("HPF Build 520 Hz");
  }

  if (/\bmore\s+reverb\b|\bwetter\b|\bspacey\b/.test(lower)) {
    patch.set_fx = {
      ...(patch.set_fx ?? {}),
      reverbSend: Math.min(0.7, Number((currentState.fx.reverbSend + 0.18).toFixed(2))),
    };
    parts.push("Reverb+");
  } else if (/\bdry\b|\bless\s+reverb\b/.test(lower)) {
    patch.set_fx = { ...(patch.set_fx ?? {}), reverbSend: 0.06, delaySend: 0.08 };
    parts.push("Dry Mix");
  }

  if (/\bmore\s+delay\b|\bdub\s+delay\b|\becho\b/.test(lower)) {
    patch.set_fx = {
      ...(patch.set_fx ?? {}),
      delaySend: Math.min(0.68, Number((currentState.fx.delaySend + 0.2).toFixed(2))),
      delayFeedback: 0.48,
    };
    parts.push("Delay+");
  }

  if (parts.length === 0) {
    return null;
  }

  patch.summary = parts.join(" · ");
  patch.apply_timing = isStructuralPatch(patch) ? "loop_boundary" : "immediate";
  return LiveLoopPatchSchema.parse(patch);
}

const LIVE_DIRECTOR_SYSTEM_PROMPT = `You are the silent Live Studio Groove Director for Audio-swarm (UK Garage, Speed Garage, Bassline, Tech House).
Return ONLY valid JSON conforming strictly to the LiveLoopPatch schema. Never output prose or markdown fences.
Rules:
1. Modify ONLY the parameters or tracks the producer asked for — leave untouched tracks omitted from update_track_pattern so they keep grooving cleanly.
2. Keep summary ultra-short for a live HUD ticker (e.g., "+UKG Reese Bass (F minor) · Swing 58%").
3. Use symbolic MIDI pitches (0-127, 60=C4; bass sweet spot 31-52, chords 48-74, lead 60-84) and beat-based timing (startBeat in [0, loopBars*4), durationBeats > 0).
4. Complete musical phrases across all loopBars (usually 4 bars = 16 beats / 64 sixteenth steps) with proper club cadence and resolution.
5. For drum patterns, step is 0..loopBars*16-1 (e.g., 2-step kick at 0, 10; 4x4 kick at 0, 4, 8, 12; snare/clap at 4, 12; swung hats on offbeats).
6. Set apply_timing="immediate" for pure FX/filter/mute/solo/BPM/swing tweaks, and "loop_boundary" for pattern, preset, or key changes.`;

interface GeminiInteractionStep {
  type?: string;
  role?: string;
  content?: Array<{ type?: string; text?: string }> | string;
}

interface GeminiInteractionApiResponse {
  steps?: GeminiInteractionStep[];
  error?: { message?: string };
}

export function extractTextFromGeminiSteps(resp: GeminiInteractionApiResponse): string | null {
  if (!Array.isArray(resp.steps)) return null;
  const out: string[] = [];
  for (const step of resp.steps) {
    if (!step || (step.type !== "model_output" && step.role !== "model")) continue;
    if (typeof step.content === "string" && step.content.trim()) {
      out.push(step.content.trim());
    } else if (Array.isArray(step.content)) {
      for (const part of step.content) {
        if (part?.type === "text" && typeof part.text === "string" && part.text.trim()) {
          out.push(part.text.trim());
        }
      }
    }
  }
  return out.length > 0 ? (out[out.length - 1] ?? null) : null;
}

export function buildGeminiPatchRequestBody(
  command: string,
  currentState: SymbolicLoopState,
  model: LiveDirectorModel = "gemini-3.5-flash-lite"
): Record<string, unknown> {
  const compactState = formatLoopStateCompact(currentState);
  const body: Record<string, unknown> = {
    model,
    store: false,
    system_instruction: LIVE_DIRECTOR_SYSTEM_PROMPT,
    input: `Current Loop State:\n${compactState}\n\nProducer Voice Command:\n"${command.trim()}"`,
    response_format: {
      type: "text",
      mime_type: "application/json",
      schema: LIVE_LOOP_PATCH_JSON_SCHEMA,
    },
  };
  if (model === "gemini-4-neon") {
    body.generation_config = {
      thinking_level: "low",
      max_output_tokens: 4096,
    };
  }
  return body;
}

export interface DirectorPatchOutcome {
  patch: LiveLoopPatch;
  source: "gemini" | "offline";
  modelUsed: string;
}

/**
 * Translates a hands-free voice or text producer command into a strict `zod`-validated
 * `LiveLoopPatch` via Gemini Interactions API (`gemini-3.5-flash-lite` default or
 * `gemini-4-neon` with `thinking_level: "low"`), falling back seamlessly to deterministic
 * offline club directives when offline or before a BYO `GEMINI_API_KEY` is entered.
 */
export async function resolveDirectorPatch(
  command: string,
  currentState: SymbolicLoopState,
  options: {
    apiKey?: string;
    model?: LiveDirectorModel;
    preferOfflineIfMatched?: boolean;
    fetchImpl?: typeof fetch;
  } = {}
): Promise<DirectorPatchOutcome> {
  const apiKey = (options.apiKey || "").trim();
  const model = options.model ?? "gemini-3.5-flash-lite";
  const fetchImpl = options.fetchImpl ?? fetch;

  const offlineHit = parseOfflineDirectorCommand(command, currentState);
  if (!apiKey || (options.preferOfflineIfMatched && offlineHit)) {
    if (offlineHit) {
      return { patch: offlineHit, source: "offline", modelUsed: "offline-deterministic" };
    }
    throw new Error(
      "No GEMINI_API_KEY configured — try built-in commands like '4x4 traditional UKG', '2-step garage', '128 BPM tech house', 'mute drums', or add your key in Settings."
    );
  }

  const body = buildGeminiPatchRequestBody(command, currentState, model);
  const res = await fetchImpl(GEMINI_INTERACTIONS_URL, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "x-goog-api-key": apiKey,
      "Api-Revision": GEMINI_API_REVISION,
    },
    body: JSON.stringify(body),
  });

  if (!res.ok) {
    if (offlineHit) {
      return { patch: offlineHit, source: "offline", modelUsed: "offline-fallback" };
    }
    const errTxt = await res.text();
    throw new Error(`Gemini API HTTP ${res.status}: ${errTxt.slice(0, 180)}`);
  }

  const data = (await res.json()) as GeminiInteractionApiResponse;
  const rawText = extractTextFromGeminiSteps(data);
  if (!rawText) {
    if (offlineHit) {
      return { patch: offlineHit, source: "offline", modelUsed: "offline-fallback" };
    }
    throw new Error("Gemini returned no model_output text in steps.");
  }

  const cleaned = rawText
    .replace(/^```(?:json)?\s*/i, "")
    .replace(/\s*```$/i, "")
    .trim();
  const parsedJson: unknown = JSON.parse(cleaned);
  const validated = LiveLoopPatchSchema.parse(parsedJson);
  return { patch: validated, source: "gemini", modelUsed: model };
}
