import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it, vi } from "vitest";
import {
  LiveLoopPatchSchema,
  applyLiveLoopPatch,
  buildGeminiPatchRequestBody,
  extractTextFromGeminiSteps,
  parseOfflineDirectorCommand,
  resolveDirectorPatch,
} from "../src/ai/patchEngine";
import {
  computeNextQuantizedBar,
  shouldApplyQueuedSwapAtStep,
  sixteenthStepDurationSec,
  swingOffsetForStepSec,
  type QueuedStateSwap,
} from "../src/audio/transport";
import {
  BOUNCE_SAMPLE_RATE,
  MIDI_PPQ,
  buildStudioBridgeUrl,
  buildStudioCloudPrompt,
  encodeWavStereo16,
  exportLoopToMidiBytes,
  generateScapsBlueprint,
} from "../src/export/swarmBridge";
import {
  ccToLogFrequency,
  parseMidiEvent,
  routeMidiEventToHandlers,
} from "../src/midi/webMidi";
import { createPresetGroove } from "../src/state/loopState";
import {
  LiveSessionHistory,
  MAX_UNDO_HISTORY,
} from "../src/state/sessionController";
import {
  detectKey,
  keyToCamelot,
  noteNameToMidi,
  pitchLabel,
} from "../src/theory/musicTheory";

function collectFilesRecursive(dir: string): string[] {
  if (!existsSync(dir)) return [];
  const results: string[] = [];
  for (const entry of readdirSync(dir)) {
    const full = join(dir, entry);
    const st = statSync(full);
    if (st.isDirectory()) {
      results.push(...collectFilesRecursive(full));
    } else {
      results.push(full);
    }
  }
  return results;
}

describe("LiveLoopPatch zod schema validation & partial-state merging", () => {
  it("validates strict LiveLoopPatch payloads and rejects invalid bounds or extra keys", () => {
    const valid = LiveLoopPatchSchema.safeParse({
      summary: "+UKG Reese Bass (F minor) · Swing 58%",
      set_swing: 58,
      set_key: "F minor",
      tweak_synth_param: { bass_cutoff_hz: 620, bass_drive: 0.55 },
    });
    expect(valid.success).toBe(true);

    // Out-of-bounds BPM (> 160) rejected
    const badBpm = LiveLoopPatchSchema.safeParse({
      summary: "Too fast",
      set_bpm: 220,
    });
    expect(badBpm.success).toBe(false);

    // Out-of-bounds MIDI pitch (> 127) rejected
    const badPitch = LiveLoopPatchSchema.safeParse({
      summary: "Bad pitch",
      update_track_pattern: {
        bass: [{ pitch: 140, velocity: 100, startBeat: 0, durationBeats: 1 }],
      },
    });
    expect(badPitch.success).toBe(false);

    // Unknown top-level key rejected (.strict())
    const unknownKey = LiveLoopPatchSchema.safeParse({
      summary: "Extra field",
      arbitrary_injection: true,
    });
    expect(unknownKey.success).toBe(false);
  });

  it("merges partial track updates while strictly preserving untouched tracks verbatim", () => {
    const base = createPresetGroove("ukg_2step");
    const originalDrums = structuredClone(base.tracks.drums);
    const originalChords = structuredClone(base.tracks.chords);
    const originalLead = structuredClone(base.tracks.lead);

    const res = applyLiveLoopPatch(base, {
      summary: "+Dark Reese Bass · Swing 58%",
      set_swing: 58,
      tweak_synth_param: { bass_cutoff_hz: 580, bass_drive: 0.6 },
      update_track_pattern: {
        bass: [
          { pitch: 41, velocity: 120, startBeat: 0, durationBeats: 1.5 },
          { pitch: 44, velocity: 112, startBeat: 2, durationBeats: 1.0 },
        ],
      },
    });

    expect(res.isStructural).toBe(true);
    expect(res.timing).toBe("loop_boundary");
    expect(res.nextState.swing).toBe(58);
    expect(res.nextState.tracks.bass.notes).toHaveLength(2);
    expect(res.nextState.tracks.bass.synth.cutoffHz).toBe(580);
    expect(res.nextState.tracks.bass.synth.drive).toBe(0.6);

    // Untouched tracks MUST remain byte-for-byte identical
    expect(res.nextState.tracks.drums).toEqual(originalDrums);
    expect(res.nextState.tracks.chords).toEqual(originalChords);
    expect(res.nextState.tracks.lead).toEqual(originalLead);

    // Original state must not be mutated
    expect(base.swing).toBe(60);
    expect(base.tracks.bass.notes.length).toBeGreaterThan(2);
  });

  it("marks pure FX/mute tweaks as immediate without interrupting loop structure", () => {
    const base = createPresetGroove("ukg_2step");
    const res = applyLiveLoopPatch(base, {
      summary: "LPF 950 Hz · Mute Lead",
      set_fx: { masterFilterHz: 950, reverbSend: 0.4 },
      mute_tracks: { lead: true },
    });

    expect(res.isStructural).toBe(false);
    expect(res.timing).toBe("immediate");
    expect(res.nextState.fx.masterFilterHz).toBe(950);
    expect(res.nextState.fx.reverbSend).toBe(0.4);
    expect(res.nextState.tracks.lead.muted).toBe(true);
    expect(res.nextState.tracks.drums.hits).toEqual(base.tracks.drums.hits);
  });
});

describe("Bar-quantized lookahead timing, Undo/Redo stack & Scene Slots A-D", () => {
  it("queues loop_boundary swaps strictly onto bar % loopBars === 0 (e.g. Bar 5 on 4-bar loop)", () => {
    // Playing Bar 1..4 (0-indexed bars 0..3 -> steps 0..63), next boundary is 0-indexed bar 4 (displayed Bar 5)
    expect(computeNextQuantizedBar(0, 4, "loop_boundary")).toBe(4);
    expect(computeNextQuantizedBar(27, 4, "loop_boundary")).toBe(4);
    expect(computeNextQuantizedBar(63, 4, "loop_boundary")).toBe(4);
    // Once at step 64 (0-indexed bar 4 = Bar 5), next loop boundary is bar 8 (displayed Bar 9)
    expect(computeNextQuantizedBar(64, 4, "loop_boundary")).toBe(8);
    // next_bar mode targets immediate next bar downbeat
    expect(computeNextQuantizedBar(27, 4, "next_bar")).toBe(2);

    const queued: QueuedStateSwap = {
      nextState: createPresetGroove("ukg_4x4"),
      label: "4x4 Traditional UKG",
      quantizeMode: "loop_boundary",
      targetBarZeroIndexed: 4,
    };

    // Mid-bar steps never trigger a swap
    expect(shouldApplyQueuedSwapAtStep(63, 4, queued)).toBe(false);
    expect(shouldApplyQueuedSwapAtStep(65, 4, queued)).toBe(false);
    // Exact Bar 5 downbeat (step 64 = bar 4, 4 % 4 === 0) triggers swap
    expect(shouldApplyQueuedSwapAtStep(64, 4, queued)).toBe(true);
    // Earlier downbeat (step 48 = bar 3) does not trigger
    expect(shouldApplyQueuedSwapAtStep(48, 4, queued)).toBe(false);
  });

  it("computes accurate 16th-step timing and UKG odd-step swing offset", () => {
    expect(sixteenthStepDurationSec(120)).toBeCloseTo(0.125, 6);
    expect(swingOffsetForStepSec(0, 132, 60)).toBe(0);
    expect(swingOffsetForStepSec(1, 132, 50)).toBe(0);
    // Swing 60% adds (10/50) = 20% of a 16th note on odd steps
    expect(swingOffsetForStepSec(1, 132, 60)).toBeCloseTo(
      sixteenthStepDurationSec(132) * 0.2,
      6
    );
  });

  it("supports 20-state Undo/Redo rollback and 4 quick-save Scene Slots (A/B/C/D)", () => {
    const start = createPresetGroove("ukg_2step");
    const history = new LiveSessionHistory(start, false);

    // Push 25 distinct BPM mutations to test MAX_UNDO_HISTORY = 20 cap
    for (let i = 1; i <= 25; i += 1) {
      const next = history.getCurrent();
      next.bpm = 120 + i;
      history.pushState(next);
    }

    expect(history.getCurrent().bpm).toBe(145);
    expect(history.getUndoDepth()).toBe(MAX_UNDO_HISTORY);

    const afterUndo = history.undo();
    expect(afterUndo?.bpm).toBe(144);
    expect(history.canRedo()).toBe(true);

    const afterRedo = history.redo();
    expect(afterRedo?.bpm).toBe(145);

    // Save Scene A (145 BPM), switch to Tech House, save Scene B, recall Scene A
    history.saveScene("A", "Peak 2-Step");
    const house = createPresetGroove("tech_house");
    history.pushState(house);
    history.saveScene("B", "128 Tech House");

    expect(history.getScene("A")?.state.bpm).toBe(145);
    expect(history.getScene("B")?.state.bpm).toBe(128);

    const recalledA = history.recallScene("A");
    expect(recalledA?.bpm).toBe(145);
    expect(history.getActiveScene()).toBe("A");
    // Recalling a scene pushes onto Undo stack so user can undo a scene switch live
    expect(history.undo()?.bpm).toBe(128);
  });
});

describe("48 kHz WAV header/PCM, Standard MIDI File (.mid) & SCAPs export", () => {
  it("encodes a valid 48 kHz 16-bit stereo RIFF/WAVE header and non-silent PCM buffer", () => {
    const frames = 4800; // 0.1s @ 48 kHz
    const left = new Float32Array(frames);
    const right = new Float32Array(frames);
    for (let i = 0; i < frames; i += 1) {
      left[i] = Math.sin((2 * Math.PI * 440 * i) / BOUNCE_SAMPLE_RATE) * 0.7;
      right[i] = Math.sin((2 * Math.PI * 220 * i) / BOUNCE_SAMPLE_RATE) * 0.6;
    }

    const wav = encodeWavStereo16(left, right, BOUNCE_SAMPLE_RATE);
    const view = new DataView(wav.buffer, wav.byteOffset, wav.byteLength);
    const ascii = (offset: number, len: number) =>
      String.fromCharCode(...wav.slice(offset, offset + len));

    expect(wav.byteLength).toBe(44 + frames * 4);
    expect(ascii(0, 4)).toBe("RIFF");
    expect(view.getUint32(4, true)).toBe(36 + frames * 4);
    expect(ascii(8, 4)).toBe("WAVE");
    expect(ascii(12, 4)).toBe("fmt ");
    expect(view.getUint32(16, true)).toBe(16);
    expect(view.getUint16(20, true)).toBe(1); // PCM
    expect(view.getUint16(22, true)).toBe(2); // Stereo
    expect(view.getUint32(24, true)).toBe(48000);
    expect(view.getUint32(28, true)).toBe(48000 * 4);
    expect(view.getUint16(32, true)).toBe(4);
    expect(view.getUint16(34, true)).toBe(16);
    expect(ascii(36, 4)).toBe("data");
    expect(view.getUint32(40, true)).toBe(frames * 4);

    // Verify non-silent PCM samples exist
    let peak = 0;
    for (let off = 44; off < wav.byteLength; off += 2) {
      peak = Math.max(peak, Math.abs(view.getInt16(off, true)));
    }
    expect(peak).toBeGreaterThan(18000);
  });

  it("exports valid Standard MIDI File (SMF Format 1) bytes with tempo, Ch10 drums, and End-of-Track markers", () => {
    const state = createPresetGroove("ukg_2step");
    const midi = exportLoopToMidiBytes(state, 4);
    const view = new DataView(midi.buffer, midi.byteOffset, midi.byteLength);
    const ascii = (offset: number, len: number) =>
      String.fromCharCode(...midi.slice(offset, offset + len));

    expect(ascii(0, 4)).toBe("MThd");
    expect(view.getUint32(4, false)).toBe(6);
    expect(view.getUint16(8, false)).toBe(1); // Format 1
    expect(view.getUint16(10, false)).toBe(5); // Meta + Drums + Bass + Chords + Lead
    expect(view.getUint16(12, false)).toBe(MIDI_PPQ);

    // Walk all 5 MTrk chunks and verify exact byte lengths & FF 2F 00 terminators
    let offset = 14;
    let trackCount = 0;
    let sawTempo = false;
    let sawDrumNoteOn = false;

    while (offset < midi.byteLength) {
      expect(ascii(offset, 4)).toBe("MTrk");
      const chunkLen = view.getUint32(offset + 4, false);
      const chunkStart = offset + 8;
      const chunkEnd = chunkStart + chunkLen;
      expect(chunkEnd).toBeLessThanOrEqual(midi.byteLength);

      // Must terminate with End-of-Track (FF 2F 00)
      expect(midi[chunkEnd - 3]).toBe(0xff);
      expect(midi[chunkEnd - 2]).toBe(0x2f);
      expect(midi[chunkEnd - 1]).toBe(0x00);

      for (let i = chunkStart; i < chunkEnd - 2; i += 1) {
        if (midi[i] === 0xff && midi[i + 1] === 0x51 && midi[i + 2] === 0x03) {
          sawTempo = true;
        }
        if (trackCount === 1 && midi[i] === 0x99 && midi[i + 1] === 36) {
          sawDrumNoteOn = true;
        }
      }

      offset = chunkEnd;
      trackCount += 1;
    }

    expect(offset).toBe(midi.byteLength);
    expect(trackCount).toBe(5);
    expect(sawTempo).toBe(true);
    expect(sawDrumNoteOn).toBe(true);
  });

  it("emits a Pass-7 compatible 3-block SCAPs blueprint", () => {
    const state = createPresetGroove("ukg_4x4");
    const scaps = generateScapsBlueprint(state);
    expect(scaps).toContain("[GLOBAL_METADATA]");
    expect(scaps).toContain("[VOCAL_DETAILS]");
    expect(scaps).toContain("[SECTION_ARRANGEMENT_EVOLUTION]");
    expect(scaps).toContain("134 BPM");
    expect(scaps).toContain("Bb minor (3A)");
    expect(scaps).toContain("ACE-Step 1.5 XL Turbo");
    expect(scaps).toContain("SubRoformer 48k");
    expect(scaps).toContain("StemFX");
  });
});

describe("Deterministic offline UKG/House groove director & Gemini Interactions contract", () => {
  it("resolves offline club directives instantaneously without an API key", () => {
    const base = createPresetGroove("ukg_2step");

    const ukg4 = parseOfflineDirectorCommand("4x4 traditional UKG", base);
    expect(ukg4?.load_preset_groove).toBe("ukg_4x4");
    expect(ukg4?.apply_timing).toBe("loop_boundary");

    const twoStep = parseOfflineDirectorCommand("2-step garage", base);
    expect(twoStep?.load_preset_groove).toBe("ukg_2step");

    const techHouse = parseOfflineDirectorCommand("128 BPM tech house", base);
    expect(techHouse?.load_preset_groove).toBe("tech_house");
    expect(techHouse?.set_bpm).toBe(128);

    const reese = parseOfflineDirectorCommand("add UKG Reese bass in F minor swing 58%", base);
    expect(reese?.set_key).toBe("F minor");
    expect(reese?.set_swing).toBe(58);
    expect(reese?.update_track_pattern?.bass?.length).toBeGreaterThan(8);

    const muteDrums = parseOfflineDirectorCommand("mute drums", base);
    expect(muteDrums?.mute_tracks?.drums).toBe(true);
    expect(muteDrums?.apply_timing).toBe("immediate");
  });

  it("constructs strict Gemini Interactions payloads (zero temperature/top_p) and parses steps", async () => {
    const base = createPresetGroove("ukg_2step");
    const liteBody = buildGeminiPatchRequestBody("darker chords", base, "gemini-3.5-flash-lite");
    expect(liteBody.model).toBe("gemini-3.5-flash-lite");
    expect(liteBody.store).toBe(false);
    expect(liteBody.temperature).toBeUndefined();
    expect(liteBody.top_p).toBeUndefined();

    const neonBody = buildGeminiPatchRequestBody("darker chords", base, "gemini-4-neon");
    expect(neonBody.model).toBe("gemini-4-neon");
    expect(neonBody.generation_config).toEqual({
      thinking_level: "low",
      max_output_tokens: 4096,
    });

    const extracted = extractTextFromGeminiSteps({
      steps: [
        { type: "thought", content: [{ type: "thought", text: "thinking..." }] },
        {
          type: "model_output",
          content: [
            {
              type: "text",
              text: JSON.stringify({
                summary: "Darker Dub Chords · Delay+",
                tweak_synth_param: { chords_voice: "dub_chord", chords_cutoff_hz: 1900 },
                set_fx: { delaySend: 0.45 },
              }),
            },
          ],
        },
      ],
    });
    expect(extracted).toContain("Darker Dub Chords");

    const mockFetch = vi.fn(async () =>
      new Response(
        JSON.stringify({
          steps: [
            {
              type: "model_output",
              content: [
                {
                  type: "text",
                  text: JSON.stringify({
                    summary: "Acid Lead Arp",
                    set_swing: 58,
                    tweak_synth_param: { lead_waveform: "square" },
                  }),
                },
              ],
            },
          ],
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      )
    ) as unknown as typeof fetch;

    const outcome = await resolveDirectorPatch("give me an acid square lead", base, {
      apiKey: "test-ephemeral-key",
      model: "gemini-4-neon",
      fetchImpl: mockFetch,
    });
    expect(outcome.source).toBe("gemini");
    expect(outcome.modelUsed).toBe("gemini-4-neon");
    expect(outcome.patch.tweak_synth_param?.lead_waveform).toBe("square");
  });
});

describe("Music theory spelling, key detection & Web MIDI normalization", () => {
  it("handles key-aware enharmonic spelling, Camelot wheel, and Krumhansl key detection", () => {
    expect(keyToCamelot("F minor")).toBe("4A");
    expect(keyToCamelot("Bb minor")).toBe("3A");
    expect(pitchLabel(68, "F minor")).toBe("Ab4");
    expect(pitchLabel(68, "E major")).toBe("G#4");
    expect(noteNameToMidi("C4")).toBe(60);

    const fmNotes = createPresetGroove("ukg_2step").tracks.chords.notes;
    expect(detectKey(fmNotes)).toMatch(/minor|major/);
  });

  it("normalizes 0x90 velocity=0 to noteoff and scales CC filter sweeps logarithmically", () => {
    expect(parseMidiEvent([0x90, 60, 0])).toEqual({
      type: "noteoff",
      channel: 0,
      pitch: 60,
      velocity: 0,
    });
    expect(parseMidiEvent([0x90, 60, 100])).toEqual({
      type: "noteon",
      channel: 0,
      pitch: 60,
      velocity: 100,
    });
    expect(ccToLogFrequency(0)).toBe(80);
    expect(ccToLogFrequency(127)).toBe(20000);
    expect(ccToLogFrequency(64)).toBeGreaterThan(1000);
    expect(ccToLogFrequency(64)).toBeLessThan(1500);

    const onMasterFilterHz = vi.fn();
    const onToggleTrackMute = vi.fn();
    routeMidiEventToHandlers(
      { type: "cc", channel: 0, controller: 74, value: 64 },
      { onMasterFilterHz, onToggleTrackMute }
    );
    routeMidiEventToHandlers(
      { type: "cc", channel: 0, controller: 16, value: 127 },
      { onMasterFilterHz, onToggleTrackMute }
    );
    expect(onMasterFilterHz).toHaveBeenCalledTimes(1);
    expect(onToggleTrackMute).toHaveBeenCalledWith("drums");
  });
});

describe("Secret hygiene across Live Studio source & built output", () => {
  it("contains zero hardcoded API keys or tokens in src/ or docs/live/", () => {
    const testDir = dirname(fileURLToPath(import.meta.url));
    const appRoot = resolve(testDir, "..");
    const repoRoot = resolve(appRoot, "../..");
    const filesToScan = [
      ...collectFilesRecursive(join(appRoot, "src")),
      ...collectFilesRecursive(join(repoRoot, "docs/live")),
    ];
    expect(filesToScan.length).toBeGreaterThan(0);

    const forbiddenPatterns = [
      /AIzaSy[0-9A-Za-z_-]{10,}/,
      /ghp_[0-9A-Za-z]{10,}/,
      /github_pat_[0-9A-Za-z_]{10,}/,
      /sk-[0-9A-Za-z]{16,}/,
    ];

    for (const file of filesToScan) {
      const content = readFileSync(file, "utf8");
      for (const pattern of forbiddenPatterns) {
        expect(content, `Secret-like pattern matched in ${file}`).not.toMatch(pattern);
      }
    }
  });
});

describe("Wave 7 Live Studio -> Booly Audio Studio 1-click bridge", () => {
  it("builds a clean deep-link URL and producer prompt preserving genre, BPM, key, and swing", () => {
    const ukg = createPresetGroove("ukg_2step");
    const prompt = buildStudioCloudPrompt(ukg);
    expect(prompt).toContain("uk garage");
    expect(prompt).toContain(`${ukg.bpm} BPM`);
    expect(prompt).toContain(ukg.key);

    const url = buildStudioBridgeUrl(ukg, "https://boolyaudio.com/");
    expect(url.startsWith("https://boolyaudio.com/?")).toBe(true);
    expect(url.endsWith("#studio")).toBe(true);
    const parsed = new URL(url);
    expect(parsed.searchParams.get("mode")).toBe("create");
    expect(parsed.searchParams.get("genre")).toBe("uk_garage");
    expect(parsed.searchParams.get("source")).toBe("live_studio");
    expect(parsed.searchParams.get("bpm")).toBe(String(Math.round(ukg.bpm)));
    expect(parsed.searchParams.get("prompt")).toBe(prompt);

    const house = createPresetGroove("tech_house");
    const houseUrl = new URL(buildStudioBridgeUrl(house, "https://boolyaudio.com/"));
    expect(houseUrl.searchParams.get("genre")).toBe("tech_house");
  });
});
