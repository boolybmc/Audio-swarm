/**
 * Optional non-blocking Web MIDI controller listener (Chrome HTTPS / localhost).
 * Follows Google Creative Lab `gemjam` `midi-capture-and-assessment` conventions:
 * - Normalizes `0x90` with `velocity === 0` to `noteoff`
 * - Maps hardware CC knobs cleanly to Master Filter cutoff, resonance, FX sends, and track mutes
 */

import type { TrackId } from "../state/loopState";

export type ParsedMidiEvent =
  | { type: "noteon"; channel: number; pitch: number; velocity: number }
  | { type: "noteoff"; channel: number; pitch: number; velocity: number }
  | { type: "cc"; channel: number; controller: number; value: number };

export function parseMidiEvent(
  data: Uint8Array | readonly number[] | null | undefined
): ParsedMidiEvent | null {
  if (!data || data.length < 3) return null;
  const status = data[0] ?? 0;
  const d1 = data[1] ?? 0;
  const d2 = data[2] ?? 0;
  const command = status & 0xf0;
  const channel = status & 0x0f;

  if (command === 0x90 && d2 > 0) {
    return { type: "noteon", channel, pitch: d1 & 0x7f, velocity: d2 & 0x7f };
  }
  if (command === 0x80 || (command === 0x90 && d2 === 0)) {
    return { type: "noteoff", channel, pitch: d1 & 0x7f, velocity: d2 & 0x7f };
  }
  if (command === 0xb0) {
    return { type: "cc", channel, controller: d1 & 0x7f, value: d2 & 0x7f };
  }
  return null;
}

/**
 * Logarithmic CC (0..127) -> frequency (Hz) curve for smooth hardware filter sweeps.
 */
export function ccToLogFrequency(ccValue: number, minHz = 80, maxHz = 20000): number {
  const norm = Math.max(0, Math.min(1, ccValue / 127));
  const hz = minHz * (maxHz / minHz) ** norm;
  return Math.round(hz);
}

export interface LiveMidiHandlers {
  onMasterFilterHz?: (hz: number) => void;
  onMasterResonance?: (q: number) => void;
  onDelaySend?: (send: number) => void;
  onReverbSend?: (send: number) => void;
  onToggleTrackMute?: (trackId: TrackId) => void;
  onStatusChange?: (status: {
    supported: boolean;
    connected: boolean;
    devices: string[];
    detail: string;
  }) => void;
}

const MUTE_CC_MAP: Record<number, TrackId> = {
  16: "drums",
  17: "bass",
  18: "chords",
  19: "lead",
};

const MUTE_NOTE_MAP: Record<number, TrackId> = {
  36: "drums",
  37: "bass",
  38: "chords",
  39: "lead",
};

export function routeMidiEventToHandlers(
  event: ParsedMidiEvent,
  handlers: LiveMidiHandlers
): void {
  if (event.type === "cc") {
    // CC 1 (Mod Wheel) or CC 74 (Filter Cutoff) -> Master Filter Cutoff
    if (event.controller === 1 || event.controller === 74) {
      handlers.onMasterFilterHz?.(ccToLogFrequency(event.value, 80, 20000));
      return;
    }
    // CC 71 -> Master Filter Resonance
    if (event.controller === 71) {
      const q = Number((0.5 + (event.value / 127) * 10.5).toFixed(2));
      handlers.onMasterResonance?.(q);
      return;
    }
    // CC 91 -> Reverb Send
    if (event.controller === 91) {
      handlers.onReverbSend?.(Number(((event.value / 127) * 0.72).toFixed(2)));
      return;
    }
    // CC 94 or CC 12 -> Delay Send
    if (event.controller === 94 || event.controller === 12) {
      handlers.onDelaySend?.(Number(((event.value / 127) * 0.72).toFixed(2)));
      return;
    }
    // CC 16..19 -> Track Mutes (trigger toggle on press >= 64)
    const ccTrack = MUTE_CC_MAP[event.controller];
    if (ccTrack && event.value >= 64) {
      handlers.onToggleTrackMute?.(ccTrack);
    }
    return;
  }

  if (event.type === "noteon") {
    const noteTrack = MUTE_NOTE_MAP[event.pitch];
    if (noteTrack) {
      handlers.onToggleTrackMute?.(noteTrack);
    }
  }
}

export async function connectLiveWebMidi(
  handlers: LiveMidiHandlers
): Promise<() => void> {
  if (typeof navigator === "undefined") {
    handlers.onStatusChange?.({
      supported: false,
      connected: false,
      devices: [],
      detail: "Web MIDI unavailable outside browser",
    });
    return () => {};
  }

  if (typeof navigator.requestMIDIAccess !== "function") {
    handlers.onStatusChange?.({
      supported: false,
      connected: false,
      devices: [],
      detail: "Web MIDI unsupported in this browser (use Chrome over HTTPS/localhost)",
    });
    return () => {};
  }

  try {
    const access = await navigator.requestMIDIAccess({ sysex: false });
    const attached = new Set<MIDIInput>();

    const bindInputs = () => {
      for (const oldInput of attached) {
        oldInput.onmidimessage = null;
      }
      attached.clear();

      const names: string[] = [];
      access.inputs.forEach((input: MIDIInput) => {
        names.push(input.name || "MIDI Controller");
        input.onmidimessage = (msg: MIDIMessageEvent) => {
          const parsed = parseMidiEvent(msg.data);
          if (parsed) {
            routeMidiEventToHandlers(parsed, handlers);
          }
        };
        attached.add(input);
      });

      handlers.onStatusChange?.({
        supported: true,
        connected: names.length > 0,
        devices: names,
        detail:
          names.length > 0
            ? `MIDI Live: ${names.join(", ")} (CC1/74 Filter · CC71 Res · CC91 Rev · CC94 Del · CC16-19 Mute)`
            : "Web MIDI ready — connect a USB/Bluetooth MIDI controller (CC1/74 Filter, CC16-19 Mutes)",
      });
    };

    bindInputs();
    access.onstatechange = bindInputs;

    return () => {
      access.onstatechange = null;
      for (const input of attached) {
        input.onmidimessage = null;
      }
      attached.clear();
    };
  } catch (err) {
    handlers.onStatusChange?.({
      supported: true,
      connected: false,
      devices: [],
      detail: `Web MIDI inactive (${err instanceof Error ? err.message : "permission declined"})`,
    });
    return () => {};
  }
}
