import {
  TRACK_IDS,
  isTrackAudible,
  type DrumHit,
  type SymbolicLoopState,
  type TrackId,
} from "../state/loopState";
import { midiToFrequency, type SymbolicNote } from "../theory/musicTheory";

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

function createNoiseBuffer(ctx: BaseAudioContext, durationSec = 1.5): AudioBuffer {
  const length = Math.max(1, Math.floor(ctx.sampleRate * durationSec));
  const buf = ctx.createBuffer(1, length, ctx.sampleRate);
  const data = buf.getChannelData(0);
  // Deterministic Mulberry32 PRNG so offline bounces are reproducible
  let seed = 0x51a7c0de;
  for (let i = 0; i < length; i += 1) {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    const rand = ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    data[i] = rand * 2 - 1;
  }
  return buf;
}

function createReverbImpulse(
  ctx: BaseAudioContext,
  decaySec = 1.8
): AudioBuffer {
  const duration = clamp(decaySec, 0.4, 4.0);
  const length = Math.max(1, Math.floor(ctx.sampleRate * duration));
  const impulse = ctx.createBuffer(2, length, ctx.sampleRate);
  let seed = 0x9e3779b9;
  const nextRand = (): number => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  for (let ch = 0; ch < 2; ch += 1) {
    const channelData = impulse.getChannelData(ch);
    for (let i = 0; i < length; i += 1) {
      const env = (1 - i / length) ** 2.6;
      channelData[i] = (nextRand() * 2 - 1) * env;
    }
  }
  return impulse;
}

function createDriveCurve(amount: number): Float32Array<ArrayBuffer> {
  const samples = 512;
  const curve = new Float32Array(new ArrayBuffer(samples * 4));
  const k = 1 + clamp(amount, 0, 1) * 18;
  for (let i = 0; i < samples; i += 1) {
    const x = (i * 2) / samples - 1;
    curve[i] = Math.tanh(x * k) / Math.tanh(k);
  }
  return curve;
}

function createSoftLimiterCurve(): Float32Array<ArrayBuffer> {
  const samples = 1024;
  const curve = new Float32Array(new ArrayBuffer(samples * 4));
  const ceiling = 0.891; // ~ -1.0 dBTP headroom
  for (let i = 0; i < samples; i += 1) {
    const x = (i * 2) / samples - 1;
    curve[i] = Math.tanh(x * 1.15) * ceiling;
  }
  return curve;
}

export function delayDivisionToSeconds(
  bpm: number,
  division: "3/16" | "1/8" | "1/4"
): number {
  const beatSec = 60 / clamp(bpm, 90, 160);
  if (division === "3/16") return beatSec * 0.75;
  if (division === "1/8") return beatSec * 0.5;
  return beatSec;
}

export interface SynthEngineGraph {
  readonly ctx: BaseAudioContext;
  applyContinuousParams(state: SymbolicLoopState, atTime?: number): void;
  triggerDrumHit(hit: DrumHit, time: number, state: SymbolicLoopState): void;
  triggerBassNote(
    note: SymbolicNote,
    time: number,
    durationSec: number,
    prevPitch: number | null,
    state: SymbolicLoopState
  ): void;
  triggerChordNote(
    note: SymbolicNote,
    time: number,
    durationSec: number,
    state: SymbolicLoopState
  ): void;
  triggerLeadNote(
    note: SymbolicNote,
    time: number,
    durationSec: number,
    state: SymbolicLoopState
  ): void;
  dispose(): void;
}

/**
 * Shared zero-dependency Web Audio synthesizer & master FX graph.
 * Runs identically on live `AudioContext` and 48 kHz `OfflineAudioContext`.
 */
export function createSynthGraph(
  ctx: BaseAudioContext,
  initialState: SymbolicLoopState
): SynthEngineGraph {
  const noiseBuffer = createNoiseBuffer(ctx, 1.6);
  const reverbImpulse = createReverbImpulse(ctx, initialState.fx.reverbDecaySec);

  // Per-track buses
  const trackGains: Record<TrackId, GainNode> = {
    drums: ctx.createGain(),
    bass: ctx.createGain(),
    chords: ctx.createGain(),
    lead: ctx.createGain(),
  };

  // Drums bus with gentle high-cut tone shaper
  const drumsFilter = ctx.createBiquadFilter();
  drumsFilter.type = "lowpass";
  drumsFilter.frequency.value = initialState.tracks.drums.filterCutoffHz;
  trackGains.drums.connect(drumsFilter);

  // Bass bus strictly mono-locked for club sub-bass phase integrity
  const bassMonoBus = ctx.createGain();
  bassMonoBus.channelCount = 1;
  bassMonoBus.channelCountMode = "explicit";
  bassMonoBus.channelInterpretation = "speakers";
  trackGains.bass.connect(bassMonoBus);

  // Pre-master summing bus
  const dryBus = ctx.createGain();
  drumsFilter.connect(dryBus);
  bassMonoBus.connect(dryBus);
  trackGains.chords.connect(dryBus);
  trackGains.lead.connect(dryBus);

  // Tempo-synced stereo ping-pong delay send (chords + lead + light drums)
  const delayInput = ctx.createGain();
  delayInput.gain.value = initialState.fx.delaySend;
  const delayLeft = ctx.createDelay(2.0);
  const delayRight = ctx.createDelay(2.0);
  const delayTime = delayDivisionToSeconds(initialState.bpm, initialState.fx.delayDivision);
  delayLeft.delayTime.value = delayTime;
  delayRight.delayTime.value = clamp(delayTime * 0.5, 0.05, 1.9);

  const delayTone = ctx.createBiquadFilter();
  delayTone.type = "lowpass";
  delayTone.frequency.value = 4200;

  const delayFeedback = ctx.createGain();
  delayFeedback.gain.value = initialState.fx.delayFeedback;

  const delayMerger = ctx.createChannelMerger(2);
  delayInput.connect(delayLeft);
  delayLeft.connect(delayTone);
  delayTone.connect(delayRight);
  delayRight.connect(delayFeedback);
  delayFeedback.connect(delayLeft);
  delayLeft.connect(delayMerger, 0, 0);
  delayRight.connect(delayMerger, 0, 1);

  trackGains.chords.connect(delayInput);
  trackGains.lead.connect(delayInput);

  // Algorithmic reverb send (chords + lead + subtle drum snare/hat ambience)
  const reverbSend = ctx.createGain();
  reverbSend.gain.value = initialState.fx.reverbSend;
  const convolver = ctx.createConvolver();
  convolver.buffer = reverbImpulse;
  const reverbHpf = ctx.createBiquadFilter();
  reverbHpf.type = "highpass";
  reverbHpf.frequency.value = 260; // keep sub-bass clean of reverb wash
  reverbSend.connect(reverbHpf);
  reverbHpf.connect(convolver);

  trackGains.chords.connect(reverbSend);
  trackGains.lead.connect(reverbSend);

  const drumReverbTap = ctx.createGain();
  drumReverbTap.gain.value = 0.25;
  drumsFilter.connect(drumReverbTap);
  drumReverbTap.connect(reverbSend);

  // Master filter -> soft compressor/limiter -> safety soft clipper -> master volume
  const masterFilter = ctx.createBiquadFilter();
  masterFilter.type = initialState.fx.masterFilterType;
  masterFilter.frequency.value = clamp(initialState.fx.masterFilterHz, 80, 20000);
  masterFilter.Q.value = clamp(initialState.fx.masterResonance, 0.5, 12);

  dryBus.connect(masterFilter);
  delayMerger.connect(masterFilter);
  convolver.connect(masterFilter);

  const masterCompressor = ctx.createDynamicsCompressor();
  masterCompressor.threshold.value = -5;
  masterCompressor.knee.value = 6;
  masterCompressor.ratio.value = 10;
  masterCompressor.attack.value = 0.002;
  masterCompressor.release.value = 0.085;

  const safetyClipper = ctx.createWaveShaper();
  safetyClipper.curve = createSoftLimiterCurve();
  safetyClipper.oversample = "2x";

  const masterVolume = ctx.createGain();
  masterVolume.gain.value = clamp(initialState.fx.masterVolume, 0, 1);

  masterFilter.connect(masterCompressor);
  masterCompressor.connect(safetyClipper);
  safetyClipper.connect(masterVolume);
  masterVolume.connect(ctx.destination);

  let currentBassDriveCurve = createDriveCurve(initialState.tracks.bass.synth.drive);
  let lastBassDriveVal = initialState.tracks.bass.synth.drive;

  function applyContinuousParams(state: SymbolicLoopState, atTime?: number): void {
    const t = atTime ?? ctx.currentTime;
    const smoothTau = 0.018;

    for (const trackId of TRACK_IDS) {
      const targetVol = isTrackAudible(state, trackId)
        ? clamp(state.tracks[trackId].volume, 0, 1)
        : 0;
      trackGains[trackId].gain.setTargetAtTime(targetVol, t, smoothTau);
    }

    drumsFilter.frequency.setTargetAtTime(
      clamp(state.tracks.drums.filterCutoffHz, 200, 20000),
      t,
      smoothTau
    );

    if (masterFilter.type !== state.fx.masterFilterType) {
      masterFilter.type = state.fx.masterFilterType;
    }
    const safeMasterHz = clamp(state.fx.masterFilterHz, 80, 20000);
    masterFilter.frequency.setTargetAtTime(safeMasterHz, t, 0.025);
    masterFilter.Q.setTargetAtTime(clamp(state.fx.masterResonance, 0.5, 12), t, 0.025);

    const nextDelaySec = delayDivisionToSeconds(state.bpm, state.fx.delayDivision);
    delayLeft.delayTime.setTargetAtTime(nextDelaySec, t, 0.03);
    delayRight.delayTime.setTargetAtTime(clamp(nextDelaySec * 0.5, 0.05, 1.9), t, 0.03);
    delayInput.gain.setTargetAtTime(clamp(state.fx.delaySend, 0, 0.75), t, smoothTau);
    delayFeedback.gain.setTargetAtTime(clamp(state.fx.delayFeedback, 0, 0.75), t, smoothTau);
    reverbSend.gain.setTargetAtTime(clamp(state.fx.reverbSend, 0, 0.75), t, smoothTau);
    masterVolume.gain.setTargetAtTime(clamp(state.fx.masterVolume, 0, 1), t, smoothTau);

    if (Math.abs(state.tracks.bass.synth.drive - lastBassDriveVal) > 0.02) {
      lastBassDriveVal = state.tracks.bass.synth.drive;
      currentBassDriveCurve = createDriveCurve(lastBassDriveVal);
    }
  }

  function triggerDrumHit(hit: DrumHit, time: number, state: SymbolicLoopState): void {
    if (!isTrackAudible(state, "drums")) return;
    const vel = clamp(hit.velocity / 127, 0.05, 1);

    if (hit.voice === "kick") {
      // Punchy 909/UKG kick: fast pitch drop + crisp click transient
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(165, time);
      osc.frequency.exponentialRampToValueAtTime(52, time + 0.048);
      osc.frequency.exponentialRampToValueAtTime(38, time + 0.24);

      gain.gain.setValueAtTime(0.001, time);
      gain.gain.linearRampToValueAtTime(vel * 1.05, time + 0.003);
      gain.gain.exponentialRampToValueAtTime(0.0008, time + 0.3);

      osc.connect(gain);
      gain.connect(trackGains.drums);
      osc.start(time);
      osc.stop(time + 0.32);
      osc.onended = () => {
        osc.disconnect();
        gain.disconnect();
      };

      // Sub-millisecond beater click for club PA definition
      const click = ctx.createOscillator();
      const clickGain = ctx.createGain();
      click.type = "triangle";
      click.frequency.setValueAtTime(980, time);
      click.frequency.exponentialRampToValueAtTime(160, time + 0.015);
      clickGain.gain.setValueAtTime(vel * 0.32, time);
      clickGain.gain.exponentialRampToValueAtTime(0.001, time + 0.018);
      click.connect(clickGain);
      clickGain.connect(trackGains.drums);
      click.start(time);
      click.stop(time + 0.022);
      click.onended = () => {
        click.disconnect();
        clickGain.disconnect();
      };
      return;
    }

    if (hit.voice === "snare") {
      const noise = ctx.createBufferSource();
      noise.buffer = noiseBuffer;
      const filter = ctx.createBiquadFilter();
      filter.type = "highpass";
      filter.frequency.value = 1400;
      const nGain = ctx.createGain();
      nGain.gain.setValueAtTime(vel * 0.65, time);
      nGain.gain.exponentialRampToValueAtTime(0.001, time + 0.16);
      noise.connect(filter);
      filter.connect(nGain);
      nGain.connect(trackGains.drums);
      noise.start(time);
      noise.stop(time + 0.17);
      noise.onended = () => {
        noise.disconnect();
        filter.disconnect();
        nGain.disconnect();
      };

      const body = ctx.createOscillator();
      const bGain = ctx.createGain();
      body.type = "triangle";
      body.frequency.setValueAtTime(220, time);
      body.frequency.exponentialRampToValueAtTime(135, time + 0.075);
      bGain.gain.setValueAtTime(vel * 0.55, time);
      bGain.gain.exponentialRampToValueAtTime(0.001, time + 0.11);
      body.connect(bGain);
      bGain.connect(trackGains.drums);
      body.start(time);
      body.stop(time + 0.12);
      body.onended = () => {
        body.disconnect();
        bGain.disconnect();
      };
      return;
    }

    if (hit.voice === "clap") {
      // 3x micro-slap bandpass noise burst for classic 909/UKG clap
      const offsets = [0, 0.011, 0.022];
      for (let i = 0; i < offsets.length; i += 1) {
        const tHit = time + (offsets[i] ?? 0);
        const isTail = i === offsets.length - 1;
        const src = ctx.createBufferSource();
        src.buffer = noiseBuffer;
        const bp = ctx.createBiquadFilter();
        bp.type = "bandpass";
        bp.frequency.value = 1350;
        bp.Q.value = 1.4;
        const g = ctx.createGain();
        g.gain.setValueAtTime(vel * (isTail ? 0.52 : 0.36), tHit);
        g.gain.exponentialRampToValueAtTime(0.001, tHit + (isTail ? 0.18 : 0.032));
        src.connect(bp);
        bp.connect(g);
        g.connect(trackGains.drums);
        src.start(tHit);
        src.stop(tHit + (isTail ? 0.19 : 0.035));
        src.onended = () => {
          src.disconnect();
          bp.disconnect();
          g.disconnect();
        };
      }
      return;
    }

    if (hit.voice === "closedHat" || hit.voice === "openHat") {
      const dur = hit.voice === "openHat" ? 0.27 : 0.048;
      const src = ctx.createBufferSource();
      src.buffer = noiseBuffer;
      const hp = ctx.createBiquadFilter();
      hp.type = "highpass";
      hp.frequency.value = 7200;
      const bp = ctx.createBiquadFilter();
      bp.type = "bandpass";
      bp.frequency.value = 9800;
      bp.Q.value = 0.85;
      const g = ctx.createGain();
      g.gain.setValueAtTime(vel * (hit.voice === "openHat" ? 0.34 : 0.28), time);
      g.gain.exponentialRampToValueAtTime(0.0008, time + dur);
      src.connect(hp);
      hp.connect(bp);
      bp.connect(g);
      g.connect(trackGains.drums);
      src.start(time);
      src.stop(time + dur + 0.01);
      src.onended = () => {
        src.disconnect();
        hp.disconnect();
        bp.disconnect();
        g.disconnect();
      };
      return;
    }

    if (hit.voice === "rim") {
      const osc = ctx.createOscillator();
      const bp = ctx.createBiquadFilter();
      const g = ctx.createGain();
      osc.type = "triangle";
      osc.frequency.setValueAtTime(1680, time);
      osc.frequency.exponentialRampToValueAtTime(720, time + 0.025);
      bp.type = "bandpass";
      bp.frequency.value = 1650;
      bp.Q.value = 3.0;
      g.gain.setValueAtTime(vel * 0.48, time);
      g.gain.exponentialRampToValueAtTime(0.001, time + 0.038);
      osc.connect(bp);
      bp.connect(g);
      g.connect(trackGains.drums);
      osc.start(time);
      osc.stop(time + 0.045);
      osc.onended = () => {
        osc.disconnect();
        bp.disconnect();
        g.disconnect();
      };
      return;
    }

    // shaker
    const src = ctx.createBufferSource();
    src.buffer = noiseBuffer;
    const bp = ctx.createBiquadFilter();
    bp.type = "bandpass";
    bp.frequency.value = 8400;
    bp.Q.value = 2.0;
    const g = ctx.createGain();
    g.gain.setValueAtTime(0.001, time);
    g.gain.linearRampToValueAtTime(vel * 0.2, time + 0.012);
    g.gain.exponentialRampToValueAtTime(0.0008, time + 0.055);
    src.connect(bp);
    bp.connect(g);
    g.connect(trackGains.drums);
    src.start(time);
    src.stop(time + 0.06);
    src.onended = () => {
      src.disconnect();
      bp.disconnect();
      g.disconnect();
    };
  }

  function triggerBassNote(
    note: SymbolicNote,
    time: number,
    durationSec: number,
    prevPitch: number | null,
    state: SymbolicLoopState
  ): void {
    if (!isTrackAudible(state, "bass")) return;
    const params = state.tracks.bass.synth;
    const vel = clamp(note.velocity / 127, 0.08, 1);
    const targetFreq = midiToFrequency(note.pitch);
    const startFreq = prevPitch !== null && params.glideSec > 0.004 ? midiToFrequency(prevPitch) : targetFreq;
    const dur = Math.max(0.06, durationSec);
    const rel = clamp(params.releaseSec, 0.03, 0.6);

    // Dual detuned Reese oscillators + dedicated pure mono sine sub
    const oscA = ctx.createOscillator();
    const oscB = ctx.createOscillator();
    const subOsc = ctx.createOscillator();
    oscA.type = "sawtooth";
    oscB.type = "sawtooth";
    subOsc.type = "sine";

    oscA.detune.value = -9;
    oscB.detune.value = 9;

    oscA.frequency.setValueAtTime(startFreq, time);
    oscB.frequency.setValueAtTime(startFreq, time);
    subOsc.frequency.setValueAtTime(startFreq, time);

    if (params.glideSec > 0.004 && startFreq !== targetFreq) {
      const glideEnd = time + Math.min(params.glideSec, dur * 0.65);
      oscA.frequency.exponentialRampToValueAtTime(targetFreq, glideEnd);
      oscB.frequency.exponentialRampToValueAtTime(targetFreq, glideEnd);
      subOsc.frequency.exponentialRampToValueAtTime(targetFreq, glideEnd);
    }

    const reeseGain = ctx.createGain();
    reeseGain.gain.value = clamp(1 - params.subMix * 0.55, 0.25, 0.9);
    const subGain = ctx.createGain();
    subGain.gain.value = clamp(params.subMix, 0.1, 1.0);

    const filter = ctx.createBiquadFilter();
    filter.type = "lowpass";
    const baseCut = clamp(params.cutoffHz, 80, 4000);
    filter.Q.value = clamp(params.resonance, 0.5, 16);
    filter.frequency.setValueAtTime(clamp(baseCut * 2.1, 120, 6000), time);
    filter.frequency.exponentialRampToValueAtTime(baseCut, time + Math.min(0.14, dur * 0.7));

    const shaper = ctx.createWaveShaper();
    shaper.curve = currentBassDriveCurve;

    const env = ctx.createGain();
    const atk = clamp(params.attackSec, 0.003, 0.08);
    env.gain.setValueAtTime(0.0008, time);
    env.gain.linearRampToValueAtTime(vel * 0.62, time + atk);
    env.gain.setValueAtTime(vel * 0.54, time + dur);
    env.gain.exponentialRampToValueAtTime(0.0008, time + dur + rel);

    oscA.connect(reeseGain);
    oscB.connect(reeseGain);
    reeseGain.connect(filter);
    filter.connect(shaper);
    shaper.connect(env);

    subOsc.connect(subGain);
    subGain.connect(env);
    env.connect(trackGains.bass);

    const stopAt = time + dur + rel + 0.02;
    oscA.start(time);
    oscB.start(time);
    subOsc.start(time);
    oscA.stop(stopAt);
    oscB.stop(stopAt);
    subOsc.stop(stopAt);

    oscA.onended = () => {
      oscA.disconnect();
      oscB.disconnect();
      subOsc.disconnect();
      reeseGain.disconnect();
      subGain.disconnect();
      filter.disconnect();
      shaper.disconnect();
      env.disconnect();
    };
  }

  function triggerChordNote(
    note: SymbolicNote,
    time: number,
    durationSec: number,
    state: SymbolicLoopState
  ): void {
    if (!isTrackAudible(state, "chords")) return;
    const params = state.tracks.chords.synth;
    const vel = clamp(note.velocity / 127, 0.08, 1);
    const freq = midiToFrequency(note.pitch);
    const dur = Math.max(0.06, durationSec);
    const rel = clamp(params.releaseSec, 0.05, 0.8);

    const filter = ctx.createBiquadFilter();
    filter.type = params.voice === "dub_chord" ? "bandpass" : "lowpass";
    filter.Q.value = clamp(params.resonance, 0.5, 10);
    const cut = clamp(params.cutoffHz, 300, 16000);
    filter.frequency.setValueAtTime(clamp(cut * 1.4, 400, 18000), time);
    filter.frequency.exponentialRampToValueAtTime(cut, time + Math.min(0.18, dur));

    const env = ctx.createGain();
    const atk = clamp(params.attackSec, 0.003, 0.05);
    env.gain.setValueAtTime(0.0005, time);
    env.gain.linearRampToValueAtTime(vel * 0.16, time + atk);
    env.gain.exponentialRampToValueAtTime(vel * 0.09, time + dur);
    env.gain.exponentialRampToValueAtTime(0.0005, time + dur + rel);

    const oscs: OscillatorNode[] = [];
    const subGains: GainNode[] = [];

    if (params.voice === "m1_organ") {
      // Classic UKG/House M1-style percussive organ additive harmonics
      const ratios: Array<[number, number, OscillatorType]> = [
        [1, 0.55, "sine"],
        [2, 0.35, "sine"],
        [3, 0.18, "triangle"],
        [4, 0.12, "sine"],
      ];
      for (const [mult, weight, type] of ratios) {
        const o = ctx.createOscillator();
        const g = ctx.createGain();
        o.type = type;
        o.frequency.setValueAtTime(freq * mult, time);
        o.detune.value = (mult - 1) * (params.detuneCents * 0.4);
        g.gain.value = weight;
        o.connect(g);
        g.connect(filter);
        oscs.push(o);
        subGains.push(g);
      }
    } else {
      const o1 = ctx.createOscillator();
      const o2 = ctx.createOscillator();
      o1.type = params.voice === "dub_chord" ? "sawtooth" : "triangle";
      o2.type = "sawtooth";
      o1.frequency.setValueAtTime(freq, time);
      o2.frequency.setValueAtTime(freq, time);
      o1.detune.value = -params.detuneCents;
      o2.detune.value = params.detuneCents;
      o1.connect(filter);
      o2.connect(filter);
      oscs.push(o1, o2);
    }

    filter.connect(env);
    env.connect(trackGains.chords);

    const stopAt = time + dur + rel + 0.02;
    for (const o of oscs) {
      o.start(time);
      o.stop(stopAt);
    }
    const firstOsc = oscs[0];
    if (firstOsc) {
      firstOsc.onended = () => {
        for (const o of oscs) o.disconnect();
        for (const g of subGains) g.disconnect();
        filter.disconnect();
        env.disconnect();
      };
    }
  }

  function triggerLeadNote(
    note: SymbolicNote,
    time: number,
    durationSec: number,
    state: SymbolicLoopState
  ): void {
    if (!isTrackAudible(state, "lead")) return;
    const params = state.tracks.lead.synth;
    const vel = clamp(note.velocity / 127, 0.08, 1);
    const freq = midiToFrequency(note.pitch);
    const dur = Math.max(0.05, durationSec);
    const rel = clamp(params.releaseSec, 0.04, 0.6);

    const osc = ctx.createOscillator();
    osc.type = params.waveform;
    osc.frequency.setValueAtTime(freq, time);

    // Subtle pitch/filter vibrato LFO
    const lfo = ctx.createOscillator();
    const lfoGain = ctx.createGain();
    lfo.frequency.setValueAtTime(clamp(params.lfoRateHz, 0.1, 12), time);
    lfoGain.gain.setValueAtTime(clamp(params.lfoDepth, 0, 1) * 18, time);
    lfo.connect(lfoGain);
    lfoGain.connect(osc.detune);

    const filter = ctx.createBiquadFilter();
    filter.type = "lowpass";
    filter.Q.value = clamp(params.resonance, 0.5, 14);
    const baseCut = clamp(params.cutoffHz, 300, 18000);
    const peakCut = clamp(baseCut + params.envDepthHz, 400, 18500);
    filter.frequency.setValueAtTime(peakCut, time);
    filter.frequency.exponentialRampToValueAtTime(baseCut, time + Math.min(0.16, dur));

    const env = ctx.createGain();
    const atk = clamp(params.attackSec, 0.003, 0.06);
    env.gain.setValueAtTime(0.0006, time);
    env.gain.linearRampToValueAtTime(vel * 0.24, time + atk);
    env.gain.exponentialRampToValueAtTime(vel * 0.14, time + dur);
    env.gain.exponentialRampToValueAtTime(0.0006, time + dur + rel);

    osc.connect(filter);
    filter.connect(env);
    env.connect(trackGains.lead);

    const stopAt = time + dur + rel + 0.02;
    osc.start(time);
    lfo.start(time);
    osc.stop(stopAt);
    lfo.stop(stopAt);

    osc.onended = () => {
      osc.disconnect();
      lfo.disconnect();
      lfoGain.disconnect();
      filter.disconnect();
      env.disconnect();
    };
  }

  function dispose(): void {
    for (const id of TRACK_IDS) {
      trackGains[id].disconnect();
    }
    drumsFilter.disconnect();
    bassMonoBus.disconnect();
    dryBus.disconnect();
    delayInput.disconnect();
    delayLeft.disconnect();
    delayRight.disconnect();
    delayTone.disconnect();
    delayFeedback.disconnect();
    delayMerger.disconnect();
    reverbSend.disconnect();
    reverbHpf.disconnect();
    convolver.disconnect();
    drumReverbTap.disconnect();
    masterFilter.disconnect();
    masterCompressor.disconnect();
    safetyClipper.disconnect();
    masterVolume.disconnect();
  }

  applyContinuousParams(initialState, 0);

  return {
    ctx,
    applyContinuousParams,
    triggerDrumHit,
    triggerBassNote,
    triggerChordNote,
    triggerLeadNote,
    dispose,
  };
}
