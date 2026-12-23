import { cloneLoopState, type SymbolicLoopState } from "../state/loopState";
import { createSynthGraph, type SynthEngineGraph } from "./synthEngine";

export type QuantizeMode = "loop_boundary" | "next_bar";

export interface QueuedStateSwap {
  nextState: SymbolicLoopState;
  label: string;
  quantizeMode: QuantizeMode;
  targetBarZeroIndexed: number;
}

export interface TransportPhase {
  playing: boolean;
  globalStep: number;
  barIndex: number; // 0-indexed continuous bar counter
  barInLoop: number; // 0 .. loopBars - 1
  beatInBar: number; // 0 .. 3
  stepInBar: number; // 0 .. 15
  stepInLoop: number; // 0 .. (loopBars * 16 - 1)
}

export interface TransportCallbacks {
  onPhase?: (phase: TransportPhase) => void;
  onStateSwapped?: (appliedState: SymbolicLoopState, barNumber1Based: number, label: string) => void;
  onStateQueued?: (targetBarNumber1Based: number, label: string) => void;
}

export const SCHEDULE_AHEAD_SEC = 0.12;
export const LOOKAHEAD_TICK_MS = 25;

/**
 * Duration of one 16th-note step in seconds.
 */
export function sixteenthStepDurationSec(bpm: number): number {
  const safeBpm = Math.max(90, Math.min(160, bpm));
  return 60 / safeBpm / 4;
}

/**
 * Swing offset in seconds applied to odd 16th steps (steps 1, 3, 5, ..., 15).
 * swing = 50 -> 0s (straight), swing = 60 -> +20% of a 16th step (classic UKG 2-step swing).
 */
export function swingOffsetForStepSec(stepIndex: number, bpm: number, swingPct: number): number {
  if (stepIndex % 2 === 0) return 0;
  const clamped = Math.max(50, Math.min(72, swingPct));
  return ((clamped - 50) / 50) * sixteenthStepDurationSec(bpm);
}

/**
 * Computes the next 0-indexed bar where a queued structural patch will land.
 * - `loop_boundary` (default): next bar satisfying `bar % loopBars === 0` (e.g., Bar 5 on a 4-bar loop).
 * - `next_bar`: immediate next bar downbeat (`currentBar + 1`).
 */
export function computeNextQuantizedBar(
  currentGlobalStep: number,
  loopBars: number,
  quantizeMode: QuantizeMode = "loop_boundary"
): number {
  const safeLoopBars = Math.max(1, Math.min(8, Math.round(loopBars)));
  const currentBar = Math.floor(Math.max(0, currentGlobalStep) / 16);
  if (quantizeMode === "next_bar") {
    return currentBar + 1;
  }
  const nextCycleIndex = Math.floor(currentBar / safeLoopBars) + 1;
  return nextCycleIndex * safeLoopBars;
}

/**
 * Pure check for whether a queued state swap should execute at `globalStep`.
 * Only fires on exact bar downbeats (`globalStep % 16 === 0`) when bar reaches `targetBarZeroIndexed`
 * (or on `bar % loopBars === 0` for `loop_boundary`).
 */
export function shouldApplyQueuedSwapAtStep(
  globalStep: number,
  loopBars: number,
  queued: QueuedStateSwap | null
): boolean {
  if (!queued) return false;
  if (globalStep % 16 !== 0) return false;
  const bar = Math.floor(globalStep / 16);
  if (bar < queued.targetBarZeroIndexed) return false;
  if (queued.quantizeMode === "loop_boundary") {
    return bar % Math.max(1, loopBars) === 0;
  }
  return true;
}

/**
 * Schedules all audio events for a single 16th-note step (`stepInLoop`) into `graph`
 * at exact Web Audio hardware time `stepTime`. Reusable across live `AudioContext`
 * and offline 48 kHz `OfflineAudioContext` bounce!
 */
export function scheduleStepIntoGraph(
  graph: SynthEngineGraph,
  state: SymbolicLoopState,
  stepInLoop: number,
  stepTime: number,
  lastBassPitchRef: { current: number | null }
): void {
  const stepSec = sixteenthStepDurationSec(state.bpm);
  const swingSec = swingOffsetForStepSec(stepInLoop, state.bpm, state.swing);
  const hitTime = stepTime + swingSec;
  const totalSteps = state.loopBars * 16;
  const normalizedStep = ((stepInLoop % totalSteps) + totalSteps) % totalSteps;
  const beatStart = normalizedStep * 0.25;
  const beatEnd = beatStart + 0.25;
  const beatSec = stepSec * 4;

  // 1. Drums
  for (const hit of state.tracks.drums.hits) {
    if (hit.step % totalSteps === normalizedStep) {
      graph.triggerDrumHit(hit, hitTime, state);
    }
  }

  // 2. Bass (tracks previous pitch for glide)
  for (const note of state.tracks.bass.notes) {
    const wrappedBeat = ((note.startBeat % (state.loopBars * 4)) + state.loopBars * 4) % (state.loopBars * 4);
    if (wrappedBeat >= beatStart - 1e-4 && wrappedBeat < beatEnd - 1e-4) {
      const subBeatOffset = Math.max(0, wrappedBeat - beatStart) * beatSec;
      const durSec = Math.max(0.05, note.durationBeats * beatSec);
      graph.triggerBassNote(note, hitTime + subBeatOffset, durSec, lastBassPitchRef.current, state);
      lastBassPitchRef.current = note.pitch;
    }
  }

  // 3. Chords
  for (const note of state.tracks.chords.notes) {
    const wrappedBeat = ((note.startBeat % (state.loopBars * 4)) + state.loopBars * 4) % (state.loopBars * 4);
    if (wrappedBeat >= beatStart - 1e-4 && wrappedBeat < beatEnd - 1e-4) {
      const subBeatOffset = Math.max(0, wrappedBeat - beatStart) * beatSec;
      const durSec = Math.max(0.05, note.durationBeats * beatSec);
      graph.triggerChordNote(note, hitTime + subBeatOffset, durSec, state);
    }
  }

  // 4. Lead / Arp
  for (const note of state.tracks.lead.notes) {
    const wrappedBeat = ((note.startBeat % (state.loopBars * 4)) + state.loopBars * 4) % (state.loopBars * 4);
    if (wrappedBeat >= beatStart - 1e-4 && wrappedBeat < beatEnd - 1e-4) {
      const subBeatOffset = Math.max(0, wrappedBeat - beatStart) * beatSec;
      const durSec = Math.max(0.05, note.durationBeats * beatSec);
      graph.triggerLeadNote(note, hitTime + subBeatOffset, durSec, state);
    }
  }
}

interface ScheduledStepMarker {
  time: number;
  phase: TransportPhase;
}

/**
 * Sample-accurate continuous lookahead transport isolating all Web Audio state
 * (strictly obeying `gemjam` `web-audio-synth-transport` architecture):
 * - Lazy AudioContext creation on first user gesture `start()`
 * - Sample-accurate lookahead scheduling via `AudioContext.currentTime`
 * - `requestAnimationFrame` visual playhead synced to scheduled Web Audio timestamps
 * - Zero stop/restart during live pattern/FX mutations via bar-quantized hot-swapping
 */
export class LiveTransport {
  private ctx: AudioContext | null = null;
  private graph: SynthEngineGraph | null = null;
  private state: SymbolicLoopState;
  private queuedSwap: QueuedStateSwap | null = null;
  private callbacks: TransportCallbacks;

  private isPlaying = false;
  private schedulerTimer: ReturnType<typeof setTimeout> | null = null;
  private rafId: number | null = null;

  private nextStepTime = 0;
  private scheduledGlobalStep = 0;
  private lastBassPitchRef: { current: number | null } = { current: null };
  private visualQueue: ScheduledStepMarker[] = [];
  private lastEmittedPhase: TransportPhase;

  constructor(initialState: SymbolicLoopState, callbacks: TransportCallbacks = {}) {
    this.state = cloneLoopState(initialState);
    this.callbacks = callbacks;
    this.lastEmittedPhase = {
      playing: false,
      globalStep: 0,
      barIndex: 0,
      barInLoop: 0,
      beatInBar: 0,
      stepInBar: 0,
      stepInLoop: 0,
    };
  }

  public getState(): SymbolicLoopState {
    return cloneLoopState(this.state);
  }

  public getQueuedSwap(): QueuedStateSwap | null {
    return this.queuedSwap;
  }

  public getPhase(): TransportPhase {
    return { ...this.lastEmittedPhase };
  }

  public isRunning(): boolean {
    return this.isPlaying;
  }

  private ensureAudioContext(): AudioContext {
    if (!this.ctx || this.ctx.state === "closed") {
      const AudioCtor =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      this.ctx = new AudioCtor();
      this.graph = createSynthGraph(this.ctx, this.state);
    }
    return this.ctx;
  }

  public async start(): Promise<void> {
    if (this.isPlaying) return;
    const ctx = this.ensureAudioContext();
    if (ctx.state === "suspended") {
      await ctx.resume();
    }
    if (!this.graph) {
      this.graph = createSynthGraph(ctx, this.state);
    }
    this.graph.applyContinuousParams(this.state, ctx.currentTime);

    this.isPlaying = true;
    this.scheduledGlobalStep = 0;
    this.visualQueue = [];
    this.lastBassPitchRef.current = null;
    this.nextStepTime = ctx.currentTime + 0.04;

    this.schedulerLoop();
    this.startPlayheadRaf();
  }

  public stop(): void {
    this.isPlaying = false;
    if (this.schedulerTimer !== null) {
      clearTimeout(this.schedulerTimer);
      this.schedulerTimer = null;
    }
    if (this.rafId !== null && typeof cancelAnimationFrame === "function") {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    this.visualQueue = [];
    this.queuedSwap = null;
    this.lastEmittedPhase = {
      playing: false,
      globalStep: 0,
      barIndex: 0,
      barInLoop: 0,
      beatInBar: 0,
      stepInBar: 0,
      stepInLoop: 0,
    };
    this.callbacks.onPhase?.(this.getPhase());
  }

  public dispose(): void {
    this.stop();
    if (this.graph) {
      this.graph.dispose();
      this.graph = null;
    }
    if (this.ctx && this.ctx.state !== "closed") {
      void this.ctx.close();
      this.ctx = null;
    }
  }

  /**
   * Applies continuous FX/mix/mute/swing/BPM tweaks smoothly WITHOUT interrupting playback.
   */
  public applyImmediate(nextState: SymbolicLoopState): void {
    this.state = cloneLoopState(nextState);
    if (this.graph && this.ctx) {
      this.graph.applyContinuousParams(this.state, this.ctx.currentTime);
    }
  }

  /**
   * Queues a structural pattern/preset/scene mutation to swap seamlessly on the next
   * bar boundary (`bar % loopBars === 0` by default, or `next_bar`).
   * If transport is stopped, applies immediately so offline edits reflect right away.
   */
  public queueStateSwap(
    nextState: SymbolicLoopState,
    label: string,
    quantizeMode: QuantizeMode = "loop_boundary"
  ): { appliedImmediately: boolean; targetBarNumber1Based: number } {
    if (!this.isPlaying) {
      this.state = cloneLoopState(nextState);
      if (this.graph && this.ctx) {
        this.graph.applyContinuousParams(this.state, this.ctx.currentTime);
      }
      this.callbacks.onStateSwapped?.(this.getState(), 1, label);
      return { appliedImmediately: true, targetBarNumber1Based: 1 };
    }

    const targetBarZero = computeNextQuantizedBar(
      this.scheduledGlobalStep,
      this.state.loopBars,
      quantizeMode
    );
    this.queuedSwap = {
      nextState: cloneLoopState(nextState),
      label,
      quantizeMode,
      targetBarZeroIndexed: targetBarZero,
    };
    this.callbacks.onStateQueued?.(targetBarZero + 1, label);
    return { appliedImmediately: false, targetBarNumber1Based: targetBarZero + 1 };
  }

  private schedulerLoop = (): void => {
    if (!this.isPlaying || !this.ctx || !this.graph) return;

    while (this.nextStepTime < this.ctx.currentTime + SCHEDULE_AHEAD_SEC) {
      if (shouldApplyQueuedSwapAtStep(this.scheduledGlobalStep, this.state.loopBars, this.queuedSwap)) {
        const swap = this.queuedSwap!;
        this.queuedSwap = null;
        this.state = cloneLoopState(swap.nextState);
        this.graph.applyContinuousParams(this.state, this.nextStepTime);
        const bar1Based = Math.floor(this.scheduledGlobalStep / 16) + 1;
        this.callbacks.onStateSwapped?.(this.getState(), bar1Based, swap.label);
      }

      const totalSteps = this.state.loopBars * 16;
      const stepInLoop = this.scheduledGlobalStep % totalSteps;
      scheduleStepIntoGraph(
        this.graph,
        this.state,
        stepInLoop,
        this.nextStepTime,
        this.lastBassPitchRef
      );

      const barIndex = Math.floor(this.scheduledGlobalStep / 16);
      const stepInBar = this.scheduledGlobalStep % 16;
      this.visualQueue.push({
        time: this.nextStepTime,
        phase: {
          playing: true,
          globalStep: this.scheduledGlobalStep,
          barIndex,
          barInLoop: barIndex % this.state.loopBars,
          beatInBar: Math.floor(stepInBar / 4),
          stepInBar,
          stepInLoop,
        },
      });

      this.nextStepTime += sixteenthStepDurationSec(this.state.bpm);
      this.scheduledGlobalStep += 1;
    }

    this.schedulerTimer = setTimeout(this.schedulerLoop, LOOKAHEAD_TICK_MS);
  };

  private startPlayheadRaf(): void {
    if (typeof requestAnimationFrame !== "function") return;
    const tick = () => {
      if (!this.isPlaying || !this.ctx) return;
      const now = this.ctx.currentTime;
      let latest: TransportPhase | null = null;
      while (this.visualQueue.length > 0 && (this.visualQueue[0]?.time ?? Infinity) <= now) {
        const marker = this.visualQueue.shift();
        if (marker) latest = marker.phase;
      }
      if (latest) {
        this.lastEmittedPhase = latest;
        this.callbacks.onPhase?.(latest);
      }
      this.rafId = requestAnimationFrame(tick);
    };
    this.rafId = requestAnimationFrame(tick);
  }
}
