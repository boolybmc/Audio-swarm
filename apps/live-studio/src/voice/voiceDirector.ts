/**
 * Hands-Free Silent Voice Director (`SpeechRecognition` / `webkitSpeechRecognition`).
 * Strictly ZERO TTS/speechSynthesis, ZERO audio pausing, ZERO blocking modals.
 * Supports:
 * - Hands-Free Continuous listening (auto-restarts cleanly without touching audio)
 * - Push-to-Talk (`Space` bar hold outside text inputs)
 * - Quick Text Command fallback
 */

export type VoiceMode = "off" | "hands_free" | "push_to_talk";

export interface VoiceDirectorCallbacks {
  onTranscript?: (transcript: string, isFinal: boolean) => void;
  onCommand?: (command: string) => void;
  onStatusChange?: (status: {
    mode: VoiceMode;
    listening: boolean;
    supported: boolean;
    message?: string;
  }) => void;
}

interface SpeechRecognitionAlternativeLike {
  transcript: string;
}

interface SpeechRecognitionResultLike {
  isFinal: boolean;
  length: number;
  [index: number]: SpeechRecognitionAlternativeLike | undefined;
}

interface SpeechRecognitionEventLike {
  resultIndex: number;
  results: {
    length: number;
    [index: number]: SpeechRecognitionResultLike | undefined;
  };
}

interface SpeechRecognitionErrorEventLike {
  error?: string;
}

interface SpeechRecognitionLike {
  continuous: boolean;
  interimResults: boolean;
  lang: string;
  onresult: ((ev: SpeechRecognitionEventLike) => void) | null;
  onerror: ((ev: SpeechRecognitionErrorEventLike) => void) | null;
  onend: (() => void) | null;
  onstart: (() => void) | null;
  start(): void;
  stop(): void;
  abort(): void;
}

type SpeechRecognitionCtor = new () => SpeechRecognitionLike;

function getSpeechRecognitionCtor(): SpeechRecognitionCtor | null {
  if (typeof window === "undefined") return null;
  const win = window as unknown as {
    SpeechRecognition?: SpeechRecognitionCtor;
    webkitSpeechRecognition?: SpeechRecognitionCtor;
  };
  return win.SpeechRecognition ?? win.webkitSpeechRecognition ?? null;
}

export class SilentVoiceDirector {
  private mode: VoiceMode = "off";
  private recognition: SpeechRecognitionLike | null = null;
  private listening = false;
  private pttHeld = false;
  private restartTimer: ReturnType<typeof setTimeout> | null = null;
  private lastDispatchedText = "";
  private lastDispatchedAtMs = 0;
  private callbacks: VoiceDirectorCallbacks;
  private keydownHandler: ((ev: KeyboardEvent) => void) | null = null;
  private keyupHandler: ((ev: KeyboardEvent) => void) | null = null;

  constructor(callbacks: VoiceDirectorCallbacks = {}) {
    this.callbacks = callbacks;
    this.bindSpacebarPtt();
  }

  public isSupported(): boolean {
    return getSpeechRecognitionCtor() !== null;
  }

  public getMode(): VoiceMode {
    return this.mode;
  }

  public isListening(): boolean {
    return this.listening;
  }

  public setMode(nextMode: VoiceMode): void {
    this.mode = nextMode;
    this.clearRestartTimer();

    if (nextMode === "off") {
      this.pttHeld = false;
      this.stopRecognition();
      this.emitStatus("Mic off · Text command ready");
      return;
    }

    if (!this.isSupported()) {
      this.emitStatus("Web Speech API unavailable in this browser — use Quick Text Command");
      return;
    }

    if (nextMode === "hands_free") {
      this.startRecognition(true);
      this.emitStatus("Hands-Free Continuous Mic LIVE");
    } else {
      this.stopRecognition();
      this.emitStatus("Push-to-Talk ready — hold Space to direct");
    }
  }

  public submitTextCommand(text: string): void {
    const clean = text.trim();
    if (!clean) return;
    this.callbacks.onTranscript?.(clean, true);
    this.callbacks.onCommand?.(clean);
  }

  public dispose(): void {
    this.mode = "off";
    this.clearRestartTimer();
    this.stopRecognition();
    if (typeof window !== "undefined") {
      if (this.keydownHandler) window.removeEventListener("keydown", this.keydownHandler);
      if (this.keyupHandler) window.removeEventListener("keyup", this.keyupHandler);
    }
  }

  private bindSpacebarPtt(): void {
    if (typeof window === "undefined") return;

    const isEditable = (target: EventTarget | null): boolean => {
      if (!(target instanceof HTMLElement)) return false;
      const tag = target.tagName;
      return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || target.isContentEditable;
    };

    this.keydownHandler = (ev: KeyboardEvent) => {
      if (this.mode !== "push_to_talk") return;
      if (ev.code !== "Space" || ev.repeat || isEditable(ev.target)) return;
      ev.preventDefault();
      if (!this.pttHeld) {
        this.pttHeld = true;
        this.startRecognition(false);
        this.emitStatus("Listening (Space held)...");
      }
    };

    this.keyupHandler = (ev: KeyboardEvent) => {
      if (this.mode !== "push_to_talk") return;
      if (ev.code !== "Space" || !this.pttHeld) return;
      ev.preventDefault();
      this.pttHeld = false;
      this.stopRecognition();
      this.emitStatus("Push-to-Talk ready — hold Space to direct");
    };

    window.addEventListener("keydown", this.keydownHandler);
    window.addEventListener("keyup", this.keyupHandler);
  }

  private startRecognition(continuous: boolean): void {
    const Ctor = getSpeechRecognitionCtor();
    if (!Ctor) return;
    this.stopRecognition();

    const rec = new Ctor();
    rec.continuous = continuous;
    rec.interimResults = true;
    rec.lang = "en-US";

    rec.onstart = () => {
      this.listening = true;
      this.emitStatus(
        this.mode === "hands_free" ? "Hands-Free Continuous Mic LIVE" : "Listening (Space held)..."
      );
    };

    rec.onresult = (ev: SpeechRecognitionEventLike) => {
      let interim = "";
      for (let i = ev.resultIndex; i < ev.results.length; i += 1) {
        const result = ev.results[i];
        const transcript = result?.[0]?.transcript?.trim() ?? "";
        if (!transcript) continue;
        if (result?.isFinal) {
          this.dispatchTranscript(transcript);
        } else {
          interim = transcript;
        }
      }
      if (interim) {
        this.callbacks.onTranscript?.(interim, false);
      }
    };

    rec.onerror = (ev: SpeechRecognitionErrorEventLike) => {
      const errCode = ev.error || "unknown";
      if (errCode === "not-allowed" || errCode === "service-not-allowed") {
        this.mode = "off";
        this.listening = false;
        this.emitStatus("Mic permission blocked — use Quick Text Command");
      } else if (errCode !== "no-speech" && errCode !== "aborted") {
        this.emitStatus(`Mic notice (${errCode}) — listening continues`);
      }
    };

    rec.onend = () => {
      this.listening = false;
      if (this.mode === "hands_free") {
        this.clearRestartTimer();
        this.restartTimer = setTimeout(() => {
          if (this.mode === "hands_free") {
            this.startRecognition(true);
          }
        }, 220);
      } else {
        this.emitStatus(
          this.mode === "push_to_talk"
            ? "Push-to-Talk ready — hold Space to direct"
            : "Mic off · Text command ready"
        );
      }
    };

    this.recognition = rec;
    try {
      rec.start();
    } catch {
      this.listening = false;
    }
  }

  private stopRecognition(): void {
    if (this.recognition) {
      try {
        this.recognition.stop();
      } catch {
        // Already stopped
      }
      this.recognition = null;
    }
    this.listening = false;
  }

  private clearRestartTimer(): void {
    if (this.restartTimer !== null) {
      clearTimeout(this.restartTimer);
      this.restartTimer = null;
    }
  }

  private dispatchTranscript(text: string): void {
    const now = Date.now();
    // Deduplicate identical final transcripts within 1.2s
    if (text.toLowerCase() === this.lastDispatchedText.toLowerCase() && now - this.lastDispatchedAtMs < 1200) {
      return;
    }
    this.lastDispatchedText = text;
    this.lastDispatchedAtMs = now;
    this.callbacks.onTranscript?.(text, true);
    this.callbacks.onCommand?.(text);
  }

  private emitStatus(message?: string): void {
    this.callbacks.onStatusChange?.({
      mode: this.mode,
      listening: this.listening,
      supported: this.isSupported(),
      message,
    });
  }
}
