import { cloneLoopState, type SymbolicLoopState } from "../state/loopState";

export const SCENE_SLOTS = ["A", "B", "C", "D"] as const;
export type SceneSlotId = (typeof SCENE_SLOTS)[number];

export const MAX_UNDO_HISTORY = 20;
const SCENES_STORAGE_KEY = "audio_swarm_live_scenes_v1";

export interface SavedSceneSlot {
  slot: SceneSlotId;
  label: string;
  savedAtIso: string;
  state: SymbolicLoopState;
}

/**
 * Pure Undo/Redo (last 20 states) + 4 Scene Slots (A / B / C / D) session safety net.
 * Strictly decoupled from Web Audio so it is 100% deterministic in Node unit tests.
 */
export class LiveSessionHistory {
  private current: SymbolicLoopState;
  private undoStack: SymbolicLoopState[] = [];
  private redoStack: SymbolicLoopState[] = [];
  private scenes: Record<SceneSlotId, SavedSceneSlot | null> = {
    A: null,
    B: null,
    C: null,
    D: null,
  };
  private activeScene: SceneSlotId | null = null;

  constructor(initialState: SymbolicLoopState, loadFromStorage = true) {
    this.current = cloneLoopState(initialState);
    if (loadFromStorage) {
      this.hydrateScenesFromStorage();
    }
  }

  public getCurrent(): SymbolicLoopState {
    return cloneLoopState(this.current);
  }

  public canUndo(): boolean {
    return this.undoStack.length > 0;
  }

  public canRedo(): boolean {
    return this.redoStack.length > 0;
  }

  public getUndoDepth(): number {
    return this.undoStack.length;
  }

  public getRedoDepth(): number {
    return this.redoStack.length;
  }

  /**
   * Commits a new state snapshot onto the Undo stack (capped at 20 snapshots)
   * and clears the Redo stack.
   */
  public pushState(nextState: SymbolicLoopState): SymbolicLoopState {
    this.undoStack.push(cloneLoopState(this.current));
    if (this.undoStack.length > MAX_UNDO_HISTORY) {
      this.undoStack.shift();
    }
    this.redoStack = [];
    this.current = cloneLoopState(nextState);
    return this.getCurrent();
  }

  /**
   * Updates current state in place (e.g. smooth slider drags) without flooding the Undo stack.
   */
  public replaceCurrentWithoutHistory(nextState: SymbolicLoopState): SymbolicLoopState {
    this.current = cloneLoopState(nextState);
    return this.getCurrent();
  }

  public undo(): SymbolicLoopState | null {
    const prev = this.undoStack.pop();
    if (!prev) return null;
    this.redoStack.push(cloneLoopState(this.current));
    if (this.redoStack.length > MAX_UNDO_HISTORY) {
      this.redoStack.shift();
    }
    this.current = cloneLoopState(prev);
    return this.getCurrent();
  }

  public redo(): SymbolicLoopState | null {
    const next = this.redoStack.pop();
    if (!next) return null;
    this.undoStack.push(cloneLoopState(this.current));
    if (this.undoStack.length > MAX_UNDO_HISTORY) {
      this.undoStack.shift();
    }
    this.current = cloneLoopState(next);
    return this.getCurrent();
  }

  public saveScene(slot: SceneSlotId, label?: string): SavedSceneSlot {
    const entry: SavedSceneSlot = {
      slot,
      label: label || `${this.current.name} (${this.current.bpm} BPM)`,
      savedAtIso: new Date().toISOString(),
      state: cloneLoopState(this.current),
    };
    this.scenes[slot] = entry;
    this.activeScene = slot;
    this.persistScenesToStorage();
    return entry;
  }

  public getScene(slot: SceneSlotId): SavedSceneSlot | null {
    const found = this.scenes[slot];
    return found ? { ...found, state: cloneLoopState(found.state) } : null;
  }

  public getAllScenes(): Record<SceneSlotId, SavedSceneSlot | null> {
    return {
      A: this.getScene("A"),
      B: this.getScene("B"),
      C: this.getScene("C"),
      D: this.getScene("D"),
    };
  }

  public getActiveScene(): SceneSlotId | null {
    return this.activeScene;
  }

  public recallScene(slot: SceneSlotId): SymbolicLoopState | null {
    const saved = this.scenes[slot];
    if (!saved) return null;
    this.activeScene = slot;
    return this.pushState(saved.state);
  }

  private persistScenesToStorage(): void {
    if (typeof localStorage === "undefined") return;
    try {
      localStorage.setItem(SCENES_STORAGE_KEY, JSON.stringify(this.scenes));
    } catch {
      // Ignore storage quota errors
    }
  }

  private hydrateScenesFromStorage(): void {
    if (typeof localStorage === "undefined") return;
    try {
      const raw = localStorage.getItem(SCENES_STORAGE_KEY);
      if (!raw) return;
      const parsed = JSON.parse(raw) as Partial<Record<SceneSlotId, SavedSceneSlot | null>>;
      for (const slot of SCENE_SLOTS) {
        const entry = parsed[slot];
        if (entry && entry.state && entry.state.tracks) {
          this.scenes[slot] = entry;
        }
      }
    } catch {
      // Ignore malformed stored scenes
    }
  }
}
