/**
 * Symbolic MIDI & Music Theory utilities following Google Creative Lab `gemjam`
 * `symbolic-midi-and-theory` skill contracts:
 * - Integer MIDI pitch (0..127, 60 = C4) as ground truth
 * - Beat-based symbolic timing (startBeat, durationBeats)
 * - Context-aware enharmonic pitch spelling (`spellPitch`, `pitchLabel`, `noteNameToMidi`)
 * - Krumhansl-Schmuckler key detection (`detectKey`) + Camelot DJ wheel mapping
 */

export interface SymbolicNote {
  id: string;
  pitch: number; // Integer 0..127 (60 = C4)
  velocity: number; // Integer 1..127
  startBeat: number; // Quarter-note offset >= 0
  durationBeats: number; // > 0
  channel?: number;
}

const VALID_MAJOR_KEYS = [
  "C", "G", "D", "A", "E", "B", "F#", "C#",
  "F", "Bb", "Eb", "Ab", "Db", "Gb", "Cb",
];
const VALID_MINOR_KEYS = [
  "Am", "Em", "Bm", "F#m", "C#m", "G#m", "D#m", "A#m",
  "Dm", "Gm", "Cm", "Fm", "Bbm", "Ebm", "Abm",
];
const MAJOR_ALIASES: Record<string, string> = {
  "G#": "Ab", "D#": "Eb", "A#": "Bb", "E#": "F", "B#": "C",
};
const MINOR_ALIASES: Record<string, string> = {
  Fbm: "Em", Cbm: "Bm", Gbm: "F#m", Dbm: "C#m",
};

const LETTERS = ["C", "D", "E", "F", "G", "A", "B"] as const;
const NATURAL_PITCHES = [0, 2, 4, 5, 7, 9, 11] as const;
const NATURAL_OFFSET: Record<string, number> = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 };
const SHARPS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"] as const;
const FLATS = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"] as const;
const FLAT_KEYS = new Set([
  "F", "Bb", "Eb", "Ab", "Db", "Gb", "Cb",
  "Dm", "Gm", "Cm", "Fm", "Bbm", "Ebm", "Abm",
]);

const MAJOR_TONIC_NAMES = ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"] as const;
const MINOR_TONIC_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B"] as const;
const MAJOR_PROFILE = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88];
const MINOR_PROFILE = [6.33, 2.68, 3.52, 5.38, 2.6, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17];

const CAMELOT_MAP: Record<string, string> = {
  Abm: "1A", "G#m": "1A", B: "1B", Cb: "1B",
  Ebm: "2A", "D#m": "2A", "F#": "2B", Gb: "2B",
  Bbm: "3A", "A#m": "3A", Db: "3B", "C#": "3B",
  Fm: "4A", Ab: "4B",
  Cm: "5A", Eb: "5B",
  Gm: "6A", Bb: "6B",
  Dm: "7A", F: "7B",
  Am: "8A", C: "8B",
  Em: "9A", G: "9B",
  Bm: "10A", D: "10B",
  "F#m": "11A", A: "11B",
  "C#m": "12A", E: "12B",
};

export function pitchClass(pitch: number): number {
  return ((Math.round(pitch) % 12) + 12) % 12;
}

export function midiToFrequency(pitch: number): number {
  return 440 * 2 ** ((pitch - 69) / 12);
}

export function parseKeySignature(keyStr?: string): string {
  if (!keyStr || typeof keyStr !== "string") return "Fm";
  const cleaned = keyStr
    .trim()
    .toLowerCase()
    .replace(/-?\s*flat|♭/g, "b")
    .replace(/-?\s*sharp|♯/g, "#")
    .replace(/\s+/g, "");
  const match = cleaned.match(/^([a-g])([#b]?)/);
  if (!match || !match[1]) return "Fm";
  const root = match[1].toUpperCase() + (match[2] ?? "");
  const minor = cleaned.includes("min") || cleaned.endsWith("m");
  if (minor) {
    const key = `${root}m`;
    return VALID_MINOR_KEYS.includes(key) ? key : (MINOR_ALIASES[key] ?? "Am");
  }
  return VALID_MAJOR_KEYS.includes(root) ? root : (MAJOR_ALIASES[root] ?? "C");
}

export function keyToCamelot(keyStr?: string): string {
  const canonical = parseKeySignature(keyStr);
  return CAMELOT_MAP[canonical] ?? "4A";
}

export function keyRootPitchClass(keyStr?: string): { tonicPc: number; isMinor: boolean } {
  const canonical = parseKeySignature(keyStr);
  const isMinor = canonical.endsWith("m");
  const root = isMinor ? canonical.slice(0, -1) : canonical;
  const letter = root[0] ?? "F";
  const acc = root[1] ?? "";
  const base = NATURAL_OFFSET[letter] ?? 5;
  const offset = acc === "#" ? 1 : acc === "b" ? -1 : 0;
  return { tonicPc: pitchClass(base + offset), isMinor };
}

function alterationFor(letterIndex: number, target: number): number {
  return ((target - (NATURAL_PITCHES[letterIndex] ?? 0) + 18) % 12) - 6;
}

function accidentalName(letterIndex: number, target: number): string {
  const alteration = alterationFor(letterIndex, target);
  const letter = LETTERS[letterIndex] ?? "C";
  return letter + (alteration < 0 ? "b".repeat(-alteration) : "#".repeat(alteration));
}

const spellingCache = new Map<string, readonly string[]>();

export function namesForKey(key: string): readonly string[] {
  const cached = spellingCache.get(key);
  if (cached) return cached;

  const minor = key.endsWith("m");
  const root = minor ? key.slice(0, -1) : key;
  const firstLetter = Math.max(0, LETTERS.indexOf((root[0] ?? "C") as (typeof LETTERS)[number]));
  const tonic =
    (NATURAL_PITCHES[firstLetter] ?? 0) + (root[1] === "#" ? 1 : root[1] === "b" ? -1 : 0);
  const isFlat = FLAT_KEYS.has(key);
  const names: string[] = [...(isFlat ? FLATS : SHARPS)];
  const intervals = minor ? [0, 2, 3, 5, 7, 8, 10] : [0, 2, 4, 5, 7, 9, 11];

  intervals.forEach((interval, degree) => {
    const target = pitchClass(tonic + interval);
    names[target] = accidentalName((firstLetter + degree) % 7, target);
  });

  const chromaticDegrees: ReadonlyArray<readonly [number, number]> = minor
    ? [
        [1, 1],
        [4, 2],
        [6, 3],
        [9, 5],
      ]
    : [
        [1, isFlat ? 1 : 0],
        [3, isFlat ? 2 : 1],
        [6, 3],
        [8, isFlat ? 5 : 4],
        [10, 6],
      ];

  for (const [interval, degree] of chromaticDegrees) {
    const target = pitchClass(tonic + interval);
    const letterIndex = (firstLetter + degree) % 7;
    if (Math.abs(alterationFor(letterIndex, target)) <= 1) {
      names[target] = accidentalName(letterIndex, target);
    }
  }

  if (minor) {
    const target = pitchClass(tonic + 11);
    names[target] = accidentalName((firstLetter + 6) % 7, target);
  }

  spellingCache.set(key, names);
  return names;
}

export function spellPitch(pitch: number, keySignature?: string): { name: string; octave: number } {
  const pc = pitchClass(pitch);
  const name = keySignature
    ? (namesForKey(parseKeySignature(keySignature))[pc] ?? SHARPS[pc] ?? "C")
    : (SHARPS[pc] ?? "C");
  const letterIdx = Math.max(0, LETTERS.indexOf((name[0] ?? "C") as (typeof LETTERS)[number]));
  const alteration = [...name.slice(1)].reduce(
    (sum, acc) => sum + (acc === "#" ? 1 : -1),
    0
  );
  return {
    name,
    octave: Math.round((pitch - (NATURAL_PITCHES[letterIdx] ?? 0) - alteration) / 12) - 1,
  };
}

export function pitchLabel(pitch: number, keySignature?: string): string {
  const { name, octave } = spellPitch(pitch, keySignature);
  return `${name}${octave}`;
}

export function noteNameToMidi(label: string): number | null {
  const match = label.trim().match(/^([A-Ga-g])([#b♯♭]*)(-?\d+)$/);
  if (!match || !match[1] || !match[3]) return null;
  const letter = match[1].toUpperCase();
  const accidentals = (match[2] ?? "").replace(/♯/g, "#").replace(/♭/g, "b");
  const octave = Number.parseInt(match[3], 10);
  const alteration = [...accidentals].reduce((s, c) => s + (c === "#" ? 1 : -1), 0);
  const midi = (octave + 1) * 12 + (NATURAL_OFFSET[letter] ?? 0) + alteration;
  if (midi < 0 || midi > 127) return null;
  return midi;
}

function pearson(a: number[], b: number[]): number {
  const n = a.length;
  const meanA = a.reduce((s, x) => s + x, 0) / n;
  const meanB = b.reduce((s, x) => s + x, 0) / n;
  let num = 0;
  let da = 0;
  let db = 0;
  for (let i = 0; i < n; i += 1) {
    const x = (a[i] ?? 0) - meanA;
    const y = (b[i] ?? 0) - meanB;
    num += x * y;
    da += x * x;
    db += y * y;
  }
  const den = Math.sqrt(da * db);
  return den === 0 ? 0 : num / den;
}

export function detectKey(
  notes: Array<{ pitch: number; durationBeats: number }>
): string | null {
  if (notes.length < 3) return null;
  const histogram = new Array<number>(12).fill(0);
  for (const note of notes) {
    const pc = pitchClass(note.pitch);
    histogram[pc] = (histogram[pc] ?? 0) + Math.max(0.1, note.durationBeats);
  }
  let best: { tonic: number; mode: "major" | "minor" } | null = null;
  let bestScore = Number.NEGATIVE_INFINITY;
  for (let tonic = 0; tonic < 12; tonic += 1) {
    for (const [mode, profile] of [
      ["major", MAJOR_PROFILE],
      ["minor", MINOR_PROFILE],
    ] as const) {
      const rotated = Array.from({ length: 12 }, (_, i) => profile[(i - tonic + 12) % 12] ?? 0);
      const score = pearson(histogram, rotated);
      if (score > bestScore) {
        bestScore = score;
        best = { tonic, mode };
      }
    }
  }
  if (!best) return null;
  const tonicName =
    best.mode === "minor"
      ? (MINOR_TONIC_NAMES[best.tonic] ?? "F")
      : (MAJOR_TONIC_NAMES[best.tonic] ?? "C");
  return `${tonicName} ${best.mode}`;
}

export function sortNotesByStart<T extends { startBeat: number }>(notes: T[]): T[] {
  return [...notes].sort((a, b) => a.startBeat - b.startBeat);
}

/**
 * Computes exact swung beat offset for a 16th-note grid step.
 * swing = 50 -> straight 16ths; swing = 60 -> classic UKG shuffle; swing = 66.7 -> triplet.
 */
export function stepToSwungBeats(stepIndex: number, swingPct: number): number {
  const clampedSwing = Math.max(50, Math.min(72, swingPct));
  const baseBeats = stepIndex * 0.25;
  if (stepIndex % 2 === 1) {
    const swingDelayBeats = ((clampedSwing - 50) / 50) * 0.25;
    return baseBeats + swingDelayBeats;
  }
  return baseBeats;
}

export function transposeNotesToKey(
  notes: SymbolicNote[],
  fromKey: string,
  toKey: string
): SymbolicNote[] {
  const src = keyRootPitchClass(fromKey);
  const dst = keyRootPitchClass(toKey);
  let delta = dst.tonicPc - src.tonicPc;
  if (delta > 6) delta -= 12;
  if (delta < -6) delta += 12;
  return notes.map((n) => ({
    ...n,
    pitch: Math.max(24, Math.min(108, n.pitch + delta)),
  }));
}
