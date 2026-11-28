// Sound: one plucked note per mudra, made with Tone.js.
//
// Browsers only allow audio after a click, so Tone.js is loaded and started
// inside the first click (startSound), never on page load.

const TONE_URL = "https://cdn.jsdelivr.net/npm/tone@15.1.22/+esm";

let Tone = null;
let synth = null;
let starting = null;
let muted = false;

export function startSound() {
  starting ??= (async () => {
    Tone = await import(TONE_URL);
    await Tone.start();

    // a soft, bell-like pluck: FM synthesis with a fast decay
    const reverb = new Tone.Reverb({ decay: 5, wet: 0.35 }).toDestination();
    const delay = new Tone.FeedbackDelay({ delayTime: "8n.", feedback: 0.22, wet: 0.18 }).connect(reverb);
    synth = new Tone.PolySynth(Tone.FMSynth, {
      harmonicity: 3,
      modulationIndex: 5,
      oscillator: { type: "sine" },
      modulation: { type: "triangle" },
      envelope: { attack: 0.004, decay: 1.6, sustain: 0, release: 1.6 },
      modulationEnvelope: { attack: 0.002, decay: 0.35, sustain: 0, release: 0.4 },
    }).connect(delay);
    synth.volume.value = -9;
  })();
  return starting;
}

export async function playNote(note) {
  await startSound();
  if (muted) return;
  synth.triggerAttackRelease(note, 1.2);
}

export function setMuted(value) {
  muted = value;
  if (muted && synth) synth.releaseAll();
}

export const isMuted = () => muted;
