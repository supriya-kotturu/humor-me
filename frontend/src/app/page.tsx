"use client";

import { useEffect, useState } from "react";
import { useShow, type ShowSetup, type ShowState } from "./useShow";
import { REACTIONS, isPauseKey, keyInput, ratingFor, reactionKeyFor, type Room } from "./reactionKeys";
import Waveform from "./Waveform";
import TonightPanel from "./TonightPanel";
import Lyrics from "./Lyrics";
import RoomStrip from "./RoomStrip";
import WriterPicker from "./WriterPicker";
import styles from "./page.module.css";

// [value the backend expects, what a first-time operator reads]
const VENUES: [string, string][] = [["bar", "Bar"], ["company_event", "Work event"], ["showcase", "Comedy showcase"]];
const ENERGIES: [string, string][] = [["low", "Quiet"], ["normal", "Normal"], ["high", "Lively"]];
const AGES: [string, string][] = [["teens", "Teens"], ["young_adults", "Young adults"], ["mixed", "Mixed ages"]];

const label = (options: [string, string][], value: string) => options.find(([v]) => v === value)?.[1] ?? value;

const ROOMS: { value: Room; title: string; body: string }[] = [
  { value: "sim", title: "Practice", body: "A pretend audience laughs on its own. Nothing to press. Best for a first try." },
  { value: "live", title: "Real audience", body: "People are watching. After each joke you press a key for how they reacted, then once more for the whole bit." },
];

const STATUS: Record<ShowState, string> = {
  idle: "",
  connecting: "Getting the robot ready. The first show can take a minute.",
  speaking: "",
  done: "That's the show!",
  error: "Can't reach the show server. Start the backend (see the README), then try again.",
};

export default function Home() {
  const {
    state, lyrics, analyser, start, room, reactionWindow, pressed, flash, notice, endStatus, rating, rate, react,
    paused, togglePause, writer,
  } = useShow();
  const [setup, setSetup] = useState<ShowSetup>({
    venue: "bar",
    energy: "normal",
    age: "mixed",
    operator: "",
    room: "sim",
    consent: false,
    debug: false,
  });
  const [debug, setDebug] = useState(false); // the show screen's own toggle, seeded from the setup form
  const [confirming, setConfirming] = useState(false);
  const busy = state === "connecting" || state === "speaking";
  // Display only; whether a press sends is decided in `react`. A simulated room opens windows too.
  const canReact = room === "live" && reactionWindow !== null;

  // Keys are read only during a show. No control can hold focus then (the form and dialog are gone and the
  // reaction buttons never take it), so a key press can't also click a button.
  useEffect(() => {
    if (!busy) return;
    const onKeyDown = (event: KeyboardEvent) => {
      const input = keyInput(event);
      if (isPauseKey(input)) {
        event.preventDefault();
        togglePause();
        return;
      }
      const key = reactionKeyFor(input);
      if (!key) return;
      event.preventDefault(); // Space would scroll the page
      react(key);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [busy, react, togglePause]);

  // The prompt owns the digit keys only while it is up; the form's fields are not on screen then.
  const ratingOpen = rating === "ask";
  useEffect(() => {
    if (!ratingOpen) return;
    const onKeyDown = (event: KeyboardEvent) => {
      const value = ratingFor(keyInput(event));
      if (value === null) return;
      event.preventDefault();
      rate(value);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [ratingOpen, rate]);

  const launch = () => {
    setConfirming(false);
    setDebug(!!setup.debug);
    start(setup);
    set({ consent: false }); // consent is for one show; the next one asks again
  };

  const onSubmit = (event: React.FormEvent) => {
    event.preventDefault();
    if (!setup.operator.trim()) return;
    if (setup.room === "live") setConfirming(true);
    else launch();
  };

  const set = (patch: Partial<ShowSetup>) => setSetup((s) => ({ ...s, ...patch }));

  // A row of buttons rather than a dropdown, so every option is visible at once.
  const choice = (name: "venue" | "energy" | "age", text: string, options: [string, string][]) => (
    <fieldset className={styles.choice}>
      <legend>{text}</legend>
      <div className={styles.chips}>
        {options.map(([value, shown]) => (
          <label key={value} className={setup[name] === value ? styles.chipOn : styles.chip}>
            <input type="radio" name={name} checked={setup[name] === value} onChange={() => set({ [name]: value })} />
            {shown}
          </label>
        ))}
      </div>
    </fieldset>
  );

  const ratingUp = rating === "ask" || rating === "saving";
  const showing = busy || ratingUp;
  const status = state === "done" && endStatus === "aborted" ? "The show ended early." : STATUS[state];

  return (
    <main className={showing ? styles.stage : styles.setupStage}>
      {!showing && (
        <header className={styles.header}>
          <h1>humor-me</h1>
          <p>A robot comedian that listens to the room. Pick a few settings, press Start, and it performs.</p>
        </header>
      )}
      <div className={showing ? styles.wave : styles.waveSmall} aria-hidden="true">
        <Waveform analyser={analyser} />
      </div>
      {busy && (
        // Under the wave because it stops the audio. Never takes focus, like the reaction buttons, so Space can't press it.
        <button
          type="button"
          tabIndex={-1}
          className={styles.pause}
          aria-pressed={paused}
          aria-label={paused ? "Resume (P)" : "Pause (P)"}
          title={paused ? "Resume (P)" : "Pause (P)"}
          onMouseDown={(e) => e.preventDefault()}
          onClick={togglePause}
        >
          <svg viewBox="0 0 24 24" width="22" height="22" aria-hidden="true">
            {paused ? <path d="M8 5v14l11-7z" fill="currentColor" /> : <path d="M7 5h4v14H7zM13 5h4v14h-4z" fill="currentColor" />}
          </svg>
        </button>
      )}
      {busy && (
        // A setting, not an action, so it sits in the corner. A switch, never a key: keys are reactions.
        <button
          type="button"
          role="switch"
          tabIndex={-1}
          className={styles.modeSwitch}
          aria-checked={debug}
          title="Show the spoken lines (debug). Keep off for an audience."
          onMouseDown={(e) => e.preventDefault()}
          onClick={() => setDebug((d) => !d)}
        >
          <span className={styles.modeLabel}>Lines</span>
          <span className={debug ? styles.trackOn : styles.track}>
            <span className={styles.thumb} />
          </span>
        </button>
      )}
      {showing && (
        <RoomStrip
          items={[
            ["Where", label(VENUES, setup.venue)],
            ["Mood", label(ENERGIES, setup.energy)],
            ["Ages", label(AGES, setup.age)],
            // The model actually speaking, as the server reports it (D-136), so a show on the wrong writer is caught on screen.
            ...(writer ? [["Writer", writer] as [string, string]] : []),
          ]}
        />
      )}
      {/* Audience mode: no line text anywhere in the page, only the wave. */}
      {state === "speaking" && debug && <Lyrics lyrics={lyrics} />}
      {state !== "speaking" && status && (
        <p className={styles.line} aria-live="polite">
          {status}
        </p>
      )}
      {notice && (
        <p className={styles.notice} role="alert">
          {notice}
        </p>
      )}

      {busy ? (
        <section className={styles.panel} aria-label="Reactions">
          <p className={canReact ? styles.windowOpen : styles.windowIdle} role="status">
            {paused
              ? "Paused. Press P or Resume to carry on."
              : room === "sim"
                ? "Practice show: the pretend audience reacts by itself. Just watch."
                : canReact
                  ? reactionWindow?.joke === null
                    ? "Rate the whole bit. How was it, start to finish? Press one key."
                    : "Now! How did the room react? Press one key."
                  : "Listen. Wait for the joke to finish."}
          </p>
          <div className={styles.buttons}>
            {REACTIONS.map(({ key, hint, name, meaning }) => {
              const lit = room === "live" ? pressed === key : flash === key;
              return (
                <button
                  key={key}
                  type="button"
                  tabIndex={-1}
                  className={`${styles.reaction} ${lit ? styles.lit : ""}`}
                  aria-pressed={lit}
                  onMouseDown={(e) => e.preventDefault()}
                  onClick={() => react(key)}
                >
                  <span className={styles.reactionName}>{name}</span>
                  <kbd className={styles.key}>{hint}</kbd>
                  <span className={styles.meaning}>{meaning}</span>
                </button>
              );
            })}
          </div>
        </section>
      ) : ratingUp ? (
        <section className={styles.panel} aria-label="Rating">
          <h2 className={styles.question}>How much did the audience enjoy the show?</h2>
          <div className={styles.row}>
            {[1, 2, 3, 4, 5].map((n) => (
              <button
                key={n}
                type="button"
                className={styles.rate}
                disabled={rating === "saving"}
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => rate(n)}
              >
                {n}
              </button>
            ))}
          </div>
          <p className={styles.scale}>
            <span>1 = not at all</span>
            <span>5 = loved it</span>
          </p>
          <button type="button" className={styles.secondary} disabled={rating === "saving"} onClick={() => rate(null)}>
            Skip
          </button>
        </section>
      ) : confirming ? (
        <section className={styles.dialog} role="alertdialog" aria-label="Confirm real audience">
          <h2 className={styles.question}>Before you start a real show</h2>
          <ul>
            <li>
              After each joke, press one key for what the room did: <kbd>W</kbd> big laugh, <kbd>K</kbd> laugh,{" "}
              <kbd>Space</kbd> chuckle, <kbd>D</kbd> silence.
            </li>
            <li>Every press is saved and teaches the robot, so press only what really happened.</li>
            <li>
              <kbd>P</kbd> pauses the show.
            </li>
          </ul>
          <div className={styles.row}>
            <button type="button" className={styles.secondary} onClick={() => setConfirming(false)}>
              Back
            </button>
            <button type="button" className={styles.go} onClick={launch} autoFocus>
              Got it, start
            </button>
          </div>
        </section>
      ) : (
        <form className={styles.form} onSubmit={onSubmit}>
          <section className={styles.step}>
            <h2>
              <span className={styles.num}>1</span> Who is in the audience?
            </h2>
            {choice("venue", "Where", VENUES)}
            {choice("energy", "Mood", ENERGIES)}
            {choice("age", "Ages", AGES)}
          </section>

          <section className={styles.step}>
            <h2>
              <span className={styles.num}>2</span> Who reacts to the jokes?
            </h2>
            <div className={styles.rooms}>
              {ROOMS.map(({ value, title, body }) => (
                <label key={value} className={setup.room === value ? styles.roomOn : styles.room}>
                  <input type="radio" name="room" checked={setup.room === value} onChange={() => set({ room: value })} />
                  <strong>{title}</strong>
                  <span>{body}</span>
                </label>
              ))}
            </div>
          </section>

          <section className={styles.step}>
            <h2>
              <span className={styles.num}>3</span> Your name
            </h2>
            <input
              className={styles.text}
              value={setup.operator}
              onChange={(e) => set({ operator: e.target.value })}
              placeholder="e.g. Jane Doe"
              aria-label="Your name"
              required
            />
            <p className={styles.help}>The comic or producer running this show. Saved with the show so we know who ran it.</p>
            <label className={styles.consent}>
              <input type="checkbox" checked={setup.consent} onChange={(e) => set({ consent: e.target.checked })} />
              Record the audience&apos;s sound. Tick only if they were told and said yes.
            </label>
          </section>

          <label className={styles.consent}>
            <input type="checkbox" checked={!!setup.debug} onChange={(e) => set({ debug: e.target.checked })} />
            Show the lines (debug). Leave off for an audience: reading a joke spoils it, they should only hear it.
          </label>

          {/* Closed by default; both panels still mount, so their defaults reach the setup unopened. */}
          <details className={styles.more}>
            <summary>More options (you can skip these)</summary>
            <WriterPicker onChange={(choice) => set(choice)} />
            <TonightPanel onChange={(tonight) => set({ tonight })} />
          </details>

          <button type="submit" className={styles.go} disabled={!setup.operator.trim()}>
            {state === "done" ? "Start another show" : "Start the show"}
          </button>
          {!setup.operator.trim() && <p className={styles.help}>Type your name in step 3 to start.</p>}
        </form>
      )}
    </main>
  );
}
