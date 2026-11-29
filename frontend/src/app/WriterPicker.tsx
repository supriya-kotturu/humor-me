"use client";

import { useEffect, useRef, useState } from "react";
import styles from "./page.module.css";

const API = "http://localhost:8000";

type Writer = { model: string; label: string; installed: boolean };
type Prompt = { id: string; label: string };
const STEM_PROMPT = "gen-v7";
type Listing = {
  enabled: boolean;
  default: string | null;
  writers: Writer[];
  prompts?: Prompt[];
  default_prompt?: string;
  distinct_default?: boolean;
  stem_modes?: Prompt[];
  default_stem_mode?: string;
};
export type WriterChoice = { writer?: string; prompt?: string; distinct?: boolean; stem_mode?: string };

// Which local model writes tonight's jokes (D-127), which writer version it runs and whether the show picks the most
// different thread (D-129); gen-v7 also shows how its opening stem is enforced (D-130). Renders nothing when the backend has no local writer or cannot be reached: the show then
// starts with the server's own defaults.
export default function WriterPicker({ onChange }: { onChange: (choice: WriterChoice) => void }) {
  const [data, setData] = useState<Listing | null>(null);
  const [value, setValue] = useState("");
  const [prompt, setPrompt] = useState("");
  const [distinct, setDistinct] = useState(false);
  const [stemMode, setStemMode] = useState("");

  // The parent passes a new function on every render; calling it through a ref keeps the effects below from looping.
  const report = useRef(onChange);
  useEffect(() => {
    report.current = onChange;
  }, [onChange]);

  useEffect(() => {
    fetch(`${API}/writers`)
      .then((r) => r.json())
      .then((d: Listing) => {
        if (!d.enabled) return;
        const installed = d.writers.filter((w) => w.installed);
        const first = installed.find((w) => w.model === d.default) ?? installed[0];
        setData(d);
        const p = d.default_prompt ?? d.prompts?.[0]?.id;
        const x = d.distinct_default ?? false;
        setValue(first?.model ?? "");
        setPrompt(p ?? "");
        setDistinct(x);
        setStemMode(d.default_stem_mode ?? "");
        report.current({
          writer: first?.model,
          prompt: p,
          distinct: d.prompts ? x : undefined,
          stem_mode: p === STEM_PROMPT ? d.default_stem_mode : undefined,
        });
      })
      .catch(() => setData(null));
  }, []);

  if (!data) return null;
  const send = (next: { writer?: string; prompt?: string; distinct?: boolean; stem_mode?: string }) => {
    const c = { writer: value, prompt, distinct, stem_mode: stemMode, ...next };
    report.current({
      writer: c.writer || undefined,
      prompt: c.prompt || undefined,
      distinct: data.prompts ? c.distinct : undefined,
      stem_mode: c.prompt === STEM_PROMPT ? c.stem_mode || undefined : undefined,
    });
  };
  const pick = (model: string) => {
    setValue(model);
    send({ writer: model });
  };
  return (
    <>
      <label className={styles.field}>
        <span>Writer</span>
        <select value={value} onChange={(e) => pick(e.target.value)}>
          {!value && <option value="" disabled />}
          {data.writers.map((w) => (
            <option key={w.model} value={w.model} disabled={!w.installed}>
              {w.label}
              {w.installed ? "" : " (not installed)"}
            </option>
          ))}
        </select>
      </label>
      {data.prompts && (
        <>
          <label className={styles.field}>
            <span>Writer version</span>
            <select
              value={prompt}
              onChange={(e) => {
                setPrompt(e.target.value);
                send({ prompt: e.target.value });
              }}
            >
              {data.prompts.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.label}
                </option>
              ))}
            </select>
          </label>
          {prompt === STEM_PROMPT && data.stem_modes && (
            <label className={styles.field}>
              <span>Opening stem</span>
              <select
                value={stemMode}
                onChange={(e) => {
                  setStemMode(e.target.value);
                  send({ stem_mode: e.target.value });
                }}
              >
                {data.stem_modes.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label}
                  </option>
                ))}
              </select>
            </label>
          )}
          <label className={styles.consent}>
            <input
              type="checkbox"
              checked={distinct}
              onChange={(e) => {
                setDistinct(e.target.checked);
                send({ distinct: e.target.checked });
              }}
            />
            Pick the most different thread (D-129)
          </label>
          <p className={styles.hint}>Of the 3 drafts per bit, plays the one least like what this show already said (Exp 43: little effect with B, whose drafts usually open alike).</p>
        </>
      )}
      {!value && <p className={styles.hint}>No writer installed: run ollama create humor-qwen3-B -f Modelfile.B in data/dpo/train/gguf</p>}
    </>
  );
}
