"""Step 1 of the judge redo: turn the 150 people's pairs into three blind Google Forms of 50 pairs each.

Writes data/judge_redo/form.gs, a Google Apps Script. Paste it into script.google.com and run makeForms():
it creates the three forms and logs their links. Nothing names a model, a persona or a writer.
Each part mixes the three kinds (SemEval, robot openers, robot tags) in a seeded order. Every pair needs at least
3 voters, so each part needs at least 3 people; one person may do several parts.
Votes come back as each form's response CSV; judge_redo/score.py reads them as {pair_id, voter, choice}.

Usage (repo root):
    python3 -m judge_redo.make_form     # -> data/judge_redo/form.gs
"""
import json
import pathlib
import random

DATA = pathlib.Path(__file__).resolve().parent.parent / "data" / "judge_redo"
SEED = "judge-redo-form-v1"
PARTS = 3
CHOICES = ["Joke A", "Joke B", "Both equal"]
TITLE = "Which joke is funnier? Part {n} of 3"
INTRO = ("You'll see 50 pairs of short jokes. For each pair, pick the one you find funnier, or 'Both equal'. "
         "Go with your first reaction; there are no right answers. Some jokes are lines from a robot comedian's "
         "stand-up bit: the setup tells you where the line goes. Takes about 15 minutes.")


def setup_text(item: dict) -> str:
    if item["kind"] == "headline":
        return f'Written for this news headline: "{item["headline"]}"'
    if item["kind"] == "wordpair":
        return f"Written to include the words: {item['word1']}, {item['word2']}"
    s = f'A robot comedian\'s bit. Premise: "{item["premise"]}"'
    if item.get("lines"):
        s += "\nThe bit so far:\n" + "\n".join(f"- {t}" for t in item["lines"])
    role = {"opener": "the opening line", "tag": "the next line", "closer": "the closing line"}[item["role"]]
    return s + f"\nBoth jokes are candidates for {role}."


def question(n: int, pair: dict) -> dict:
    return {"pair_id": pair["pair_id"], "title": f"Pair {n} ({pair['pair_id']}): which is funnier?",
            "help": f"{setup_text(pair['item'])}\n\nJoke A: {pair['a']['joke']}\n\nJoke B: {pair['b']['joke']}"}


def main():
    pairs = [json.loads(x) for x in open(DATA / "pairs.jsonl")]
    rng = random.Random(SEED)
    people = [p for p in pairs if p["human"]]
    parts = [[] for _ in range(PARTS)]
    for kind in ("semeval", "opener", "tag"):  # deal each kind round-robin so every part gets a mix
        ps = rng.sample([p for p in people if p["kind"] == kind], sum(p["kind"] == kind for p in people))
        for i, p in enumerate(ps):
            parts[min(range(PARTS), key=lambda k: len(parts[k]))].append(p)
    forms = []
    for n, part in enumerate(parts, 1):
        rng.shuffle(part)
        forms.append({"title": TITLE.format(n=n), "intro": INTRO,
                      "questions": [question(i, p) for i, p in enumerate(part, 1)]})
    gs = f"""// Paste into a new project at script.google.com, then Run > makeForms. The log shows the three form links.
const FORMS = {json.dumps(forms, ensure_ascii=False, indent=1)};
const CHOICES = {json.dumps(CHOICES)};

function makeForms() {{
  FORMS.forEach(function (spec) {{
    const form = FormApp.create(spec.title).setDescription(spec.intro).setProgressBar(true).setCollectEmail(false);
    form.addTextItem().setTitle("Your initials (so your answers count once)").setRequired(true);
    spec.questions.forEach(function (q, i) {{
      if (i > 0 && i % 10 === 0) form.addPageBreakItem().setTitle("Pairs " + (i + 1) + " to " + Math.min(i + 10, spec.questions.length));
      form.addMultipleChoiceItem().setTitle(q.title).setHelpText(q.help).setChoiceValues(CHOICES).setRequired(true);
    }});
    Logger.log(spec.title + ": " + form.getPublishedUrl() + "  (edit: " + form.getEditUrl() + ")");
  }});
}}
"""
    (DATA / "form.gs").write_text(gs)
    key = {f"part{n}": [q["pair_id"] for q in f["questions"]] for n, f in enumerate(forms, 1)}
    (DATA / "form_key.json").write_text(json.dumps(key, indent=1))
    print("parts:", [len(f["questions"]) for f in forms], "->", DATA / "form.gs")


if __name__ == "__main__":
    main()
