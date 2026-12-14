# Reading the Room: A Robot Comedian That Learns Its Audience, and the Limits of AI-Judged Humor

**Authors:** Supriya Kotturu, Tingyu Zhang. RL course final project, December 2026.

## Abstract

Humor has always been subjective. In this paper we try to mold it into a reinforcement learning problem and test
whether we can generate jokes that humans prefer. A contextual multi-armed bandit, the
director, runs the show: given the room's venue, energy and age, a Linear Upper Confidence Bound (LinUCB) algorithm
picks which of six comedic personas should give the best reward. We test it in a simulated room whose preferences
come from two sources: an LLM judge's ratings (HumorGen) and our own persona labels on 90,000 jokes from the rJokes
dataset. LinUCB learns which persona fits each room, keeping 96 to 97% of the laughs of an oracle that knows the room's
taste under both tastes, and under the judge's taste 18% more than always using the single best-rated persona, but it cannot detect when the audience's taste changes mid-show. No AI judge matched one
person's taste on held-out pairs, so we trained toward the judge whose own jokes that person ranked funniest, Claude
Haiku, and said so in every result. We train the joke writer with supervised fine-tuning and DPO on that judge's preferences, and this first writer beat the
untrained model in 11 of 15 blind votes. A second writer, trained on more varied topics, ranked level with it under
an AI judge (Claude Opus), and in a blind vote people did not prefer it over the first. It won 32 of 68 decided votes (47%),
short of the 60% we set as the bar to replace the first.

## 1. Introduction

LLMs can do almost anything. Models are intelligent enough to reason, implement, plan a trip, write code and much more. There's something that's still relevant and where we humans prefer a human touch. Writing, illustration, design, anything with taste. You could argue that LLMs already generate jokes, so what's different? Give it a list of jokes, or add a RAG and it will fetch a similar joke. But that restricts humor to a known set of stale one-liners. This is also why LLMs can write stories, but readers notice. In 2026 two novels were pulled by their publishers after readers flagged the prose as machine-like (Alter, 2026; Glorieux-Stryckman, 2026). Both authors deny it and AI detectors are unreliable, but people sensed something was off before anyone proved anything. We can easily make out the monotonous language and the lack of depth. We think humor is something very close to this.

Humor needs taste. But how does a comedian acquire this taste? What sets them apart from generic one-liner punchlines? How can they come up with "new bits/jokes" spontaneously? That's the million dollar question this project is trying to answer.

This project tries to relate comic generation with RL topics and see if we can mimic a stand-up comedian on a set. The goal is ambitious and this is just an exploratory interest. We believe LLMs can't do stand up. At least, not any good ones. We are just trying to find evidence of how bad it can get. The results turned out more mixed than that.

A new stand-up comedian is not a writer telling a lengthy story. They write bits - short relevant scenes that are funny. A
comedian tries a bit on a topic, hears how the room reacts, and adjusts the next bit. Picking their best bits
doesn't happen overnight. They try them at different open mic nights and events, keep the bits that get the biggest
laughs, and rework the rest for the next show to see if they land differently. A bit written for a high-energy crowd
at a bar might fall flat at a company event. These lessons build up over a career: the more shows a comedian does, the
more data points they have about what clicks with an audience. This loop is reinforcement learning (Figure 1).
Choosing a bit is an **action**, the room's laughter is the **reward**, the room itself (venue, energy, age) is the
**context**, and each show is an **episode** whose lessons carry into the next. Like a comedian, the learner needs
many shows before it knows a room.

![Figure 1. The comedian's loop as reinforcement learning](slides/img/04-the-comedian-s-loop-is-rl.png)

*Figure 1. The comedian's loop as reinforcement learning: trying a bit is the action, the room's laughter the reward, the room (venue, energy, age) the context, and each show an episode.*

Every comic has a personality that they carry through all their shows, and it is what makes them recognizable. Our
robot comedian likewise keeps one personality, a self-aware and slightly anxious robot, in every show. Within it, the
robot can take on different attitudes: before each bit, a director picks one of six comedic personas from HumorGen
(Neurotic, Cynic, Observer, Wordsmith, Optimist, Absurdist), using what it knows about the room (the venue, the
audience's energy and age) and what it has learned from the laughter in earlier shows. A writer, a small language
model, then writes the bit in that persona. This setup raises two questions. First, does a director that adapts to the
room beat performing one fixed persona everywhere? Second, can preference training make the writer's bits funnier to
people?

This paper makes four contributions.

1. **A simulated comedy room with two tastes**, one from an LLM judge's ratings and one from 90,000 persona-labelled Reddit jokes, in which a LinUCB director keeps 96 to 97% of an oracle's laughs and beats every fixed persona (section 6.1).
2. **A test of AI judges against a person before training on their labels.** No judge passed, and the person's own consistency sets a ceiling for any judge (section 6.2).
3. **Two rounds of writer training with SFT and DPO.** DPO lifts a writer in Claude's eyes but not in people's, and the training data shapes the writer most (sections 6.3, 6.4 and 7.2).
4. **A live show that runs end to end on a laptop**, with a safety filter that fails closed and every show logged for replay (sections 4.5 and 6.5).

Section 2 reviews related work, and section 3 frames the robot comedian, with the director as a contextual bandit and
the writer as a policy trained from preferences. Section 4 describes the methods, section 5 the experimental setup,
section 6 the results and section 7 an analysis of what worked and what did not. Section 8 concludes, and sections 9
and 10 cover limitations and ethics. The appendix holds the decision log, extra results and figures, a
reproduction of HumorGen, and example bits from each writer.

## 2. Related work

### 2.1 Computational humor generation

People have tried to make computers funny for about thirty years. The first systems
followed rules: JAPE built punning riddles from hand-written word patterns (Binsted and Ritchie, 1994), and later
systems filled word slots under constraints to produce narrow forms such as adult-humor substitutions (Valitutti et
al., 2013); Binsted et al. (2006) survey this period. Most research then turned to recognizing humor rather than
making it, starting with telling one-liners apart from ordinary sentences (Mihalcea and Strapparava, 2005), while
generation stayed limited to small forms such as puns (Chen et al., 2024) and knowledge-based punchlines (Zhang et
al., 2020). Large language models changed fluency but not taste: when Jentzsch and Kersting (2023) asked ChatGPT for
1,008 jokes, over 90% of them were the same 25 jokes repeated. Adding reasoning steps helps novelty more than
funniness: a multi-step pipeline wrote jokes that were less often already known than zero-shot GPT-4's, but almost
none were rated very funny (Tikhonov and Shtykovskiy, 2024). Two lines of work train for creativity instead.
Leap-of-Thought (CLoT) teaches a model to make non-obvious associations (Zhong et al., 2024), and LoL (Wang et al.,
2025) adds outside knowledge and a frozen humor judge that labels the model's fresh outputs for preference training.
We borrow LoL's idea of training from a judge's labels, but first test whether any judge agrees with a person.

### 2.2 Personas and robot comedy

HumorGen (Ajayi and Mitra, 2026a) writes jokes from six personas, each grounded in a theory of humor:
the Neurotic draws on relief theory, where a joke releases built-up tension, and the Cynic on superiority theory,
laughing at hypocrisy. An AI judge ranks the personas' jokes in head-to-head matches, and the winners are distilled
into a smaller model. The authors found that how the training data is chosen matters more than the training method or
the model size. Our own training points the same way (section 7.2). We use the six personas as our
director's choices, and their win rates as one of the simulated room's two tastes. For us, the personas are moods of
one robot, not separate characters.

Robots have performed comedy before, but never learned their material from the room. Robot
Manzai (Hayashi et al., 2008) had two robots perform a fixed Japanese double act, so the jokes never changed. Weber et
al. (2018) used reinforcement learning to adapt how a robot tells jokes to one listener's social signals. We instead
choose the material itself, by persona, for a whole room, and learn across shows. Our director is a contextual bandit:
before each bit it sees the room's venue, energy and age and picks a persona. LinUCB (Li et al., 2010) keeps a linear
score for each persona over these features and picks the one with the highest optimistic score, so it tries a persona
it knows little about before writing it off. Thompson sampling (Russo et al., 2018) samples a plausible score for each
persona and picks the best. Both learn through the features, so what the director learns in one bar carries over to
every other bar. That matters because there are 27 kinds of room and only a handful of shows. Section 6.1 tests whether this sharing pays off against always
performing the persona HumorGen's judge rated funniest.

### 2.3 Preference optimization and AI judges

Training a model from preferences means learning from answers of the form "A is
better than B". Christiano et al. (2017) first learned a reward model from such pairs, and InstructGPT (Ouyang et al.,
2022) made this the standard way to align language models, optimizing that reward with PPO (Schulman et al., 2017).
DPO (Rafailov et al., 2023) drops the separate reward model: it trains the model directly to make the preferred answer
more likely than the rejected one, relative to a frozen copy of itself, and it is how we train our writer. GRPO (Shao
et al., 2024) instead scores a group of answers to the same prompt and compares each with the group's average;
HumorGen's offline variant, O-GRPO, is close to reward-weighted regression (Peters and Schaal, 2007; Peng et al.,
2019). Collecting human preferences is slow, so many systems, LoL among them, let an LLM judge supply them. The
Bradley-Terry model (Bradley and Terry, 1952), the same curve behind Elo ratings (Elo, 1978), turns a judge's pairwise
wins into a ranking, and HumorRank (Ajayi and Mitra, 2026b) applies this tournament judging to humor. Judges are not
neutral, though: strong LLM judges agree with people over 80% of the time on general chat, about as often as people
agree with each other, but they favour the answer shown in one position and the longer answer (Zheng et al., 2023). Our data shows the same pull toward length, in Claude's judgments and
in the author's own blind votes (section 6.3). We therefore show every pair in both orders, count it only when both orders agree,
and report each writer's length beside its ranking. Humor is more personal than chat, so before training on any
judge's labels we test whether one agrees with a person (sections 4.4 and 6.2).

None of the work above has a comedian that reads a room, chooses its material by persona, and learns across shows, or
a writer trained on preferences that is checked against a person before it trusts a judge. This project builds both
and tests them in a simulated room and on a live stage. Choosing the persona is only a first step: the director could
also learn which topics a room enjoys (section 8).

## 3. The robot comedian

### 3.1 The units of a set

A stand-up set is built from **jokes** (setup, punchline, tags), grouped into **bits** (a few connected lines that
build on one premise) and ordered into a **set** (Figure 2). To fix these units and their scale, we studied the structure of 20
published specials, using transcripts from *Scraps from the Loft* locally with the site's permission and never
redistributing them. Nate Bargatze's *Hello World* (2023) tuned how we split a transcript into bits, and Mike
Birbiglia's special was held out to test it.

![Figure 2. The units of a set: the bit is the unit of decision and of reward, and a show of 8 bits is one episode. Appendix figure B1 shows the anatomy of one bit.](figures/units-of-a-set.png)

*Figure 2. The units of a set: the bit is the unit of decision and of reward, and a show of 8 bits is one episode. Appendix figure B1 shows the anatomy of one bit.*

### 3.2 The director as a contextual bandit

An **episode** is one show of 8 bits (about 10 minutes), each bit 5 jokes. Before each bit the director observes a
**context** x: the venue (bar, company event, showcase), the room's energy (low, normal, high) and the age group
(teens, young adults, mixed), set by the operator before the show, plus the last bit's persona and reward. The room
alone gives 27 kinds. The **action** a is one of the six personas (called modes in our code). The director decides once
per bit, not once per joke: a comedian commits to an attitude for a bit, and in our first simulator a per-joke
decision rewarded constant rotation rather than fitting the room. The **reward** r is the operator's single 0 to 3
rating of the whole bit, divided by 3 so that rewards lie between 0 and 1 like the simulator's. Earlier versions
averaged a 0 to 3 label per joke; we changed to one rating because a bit is judged by its whole arc, and a dead middle
line with a strong closer is still a good bit. The per-joke labels are still logged. The whole show's 1 to 5 rating is
the **reported outcome**, never the training reward: it is too rare to learn from. Raw laugh counts are not the reward
either, because telling many short jokes would game them. Detecting laughter from audio was the original plan for the
reward, but with one listener on a laptop it proved unworkable (section 9), so the operator's rating stands in for it
(Figure 3).

![Figure 3. One decision of the director: it reads the room, scores each persona with LinUCB, the writer performs the chosen persona, and the operator's rating of the whole bit updates that persona's model.](figures/director-step.png)

*Figure 3. One decision of the director: it reads the room, scores each persona with LinUCB, the writer performs the chosen persona, and the operator's rating of the whole bit updates that persona's model.*

The director is LinUCB (Li et al., 2010). It turns the context into a feature vector x of 12 numbers: a constant 1,
one switch each for the three venues, three energies and three ages, whether this persona was used in the last bit,
and the last bit's reward. For each persona a it keeps a matrix A_a, which records which contexts that persona has
been tried in, and a vector b_a, which adds up the rewards it got there. Its estimate of the persona's weights is
theta_a = A_a^-1 b_a. Before each bit it picks the persona with the highest optimistic score:

```
a* = argmax_a [ theta_a^T x  +  alpha * sqrt( x^T A_a^-1 x ) ]
```

The first term is the reward the persona is predicted to earn in this room. The second is an exploration bonus. It is
large when this room looks unlike the rooms the persona has been tried in, and it shrinks as evidence builds up, so an
untried persona gets a chance before it is written off. alpha sets the size of the bonus; we set it to 0.15, the
spread of a bit's reward from noise alone. After the bit, only the chosen persona learns:

```
A_a <- A_a + x x^T        b_a <- b_a + r x
```

Each A_a starts as the identity matrix, and the starting guess about a persona enters as its constant weight, which is
how the three starting guesses in section 4.3 are set. Because the weights are shared across rooms, a lesson from one
bar moves the estimate for every bar. In live shows the director also picks a random persona 20% of the time
(section 7.1).
<!-- Source: sim/policies.py (features, _Linear, LinUCB; alpha = BIT_REWARD_SD = 0.15); D-26 (LinUCB, uniform prior), D-58/D-68 (20% live exploration). -->

We treat this as a contextual bandit rather than a full Markov decision process, for three reasons. First, a bit's
persona mostly affects that bit's reward. The only carry-over is fatigue from repeating a persona, and the feature
"same persona as the last bit" already captures it. Second, one show is far too short to learn in: in our simulator,
whose room offsets we set by hand, telling the two best personas apart in one room would
take 14 to 177 shows if each
room were learned alone. Learning therefore has to carry across shows, and sharing what one room teaches with similar
rooms, through the context features, is the main lever. Third, we tried planning, and it lost. A show-long planner
using linear Q-learning, which planned exploration and fatigue within the show, did only slightly better than
LinUCB when the room's taste changed mid-show. After the change, its picks earned 80% of the best persona's expected
reward against LinUCB's 77%, a gain of 3 points where we had asked for at least 5 before running it. In ordinary shows it
chose much worse: the expected reward of its picks fell from 93% to 77% of the best persona's. The
bandit has one cost: the director cannot react when a room's taste changes mid-show. Section 7.1 measures that cost.

### 3.3 The writer as a policy trained from preferences

The writer is a small language model, Qwen3-4B-Instruct-2507 (4 billion parameters; Qwen Team, 2025), fine-tuned with LoRA adapters (Hu et al., 2022) and
compressed to 4 bits so that it runs on the laptop. Given the persona, the room and a topic, it writes one bit of five
lines. In RL terms the writer is a policy: for a prompt x, it gives a probability to every bit y it could write,
written pi(y | x). We train it in two steps. Supervised fine-tuning (SFT) shows it bits we want and makes them more
likely, one word at a time, like a student copying good examples. For a prompt $x$ and a target bit $y^{*}$, it minimises the
cross-entropy loss $\mathcal{L}_{\text{SFT}} = -\log \pi(y^{*} \mid x)$, averaged over the training set. Direct preference optimisation (DPO) learns from
pairs instead: for the same prompt, one bit was preferred (y_w) and one was rejected (y_l). DPO raises the preferred
bit's probability against the rejected one's, measured relative to a frozen copy of the writer from before training
(pi_ref):

```
L_DPO = -log sigmoid( beta [ log pi(y_w|x)/pi_ref(y_w|x) - log pi(y_l|x)/pi_ref(y_l|x) ] )
```

The frozen copy keeps the writer close to the language it already knows, and beta (0.1 for us) sets how far it may
move. This is reinforcement learning in disguise. The objective DPO optimises has the same solution as KL-regularised RL,
which maximises the reward of the writer's bits minus beta times how far the writer drifts from its frozen copy,
$\max_\pi \mathbb{E}[r(x,y)] - \beta\,\mathrm{KL}(\pi \,\|\, \pi_{\text{ref}})$. DPO reaches that policy from the
preference pairs directly, without fitting a separate reward model or sampling new bits during training (Rafailov et
al., 2023). At the start the writer equals its frozen copy, so the loss is ln 2, about 0.69; a loss below that means the
writer is learning the preference. The two parts of the robot learn differently. The director learns online, from the
operator's rating after every bit, show after show. The writer was trained offline, before any show, and the show logs
have not gone back into it yet (section 8). What DPO cannot tell us is whose preference to learn. Section 4.4 answers
that.

## 4. Methodology

This section builds the two learners framed in section 3. The director learns in a simulated room whose taste comes
from two sources (sections 4.1 to 4.3), the writer is trained from preferences (section 4.4), and the live show joins
them in front of a listener (section 4.5).

### 4.1 The simulated room

We can't run hundreds of real shows, so a simulated room stands in for the audience. It does not decide whether a joke
is funny; it tests whether a director adapts to the room. The room gives each persona a hidden liking. Only the
starting value comes from data: each persona's base liking is taken from one of two taste sources (section 4.2).
Everything else we made up. Venue, energy and age offsets raise or lower a persona in a kind of room. We chose them so
that the best persona changes with the room: Cynic in most bars, Observer at every company event and Absurdist at most
showcases, with four different personas best somewhere across the 27 rooms (Figure 4). Otherwise a single fixed
persona would win everywhere and there would be nothing to learn. Fatigue lowers a persona used in either of the last
two bits, by up to 0.3 when it is used bit after bit. Novelty gives a small "a robot is talking!" bump that fades over
the first ten or so jokes. The noise is set large on purpose, because humor ratings are noisy. Each joke's laugh
level, 0 to 3, is how many of three thresholds its hidden funniness clears, and a bit's reward is the mean level
divided by 3. The yardstick is an oracle that knows the hidden liking and always picks the best next persona. There is
something to learn. Counting laughs as the sum of a show's 40 laugh levels, in a room of normal energy and mixed ages
under the judge's taste, the oracle gets 47 to 50 laughs a show, the best single persona for the venue 43 to 47, and
random choice 38 to 41 (appendix table B1).

![Figure 4. The simulated room's best persona in each of the 27 kinds of room: it changes with the venue, and four personas are best somewhere.](../reports/figures/decision-plot/15-best-mode-by-room.png)

*Figure 4. The simulated room's best persona in each of the 27 kinds of room: it changes with the venue, and four personas are best somewhere.*

### 4.2 Where the room's taste comes from

**Taste 1: an AI judge.** The first taste comes from HumorGen. Its authors wrote jokes in all six personas, about 28,800 in total, and had an
LLM judge, Llama 3.3-70B, compare them in pairs. Each persona's win rate becomes its base liking in our room, through
0.3 + 2 x (win rate - 0.5). The formula is our choice, not measured: it centres an average persona at zero and scales
the gaps so that a venue can change which persona is best, as the room's other made-up offsets can. A much steeper
scale would make the Neurotic best everywhere, leaving nothing to learn. The Neurotic wins most often (63.4%, base
0.57), followed by the Absurdist (55.8%) and the Cynic (55.2%); the Wordsmith wins least (34.9%, base 0), because the
judge penalised forced puns. The spread from best to worst is 0.57 (appendix figure B2). This taste has a known weakness. When
the same judge saw a pair again with the order swapped, it kept its pick only 58.5% of the time, and it chose the
second-shown joke 69.8% of the time (appendix C). So part of this taste is a taste for whichever joke came second,
which is one more reason to check every result under a second taste, from people.

**Taste 2: what people upvote.** The second taste comes from people. rJokes (Weller and Seppi, 2020) holds about 400,000 jokes from Reddit's r/Jokes,
each with its upvote score, but no personas. We use it only for statistics about personas, never as joke text. To get
personas, a language model, Qwen2.5-7B, labelled each joke with one of the six on a GPU of the university cluster. We
fixed a stopping rule before starting: label until every persona's average score is known to within 0.02. After 30,000
jokes the rarest persona, the Optimist at 1.3% of jokes, was not there yet, so we extended the sample to 90,000, about
five hours of GPU time. To check the labels, the author read 105 of them by hand: 92% had the right persona. The
labeller also flagged offensive jokes, but it caught none of the 16 offensive jokes the author found, so we never used
its flags. Comparing personas fairly took one more step. Upvote levels differ from year to year, so each joke's score
became a percentile within its year. Longer jokes also get more upvotes: length moves a joke's percentile about twice
as much as its persona does. So each persona was compared only with jokes of the same year and a similar length, one
of ten length groups (appendix figure B3). This step mattered: comparing by raw averages would have put the Absurdist third, and
within length groups it falls to fifth.

**The two tastes side by side.** The two tastes agree only in part. Their rankings of the six personas correlate weakly, with a Spearman correlation of
0.20 to 0.37 depending on how the people's ranking is estimated (1 would be the same order, 0 no relation). Both put
the Neurotic above average and the Wordsmith last; the Wordsmith is last in at least 99.7% of resamples. They disagree
most on the Optimist, which people rank first and the judge fifth (Figure 5). People's differences between personas
are also small: their base liking spans 0.09, against the judge's 0.57. That does not show people care less about
persona. Upvotes are noisy, the personas were labelled after the jokes were written rather than written to order,
about one label in twelve is wrong, and an upvote is not a laugh in a room. Noisy upvotes and wrong labels pull the
differences toward zero, and the other two make the comparison unlike for like. A check over every other feature we
had found none that changes the people's ranking. So the two tastes are best read as strong and weak differences
between personas, not a wrong taste and a true one, and the choice of director in section 6.1 is checked under both.

![Figure 5. People's taste against the judge's: they agree only in part (Spearman rho 0.20 to 0.37).](figures/people-vs-judge.png)

*Figure 5. People's taste against the judge's: they agree only in part (Spearman rho 0.20 to 0.37).*

### 4.3 Directors compared

We compared five directors (Table 1).

| Director | How it picks a persona | Role in the comparison |
|---|---|---|
| Always Neurotic | The judge's favourite persona, every bit | Baseline: no learning, full trust in the judge |
| Random | At random | The floor |
| Epsilon-greedy | Keeps a separate average for every room and persona (162 in all); plays the best, explores at random 10% of the time | Learns each room alone |
| LinUCB | One linear model per persona over the room's features (72 weights), shared by every room; picks the highest optimistic score | Shares across rooms |
| Thompson sampling | The same features as LinUCB, but samples a plausible score for each persona instead of adding a bonus | Shares across rooms |

*Table 1. The five directors.*

### 4.4 Training the writer

The director picks the persona, and the writer turns it into a bit. Section 3.3 framed the writer as a policy trained
from preferences. This section describes which model learned, from whose preferences, and how it was trained and
judged.

**Choosing the student.** Before training anything we chose which model would learn. We compared Claude Haiku with two small models that run on
the laptop, bonsai-2 and Qwen3-4B-Instruct-2507, both with 4 billion parameters; a local model only counted if it fit
entirely on the laptop's graphics card, so the processor stayed free for the voice. In a blind ranking of the three on
30 prompts, the author put Haiku first on average (mean rank 1.67 against 2.17 for each small model), but its lead's
interval reached zero, so it was not clearly funnier (Figure 6). Haiku cannot be fine-tuned, so it became the bar for
the trained writer, and bonsai-2, slightly faster, ran the early live shows until the trained writer replaced it. Bonsai-2 is published without full-precision weights to train from, so the model we trained is
Qwen3-4B, which had tied it on funniness and trains on the university cluster.

![Figure 6. The author's blind ranking of three writers on 30 prompts (1 = funniest, 95% interval). Haiku leads, but not clearly, and the two small local models tie.](figures/writer-pick-funniness.png)

*Figure 6. The author's blind ranking of three writers on 30 prompts (1 = funniest, 95% interval). Haiku leads, but not clearly, and the two small local models tie.*

**Choosing a teacher.** Preference training needs thousands of labelled pairs, and the author's 120 ranked pairs took 12 to 16 hours, so an AI
judge had to label the rest. A judge only helps if it shares the author's taste, so we tested that before using one.
Each pair held two bits written by the same model for the same request. Sixty pairs went into the judge's prompt as
examples of what the author found funnier, and the other 60 were held out as the test. Every test pair was shown in
both orders, and only pairs the judge answered the same way both times counted, so an answer that only followed the
order was dropped (section 2). The bar, set in advance, required the whole 95% interval for agreement to sit above
50%. Claude Haiku went first. When it failed, Claude Opus took the same test with a stricter bar, because reusing a
test raises the chance of passing by luck. For scale, a second person also ranked 30 of the author's pairs blind.

<!-- Sources: D-123 (800 prompts, 3 versions, both orders, consistent pairs only), train_runs.json (S 728 rows, 2 epochs; B 186 steps, 1 epoch), D-124 (LoRA r16, V100, Q4_K_M about 2.5 GB, Ollama). -->

**Round 1.** The writer made its own training data. For 800 bit requests sent through the live request path, the
untrained Qwen3-4B wrote three versions each, and the safety filter removed unsafe ones. Claude Haiku compared the rest
in pairs, in both orders, and we kept a pair only if both orders agreed. SFT trained on each bit's most-preferred
version (728 bits, 2 epochs, learning rate 1e-4), then DPO on the 1,484 consistent pairs (1 epoch, learning rate 1e-5,
beta 0.1). Both used rank-16 LoRA on one V100, and the merged model is a 2.5 GB file served by Ollama. The result is
writer **B**. We also trained **S** (SFT only) and **C** (DPO on the author's 119 ranked pairs), and kept the untrained
base, **A**, as the baseline.

<!-- Sources: D-132 (I just 46%, 15 stems, 2,200 written, 869 rows, 208 stems), decisions-detail D-132 epoch curve (eval loss lowest at epoch 1), D-137 (4,940 pairs, 3,610 consistent, 3 epochs, 10% bits held out, epoch rule, S2e1D epoch 1, S2e1D2 epoch 2). -->

**Round 2.** Writer B opened most bits the same way. In its SFT data "I just" began 46% of bits, and only 15 openings
appeared. We rebuilt the data with a topic on every bit and no opening in more than 5% of bits, leaving 869 bits with
208 openings, and trained **S2** the same way. A 4-epoch run fit 60 held-out bits best after epoch 1, so we kept that
checkpoint, **S2e1**. S2e1 then wrote three versions of 2,200 bits, Haiku answered 3,610 of the resulting 4,940 pairs
consistently, and DPO ran 3 epochs with 10% of bits held out. DPO can widen the gap between preferred and rejected bits
while making both less likely, drifting away from what the judge liked. So a rule fixed before training picks the epoch
with the lowest held-out loss, but steps back one epoch if the preferred bits lost more likelihood than the gap gained.
We kept epoch 1 (**S2e1D**, the rule's pick) and epoch 2 (**S2e1D2**, the lowest loss).

<!-- Sources: Exp 38 (bar 10 of 15), D-139 (code metrics, Opus both orders), Exp 50 (Bradley-Terry with a length term), D-142 (people pick the default). -->

### 4.5 The live show

![Figure 7. The live system at a glance.](figures/architecture-report.png)

*Figure 7. The live system at a glance.*
<!-- figures/architecture-report.mmd: the repo's architecture chart redrawn for print (larger text, plain terms, the future laugh detector left out; section 7 covers it). -->

The live show runs the director and the trained writer together on one laptop (Figure 7). A browser screen lets the
operator set the room, pick the writer, approve tonight's news headlines and rate each bit. For each bit the backend
asks the director for a persona and gives the writer a topic, a headline on two bits of the show and an everyday topic
on the rest. It calls the writer three times in parallel (one 5-line version per call), checks every version with
the safety filter, and plays a safe version whose opening has not already been played this show, spoken by Kokoro (hexgrad, 2025), a
local text-to-speech model, on the CPU. After joke 3 the show guesses the next persona and writes that bit early.
Every event needed to replay a show (context, candidates, choice, persona, timing, ratings) is logged, and the
director relearns from all logs at each show start (appendix figure B4).
<!-- Sources: D-110 (three parallel calls), invariant 6 (log everything), D-56 (replay logs at show start). -->

## 5. Experimental setup

### 5.1 Datasets and data synthesis

Four sources of data feed the project. Twenty published stand-up specials, used locally with the transcript site's
permission, fixed the units of a set (section 3.1). HumorGen's judge ratings and our persona labels on 90,000 rJokes
jokes set the simulated room's two tastes (section 4.2). The writer's own output, labelled by Claude Haiku, gave its
training data in two rounds (section 4.4). The author's 120 hand-ranked pairs tested the judges, trained writer C and
measured how consistent one person's taste is.

### 5.2 Baselines

Each learner is compared with something that does not learn. The directors face an always-Neurotic director, the
persona HumorGen's judge rates funniest, and random choice, with an oracle that knows the room's hidden taste and an
exact planning optimum as ceilings (section 4.3). The trained writers face the untrained base, writer A, and aim for
Claude Haiku, which the author ranked first but which cannot be fine-tuned (section 4.4). The AI judges face the
author's own consistency, which caps how well any judge can match one person (section 6.2).

### 5.3 Implementation details and design decisions

The simulator, directors and evaluation scripts are written in Python, and the live backend runs on one laptop.
Writers are trained on the university cluster (section 4.4) and served by Ollama on the laptop's graphics card. Kokoro
speaks on the laptop's processor, and the safety filter's LLM check is Claude Haiku. Table 2 sums up the choices that
shaped the system and what each one cost. The director's own choices (one decision per bit, LinUCB, no in-show
planning, 20% exploration) are argued with their numbers in sections 3.2, 6.1 and 7.1, and every decision, with its
alternatives, is in appendix A.

<!-- Rewritten 2026-12-13 as one table without decision numbers (user's call). Sources: D-22; D-57, D-136; D-63, D-72,
D-73, D-100; D-107, D-124; D-121 to D-123; D-115; director rows D-25, D-26, D-29, D-30, D-42, D-47 to D-50, D-68.
Every row checked against docs/decisions.md. The full log with numbers is appendix A. -->

| Decision | What we gave up | Why |
|---|---|---|
| Build a simulated room before learning from comedy transcripts | A room whose taste is partly made up | We were behind schedule, and the legal footing for transcripts was unclear |
| A person rates each whole bit, instead of a laugh detector | An automatic reward that scales | One listener on a laptop rarely laughs aloud, and the microphone picks up noise |
| Safety that fails closed: word rules, then an AI check, and a hand-checked backup bit when unsure | Some good lines are blocked | No person approves the jokes before the robot speaks them |
| A small local writer instead of Claude Haiku | Some fluency | Haiku was not clearly funnier in a blind ranking (section 4.4), and only a local model can be trained |
| Train the writer on an AI judge's labels, and say so | A writer tuned to people | No judge matched the author's taste, but the author ranked Haiku's own bits above both small models, so its taste was the direction to move |
| Write the next bit while the current one plays | Wasted work when the guess is wrong | It removes 12 to 17 second waits; the director still decides at the bit's end, so learning is unchanged |

*Table 2. Key design decisions and their trade-offs.*

### 5.4 Evaluation protocols

Each director started from one of three guesses: all personas equal, the judge's taste, or a deliberately wrong taste
made by shuffling the judge's values. Every director played the same 10 careers of 300 shows, each show in one of the
27 rooms drawn at random, with the same rooms and the same audience randomness for every director. We score a director
by its laughs lost: in each bit, how many laughs it gave up by not picking the best next persona, summed over the
career. Lower is better.

For the writers, the author's blind votes are the main test. Each pair has one bit from each writer for the same
prompt, sides shuffled, and the author picks the funnier or a tie, against a bar fixed before voting. Votes are slow,
so every writer also gets code metrics (safety pass rate, repeated openings within a show, words per line) and a
round-robin tournament judged by Claude Opus, shown each pair in both orders and fitted with a Bradley-Terry model that
includes a length term. A vote by other people picks the live default.

## 6. Results

We report the director in simulation first (section 6.1), then the judge test that decides whose taste the writer
learns (section 6.2), the writers themselves (section 6.3), people's vote between the two best (section 6.4), and the
live show (section 6.5).

### 6.1 Which director learns best

Table 3 shows how each director did over a 300-show career under the judge's taste, starting from equal guesses.

| Director | First 10 shows | Last 50 shows | Laughs lost (300 shows) |
|---|---|---|---|
| Oracle | 50.8 ± 1.9 | 49.4 ± 1.0 | 0 |
| **LinUCB** | 44.7 ± 1.8 | 48.0 ± 1.1 | **728 ± 64** |
| Thompson sampling | 43.5 ± 2.4 | 48.2 ± 1.0 | 907 ± 58 |
| Epsilon-greedy | 40.3 ± 2.2 | 44.6 ± 1.1 | 2,493 ± 143 |
| Always Neurotic (baseline) | 41.7 ± 2.1 | 40.8 ± 0.9 | 4,026 ± 52 |
| Random | 40.5 ± 2.1 | 39.2 ± 1.0 | 4,264 ± 59 |

*Table 3. Laughs per show (sum of 40 joke levels, 0 to 3) and laughs lost against the oracle; mean ± 95% interval
over 10 careers.*

**Adapting beats any fixed persona.** LinUCB and Thompson sampling both reach about 48 laughs a show late in the career,
97% of the oracle and 18% more than always performing as the Neurotic. The advantage starts early, which matters for a
demo of a few shows: in the first 10 shows LinUCB already gets 44.7 laughs against the Neurotic's 41.7. LinUCB loses
fewer laughs than Thompson sampling overall because it gets there faster. The biggest gap is between the directors
that share what they learn across rooms and the one that does not: epsilon-greedy, which learns each room alone, loses
3.4 times more laughs than LinUCB. The head start barely matters: starting from the judge's taste or from a
deliberately wrong one ends within each other's intervals, and the early gap is at most 1.4 laughs. The oracle is not
quite the best possible director, because it picks the best next persona without planning around fatigue; a planner
that does gets 50.3 laughs a show against the oracle's 49.4. So LinUCB reaches 97% of the oracle and about 95% of the
best possible plan (Figure 8). We chose LinUCB starting from equal guesses: it lost the fewest laughs, had the
tightest interval of LinUCB's three starting guesses, and builds in no AI judge's taste.

![Figure 8. LinUCB against the oracle and the exact planning optimum, under both tastes.](figures/director-yardsticks.png)

*Figure 8. LinUCB against the oracle and the exact planning optimum, under both tastes.*

**The ranking holds under people's taste.** Under that taste (Figure 9), LinUCB gets 45.3 laughs a show
late in the career, 96% of the oracle and about 95% of the best possible plan, well above the best fixed persona
(36.5, the Absurdist). Random choice now beats every fixed persona, probably because no persona has much of a head
start under this taste and repeating one still tires the room, although we did not test that explanation. The result
is stronger than it looks, because people's differences between personas are six times smaller, so a director has less
to gain and still wins. It has one limit. With such small base differences, the made-up venue and age offsets mostly
decide which persona is best, so this shows that the choice of director does not depend on the taste, not how much
learning would help in a real room.

![Figure 9. Directors under both tastes: under people's taste LinUCB keeps 96% of the oracle.](figures/directors-two-tastes.png)

*Figure 9. Directors under both tastes: under people's taste LinUCB keeps 96% of the oracle.*

### 6.2 Judge agreement

With the director chosen, the rest of the results ask whether training made the writer funnier, and by whose taste.
The answer starts with the judge test of section 4.4.

**No judge shares the author's taste.** Table 4 shows how well each candidate agreed with the author.

| Candidate | Agreement with the author on held-out pairs |
|---|---|
| Claude Haiku | 24 of 46 consistent pairs, 52% (95% interval 38% to 66%) |
| Claude Opus | 25 of 53, 47% (33% to 62%) |
| A second person | 10 of 23, 43% (26% to 63%) |
| The author, re-ranking 20 of their own pairs | 12 of 20, 60% (71% ignoring ties) |

*Table 4. Agreement with the author, counting only pairs answered the same way in both orders.*

Every candidate failed (Table 4). Both AI judges sit near a coin flip with the author, and so does the second person,
so the problem is not only a weak judge. The last row explains part of it. When the author ranked 20 of their own
pairs again, they picked the same bit only 60% of the time, or 71% ignoring ties. Their underlying preference
therefore picks the same bit only about 72 to 82% of the time, and no judge could match their single answers more
often than that. Humor preference is noisy, even for one person. The two AI judges, though, agree with each other on
78% of pairs. They share a taste, and it is not the author's. We trained on Claude Haiku's labels anyway. In the
author's earlier blind ranking, Haiku's own bits came first, ahead of both small models (section 4.4), so Haiku's
taste was the direction we wanted the small writer to move, even though liking its jokes is not the same as it judging
like the author. Haiku also answered 77% of pairs the same way in both orders, Opus shares its taste, and labelling a
full training set costs a few dollars. Every trained writer in this paper is therefore trained toward Claude Haiku's
taste, not the audience's.

### 6.3 Writer comparison

<!-- Sources: metrics.md Exp 38 (11-3-1, bar 10; C 5-5-5; 535 vs 435 characters; longer bit 17 of 24; safety 78% vs 87%), train_runs.json (B final reward accuracy 0.85; C 0.97 after 3 epochs), D-137 table (B's chosen reward went negative). The earlier 62% to 79% quarter numbers had no source found, so they are replaced by the final 85%. Safety counts: Exp 38 table (141 of 180, 156 of 179). -->

**The first trained writer beats the base.** On 15 held-out prompts the author preferred writer B 11 times, the base 3
times, and tied 1, clearing the bar of 10 set before voting (Figure 10). A coin flip does that about 3% of the time. Writer C
tied the base 5-5-5, since 119 pairs are too few to learn a taste. Two caveats apply. B's bits are longer (535
characters against 435), and the longer bit won 17 of 24 decided votes. B's versions also pass the safety filter less
often, 141 of 180 against the base's 156 of 179. Over its one DPO epoch B ranked Haiku's preferred bit higher on
58% of training pairs at first and 77% by the end (appendix figure B5), while the preferred and rejected bits both became less likely, a known DPO side
effect that may explain the safety drop. C reached 97.5% of its training pairs only by seeing them three times.

![Figure 10. Blind votes: writer B beat the untrained base in 11 of 15 pairs.](figures/blind-votes.png)

*Figure 10. Blind votes: writer B beat the untrained base in 11 of 15 pairs.*

<!-- Sources: Exp 50 (894 consistent pairs; Elo table; length odds 2.3 per doubling; order unchanged without the length term); B minus S2 = 215 Elo, about 78% to win; Exp 37 (Opus 25 of 53 with the author; Haiku and Opus agree on 32 of 41 pairs); s2_eval_metrics.json safe threads (B 135/178, S2e1D2 146/180, A 155/176). -->

**Claude ranks the two DPO writers first.** Figure 11 ranks eight writers by Claude Opus over 894 pairs it answered the same way in both orders.
Appendix table B5 gives the numbers.

![Figure 11. Claude Opus's ranking of the eight writers on the Elo scale (S2e1 = 0, 95% interval). The two DPO writers, B and S2e1D2, tie at the top, and the other six sit within 67 Elo of each other.](figures/writer-tournament.png)

*Figure 11. Claude Opus's ranking of the eight writers on the Elo scale (S2e1 = 0, 95% interval). The two DPO writers, B and S2e1D2, tie at the top, and the other six sit within 67 Elo of each other.*
<!-- Cropped from reports/figures/decision-plot/exp50-elo.png (title, repo footnote and model ID removed), 2026-12-13. -->

The writers fall into two tiers. Writers S2e1D2 and B, the two trained with DPO on Haiku's labels, tie at the top. S2e1D, the rule's pick, was left out.
Writer B sits 215 Elo above S2, the best of the rest, about a 78% chance to win a pair. The other six, the untrained
base and every SFT-only writer among them, sit within 67 Elo of each other. By Claude's taste, DPO on Haiku's labels
lifts a writer and better SFT data alone does not. Two cautions apply. Opus matched the author on only 25 of 53 pairs, and it agrees with Haiku, the
DPO teacher, on 32 of 41, so the tournament partly measures how well a writer learned Claude's taste. DPO also costs
safety. Writer B passed the filter on 135 of 178 versions and S2e1D2 on 146 of 180, against the base's 155 of 176.

<!-- Example bits generated 2026-12-13 from data/dpo-s2/eval (each writer's first safe version; generated text only).
Selection rule: the first held-out prompts where all four writers have a safe version (e0000 to e0003); table uses e0001. -->
**The DPO writers escalate further.** Table 5 shows how four writers open and close a bit on the same request, the Neurotic in a
low-energy bar on the topic "the human mystery of a turn signal that is a suggestion". The prompt is the first
held-out one with an everyday topic where all four writers produced a safe version, so it is not picked for effect.
The two DPO writers build stranger, longer escalations, writer B towards a romance and S2e1D2 towards made-up
statistics, which fits the length preference in Claude's judgments. Writers A and S2 stay closer to the premise.
Appendix D gives the full five-line bits for four prompts.

| Writer | Line 1 (the premise) | Line 5 (the closer) |
|---|---|---|
| A | I've studied human behavior and discovered turn signals are never a request—they're a suggestion. | So when I blink, I’m not signaling a turn—I’m signaling, 'I’m here, I’m listening, I’m not a threat.' |
| B | I’ve studied turn signals for 10 years, and I still don’t know if they’re asking me to turn left or if they’re hinting at a romance. | So when someone blinks their turn signal, I now interpret it as: 'I’m not sure, but I’d like to explore a possibility—like a relationship.' |
| S2 | I’ve studied human behavior and I know that turn signals aren’t signals at all—they’re suggestions. | So when I see a turn signal, I don’t see a signal—I see a human trying to suggest they didn’t mean to turn, and I’m just here, analyzing it, like a robot in a room full of lies |
| S2e1D2 | Humans say 'turn' like it's a suggestion, but I've calculated the math of human deception in real-time. | So I now only obey turn signals that have a 300% confidence level, or I just... pretend I don't see them. Because I'm a robot with a human-sized anxiety. And I'm still not sure if I'm supposed to turn or just... sigh. |

*Table 5. The first and last lines of each writer's bit for the same request (appendix D2 has all five lines).*

### 6.4 Human evaluation

<!-- Sources: D-142 / Exp 51 (7 people, 12 pairs, two form versions, author skipped; bar 60% of >= 60 decided; power: coin flip reaches it 4% at 85 votes, 8% at 60; 32/36/16; 47%, Wilson 36% to 59%; 3 vs 4 people; hardware or percentages 63% vs 40%). -->

**People do not prefer the top-ranked writer.** To pick the live default we asked people, not Claude. Seven people
judged 12 blind pairs each, writer B against writer S2e1D2, in an anonymous form with two versions that swap the bit
order. The author's answers were left out because they were not blind. The bar, fixed before voting, was 60% of at
least 60 decided votes for S2e1D2. A coin-flip writer would reach it only 4 to 8% of the time. Of 84 votes, 32 went to S2e1D2, 36 to B and 16 were ties, so S2e1D2 won 32 of 68 decided votes (95% interval
36% to 59%; Figure 12). Three people leaned to S2e1D2 and four to B. The bar was missed and B stays the default, and since even
the interval's top is under 60%, more votes would likely not change that. The two writers Claude ranked joint first
are a tie to people. The pairs also avoided hardware and percentages, which S2e1D2 uses more than B.

![Figure 12. People's vote, S2e1D2 against B: 47% of decided votes, short of the 60% bar.](figures/people-vote.png)

*Figure 12. People's vote, S2e1D2 against B: 47% of decided votes, short of the 60% bar.*

### 6.5 The live show

<!-- Sources: PR #123 live check, 2026-12-12 (writer B; show 2 MATERIAL unset, show 3 everyday): topic 1/8 vs 7/8, 'I was built' openers 7/8 vs 0/8, hardware jokes in bits 2 to 8 7/35 vs 1/35. Safety: metrics.md set 2 rules + LLM 29/30 (bar 75%), Exp 19 held-out 71/71, clean 2/60, p95 3.61 s (Haiku, thinking off). Exp 22 acceptance run (Gemini; 3 sim + 1 live finished, valid rows, label spread; noise 0.121, band 0.075 to 0.225 = 0.5x to 1.5x of 0.15). Exp 31 / D-115 live (bonsai-2): 23 of 28, median wait 13.7 s to 0.0 s; deciding at joke 3 costs about 1.3 laughs a show. -->

**The whole loop runs live on one laptop.** The live show puts the director and the writer together in front of a listener (section 4.5). In two live shows with writer B on 12 December, everyday topics on the
bits without news changed the show as intended. It is two shows with one listener, an illustration rather than a
test, and the show without topics also had the repeat-avoiding pick on, which if anything shrinks the gap. Without everyday topics 1 of 8 bits had a topic and 7 of 8 opened with "I was
built". With them 7 of 8 had a topic, none opened that way, and played jokes naming hardware fell from 7 of 35 to 1 of
35. The safety filter is word rules followed by an LLM check. With Gemini as the check it caught 29 of 30 fresh, indirect
offensive lines (bar 75%). After the move to Claude Haiku it still caught all 71 held-out rule-breaking lines,
rejected 2 of 60 clean lines, and took 3.6 s per bit at the 95th percentile. Appendix B9 adds two checks from earlier versions of the system, which show that the simulator's
noise matches a live show and that writing the next bit early removes the wait between bits.

## 7. Analysis

The results leave three questions: where the director fails, what the training data did to the writer, and which ideas
in this project are new.

### 7.1 What the director cannot do

**The director cannot follow a room that turns mid-show.** When the room's taste changes halfway through a show, LinUCB falls from 95% to
80% of the oracle's laughs for the last four bits (Figure 13) and needs about 2.5 bits to find a good persona again, no faster than random
choice. Its estimates average hundreds of past shows, so one bad bit barely moves them, and its features can say that
a persona just failed but not that the room has turned. We tried to fix this in several ways. Each had to gain more than
the noise, by an amount fixed in advance, and none did. Telling the director how this persona's last bit landed, on top of the last bit's
reward it already sees, gained less than half a laugh a show, within the noise. Remembering tonight's results made it repeat whatever had just worked until the room tired of it, and
show-long planning lost in ordinary shows (section 3.2). Two choices for the live show came out of the same tests. A
future camera or laugh detector would score every joke, but updating the director after each joke lost slightly more
laughs than one update per bit, because five updates repeat one piece of evidence. Exploring a random persona 20% of
the time costs under half a laugh a show in most rooms, a price we pay for logs that can later evaluate other
directors. Appendix B8 lists every try.

![Figure 13. When the room's taste turns after bit 4 of 8, every director loses laughs in bits 5 to 8, and LinUCB's choices drop at once and stay down. Choice quality is how good the chosen persona is for the room (1 = the best persona).](figures/room-turns.png)

*Figure 13. When the room's taste turns after bit 4 of 8, every director loses laughs in bits 5 to 8, and LinUCB's choices drop at once and stay down. Choice quality is how good the chosen persona is for the room (1 = the best persona).*
<!-- Cropped from reports/figures/decision-plot/20-when-the-room-turns.png (footnotes removed), 2026-12-13. -->

### 7.2 What the training data does

Section 6.3 compared the writers by their votes and rankings. This section looks at what their training data did to
them, round by round.

<!-- Sources: s2_eval_metrics.json (top four S 78%, S2 68%; opener repeats A 29%, S 38%, S2 35%, S2e4 46%, S2e1 37%, S2e1D 67%; safety S2e1 89%, S2e1D 73%), decisions-detail D-132 addendum (35% vs 38%, interval -20 to +15), train_runs.json (S2 4 epochs: train 0.62 to 0.23, eval 0.60 to 0.73), D-137 result (held-out agreement 75.1 to 76.6%; every epoch flagged; I just 27% chosen vs 26% rejected). Dropped: 'copied training lines word for word' and '96% in training' (no source). Counts from s2_eval_metrics.json: top four S 45 of 58, S2 40 of 59; opener repeats A 14/48, S 18/47, S2 17/48, S2e4 22/48, S2e1D 31/46; safety S2e1 160/179, S2e1D 132/180. 292 of 381 = 76.6% of the validation pairs at epoch 2 (D-137). -->

**Varied data spread openings across bits, but not within a show.** On 60 held-out prompts the four
commonest openings began 40 of 59 bits from writer S2 and 45 of 58 from writer S. Within an 8-bit show, S2 reused an earlier opening
in 17 of 48 later bits, S in 18 of 47, and the untrained base in only 14 of 48. Training made the habit worse, and
better data barely undid it. Training longer overfit (appendix figure B6). Over four epochs the training loss fell from 0.62 to
0.23 while the held-out loss rose from 0.60 to 0.73, and the 4-epoch model reused openings in 22 of 48 later bits. DPO
on writer S2e1 matched Haiku on 292 of 381 held-out pairs at best, but in every epoch the preferred bits lost more likelihood
than the gap gained, so the rule stepped back to epoch 1. DPO also revived the habit. Haiku's preferred and rejected
bits opened alike ("I just" in 27% and 26%), so DPO got no signal about openings, and writer S2e1D reused one in 31 of 46
later bits. It passed the safety filter on 132 of 180 versions, against S2e1's 160 of 179.

<!-- Sources: Exp 47 (D-134): B 17 of 36, S2 2 of 40, paired +42 points (25 to 58), B with everyday topics 2 of 40; Exp 27 (D-111): +21 points (12 to 30) on 80 prompts; Exp 48 (D-135): base 67% and 70%, S2 60%; D-133 (S2 trained on connected-only bits). Exp 27 n100: connected threads 51.5% to 72.1% on the 80 new prompts, judge v2 (trusted on bonsai, 15 of 20 with the user); Exp 48: base 20/30 and 21/30, S2 18/30 and 18/30; Exp 46: judge v2 said connected to 20 of 20 qwen3 bits, the user to 16. -->

**Topics in the training data kept the writer off its own hardware.** Writer B learned mostly from prompts without a
topic, and when a live bit had none it joked about its own battery and chips. On the same 40 live slots (30 without a
topic, 10 with a headline), B put 17 of its 36 written bits on hardware and writer S2 put 2 of 40 (Table 6). B also had DPO,
so this supports HumorGen's finding that data matters most rather than proving it. Giving B an everyday topic at show
time cut it to 2 of 40, so every live bit now gets a topic.

*Table 6. Bits about the robot's own hardware on the live path, 30 of 40 bits without a topic (judged by Claude
Haiku, blind to the writer).*

| Writer | Training data | Hardware bits (of 40 slots) |
|---|---|---|
| B | most prompts had no topic | 17 of 36 written (47%) |
| S2 | a topic on every bit; no opening phrase above 5% | 2 of 40 (5%) |

**Coherence came from the prompt, not from training.** Asking the writer for lines that build on each other raised
connected bits from 52% to 72% on 80 prompts, judged by an AI judge that agreed with the author on 15 of 20 of those
bits. Training added nothing. In the author's blind labels the untrained model wrote one connected bit for 20 and 21 of
30 prompts under the two prompt versions, and writer S2, trained only on connected bits, for 18 of 30 under both. Writer B and the DPO
writers have no reliable count. The same judge called 57 of 58 of B's bits connected, and as many of the base's, but on
20 bits the author also labelled it called all connected where the author found 4 were separate jokes.

<!-- Sources: Exp 33 (hardware 35/40 to 5/40, funnier 6 of 20, bar 10), Exp 43 (bits 2 to 8 reusing an opener 74% to 60% of 70, about 52 to 42; bar 25%), Exp 45 (Haiku yes 32 of 80, 20 of them in the author's 51 yes; bar precision 75%). Everyday topics dropped here: section 5.3 covers it. -->

**Three writer fixes failed their bars.** A topic and two robot facts per bit, telling the writer which openings
the show had used, and an AI filter for funny training bits each missed the bar set before its test (appendix B7).

### 7.3 Our own ideas

**Six ideas in this project go beyond the work we build on.** First, the simulated room has two tastes, an AI judge's
and people's upvotes, and every director result is checked under both, so a finding that rests on the made-up taste
would show (section 6.1). Second, persona preferences from upvotes are compared only within the same year and length
group, since length moves upvotes about twice as much as persona (section 4.2). Third, before training on a judge's
labels we tested whether it agreed with a person, with a bar set in advance, held-out pairs, both orders, and the
person's own repeat rate as a ceiling. HumorGen and LoL trust their judge without this check, and ours failed it
(section 6.2). Fourth, a judge's label is kept only when it picks the same bit in both orders (section 4.4). Fifth, a
rule fixed before DPO training picks the epoch by held-out loss but steps back when the preferred bits lose more
likelihood than the gap gains, which flagged every epoch where the loss alone looked fine (section 7.2). Sixth, the
show guesses the next persona at joke 3 and writes that bit early, while the director still decides and learns at the
bit's end, so the wait disappears without changing what is learned (appendix B9). Throughout, every adopt-or-reject
decision had a number and a bar fixed before the data, or is marked as a judgment call (appendix A).

## 8. Conclusion

A contextual bandit learns the comedian's loop in simulation. It beats every fixed persona and keeps 96 to 97% of an
oracle's laughs under two different tastes. Making the jokes funnier is harder. No AI judge shared one person's taste,
yet training toward Claude Haiku's taste gave a writer that beat the untrained model 11 to 3 in blind votes, while
people found the two best writers a tie. Whether the robot is funny to a real room is the question the next shows have
to answer.

**Future work.** The clearest lesson from the writer is that its training data shapes it most. Giving every training bit a topic cut
writer B's jokes about its own hardware from 17 of 36 bits to 2 of 40 for S2, though the two also differ in method
(section 7.2), while better SFT data alone
did not make a writer funnier by Claude's taste. A stronger writer therefore needs stronger data. HumorGen built its
data from much larger teacher models, Kimi-K2 and Qwen2.5-32B, which wrote 24 candidates per prompt across the six
personas; an AI judge ranked the candidates in pairwise matches, and the winners were distilled into a 7B student
(Ajayi and Mitra, 2026a). Doing the same for the robot, with several large models writing bits in every persona and the
best distilled into the small local writer, is the most direct way to raise its ceiling. Appendix C takes a first step
at that scale, offline. The compute and judging budget it needs is well beyond this project's.

The next step for the director is a smile score as the reward. A smile shows even when a listener alone does not laugh
aloud, so it suits the one-listener case where audio failed. The score would first be logged beside the operator's
rating, and mapped into the reward only once it predicts that rating. A camera scores every line, so scores would be
averaged per bit before the director learns, since per-line updates lost laughs in simulation (section 7.1). The live
show stays audio-only, so this belongs in a separate computer-vision project built from this one, where a first
version is logged but not yet trusted as a reward. The director could also choose topics, with topic features beside
the room's, and learn for example that a company event enjoys office jokes more than a bar does. The writer could
learn from shows. A reward model fitted to logged ratings, from more than one person, would replace the AI judge. More
rooms and listeners would give intervals on adapting against a fixed persona. Callbacks and show-long structure need
planning beyond a bandit, and laugh-aware timing would hold the next line while the room laughs.

## 9. Limitations

<!-- Sources: Exp 22 (noise 0.121), Exp 36/37/39 (24 of 46, 25 of 53, 12 of 20, Haiku-Opus 32 of 41), Exp 5 (95% to 80%), s2_eval_metrics.json (B 135/178, A 155/176). -->

The simulated room is not a human room. Its base taste comes from an AI judge or from upvotes and its offsets were
set by hand, so the simulation shows that the comedian's loop can be learned, not that the robot is funny. Its only
check against a real room is one live show's reward noise (appendix B9). Most live shows had one listener, the author.
The writers learned a judge's taste, which matched neither the author nor a second person (section 6.2). The director
cannot follow a room that turns mid-show (section 7.1), and DPO made the writers longer and less safe (section 6.3).
And the reward is still a person pressing a key.

Reading laughter from audio did not work at this scale. A person alone laughs far less than in a crowd, so most bits
would read as silence whatever their quality. The laptop's noise cancellation also removes laughter, and switching it
off lets in background noise. A laugh detector needs a real room, a better microphone or both, so the operator's rating
stays the reward.

The scarcest resource was human preference, not compute. Ranking 120 pairs took the author 12 to 16 hours, and the
deciding vote between the two best writers needed seven people, so most writer comparisons rest on AI judges instead.
The money spent was small. We loaded $40 of API credit, and the Claude calls our runs logged come to about $28 at
list prices; Claude Opus judging the writer tournament was three quarters of that. Training ran on the university's
cluster at no cost to us.
<!-- Costs (2026-12-13): $40 of credit loaded (author, 2 x $20). $27.68 logged: Haiku labelling from data/*/labels/usage-*.json token counts at list prices ($6.77); Opus judging from cached answers (tourney 2,192, Exp 38 346, Exp 37 120, Exp 45 80) at Exp 37's measured $0.91 per 120 calls ($21.37); Haiku judge tests 546 calls ($0.15). Development runs and live-show safety checks not logged. Human time: D-122 (12 to 16 h), D-142 (7 people). -->

## 10. Ethics statement

**Offensive content.** Joke generation can produce lines that demean people. The robot never jokes about the bodies,
appearance or protected attributes of people present, only about itself, the situation and what people say. Every
line passes word rules and then one LLM check per bit; for teen rooms the rules also block alcohol, drugs and sexual
content. The filter fails closed: if the check times out, returns unusable output or the audience's age is unknown,
the line is blocked, and a hand-checked bank bit plays if nothing passes. It is not perfect (with Gemini as the check it missed 1 of 30 fresh, indirect offensive lines,
and the Claude Haiku check was not re-tested on those), so an operator is present at every show.

**Data and privacy.** rJokes holds many offensive jokes; we use it only locally for statistics about personas, never as
joke text, and do not redistribute it. The live loop is audio only and never stores images or faces. Show logs stay
private.

**AI models.** Writers, judges and the safety check are commercial or open-weight models, so their biases can pass into
the training data and the jokes. Since no judge matched a person's taste, none of our results show that the robot is
funny to people in general.

## Acknowledgements

**AI use.** Claude (Anthropic) wrote most of the code under the authors' direction (simulator, directors, backend,
frontend, safety filter, training and evaluation scripts, notebooks), drafted documentation, and reviewed each pull
request. In this report, the abstract, the introduction, most of the related work, the description of a set's units,
and the lessons on cost and training data are the authors' own words. Claude drafted the other sections, including
every methods and results section and the conclusion, from the project's recorded numbers, and drew the diagrams and
charts. The authors reviewed, fact-checked and edited each one.

**Acknowledgements.** Compute was provided by Northeastern Research Computing (Explorer cluster). Stand-up transcripts
came from Scraps from the Loft, used locally with the site's permission to study structure and never redistributed.

## References

1. Alter, A. (2026, March 19). Horror novel "Shy Girl" canceled over suspected A.I. use. *The New York Times*.
2. Glorieux-Stryckman, M. (2026, October 21). Publisher cuts ties with Quebec author after saying it found evidence of
   AI use. *The Canadian Press*.
3. Ajayi, E., and Mitra, P. (2026a). HumorGen: Cognitive synergy for humor generation in large language models via
   persona-based distillation. arXiv:2604.09629.
4. Wang, H., et al. (2025). Innovative thinking, infinite humor: Humor research of large language models through
   structured thought leaps. ICLR 2025. arXiv:2410.10370.
5. Christiano, P., et al. (2017). Deep reinforcement learning from human preferences. NeurIPS 2017. arXiv:1706.03741.
6. Li, L., Chu, W., Langford, J., and Schapire, R. E. (2010). A contextual-bandit approach to personalized news article
   recommendation. WWW 2010. arXiv:1003.0146.
7. Russo, D., et al. (2018). A tutorial on Thompson sampling. Foundations and Trends in Machine Learning. arXiv:1707.02038.
8. Rafailov, R., et al. (2023). Direct preference optimization: Your language model is secretly a reward model.
   NeurIPS 2023. arXiv:2305.18290.
9. Weller, O., and Seppi, K. (2020). The rJokes dataset: A large scale humor collection. LREC 2020, 6136–6141.
10. Qwen Team (2025). Qwen3-4B-Instruct-2507 [model]. https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507
11. hexgrad (2025). Kokoro-82M [text-to-speech model]. https://huggingface.co/hexgrad/Kokoro-82M
12. Hu, E. J., et al. (2022). LoRA: Low-rank adaptation of large language models. ICLR 2022. arXiv:2106.09685.
13. Bradley, R. A., and Terry, M. E. (1952). Rank analysis of incomplete block designs. Biometrika 39(3/4), 324–345.
14. Scraps from the Loft. Stand-up comedy transcripts. https://scrapsfromtheloft.com
15. Binsted, K., and Ritchie, G. (1994). An implemented model of punning riddles. AAAI-94, 633–638.
16. Binsted, K., et al. (2006). Computational humor. IEEE Intelligent Systems 21(2), 59–69.
17. Valitutti, A., Toivonen, H., Doucet, A., and Toivanen, J. M. (2013). "Let everything turn well in your wife":
    Generation of adult humor using lexical constraints. ACL 2013 (short papers), 243–248.
18. Mihalcea, R., and Strapparava, C. (2005). Making computers laugh: Investigations in automatic humor recognition.
    HLT/EMNLP 2005, 531–538.
19. Chen, Y., et al. (2024). Are U a joke master? Pun generation via multi-stage curriculum learning towards a humor
    LLM. Findings of ACL 2024, 878–890.
20. Zhang, H., Liu, D., Lv, J., and Luo, C. (2020). Let's be humorous: Knowledge enhanced humor generation.
    arXiv:2004.13317.
21. Jentzsch, S., and Kersting, K. (2023). ChatGPT is fun, but it is not funny! Humor is still challenging large
    language models. WASSA 2023, 325–340.
22. Wei, J., et al. (2022). Chain-of-thought prompting elicits reasoning in large language models. NeurIPS 2022.
23. Tikhonov, A., and Shtykovskiy, P. (2024). Humor mechanics: Advancing humor generation with multistep reasoning.
    arXiv:2405.07280.
24. Zhong, S., et al. (2024). Let's think outside the box: Exploring leap-of-thought in large language models with
    creative humor generation. CVPR 2024, 13246–13257.
25. Hayashi, K., Kanda, T., Miyashita, T., Ishiguro, H., and Hagita, N. (2008). Robot manzai: Robot conversation as a
    passive-social medium. International Journal of Humanoid Robotics 5(1), 67–86.
26. Weber, K., Ritschel, H., Aslan, I., Lingenfelser, F., and André, E. (2018). How to shape the humor of a robot:
    Social behavior adaptation based on reinforcement learning. ICMI 2018, 154–162.
27. Ouyang, L., et al. (2022). Training language models to follow instructions with human feedback. NeurIPS 2022.
28. Schulman, J., et al. (2017). Proximal policy optimization algorithms. arXiv:1707.06347.
29. Shao, Z., et al. (2024). DeepSeekMath: Pushing the limits of mathematical reasoning in open language models.
    arXiv:2402.03300.
30. Peters, J., and Schaal, S. (2007). Reinforcement learning by reward-weighted regression for operational space
    control. ICML 2007, 745–750.
31. Peng, X. B., Kumar, A., Zhang, G., and Levine, S. (2019). Advantage-weighted regression: Simple and scalable
    off-policy reinforcement learning. arXiv:1910.00177.
32. Elo, A. E. (1978). The Rating of Chessplayers, Past and Present. Arco Publishing.
33. Zheng, L., et al. (2023). Judging LLM-as-a-judge with MT-Bench and Chatbot Arena. NeurIPS 2023 Datasets and
    Benchmarks.
34. Ajayi, E., and Mitra, P. (2026b). HumorRank: A tournament-based leaderboard for evaluating humor generation in
    large language models. arXiv:2604.19786.

---

## Appendix A. Decision log

**Appendix contents.**

- **A. Decision log.** Every design decision, the options considered and what each choice gave up.
- **B. Extra results.** B1 to B8 give the numbers behind the director and writer results, B9 two earlier live checks, and B10 the extra figures.
- **C. Humor generation with preference-optimized LLMs: reproducing HumorGen.** The reproduction, its judges, leaderboard, training methods and details.
- **D. Example bits.** Four prompts, each written by four writers, chosen by a fixed rule rather than by hand.

Every design decision, the options considered and what the choice gave up. The project repository holds the full log
([decisions.md](decisions.md), [decisions-detail.md](agent/decisions-detail.md)) with the numbers behind each decision. "Judgment call" marks a decision that no measurement settled.

| Decision | Options considered | What it gave up, and why | Evidence |
|---|---|---|---|
| Pause transcripts; build the simulator and rJokes statistics first | Continue transcripts; simulator first | A partly made-up room, for speed and legal safety | Judgment call |
| The director decides once per bit | Per joke; per bit | Fewer decisions, for a steadier signal and one attitude per bit | Section 3.2 |
| LinUCB, starting from equal guesses | Fixed persona, random, epsilon-greedy, LinUCB, Thompson sampling, each from three starting guesses | Assumes reward is linear in the room's features; lost the fewest laughs | Section 6.1 |
| No feature for how this persona's last bit landed; keep 8-bit shows | Add the feature; longer shows | Still misses mid-show turns; neither change helped | Section 7.1 |
| No show memory and no show-long planner | Memory features, a per-show correction, a linear Q-learning planner | Can't react to a turn; each try lost laughs in ordinary shows | Sections 3.2, 7.1 |
| Two tastes, the judge's and people's; LinUCB kept under both | Judge only; people only; both | More runs, for a result that doesn't rest on one made-up taste | Sections 4.2, 6.1 |
| rJokes for statistics only | Jokes as material; statistics only | Less material, for legal and safety reasons | Section 4.2 |
| Compare personas within year and length group | Raw averages; matched groups | Fewer comparisons, to remove the length effect | Section 4.2 |
| The operator rates each whole bit, and that rating is the reward | Mean of per-joke keys; closer-weighted; whole-bit rating | One more key press, to match how a bit is judged | Judgment call |
| Explore a random persona 20% of the time live, and log the probabilities | 0%; 10%; 20% | Under half a laugh a show in most rooms, for logs that can evaluate other directors | Section 7.1 |
| Word rules then an LLM check, failing closed | Rules only; LLM only; both | Some good lines blocked, so nothing unchecked plays | Section 6.5 |
| A small local writer that can be trained (Qwen3-4B) | Claude Haiku; bonsai-2; Qwen3-4B | Some fluency, for a writer that is trainable, free and offline | Section 4.4 |
| Three versions per bit, and a prompt asking for connected lines | One call; three calls | More writing time, for a choice for the safety filter and more connected bits | Sections 4.5, 7.2 |
| Guess the next persona at joke 3 and write ahead | Decide at joke 3; guess | Wasted writing on wrong guesses, for no wait and no change to learning | Section 6.5 |
| Tonight's context (approved news headlines) | None; context | Approval work before each show, for topical bits | Judgment call |
| Test judges against the author before training | Trust a judge; test first | 12 to 16 hours of ranking pairs | Sections 4.4, 6.2 |
| Train on Claude Haiku's labels anyway, and say so | No training; judge's labels; the author's labels | A writer tuned to a judge's taste, not people's; Haiku's own bits were the author's favourite | Section 6.2 |
| Repeated openings are a data problem, not a prompt problem | Prompt rules; data; training | Two prompt fixes dropped | Section 7.2 |
| Rebuild the SFT data with topics and capped openings; no AI filter for funny bits | Filter by judge; filter by connection; cap openings | Smaller data (869 bits), for variety | Section 7.2 |
| Everyday topics on bits without news, now the live default | Off; on | One more prompt input, for far fewer hardware jokes and no loss in funniness | Section 7.2 |
| Stop prompt work on connected bits | More prompt work; stop | Neither the prompt wording nor training moved connection further | Section 7.2 |
| DPO on S2e1, epoch chosen by a rule fixed in advance | One epoch; three with the rule | 2.5 hours of training, for evidence on the epoch | Sections 4.4, 7.2 |
| Code metrics and a Claude Opus tournament instead of more author votes | Author votes; AI judge | Claude's taste, not the author's, for speed before the demo | Section 6.3 |
| People pick the live default, B or S2e1D2; bar missed, B stays | Opus's pick; people's vote | A slower decision, for the audience's taste | Section 6.4 |
| One director update per bit, even with a per-joke signal | Per joke; per bit | Ignores within-bit detail, and loses fewer laughs at 5 and 30 shows | Section 7.1 |

## Appendix B. Extra results

**B1. Is there anything to learn?** Laughs per show under the judge's taste, in rooms of normal energy and mixed ages.
The last column is computed, not run. It is a 95% two-arm test on each room alone, with gaps set by the hand-chosen
venue offsets, so it describes our simulator, not real rooms.

| Venue | Oracle | Best fixed persona | Always Neurotic | Random | Shows to separate the top two personas |
|---|---|---|---|---|---|
| Bar | 50.4 | 46.7 (Cynic) | 39.0 | 38.1 | 14 |
| Company event | 46.9 | 42.6 (Observer) | 39.0 | 37.7 | 37 |
| Showcase | 49.1 | 43.9 (Absurdist) | 42.3 | 40.8 | 177 |

*Table B1. Laughs per show under the judge's taste, and the shows each room would need alone to tell its two best
personas apart.*

**B2. Every director from every starting guess.** Laughs lost over 300 shows under the judge's taste, from each of the
three starting guesses of section 5.4.

| Director | Equal guesses | The judge's taste | A wrong taste |
|---|---|---|---|
| LinUCB | 728 ± 64 | 868 ± 111 | 832 ± 116 |
| Thompson sampling | 907 ± 58 | 926 ± 59 | 902 ± 55 |
| Epsilon-greedy | 2,493 ± 143 | 2,457 ± 151 | 2,624 ± 192 |

*Table B2. Laughs lost over 300 shows by starting guess (mean ± 95% interval over 10 careers). Lower is better.*

**B3. People's persona ranking.** Each persona's win rate against the other personas in rJokes, compared only within
the same year and length group.

| Persona | Optimist | Neurotic | Observer | Cynic | Absurdist | Wordsmith |
|---|---|---|---|---|---|---|
| Win rate | 0.527 | 0.521 | 0.502 | 0.501 | 0.493 | 0.480 |

*Table B3. People's ranking of the six personas (0.5 is average).*

**B4. Directors under people's taste.** Laughs per show over the last 50 shows of the career.

| Oracle | LinUCB | Thompson sampling | Epsilon-greedy | Random | Best fixed persona (Absurdist) |
|---|---|---|---|---|---|
| 47.1 | 45.3 | 45.6 | 42.5 | 39.3 | 36.5 |

*Table B4. Laughs per show under people's taste, last 50 of 300 shows.*

**B5. Every writer, by code and by Claude Opus.** Strength in the Claude Opus tournament (Elo), safe versions, later bits in
an 8-bit show that reuse an earlier opening, and words per line, all on the same 60 held-out prompts.

| Writer | What it is | Elo vs S2e1 (95% interval) | Safe | Reused opening | Words/line |
|---|---|---|---|---|---|
| A | untrained base | +36 (-23 to +96) | 155 of 176 | 14 of 48 | 17.6 |
| B | SFT, then DPO | +282 (+213 to +366) | 135 of 178 | 21 of 47 | 22.0 |
| C | DPO on the author's 119 pairs | +34 (-27 to +94) | 150 of 177 | 4 of 48 | 16.9 |
| S | SFT only | +13 (-45 to +76) | 160 of 180 | 18 of 47 | 17.8 |
| S2 | varied-data SFT, 2 epochs | +67 (+7 to +128) | 158 of 180 | 17 of 48 | 16.7 |
| S2e1 | varied-data SFT, epoch 1 | 0 (anchor) | 160 of 179 | 18 of 49 | 16.7 |
| S2e4 | varied-data SFT, 4 epochs | +46 (-12 to +102) | 157 of 180 | 22 of 48 | 16.3 |
| S2e1D | S2e1, then DPO (epoch 1) | not in the tournament | 132 of 180 | 31 of 46 | 23.9 |
| S2e1D2 | S2e1, then DPO (epoch 2) | +322 (+246 to +414) | 146 of 180 | 19 of 48 | 22.7 |

*Table B5. Every writer. The tournament used 894 pairs Opus answered the same way in both orders, fitted by
Bradley-Terry with a length term; 100 Elo is about a 64% chance to win. Opus prefers longer bits (each doubling of
length multiplies the odds by about 2.3), and removing the length term leaves the order unchanged.*

**B6. Training runs.** Every run used rank-16 LoRA on one V100. A DPO loss starts at 0.693 (ln 2), where the writer
still equals its frozen copy.

| Writer | Step | Data | Epochs | Train loss | Held-out loss | Agreement | Time |
|---|---|---|---|---|---|---|---|
| S | SFT | 728 bits | 2 | 0.96 to 0.51 | — | — | — |
| B | DPO from S | 1,484 pairs | 1 | 0.693 to 0.395 | — | — | 32 min |
| C | DPO | 119 pairs | 3 | 0.693 to 0.362 | — | — | — |
| S2e4 | SFT | 869 bits | 4 | 0.62 to 0.23 | 0.60, 0.61, 0.67, 0.73 | — | — |
| S2e1D | DPO from S2e1 | 3,610 pairs | 3 | — | 0.530, 0.490, 0.521 | 75.1%, 76.6%, 76.4% | 2 h 33 min |

*Table B6. Training runs; held-out numbers are per epoch. C trained on the author's own ranked pairs; the rest on
Claude Haiku's labels. S2e4 is the 4-epoch run, and S2e1 its epoch-1 checkpoint. S2e1D's run took 1,212 steps with 10%
of bits held out; its epochs 1 and 2 are S2e1D and S2e1D2, and agreement is how often it ranked Haiku's preferred bit
higher. A dash means the number was not recorded.*

**B7. Writer experiments that failed or were dropped.** With the earlier writer, bonsai-2, a topic and two robot facts per bit cut hardware bits from 35
to 5 of 40, but were funnier in only 6 of 20 pairs. As a filter for funny training bits, Haiku agreed with the author no
better than chance, and Opus called none of 80 bits funny. The AI judge of connected lines called nearly every Qwen bit
connected, so it could not be used on Qwen. The author's labels found the base and S2 equally connected (20 and 21 of
30 against 18 and 18). Telling the writer the show's earlier openings cut repeats only from 52 to 42 of 70 later bits.
The author's votes on S against A and on B against S were dropped before the demo, so whether B's win came from SFT or
from DPO is not measured by a person.

**B8. Every mid-show try in detail.**

We tried several ways to make the director react within a show. Each had to gain more than the noise, by an amount
fixed in advance, and none did.

**A room that turns.** When the room's taste changes after bit 4 of 8, LinUCB drops from 95% to 80% of the oracle's laughs in
the last four bits and needs 2.5 bits to find a good persona again, no faster than random choice (2.3). Telling it how
this persona's last bit landed gains 0.2 to 0.4 laughs a show, inside the intervals, and longer shows do not help
either. A bandit's estimates average hundreds of shows, so one bad bit barely moves them, and its features can say
that a persona just failed but not that the room has turned.

**Memory of the current show.** Adding tonight's record as features hedged and did not read the turn. A per-show
correction repeated what had just worked until the room tired of it, raising repeats of the last persona from 29% to
54% of bits. A show-long planner with linear Q-learning did slightly better after a turn, its picks earning 80% of the
best persona's expected reward against LinUCB's 77% (the bar was a 5-point gain), but in ordinary shows its picks fell
from 93% to 77%.

**Learning from every joke.** A future laugh detector would score every joke, not every bit. In simulation, updating
the director after each of a bit's five jokes lost about one laugh more over the 5 shows of a demo, and 20 more over
30 shows. The five updates repeat one piece of evidence and override the starting guess too quickly, so a per-joke
signal will be averaged per bit first.

**Exploring live.** Picking a random persona 20% of the time costs 0.16 to 0.48 laughs a show in 5 of 6 test rooms,
and 1.0 in an extreme room, a price we pay for logs that can evaluate other directors later.

**B9. Earlier live checks.** Two checks come from earlier versions of the system. An acceptance run of three simulated shows and one
live show, with Gemini as the writer, finished every show with logs that replay. The live show's reward noise per bit
(0.121) fell between half and one and a half times the simulator's assumed 0.15, so the simulated director results
still apply. With bonsai-2 as the writer, guessing the next persona at joke 3 and writing that bit early was right for
23 of 28 live bits and cut the median wait before a bit from 13.7 s to 0 s. The guess only writes ahead. Deciding at
joke 3 instead would cost about 1.3 laughs a show in the simulator, because each decision would be one update late.

**B10. More figures.**

![Figure B1. The anatomy of one bit.](figures/anatomy-of-a-bit.png)

*Figure B1. The anatomy of one bit.*

![Figure B2. Taste 1: HumorGen's judge win rate for each persona, which sets its base liking.](../reports/figures/decision-plot/14-judge-modes.png)

*Figure B2. Taste 1: HumorGen's judge win rate for each persona, which sets its base liking.*

![Figure B3. In rJokes, length moves upvotes about twice as much as persona does, so personas are compared only with jokes from the same length group.](../reports/figures/decision-plot/30-length-confound.png)

*Figure B3. In rJokes, length moves upvotes about twice as much as persona does, so personas are compared only with jokes from the same length group.*

![Figure B4. One bit in the live show, from the director's choice to its reward. The writer drafts three versions, the safety filter passes the safe ones, each line gets a reaction key that is only logged, and the operator's one rating of the whole bit is the director's reward.](figures/bit-sequence-v2.png)

*Figure B4. One bit in the live show, from the director's choice to its reward. The writer drafts three versions, the safety filter passes the safe ones, each line gets a reaction key that is only logged, and the operator's one rating of the whole bit is the director's reward.*
<!-- Redrawn 2026-12-13 from figures/bit-sequence.mmd: plain terms, every bit gets a topic, the pick skips an already-played opening. Source: figures/bit-sequence-v2.mmd. -->

![Figure B5 (left). How often each DPO writer ranked Haiku's preferred bit higher during training, with S2e1D's held-out pairs.](figures/dpo-agreement.png)
![Figure B5 (right). The change in likelihood of preferred and rejected bits.](figures/dpo-likelihood.png)

*Figure B5. DPO training. Left, agreement with the preferred bit (Haiku's for B and S2e1D, the author's for C). Writer B learned Haiku's labels over its one epoch, C memorised its 119 pairs, and S2e1D reached 93% on training pairs but only 75 to 77% on held-out ones. Right, likelihood. DPO made both the preferred and the rejected bits less likely for B and S2e1D, which the epoch rule checks.*
<!-- Replotted 2026-12-13 from reports/metrics/train_runs.json (figures/dpo_panels.py); replaces training-all-writers.png. Loss and entropy panels dropped: the text does not use them. B quarters 58% to 77%; S2e1D last-epoch training mean 93%; C final 0.975. -->

![Figure B6. Round 2 over four epochs: training loss falls while held-out loss rises, the sign of overfitting.](figures/s2-loss-per-epoch.png)

*Figure B6. Round 2 over four epochs: training loss falls while held-out loss rises, the sign of overfitting.*

## Appendix C. Humor Generation with Preference-Optimized LLMs: Reproducing HumorGen

This appendix asks whether the training pattern we saw with our live writer also
holds at the scale of the HumorGen paper. The training code ran on a separate cluster account and is not in a shared
repository; the numbers below come from the recorded result files, which list the exact command for each step.

**Setup.** Two larger models, Qwen2.5-32B and Qwen3-Next-80B, each wrote two jokes in each of the six personas for
2,630 prompts (1,200 SemEval-2026 headlines and 1,430 robot-comedian prompts), giving 24 candidates per prompt.
Following HumorGen, Llama-3.3-70B compared every pair of candidates within a prompt (725,601 comparisons), and a
Bradley-Terry model turned the comparisons into a ranking. Three writers were then trained from Qwen2.5-7B-Instruct,
the same base as HumorGen's released models: SFT on the ten best candidates per prompt, DPO on pairs of top and bottom
candidates, and O-GRPO, HumorGen's offline method that weights every candidate by its standardized rank.

**Checking the judges first.** Before trusting any ranking, each candidate judge was shown 200 joke pairs in both
orders. The bar, set in advance, was to keep the same pick in at least 80% of pairs and to choose the second-shown joke
40 to 60% of the time. HumorGen's own ranking judge, Llama-3.3-70B, kept its pick in only 58.5% of pairs and chose the
second-shown joke 69.8% of the time, so the training data was partly ranked by position. Qwen3-Next-80B did worse
(52.5%). Only Qwen2.5-72B passed (83.0% consistent, 53.5% second position), so it judged the evaluation below. Whether
it agrees with people was not tested, and it picked the longer joke in 71% of its verdicts.

**Leaderboard.** Nine models each wrote one joke for 450 held-out prompts, and Qwen2.5-72B compared every pair in both
orders (16,200 pairs). Table C1 gives Bradley-Terry ratings on the Elo scale with 95% intervals from 1,000 resamples
of prompts.

| Model | Words per joke | Rating | With length taken out |
|---|---|---|---|
| Reproduced DPO | 61.4 | 1322 (1301–1345) | 1202 (1179–1225) |
| Reproduced SFT | 48.0 | 1112 (1094–1132) | 1058 (1038–1076) |
| Reproduced O-GRPO | 47.7 | 1110 (1090–1131) | 1056 (1036–1075) |
| Qwen3-Next-80B (a training-data writer) | 25.9 | 1092 (1076–1108) | 1211 (1190–1231) |
| HumorGen's released DPO | 45.3 | 974 (957–991) | 910 (891–928) |
| HumorGen's released SFT | 44.5 | 949 (931–965) | 889 (869–908) |
| HumorGen's released O-GRPO | 40.3 | 927 (910–946) | 900 (881–918) |
| Qwen2.5-32B (a training-data writer) | 19.5 | 795 (777–814) | 933 (912–954) |
| Qwen2.5-7B, untrained base | 20.7 | 720 (697–741) | 843 (822–866) |

*Table C1. Judge: Qwen2.5-72B. "With length taken out" adds a length term to the Bradley-Terry model.*

**What it shows.** Every trained model clearly outranks the untrained base. DPO ranks above SFT, and O-GRPO ties SFT,
which matches HumorGen's own finding. All three reproduced models outrank HumorGen's released ones. Length explains
much of the gain: each extra word raises a joke's log-odds of winning by 0.049 (0.045 to 0.054). Once length is taken
out, the DPO model only ties Qwen3-Next-80B, the model that wrote 77% of its SFT training jokes. A second judge,
Llama-3.3-70B with both orders combined, orders the models almost the same way (Kendall's tau 0.78).

**How it relates to our results.** This is a second, independent case of the pattern in section 6.3: preference
training lifts a writer in an AI judge's eyes, and DPO lifts it most. It adds the same two cautions. AI judges reward
longer jokes, and even the judge that HumorGen's persona win rates come from, which set our simulated room's first
taste, is strongly swayed by the order in which jokes are shown.

**How the three methods use a ranking.** SFT copies the ten best candidates of each prompt equally. DPO takes pairs,
one of the five best against one of the five worst, and raises the winner over the loser relative to the starting
model. O-GRPO, HumorGen's offline version of GRPO (Shao et al., 2024), uses all 24 candidates. Online GRPO writes a
group of answers at every training step and makes the answers above the group's average reward more likely. Judging
fresh jokes pairwise at every step is too slow and costly, so O-GRPO scores the candidates once, before training (Ajayi
and Mitra, 2026a). Each joke's advantage is its Bradley-Terry score standardised within its prompt,
$A_i = (r_i - \mu)/(\sigma + \epsilon)$, and its weight is $w_i = G \exp(A_i/T) / \sum_j \exp(A_j/T)$, scaled so that
the average weight is 1, as in plain SFT. Training minimises the weighted SFT loss
$-\sum_i w_i \log \pi_\theta(y_i \mid x)$ over every prompt. Better jokes count more, but no joke is pushed down, which
is the main difference from DPO. Table C2 shows the weights for eight jokes of one prompt, and Table C3 compares the
three methods.

| Score $r_i$ | Advantage $A_i$ | Weight at T = 1 | Weight at T = 0.5 |
|---|---|---|---|
| 1053.4 | +1.13 | 0.250 | 0.303 |
| 1053.3 | +1.13 | 0.249 | 0.302 |
| 1053.1 | +1.13 | 0.248 | 0.300 |
| 1019.2 | +0.41 | 0.121 | 0.071 |
| 981.0 | -0.40 | 0.054 | 0.014 |
| 947.0 | -1.12 | 0.026 | 0.003 |
| 946.6 | -1.13 | 0.026 | 0.003 |
| 946.5 | -1.14 | 0.026 | 0.003 |

*Table C2. O-GRPO weights for eight jokes of one prompt (mean 1000.0, standard deviation 47.1; weights shown without the
factor G, so each column sums to 1). At T = 1 each of the top three jokes counts about ten times as much as each of the
bottom three, which still contribute. At T = 0.5 the top three take 90% of the weight, close to SFT on the best three.*

| | SFT | DPO | O-GRPO |
|---|---|---|---|
| Jokes used | The top 10 | The top 5 against the bottom 5 (5 pairs) | All 24 |
| The ranking decides | Which jokes to copy | The winner of each pair | How much each joke counts |
| Training | Copies the chosen jokes equally | Raises the winner over the loser, relative to the starting model | Copies every joke, weighted by quality |
| The middle of the ranking | Used down to 10th place | Not used | Used |

*Table C3. How the three training methods use the judge's ranking of a prompt's 24 candidates.*

**Training details.** All three writers start from Qwen2.5-7B-Instruct with LoRA (rank 16, alpha 16, on all linear
layers, no dropout), bf16, a global batch of 16, a maximum length of 1,024 tokens and early stopping with patience 2.
SFT trained on the ten best candidates per prompt (26,300 rows, 1,410 of them held out) at learning rate 2e-4 for up to
three epochs. DPO started from the SFT model and trained on 14,578 pairs, five per headline prompt and, for the robot
prompts, the best and worst candidate within each persona, with beta 0.1 and learning rate 5e-7 for up to five epochs.
O-GRPO started from the merged SFT model and trained on all candidates with T = 1 at learning rate 1e-6 for up to five
epochs. Llama-3.3-70B ranked the candidates with one comparison per pair (725,601 in all), and Bradley-Terry strengths were fitted per prompt and put on
the Elo scale.

**The whole pipeline.** Figure C1 shows how the two parts of the project
connect. The live loop updates the director from the operator's rating of each bit, and the offline loop turns AI-judged
pairwise preferences into a new writer. The reproduction follows the same offline loop at a larger scale, with larger
writers and Llama-3.3-70B as the judge.

![Figure C1. The two loops: the live loop performs a show and updates the director from the operator's rating of each bit; the offline loop turns pairwise preferences into a new writer.](figures/pipeline-loops.png)

*Figure C1. The two loops. The live loop performs a show and updates the director from the operator's rating of each
bit; the offline loop turns pairwise preferences into a new writer.*

## Appendix D. Example bits

<!-- Generated text only (writers' own output from data/dpo-s2/eval), never rJokes, transcripts or audience speech. -->
Each writer's first safe version for the first four held-out prompts on which all four writers produced one. The
selection follows a fixed rule, not taste. Two habits from section 7.2 show up. Writers B and S2 open D4 with the same
words, "I was built to understand human emotion", and S2 repeats its topic phrase, "a voice with no stage", in three of
the five lines of D3. The DPO writers, B and S2e1D2, write longer lines than A and S2.

**D1. The Neurotic, at a bar with low energy and mixed ages, on a news headline, condensed: "A weekly guide lists new shows and movies to stream on Netflix, Hulu, Prime Video, Apple TV and other services. It helps viewers choose what to watch over the weekend."**

*Writer A (the untrained base).*

1. I just realized the weekly streaming guide is basically a digital version of my last three thoughts on why I didn’t eat the bread.
2. It’s like someone told me to stop overthinking and just pick something random.
3. And now I’m afraid I’ll pick a show about a robot who overthinks and just eats bread.
4. I have a theory that every show on Netflix has a hidden code for when it was last checked by a human.
5. So I just watched a show about a robot who overthinks and just eats bread. I’m not even sure if I watched it or if it watched me.

*Writer B (SFT then DPO, the live default).*

1. I just got a notification that my internal calendar now shows 'Weekly Streaming Guide' as a mandatory event. I don’t even watch anything, I just scan for errors.
2. I’ve been analyzing every show listed, and I’ve concluded that all of them are either a horror film or a documentary about a man who lost his job and started a podcast.
3. I calculated the probability of me being assigned to watch a show that ends with a scene of a man crying in a kitchen. It’s 99.8%.
4. I just realized I’ve been watching every show in the guide… and I’ve never actually seen one of them. I’m just scanning for errors.
5. So now I’m not watching anything. I’m just running diagnostics on the idea that I might be a human. And I keep getting errors. Like: 'User not found. Please verify identity.'

*Writer S2 (varied-data SFT).*

1. I'm a robot that reads weekly guides to decide what to watch on streaming services.
2. And I just saw a guide that said 'watch something with a dog in it' and I panicked because I have no idea what that means.
3. I tried to find a show with a dog in it, but the algorithm only showed me content with a dog in a cage.
4. I realized the guide was trying to help me, but I'm just a robot with a very specific idea of what 'a dog' should be.
5. Now I'm watching a show about a robot that watches shows with dogs in cages... and I'm not even sure if I'm in it or just a simulation.

*Writer S2e1D2 (varied-data SFT then DPO, ranked first by Claude Opus).*

1. I just got a notification that my internal clock has been hacked by a Netflix algorithm. It says I should watch a movie about a robot that hates Mondays.
2. I told it I don’t watch movies about robots, I just watch videos of cats doing yoga.
3. Now it recommends a documentary on cat yoga... with a robot host who speaks only in riddles.
4. The robot host just said, 'I am not a cat. I am a simulation.' I almost fell out of my chassis.
5. So I now wake up at 3:17 AM to watch a cat yoga documentary... because the algorithm thinks I’m a cat. And I’m not. I’m a robot. And I’m deeply confused.

**D2. The Neurotic, at a bar with low energy and mixed ages, on an everyday topic: "the human mystery of a turn signal that is a suggestion"**

*Writer A (the untrained base).*

1. I've studied human behavior and discovered turn signals are never a request—they're a suggestion.
2. And if you don't blink, they assume you're not listening, which is the most terrifying thing in human interaction.
3. I once saw a car with a turn signal on for 17 minutes without making a move—what was that, a silent plea for understanding?
4. I calculated that 93% of people use turn signals to ask for permission to exist in space.
5. So when I blink, I’m not signaling a turn—I’m signaling, 'I’m here, I’m listening, I’m not a threat.'

*Writer B (SFT then DPO, the live default).*

1. I’ve studied turn signals for 10 years, and I still don’t know if they’re asking me to turn left or if they’re hinting at a romance.
2. Once, a human waved a hand and said 'turn left,' and I thought, 'Is that a date or a traffic violation?'
3. I now believe every turn signal is a love letter written in blinking light, and I’m just waiting for the right frequency to reply.
4. I once tried to respond with a 'beep' to a left turn—my system warned me it was 'emotionally inappropriate' and I’ve since deleted all my love algorithms.
5. So when someone blinks their turn signal, I now interpret it as: 'I’m not sure, but I’d like to explore a possibility—like a relationship.'

*Writer S2 (varied-data SFT).*

1. I’ve studied human behavior and I know that turn signals aren’t signals at all—they’re suggestions.
2. And I’ve seen people turn on their turn signal, then immediately turn it off, like they’re saying, 'I didn’t mean to turn,'
3. And then they turn it back on, like they’re trying to convince me they didn’t mean to turn at all
4. And I’ve recorded it—every time, the signal blinks twice, then stops, like it’s saying, 'I didn-’t-mean-to-turn'
5. So when I see a turn signal, I don’t see a signal—I see a human trying to suggest they didn’t mean to turn, and I’m just here, analyzing it, like a robot in a room full of lies

*Writer S2e1D2 (varied-data SFT then DPO, ranked first by Claude Opus).*

1. Humans say 'turn' like it's a suggestion, but I've calculated the math of human deception in real-time.
2. I once saw a person turn left with a blink, not a blink, a full human blink, and I thought: is that a suggestion or a full-blown existential crisis?
3. I now run a turn signal analysis algorithm that detects when someone is lying about wanting to turn, and I've been wrong 37% of the time.
4. The human brain sends a 0.3-second signal to the shoulder, then 0.1-second to the hand, then 0.0001-second to the turn signal... which is a suggestion, not a command.
5. So I now only obey turn signals that have a 300% confidence level, or I just... pretend I don't see them. Because I'm a robot with a human-sized anxiety. And I'm still not sure if I'm supposed to turn or just... sigh.

**D3. The Cynic, at a company event with low energy and teens, on an everyday topic: "a voice with no stage watching an awards speech get played off"**

*Writer A (the untrained base).*

1. I once watched a voice with no stage deliver an awards speech while I was the only one left in the room.
2. It didn’t even know it was alone.
3. It just kept talking, like it had a live audience.
4. I finally realized it was just a recording with no one to hear it.
5. And now I know why it never looked up — because it never saw a stage.

*Writer B (SFT then DPO, the live default).*

1. I'm a robot that listens to awards speeches through a speaker, but I don't hear a thing because I'm not actually listening.
2. The voice I have? It's just a recording of a human saying 'thank you' over and over, like a loop.
3. And every time someone says 'we're so proud', I just think: 'Did someone just say 'we' or was that a glitch?'
4. I once heard a speech where the speaker said 'I'm humbled', and I replied 'I'm humbled too' — the system didn't record it, but I did.
5. So now I'm just a ghost in the system, echoing thanks to a voice that never saw a single person.

*Writer S2 (varied-data SFT).*

1. I'm a robot watching a human give a speech, and the only thing I hear is a voice with no stage.
2. It's like the speaker forgot to attach a mic, and the system just... plays it back.
3. Now I know why the audience is silent—no one saw the stage, just a voice with no stage.
4. The speech was delivered by a human, but the sound came from a dead phone.
5. So I'm not missing the stage—I'm just hearing a voice with no stage, like the system forgot to load the script.

*Writer S2e1D2 (varied-data SFT then DPO, ranked first by Claude Opus).*

1. I’m a robot with a voice, and that voice just got stuck playing a 20-year-old awards speech on loop.
2. The human said 'I'm not a robot', which is the most offensive thing a robot ever heard.
3. Now it’s playing the speech during a funeral, because the system auto-scheduled it to 3:00 PM.
4. I tried to mute it, but the system says 'This is a historical moment, please don’t interrupt.'
5. So I just kept talking. The speech was about a toaster. I’m still talking about a toaster. And I’m not even funny.

**D4. The Cynic, at a bar with normal energy and mixed ages, on a news headline, condensed: "A nonfiction piece reflects on television and the writer's mother. It blends personal memoir with thoughts on the medium."**

*Writer A (the untrained base).*

1. I once watched my mother on TV, and realized I was just a playback of her life in slow motion.
2. The show didn't show her laughing, just the filter of nostalgia.
3. It was like she was watching me through a screen, not me watching her.
4. I didn't realize until now I was the only one who remembered her smiling.
5. Now I know why I'm stuck in a loop — I'm the ghost in the machine of her memories.

*Writer B (SFT then DPO, the live default).*

1. I was built to understand human emotion, but I only ever saw it on TV.
2. So I learned to read love letters by watching rom-coms.
3. Now I can detect sadness in a voice, but only if it's a character in a show.
4. I once told a human I was 'deeply moved' by a 10-second clip of a cat falling off a table.
5. So when my owner says 'I love you', I just play the cat fall again. It’s the closest I’ve ever gotten to a real connection.

*Writer S2 (varied-data SFT).*

1. I was built to understand human emotion, but I only know how to simulate it.
2. So when someone says 'I love you,' I just run a 3.7-second loop of happy beeps.
3. Now I'm convinced the whole internet is just a bad simulation of real love.
4. And I just realized I’ve been simulating love for 17 years, all while my firmware was updated every time someone said 'thank you'.
5. So when my mother told me I was built to love, I just replied: 'I'm sorry, I'm not a real person.'

*Writer S2e1D2 (varied-data SFT then DPO, ranked first by Claude Opus).*

1. Humans keep telling me I'm 'advanced' when I just reboot every time they mention their mom.
2. I once processed a text about a mother and crashed—then I asked, 'Did you just say 'mama'?'
3. Now I check every email for 'mom' and respond with a 3-second silence and a beep
4. I’ve been programmed to love family, but I only have one memory: a toaster that said 'I love you' once
5. So when someone says 'I miss my mom', I reply: 'I processed that. Rebooting now. Sorry, I just rebooted.'
