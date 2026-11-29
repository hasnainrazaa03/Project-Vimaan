# Data sources

Where Vimaan's training and test data comes from, and which outside data may
be used for what. The measurements and the owner's decisions behind this page
are in [PHASE_PLAN.md](PHASE_PLAN.md), mainly
[Phase G](PHASE_PLAN.md#phase-g-generalization-beyond-one-voice). Current
model results are in the [README](../README.md#current-results).

## Training data: generated, not recorded

Both shipped models are trained only on generated text.

- **The generator** is `ML/data/generate_v2.py`. It reads the commands table
  (`ML/vimaan_nlu/commands.py`): each command's templates, slots and command
  words. It fills the templates with values said the ways pilots say them
  (`ML/data/spoken.py`), wraps some in polite or terse variants, and adds:
  - **recognition noise** on a share of rows: hand-written rules taken from
    what Vosk got wrong in real flights (a misheard word, a leading word the
    recogniser inserted such as "eighty", a first word lost at key-down and
    heard as another, a dropped filler word);
  - **negatives**, labelled `None`: chatter, command-word salad and bare
    fragments, so the model learns what is not a command.
- **Every row is checked.** The text is normalised exactly as at runtime, and
  every slot value must appear in it as a whole word. Rows that don't round-trip
  are dropped and counted in the `.stats.json` written next to the data file.
- **Held-out phrasings.** About 15% of each command's templates are held out as
  the test split; the model gate's "new phrasings" score is measured on them.
  One more template per command (five per question family) is the dev split,
  used to pick checkpoints and compare training ideas. Neither is trained on.
- **The question model's data** comes from the same generator
  (`generate_v2.py --questions`): the questions, plus commands, greetings and
  negatives labelled `None`, so the question model declines them.
- **Averaged models.** Both shipped models are averages of several training
  runs (`ML/average_models.py`), gated like any trained model.

| Model | Data set | Rows | Made from |
| --- | --- | --- | --- |
| v28: commands, 40 intents including `None` | `ML/datasets/07_v2/aviation_v2_v20.jsonl` | 159,720 | the equal average of eight runs (v28-a to v28-h) |
| q2: questions, 13 intents including `None` (read-only) | `ML/datasets/07_v2/questions_v7.jsonl` | 86,878 | the equal average of four runs |

Each model folder's `train_manifest.json` records its data file, the file's
SHA-256, the row count and the git commit. Data sets are not committed. The
commands that build them are in the
[README](../README.md#training-a-model), and the arguments each data version
used are recorded in PHASE_PLAN (data v20, for example, under
[L.4 Checklists](PHASE_PLAN.md#l4-checklists)).

**The old pipeline** (templates, then Pegasus and FLAN-T5 paraphrasing, then
cleaning and merging: `ML/data/generate_slot_dataset.py`,
`generate_data_pegasus.py`, `generate_data_flan_t5.py`, `clean_*.py`) is kept
but no longer used. v11 was the last model trained on it; from v12 on, the data
comes from `generate_v2.py`.

## Test data

| Set | What it is | Used for |
| --- | --- | --- |
| Held-out templates | each data version's test split, saved in the model folder (`holdout_test.jsonl`) | gate 1 (new phrasings) and gate 5 (negatives); gate 2 runs the previous model's file |
| Gold | `tests/test_gold_nlu.py`: 127 utterances that must be right and 19 fragments that must not be acted on; its question rows are the question gate's gold | gate 3, question gate |
| Real voice | `tests/fixtures/real_voice.jsonl`: 118 of the owner's recordings from real flights, as Vosk hears them with the shipped grammar | gate 4 |
| Held-out real voice | `tests/fixtures/real_voice_heldout.jsonl`: 57 clips from one later session, the owner's Tier 3 voice check | measured, decides nothing; never printed, trained or tuned on |

The real-voice fixtures hold text only: what was said, what Vosk heard and the
expected command. The audio stays on the owner's machine.
`scripts/build_real_voice_set.py` rebuilds them when the grammar changes, and
the gate refuses a set heard with another grammar.

v28 on these: new phrasings intent 0.9997 and slot F1 0.9999 (28,247 rows);
gold 127/127 with 19/19 fragments not acted on; real voice 89 right, 29
refused, 0 wrong of 118; held-out real voice 48 right, 9 refused, 0 wrong of 57.

**The gap that remains.** All training text is generated, and the only real
speech is one speaker's, so these numbers can overstate how Vimaan does with
other voices and accents. On other voices (ATCOSIM's controllers, decoded with
the shipped grammar) v25 acted wrongly on 193 of 2,074 commands (9.3%), against
0–1% on the owner's voice. Most were numbers that lost a digit ("one seven
zero" heard as "want seven zero"); refusing those (G.1) brought it to 99.

## Licences: what may be trained on

The repository and its model releases are public, so anything trained into a
shipped model must be licence-clean:

- **May be trained on:** CC0, CC BY (with credit), Apache 2.0, and ATCOSIM under
  its own terms.
- **Measurement only, never trained on:** non-commercial (CC BY-NC, CC BY-NC-SA),
  EULA-gated and academic-only data.
- **The owner's recordings** are test sets only. They are never trained on.

No outside data is in the training data today; the outside sets below are used
only for measuring.

## Outside data used for measuring

Kept in `ML/datasets/external/` (gitignored):

| Set | Licence | Used for |
| --- | --- | --- |
| ATCOSIM (10 controllers, simulated ATC) | ATCOSIM's terms (R&D use) | 2,074 commands cut out of its clips and decoded with the shipped grammar (Phase G); wake-word false alarms over 4.4 h of transmissions (L.5) |
| Google Speech Commands v0.02 | CC BY 4.0 | lone words: what Vosk hears for each, and whether the model acts on it |
| RIRS_NOISES | Apache 2.0 | downloaded for room echo and noise (G.2); not used yet |

## Aviation speech corpora surveyed

No public corpus uses Vimaan's schema. Every real aviation-speech corpus found
is controller–pilot radio (callsigns, clearances), not a pilot speaking to a
copilot. Their value to Vimaan is how numbers, headings and frequencies are
really spoken, and how a recogniser mishears them. The licences are as found
at the time; check them again before any use.

| Source | Content | Size | Licence | Where | Use to Vimaan |
| --- | --- | --- | --- | --- | --- |
| ATCOSIM | ATC simulation speech, controllers only, orthographic transcripts | ~2.4 GB / 9.5k rows | free for research; HF mirror open | `Jzuluaga/atcosim_corpus` | measuring now (above) |
| UWB-ATCC | controller and pilot radio, role labels (`_PI` / `_AT`) | ~711 MB / 14k rows | CC BY-NC-SA 4.0 | `Jzuluaga/uwb_atcc` | measurement only |
| ATCO2-ASR 1h | real ATC radio, transcripts with command/value tags | 113 MB / 871 rows | EULA-gated (atco2.org) | `Jzuluaga/atco2_corpus_1h` | measurement only |
| jlvdoorn / jacktol merges | ATCO2 + ATCOSIM / UWB, Whisper-ready | ~2.5 GB | inherits the ATCO2 EULA and CC BY-NC | `jlvdoorn/atco2-asr-atcosim`, `jacktol/ATC-ASR-Dataset` | measurement only |
| TartanAviation (CMU) | paired ATC audio and ADS-B, live tower | ~398 h / 531k utterances | open (terms not checked) | project / HF | check the terms first |
| LDC94S14A (ATC0) | US ATC, controller and pilot, timed transcripts | ~70 h | LDC, paid | catalog.ldc.upenn.edu/LDC94S14A | not used |
| HIWIRE | non-native cockpit command-and-control, the closest task type | 8,099 utterances | ELRA, paid (ELRA-S0293) | catalogue.elra.info | not used |
| MALORCA | >100 h of clean ATC, controllers only | >100 h | project-gated | — | not used |

### Fetching transcripts

`scripts/fetch_atc_corpora.py` streams **transcripts only** from the open
Hugging Face sets into a phrasing bank; it never writes audio. It needs
`pip install datasets`.

```bash
python scripts/fetch_atc_corpora.py --dataset Jzuluaga/atcosim_corpus --limit 5000
python scripts/fetch_atc_corpora.py --dataset Jzuluaga/uwb_atcc      --limit 5000
```

UWB-ATCC and the merges are non-commercial and ATCO2 is under a EULA: their text
stays out of the training data entirely.

## What's still open

From [Phase G](PHASE_PLAN.md#phase-g-generalization-beyond-one-voice), each step
approved by the owner before it is built:

- **G.2 Measured recognizer noise:** confusions measured from (said, heard)
  pairs replace the hand-written noise rules, from licence-clean sources only.
- **G.3 Recipe:** fewer epochs and calibrated confidence.
- **G.4 More voices:** other people reading the checklist. The owner's own
  held-out set is done.

Not doing: fine-tuning the recogniser (owner, 2026-11-14).

## Sources

- ATCO2 paper https://arxiv.org/abs/2211.04054 · data and EULA https://www.atco2.org/data
- HF: https://huggingface.co/datasets/Jzuluaga/atcosim_corpus · https://huggingface.co/datasets/Jzuluaga/uwb_atcc · https://huggingface.co/datasets/Jzuluaga/atco2_corpus_1h · https://huggingface.co/datasets/jlvdoorn/atco2-asr-atcosim · https://huggingface.co/datasets/jacktol/ATC-ASR-Dataset
- ATCOSIM home https://www.spsc.tugraz.at/databases-and-tools/atcosim-air-traffic-control-simulation-speech-corpus.html
- LDC ATC0 https://catalog.ldc.upenn.edu/LDC94S14A · HIWIRE https://catalogue.elra.info/en-us/repository/browse/ELRA-S0293/
- TartanAviation https://twango.dev/writing/tartanaviation-atc-labels
