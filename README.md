# The Tale of Two Cats

Can playtime be personalized for a 3-year-old and a 14-year-old cat?

This repository contains the data and code for my Data Mining (UPF, 2026-27) pet project:
60 five-minute play sessions (2 cats × 3 toys × 2 time slots × 5 repetitions), analyzed to
find which toy and time of day lead to the most active play for each cat.

## Repository structure

```
data/sessions.csv        one row per play session
src/analyze.py           summary table, figures, ANOVA and decision tree
figures/                 figures used in the report
results/                 summary table and full text output of the analysis
```

## Data dictionary (`data/sessions.csv`)

| Column | Description |
| --- | --- |
| session_id | Session identifier (S01–S60) |
| cat | `young` (3 years) or `senior` (14 years) |
| cat_age | Age of the cat in years |
| toy | Toy used: `wand` (feather wand), `kicker` (catnip kicker), `ball` (ball with a bell) |
| slot | Time of day: `morning` or `evening` |
| rep | Repetition number of that cat × toy × slot combination (1–5) |
| reaction_s | Seconds until the cat first touched or chased the toy |
| active_play_s | Seconds of active play out of the 300-second session |
| interactions | Number of separate contacts with the toy |
| date | Day of the session |

## How to reproduce

```bash
pip install -r requirements.txt
python src/analyze.py         # writes figures/ and results/
```

## Methods in short

- Summary statistics per cat, toy and time slot.
- Two-way ANOVA (toy × slot) per cat on log(1 + active play), followed by Tukey pairwise tests between toys.
- Mann-Whitney test between the two cats and Spearman correlations between reaction time, active play and interactions.
- Spearman correlation between date and active play, to check whether the cats got bored of the toys over time.
- Decision tree regressor (max depth 3, min 5 samples per leaf) to see which factors best predict active play, evaluated with 5-fold cross-validation and compared with a tree that only knows which cat it is.
- Quick starts (reaction time of 30 s or less) and contacts per minute of play, to measure how fast and how intensely each cat plays.
- Practical gain of the recommended routine: mean active play with the best toy and time slot for each cat, compared with its overall average.
