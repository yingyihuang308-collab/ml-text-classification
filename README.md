# HW2: Some Linear Classification Models

Yingyi Huang

## Run

Tested with Python 3.12.6. All required data is included, so experiments run offline.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_experiments.py
```

The default run compares a handwritten Perceptron, LinearSVC, and LogisticRegression on Spambase and English/Dutch text. It uses seed 142 and selects parameters using dev accuracy. Results and plots are generated in `results/`; these generated files do not need to be submitted separately because the main tables are in `report.pdf`.

## Run individual variants

```bash
python run_experiments.py --dataset spambase --output results_spam
python run_experiments.py --dataset language --features engineered --output results_engineered
python run_experiments.py --dataset language --features letter_counts letter_frequency --output results_baselines
python run_experiments.py --models Perceptron --output results_perceptron
python run_experiments.py --seed 42 --output results_seed42
python -m unittest discover -p 'test_*.py' -v
```

Reusing an output directory overwrites its results. Changing the seed changes the Spambase split and model randomness; the collected language dev/test split stays fixed.

## Code and settings

- `models.py`: Perceptron training/prediction and fixed text features. Trained weights and bias are available as `coef_` and `intercept_`.
- `run_experiments.py`: data splits, train-only StandardScaler, dev selection, test metrics, and plots.
- `test_models.py`: checks the update rule, separable prediction, stopping, and feature boundaries.

Perceptron compares 10/50/100 epochs with shuffle off/on. LinearSVC compares C=0.01/0.1/1/10 (L2 penalty, squared hinge loss, dual=False). LogisticRegression compares the same C values with L1/L2 penalties and the liblinear solver. Ties favor the first setting: fewer epochs, no shuffle, smaller C, then L2. Selected models are not refitted on dev.

Language features are `letter_counts` (255 codepoint bins after lowercasing, ignoring codepoints >=255), `letter_frequency` (26 normalized a-z counts), and `engineered` (26 letter frequencies, 18 fixed character patterns, and 16 whole-word frequencies). Inventories are in `models.py`. Patterns stay within words and may overlap. Pattern counts, including the trigram `sch`, share a within-word bigram-position denominator. Word counts are divided by token count. Every nonempty supplied training line is retained.

Confusion-matrix rows are true labels and columns are predictions. Class order is [not spam, spam] for Spambase and [English, Dutch] for language. `summary.json` contains the selected parameters and metrics; `trials.json` contains all 72 dev trials; `predictions.json` contains test predictions. The script also saves split indices, metadata, Perceptron update histories, a CSV summary, and PNG plots.

## Data and sources

- `data/spambase/spambase.data`: 4601 rows, 57 features and one label. UCI Spambase, https://archive.ics.uci.edu/dataset/94/spambase (DOI: 10.24432/C53G6X).
- `universal-declaration/`: both supplied training texts, totaling 68 English and 70 Dutch nonempty lines.
- `data/language_eval.csv`: 80 collected sentences, with labels, fixed dev/test assignments, and source URLs. Each split has 20 sentences per language.
- `data/language_sources.json`: source metadata and collection rules. English sentences come from Lewis Carroll's *Alice's Adventures in Wonderland*, https://www.gutenberg.org/ebooks/11; Dutch sentences come from Multatuli's *Max Havelaar*, https://www.gutenberg.org/ebooks/11024. Retrieved October 21, 2026.

Collection used the first 40 eligible single-sentence paragraphs per language (8-60 words), followed by a seed-142 permutation. A content audit excluded fragments and embedded foreign-language verse; Dutch candidates were restricted to the sentence starters listed in the source metadata. Original book files are not needed to run experiments and are omitted from this submission. No exact normalized sentence overlaps the supplied training texts or the other evaluation split.

The language sample is small, selected from one book per language, and includes historical Dutch spelling. Spambase uses the requested approximate 80/10/10 row split (3680/460/461); identical feature vectors occur across partitions. These limitations are discussed in the report.
