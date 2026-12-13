# Revised Book Recommender

This directory is a new, reproducible implementation. It does not modify or depend on the existing notebooks.

For complete Windows setup, build, launch, evaluation, and troubleshooting
instructions, see [howtosetup.md](howtosetup.md).

## Setup

```powershell
cd revised
py -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
py -m pip install -e .
py -c "import nltk; nltk.download('vader_lexicon')"
```

## Build

```powershell
book-recommender build
```

To also persist vectors to ChromaDB:

```powershell
py -m pip install -e ".[vector-db]"
book-recommender build --with-chroma
```

The build reads the legacy raw catalog, validates and cleans records, fits description-only K-Means K=8, applies the approved eight-to-four mapping, scores descriptions with NLTK VADER, runs lexicon-supported spherical K-Means K=2, and writes all labels/scores to `data/processed/catalog.csv`.

## Search

```powershell
book-recommender search "detective solving crimes in London" --k 10
```

The UI and CLI filter on the approved four-group mapping derived from the
persisted K=8 description clusters. These are unsupervised search groups, not
human-verified genres. The saved legacy K=4 assignments remain in the catalog
only for comparison.

```powershell
book-recommender search "detective solving crimes" --k 10 --cluster-category "Mystery, Thriller & Young Adult"
```

This CLI option filters using the approved K=8-derived group assignments.

Filter search results by lexicon-supported spherical sentiment cluster:

```powershell
book-recommender search "a hopeful story" --k 10 --sentiment-polarity Positive
```

The binary polarity labels are unsupervised pseudo-labels oriented by VADER
compound scores; they are not human-validated emotion labels. The processed
catalog also stores the raw VADER scores and its independent Positive/Negative/
Neutral lexicon class.

## Run the app

```powershell
py -m pip install -e ".[app]"
py src\book_recommender\app.py
```

The app uses the saved ChromaDB `books` collection for cosine recommendations.
Create it first with `book-recommender build --with-chroma` if it is missing.
The `app` extra installs both Gradio and ChromaDB; startup checks the collection
against the catalog and its saved SVD query encoder before serving. If no
encoder file exists yet, the app reconstructs and saves it on first startup.

The app loads the built catalog and opens at `http://127.0.0.1:7860`. Stop it
with `Ctrl+C`. Alternatively, run `book-recommender serve`.
If port 7860 is already occupied, set a different port before launching:

```powershell
$env:BOOK_RECOMMENDER_PORT = "7861"
py src\book_recommender\app.py
```

The Gradio interface uses a two-column layout with book-cover cards, quick
search examples, K=8-derived group and Positive/Negative polarity filters, and
a book selector that opens the full description and catalog metadata.

## Evaluate

```powershell
book-recommender evaluate --sample-size 600
py reports\visualize.py
```

Evaluation outputs JSON and PNG visual reports under `reports/`. Retrieval metrics are
proxy metrics based on category overlap because the raw dataset contains no user
interaction or relevance judgments. Sentiment evaluation reports cluster
separation and agreement with VADER as diagnostics only; no accuracy/F1 is
claimed without independently labeled examples.
