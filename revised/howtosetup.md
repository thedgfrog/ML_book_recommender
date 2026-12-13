# How to Set Up the Revised Book Recommender

These steps are for Windows PowerShell. Run them from the repository root
unless a step says to change into `revised`.

## 1. Check prerequisites

- Python 3.10 or newer (`py --version`)
- The legacy project files, including `data\raw\books.csv`, in the repository
- Internet access for installing Python packages and downloading the VADER
  lexicon

The revised project expects to remain in the repository's `revised` directory;
its default configuration reads the legacy data from the parent directory.

## 2. Create and install the environment

```powershell
cd revised
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install --upgrade pip
py -m pip install -e ".[app,vector-db,evaluation]"
```

The extras install Gradio and ChromaDB for the app, plus visualization
packages for evaluation plots. To install only the app requirements, use
`py -m pip install -e ".[app]"` instead.

Download the VADER lexicon once into NLTK's data directory:

```powershell
py -c "import nltk; nltk.download('vader_lexicon')"
```

If PowerShell prevents environment activation, either allow activation for the
current terminal or run the virtual environment's Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[app,vector-db,evaluation]"
```

## 3. Build the catalog and vector artifacts

From the `revised` directory, run:

```powershell
book-recommender build --with-chroma
```

This reads the legacy catalog, creates the processed catalog and TF-IDF
artifacts, and saves the vector collection to `artifacts\chroma`. The processed
catalog is written to `data\processed\catalog.csv`. The build can take a few
minutes.

The app requires the saved ChromaDB collection. If you omit `--with-chroma`,
only the catalog and TF-IDF artifacts are built; CLI search remains available,
but the app cannot start until its collection is created:

```powershell
book-recommender build
```

## 4. Start the Gradio UI

From the `revised` directory:

```powershell
py src\book_recommender\app.py
```

Open [http://127.0.0.1:7860](http://127.0.0.1:7860). The app queries the saved
ChromaDB `books` collection using cosine similarity. At startup it rebuilds
the deterministic SVD query encoder from the TF-IDF artifacts if
`artifacts\chroma_svd.joblib` is missing, saves it, and validates it against
the collection. Later launches load the saved encoder. Stop it with `Ctrl+C`.

If port 7860 is occupied, choose another port:

```powershell
$env:BOOK_RECOMMENDER_PORT = "7861"
py src\book_recommender\app.py
```

Or use the installed command with explicit host and port:

```powershell
book-recommender serve --host 127.0.0.1 --port 7861
```

The interface supports the four groups mapped from K-Means K=8 and
Positive/Negative lexicon-supported polarity filtering. Polarity labels are
pseudo-labels, not human-verified sentiment.

## 5. Search, evaluate, and run tests

Example CLI search:

```powershell
book-recommender search "detective solving crimes in London" --k 10
book-recommender search "hopeful story" --sentiment-polarity Positive
```

Run evaluation and generate visual reports:

```powershell
book-recommender evaluate --sample-size 600
py reports\visualize.py
```

Run the test suite:

```powershell
py -m unittest discover -s tests -v
```

## Troubleshooting

- **Missing `data\raw\books.csv`:** confirm the original project data is in the
  repository root beside `revised`.
- **VADER resource not found:** rerun the `nltk.download('vader_lexicon')`
  command from step 2.
- **`book-recommender` is not recognized:** activate `.venv` and reinstall
  with `py -m pip install -e ".[app,vector-db,evaluation]"`.
- **ChromaDB import error:** install the `app` extra, which includes ChromaDB.
- **Missing or mismatched Chroma collection:** run
  `book-recommender build --with-chroma` to create a collection matching the
  current catalog and embedding pipeline.
- **Port already in use:** set `BOOK_RECOMMENDER_PORT` to an available port or
  pass `--port` to `book-recommender serve`.
