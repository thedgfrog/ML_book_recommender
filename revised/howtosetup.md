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

The extras install Gradio for the UI, ChromaDB for persistent vector storage,
and visualization packages for evaluation plots. To install only the core
pipeline and UI, use `py -m pip install -e ".[app]"` instead.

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

If you do not need ChromaDB, omit `--with-chroma`; the TF-IDF artifacts required
by the app are still built:

```powershell
book-recommender build
```

## 4. Start the Gradio UI

From the `revised` directory:

```powershell
py src\book_recommender\app.py
```

Open [http://127.0.0.1:7860](http://127.0.0.1:7860). The app uses the
catalog and TF-IDF artifacts created in the previous step. Stop it with
`Ctrl+C`.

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
- **ChromaDB import error:** install the `vector-db` extra; the app itself uses
  the generated TF-IDF artifacts for recommendation retrieval.
- **Port already in use:** set `BOOK_RECOMMENDER_PORT` to an available port or
  pass `--port` to `book-recommender serve`.
