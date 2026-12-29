# Quantitative Data Pipelines

Clean a tabular dataset, compare cluster assignments, and see how much of the data each method actually covers. This repository now has a local, reproducible path in addition to the historical `DataCleaning/` and `clustering/models/` notebooks.

## Try the complete pipeline

From the repository root, with Python 3.10+:

```sh
python -m venv .venv
# Activate .venv (e.g. source .venv/bin/activate on macOS/Linux).
python -m pip install -r requirements-demo.txt
python pipeline.py --demo --out results/demo
python -m unittest discover -s tests -v
```

The example **invents** 90 vehicle records (year, mileage, price and body style) with missing values and one outlier. It uses no company data, network, models, API keys or notebooks. Re-running with the same seed and package versions gives the same results; use a new output directory each time.

To use your own **local** CSV, select features explicitly:

```sh
python pipeline.py --input cars.csv --numeric model_year km asking_price --categorical body --out results/local
```

Choose only features you are allowed to process. **Do not select names, addresses, free text or identifiers**; selected features appear in `cleaned.csv`. Unselected columns never appear in output. The comparison handles 5–5,000 input rows and up to 128 values per categorical feature to bound in-memory work.

## What to inspect

- **`cleaned.csv`**: one input row in original order, median/mode imputation, numeric IQR capping (except zero-IQR features). Invalid or infinite numeric values count as missing.
- **`labels.csv`**: 1-based data row and segment assigned by K-means, Gaussian mixture, agglomerative, DBSCAN and HDBSCAN. Density noise is labeled `-1`; numeric cluster labels have no ordering or business meaning.
- **`comparison.json`**: source type, row count, preprocessing counts, models, coverage and silhouette. Numeric features are standardized; categories are one-hot encoded. K-means selects 2–6 clusters by silhouette, agglomerative uses that count, and Gaussian mixture selects components by BIC. The two density models use fixed example parameters, not universally optimal settings. Their silhouette excludes noise and is null when undefined. Compare coverage alongside it.

## Historical notebooks

The original notebooks and output illustrations are preserved unchanged. Their paths, spreadsheets, embeddings, column names and exploratory cells are specific to the source projects; the input files are **not bundled**. The cleaning notebook includes workbook-based analysis and is not an automatic producer of the embedding arrays expected by all clustering notebooks. The demo is a separate reproducible teaching workflow, **not a reconstruction of a private dataset or the original internship results**. Running a historical experiment requires its authorized matching inputs and notebook-specific dependencies; output files should remain local.
