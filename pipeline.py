"""Local, reproducible CSV preparation and clustering; no notebook data required."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, DBSCAN, HDBSCAN, KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def example(seed=42):
    """Three invented vehicle classes, plus missing values and one outlier."""
    rng = np.random.default_rng(seed)
    values = []
    for i in range(90):
        g = i % 3
        values.append({"model_year": int([2005, 2014, 2021][g] + rng.integers(-1, 2)),
                       "km": round(max(0, rng.normal([150000, 80000, 15000][g], 3000))),
                       "asking_price": round(max(1, rng.normal([4500, 14000, 33000][g], 600))),
                       "body": ["compact", "sedan", "suv"][g]})
    df = pd.DataFrame(values)
    df.loc[9, "km"] = np.nan
    df.loc[16, "body"] = None
    df.loc[25, "asking_price"] = 1_000_000
    return df


def prepare(df, numeric, categorical):
    names = numeric + categorical
    if not names or len(set(names)) != len(names):
        raise ValueError("Select at least one feature and do not repeat feature names")
    missing = [n for n in names if n not in df.columns]
    if missing:
        raise ValueError("Missing selected columns: " + ", ".join(missing))
    if not 5 <= len(df) <= 5000:
        raise ValueError("This in-memory comparison accepts 5 through 5,000 rows")
    clean = pd.DataFrame(index=df.index)
    design = []
    audit = {}
    for n in numeric:
        s = pd.to_numeric(df[n], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if s.notna().sum() == 0:
            raise ValueError(f"{n}: no finite numeric values")
        median = float(s.median())
        q1, q3 = s.quantile([0.25, 0.75])
        filled = s.fillna(median)
        # An IQR of zero need not imply that the rare values are errors.
        spread = q3 - q1
        capped = filled.clip(q1-1.5*spread, q3+1.5*spread) if spread > 0 else filled
        clean[n] = capped
        design.append(StandardScaler().fit_transform(capped.to_numpy().reshape(-1, 1)))
        audit[n] = {"kind": "numeric", "imputed": int(s.isna().sum()),
                    "capped": int((filled != capped).sum()), "median": median}
    for n in categorical:
        s = df[n].astype("string").str.strip().replace("", pd.NA)
        if s.notna().sum() == 0:
            raise ValueError(f"{n}: no known categories")
        if s.nunique() > 128:
            raise ValueError(f"{n}: more than 128 categories; exclude IDs or free text")
        filled = s.fillna(s.mode().iloc[0])
        clean[n] = filled
        design.append(pd.get_dummies(filled, dtype=float).to_numpy())
        audit[n] = {"kind": "categorical", "imputed": int(s.isna().sum()),
                    "categories": int(filled.nunique())}
    x = np.hstack(design)
    if np.unique(x, axis=0).shape[0] < 2:
        raise ValueError("At least two distinct prepared records are required")
    return clean.reset_index(drop=True), x, audit


def measures(x, labels):
    assigned = labels >= 0
    assigned_count = int(assigned.sum())
    count = len(np.unique(labels[assigned]))
    silhouette = None
    if 1 < count < assigned_count:
        silhouette = float(silhouette_score(x[assigned], labels[assigned]))
    return {"clusters": count, "noise_rows": len(labels)-assigned_count,
            "assigned_fraction": assigned_count/len(labels), "silhouette_assigned": silhouette}


def compare(x, seed=42, limit=6):
    unique_count = np.unique(x, axis=0).shape[0]
    options = range(2, min(limit, unique_count, len(x)-1) + 1)
    if not options:
        raise ValueError("Cannot test fewer than two clusters")
    trials, labels, metrics = [], {}, {}
    with threadpool_limits(limits=1):
        for k in options:
            km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(x)
            trials.append((measures(x, km.labels_)["silhouette_assigned"], k, km.labels_))
        scored = [t for t in trials if t[0] is not None]
        if not scored:
            raise ValueError("K-means did not yield a comparable partition")
        _, best_k, labels["kmeans"] = max(scored, key=lambda t: (t[0], -t[1]))
        candidates = [GaussianMixture(n_components=k, random_state=seed, reg_covar=1e-5).fit(x)
                      for k in options]
        gm = min(candidates, key=lambda g: g.bic(x))
        labels["gaussian_mixture"] = gm.predict(x)
        labels["agglomerative"] = AgglomerativeClustering(n_clusters=best_k).fit_predict(x)
        labels["dbscan"] = DBSCAN(eps=0.7, min_samples=4).fit_predict(x)
        labels["hdbscan"] = HDBSCAN(min_cluster_size=4, copy=True).fit_predict(x)
        for name, arr in labels.items():
            metrics[name] = measures(x, arr)
        metrics["kmeans"]["chosen_k"] = best_k
        metrics["gaussian_mixture"]["chosen_components"] = int(gm.n_components)
        metrics["gaussian_mixture"]["bic"] = float(gm.bic(x))
    return labels, metrics


def run(df, output, numeric, categorical, seed, source):
    if output.exists():
        raise ValueError("Choose a new output directory; existing files are never overwritten")
    clean, x, audit = prepare(df, numeric, categorical)
    labels, metrics = compare(x, seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        clean.to_csv(stage/"cleaned.csv", index=False)
        frame = pd.DataFrame({"input_row": range(1, len(df)+1), **labels})
        frame.to_csv(stage/"labels.csv", index=False)
        report = {"source": source, "seed": seed, "rows": len(df), "features": audit,
                  "models": metrics, "noise_label": -1, "input_row": "1-based data row, excluding header",
                  "metric_note": "Density silhouettes omit noise; compare coverage alongside silhouette."}
        (stage/"comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
        stage.rename(output)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--demo", action="store_true", help="use an invented vehicle table")
    src.add_argument("--input", type=Path, help="local CSV; only selected features are exported")
    p.add_argument("--numeric", nargs="+", default=[])
    p.add_argument("--categorical", nargs="+", default=[])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args(argv)
    try:
        if a.demo and (a.numeric or a.categorical):
            raise ValueError("The demo already selects its own known features")
        if not 0 <= a.seed < 2**32:
            raise ValueError("Seed must be an unsigned 32-bit integer")
        if a.demo:
            df, num, cat, source = example(a.seed), ["model_year","km","asking_price"], ["body"], "synthetic demo"
        else:
            df = pd.read_csv(a.input, nrows=5001)
            num, cat, source = a.numeric, a.categorical, "user-supplied local CSV"
        report = run(df, a.out, num, cat, a.seed, source)
    except (ValueError, OSError, pd.errors.ParserError) as e:
        p.exit(2, f"Cannot run pipeline: {e}\n")
    print(f"{report['rows']} rows, {len(report['models'])} models -> {a.out}")


if __name__ == "__main__":
    main()
