"""Density-based and outlier detection for customer transaction data."""

import csv
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class MzansiAnomalyDetector:
    def __init__(self, X_scaled):
        self.X = np.asarray(X_scaled)
        if self.X.ndim != 2 or self.X.shape[0] == 0:
            raise ValueError("X_scaled must be a non-empty 2D array.")
        if not np.isfinite(self.X).all():
            raise ValueError("X_scaled must contain only finite values.")

    def tune_dbscan_epsilon(self, k=5):
        """Return sorted distances to each sample's k-th nearest neighbor."""
        if not isinstance(k, (int, np.integer)) or isinstance(k, bool):
            raise TypeError("k must be an integer.")
        if k < 1 or k >= self.X.shape[0]:
            raise ValueError("k must be between 1 and the number of samples - 1.")

        neighbors = NearestNeighbors(n_neighbors=k)
        neighbors.fit(self.X)
        distances, _ = neighbors.kneighbors()
        return np.sort(distances[:, -1])[::-1]

    def detect_global_anomalies(self, contamination=0.05):
        """Return Isolation Forest labels and raw decision-function scores."""
        model = IsolationForest(
            contamination=contamination,
            random_state=42,
        )
        labels = model.fit_predict(self.X)
        scores = model.decision_function(self.X)
        return labels, scores

    def detect_local_anomalies(self, n_neighbors=20):
        """Return LOF labels and negative outlier factors."""
        if not isinstance(n_neighbors, (int, np.integer)) or isinstance(
            n_neighbors, bool
        ):
            raise TypeError("n_neighbors must be an integer.")
        if n_neighbors < 1 or n_neighbors >= self.X.shape[0]:
            raise ValueError(
                "n_neighbors must be between 1 and the number of samples - 1."
            )

        model = LocalOutlierFactor(
            n_neighbors=n_neighbors,
            novelty=False,
        )
        labels = model.fit_predict(self.X)
        return labels, model.negative_outlier_factor_

    def calibrate_contamination(self, scores, target_fpr=0.05):
        """Return the lower-tail score cutoff for the requested false-positive rate."""
        if not np.isscalar(target_fpr) or not np.isfinite(target_fpr):
            raise ValueError("target_fpr must be a finite number between 0 and 1.")
        if not 0 <= target_fpr <= 1:
            raise ValueError("target_fpr must be between 0 and 1.")

        scores = np.asarray(scores)
        if scores.ndim != 1 or scores.size == 0:
            raise ValueError("scores must be a non-empty 1D array.")
        if not np.isfinite(scores).all():
            raise ValueError("scores must contain only finite values.")

        sorted_scores = np.sort(scores)
        index = min(
            int(np.floor(target_fpr * len(sorted_scores))),
            len(sorted_scores) - 1,
        )
        return float(sorted_scores[index])


def _load_customer_features(csv_path):
    with csv_path.open(newline="", encoding="utf-8") as customer_file:
        reader = csv.DictReader(customer_file)
        feature_names = [
            name for name in (reader.fieldnames or []) if name and name != "customer_id"
        ]
        rows = list(reader)

    if not rows:
        raise ValueError(f"No customer records found in {csv_path}.")

    numeric_features = []
    categorical_features = []
    for name in feature_names:
        values = [row.get(name, "") for row in rows]
        present_values = [
            value.strip()
            for value in values
            if value is not None
            and value.strip().lower() not in ("", "na", "n/a", "nan", "null")
        ]
        if not present_values:
            continue
        try:
            numeric_values = [float(value) for value in present_values]
        except ValueError:
            categorical_features.append(name)
        else:
            if not np.isfinite(numeric_values).all():
                raise ValueError(f"Non-finite numeric feature value in {csv_path}.")
            numeric_features.append(name)

    if not numeric_features and not categorical_features:
        raise ValueError(f"No usable customer features found in {csv_path}.")

    feature_arrays = []
    if numeric_features:
        numeric_rows = []
        for row in rows:
            numeric_rows.append([
                _parse_numeric_value(row.get(name)) for name in numeric_features
            ])
        feature_arrays.append(
            SimpleImputer(strategy="median").fit_transform(numeric_rows)
        )

    if categorical_features:
        categorical_rows = [
            [
                _parse_categorical_value(row.get(name))
                for name in categorical_features
            ]
            for row in rows
        ]
        imputed_categories = SimpleImputer(strategy="most_frequent").fit_transform(
            categorical_rows
        )
        encoded_categories = OneHotEncoder(handle_unknown="ignore").fit_transform(
            imputed_categories
        )
        feature_arrays.append(encoded_categories.toarray())

    return np.column_stack(feature_arrays)


def _parse_numeric_value(value):
    if value is None or value.strip().lower() in ("", "na", "n/a", "nan", "null"):
        return np.nan
    return float(value)


def _parse_categorical_value(value):
    if value is None or value.strip().lower() in ("", "na", "n/a", "nan", "null"):
        return np.nan
    return value.strip()


def main():
    dataset_path = Path(__file__).with_name("mzansi_customers.csv")
    features = _load_customer_features(dataset_path)
    X_scaled = StandardScaler().fit_transform(features)
    detector = MzansiAnomalyDetector(X_scaled)

    k_distances = detector.tune_dbscan_epsilon(k=min(5, len(X_scaled) - 1))
    global_labels, global_scores = detector.detect_global_anomalies()
    local_labels, local_scores = detector.detect_local_anomalies(
        n_neighbors=min(20, len(X_scaled) - 1)
    )
    global_cutoff = detector.calibrate_contamination(global_scores)
    local_cutoff = detector.calibrate_contamination(local_scores)

    print(f"Customers analyzed: {len(X_scaled)}")
    print(f"K-distance range: {k_distances.min():.3f} - {k_distances.max():.3f}")
    print(f"Isolation Forest anomalies: {np.count_nonzero(global_labels == -1)}")
    print(f"Isolation Forest 5% score cutoff: {global_cutoff:.3f}")
    print(f"LOF anomalies: {np.count_nonzero(local_labels == -1)}")
    print(f"LOF 5% score cutoff: {local_cutoff:.3f}")


if __name__ == "__main__":
    main()
