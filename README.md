# Phase 3: Density-Based Anomaly Detection & Local Outliers

This project provides the `MzansiAnomalyDetector` class for exploring customer
transaction anomalies with K-nearest-neighbor distances, Isolation Forest, and
Local Outlier Factor (LOF). The runnable example reads customer features from
`mzansi_customers.csv`, scales them, and prints summary anomaly results.

## Requirements

- Python 3.9 or later
- NumPy
- scikit-learn

Install the required packages:

```bash
python -m pip install numpy scikit-learn
```

## Run the example

From the repository root, run:

```bash
python mzansi_anomaly_detection.py
```

The script loads the CSV next to itself, imputes missing feature values,
one-hot encodes categorical features, standardizes the resulting columns, and
reports the number of records, K-distance range, global and local anomaly
counts, and 5% score cutoffs. The Isolation Forest uses a fixed random seed so
its results are reproducible for the same data and scikit-learn version.

## Dataset

`mzansi_customers.csv` is a small **synthetic example dataset**, included so the
script can run without any external files. It contains a customer identifier
and numeric monthly mobile-money, airtime, data-usage, and transaction-count
features. The example includes several intentionally unusual values to
demonstrate anomaly detection; it is not real customer data and should not be
used to make business or financial decisions.

To analyze a generated Milestone 1 dataset, replace the sample CSV with that
dataset, preserving a `customer_id` column. The script excludes `customer_id`,
detects numeric and categorical feature columns, imputes missing numeric values
with their median and missing categorical values with their most frequent
value, one-hot encodes categorical columns, and scales the result before
detection. Completely empty feature columns are ignored. The repository does
not include the original Phase 1 dataset; the bundled sample remains synthetic.

## Detection methods

### K-distance curve for DBSCAN

```python
distances = detector.tune_dbscan_epsilon(k=5)
```

Fits `NearestNeighbors` and returns one distance per record: the distance to
its k-th other nearest neighbor. The returned array is sorted in descending
order for plotting a K-distance graph and identifying a possible DBSCAN
`eps` elbow. This method supplies distances for tuning; it does not fit DBSCAN.
Choose `k` from 1 to `number_of_records - 1`.

### Global anomalies with Isolation Forest

```python
labels, scores = detector.detect_global_anomalies(contamination=0.05)
```

Returns labels (`-1` for an anomaly and `1` for an inlier) and raw scores from
`IsolationForest.decision_function()`. Lower decision-function scores indicate
more anomalous observations. `contamination` is the expected proportion of
outliers used by Isolation Forest to set its prediction threshold; its default
is `0.05`.

### Contextual anomalies with LOF

```python
labels, factors = detector.detect_local_anomalies(n_neighbors=20)
```

Fits `LocalOutlierFactor` with `novelty=False` and returns its training labels
and `negative_outlier_factor_` values. Labels use the same `-1`/`1` convention.
More negative factors indicate stronger local outlier behavior. The number of
neighbors must be less than the number of records.

### Score cutoff calibration

```python
cutoff = detector.calibrate_contamination(scores, target_fpr=0.05)
```

Sorts a one-dimensional array of finite scores and returns an observed score
from the requested lower tail (the score at `floor(target_fpr * sample_count)`,
capped at the final score). This provides an empirical lower-tail cutoff, not a
measured false-positive rate: evaluating an actual FPR requires labelled normal
observations. The method is intended for scores where lower values are more
anomalous, such as Isolation Forest decision scores and LOF factors.

## Use the class with your own data

Pass a two-dimensional array of preprocessed numeric features to the class:

```python
from sklearn.preprocessing import StandardScaler

X_scaled = StandardScaler().fit_transform(customer_features)
detector = MzansiAnomalyDetector(X_scaled)

k_distances = detector.tune_dbscan_epsilon(k=5)
global_labels, global_scores = detector.detect_global_anomalies()
local_labels, local_factors = detector.detect_local_anomalies(n_neighbors=20)
score_cutoff = detector.calibrate_contamination(global_scores, target_fpr=0.05)
```

The detector rejects empty/non-2D feature matrices, non-finite feature values,
and invalid neighbor counts or calibration inputs.

## Repository files

- `mzansi_anomaly_detection.py` — detector class and runnable example pipeline.
- `mzansi_customers.csv` — synthetic example customer data.
- `README.md` — setup, usage, and method documentation.
