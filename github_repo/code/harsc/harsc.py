#!/usr/bin/env python3
"""
HARSC – Human Activity Recognition using Spark Classification
MET CS 777 Term Project
Author: Michael Yeh

Implements KNN from scratch using PySpark RDD operations only.
No MLlib or external machine-learning library is used.

Sources consulted while designing this implementation:
  - UCI HAR Dataset: https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones
  - Spark RDD Programming Guide: https://spark.apache.org/docs/latest/rdd-programming-guide.html
  - Amazon EMR Documentation: https://docs.aws.amazon.com/emr/latest/ManagementGuide/emr-what-is-emr.html

Requirements covered:
  R1  – Load UCI HAR data into PySpark RDDs
  R2  – KNN via sc.broadcast + RDD.map (no MLlib)
  R3  – Accuracy, per-class precision / recall / F1
  R4  – Runs on multi-node AWS EMR or GCP Dataproc
  R5  – K sweep on validation subset, best K reported on test set
  R6  – Confusion matrix PNG + predictions CSV
  R7  – Per-phase wall-clock timing
  R8  – Configurable training-data ratio for scalability analysis
  R9  – Optional distance-weighted voting (--weighted flag)
"""

import argparse
import csv
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlparse

from pyspark import SparkConf, SparkContext

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
ACTIVITY_LABELS = {
    1: "WALKING",
    2: "WALKING_UPSTAIRS",
    3: "WALKING_DOWNSTAIRS",
    4: "SITTING",
    5: "STANDING",
    6: "LAYING",
}
NUM_CLASSES = 6


# ---------------------------------------------------------------------------
# Phase 1 – Data loading  (R1)
# ---------------------------------------------------------------------------
def load_dataset(sc, features_path, labels_path):
    """
    Load features and labels from plain-text files into an RDD.
    Returns RDD of (sample_id: int, features: list[float], label: int).
    """
    features_rdd = (
        sc.textFile(features_path)
        .zipWithIndex()
        .map(lambda x: (x[1], [float(v) for v in x[0].strip().split()]))
    )
    labels_rdd = (
        sc.textFile(labels_path)
        .zipWithIndex()
        .map(lambda x: (x[1], int(x[0].strip())))
    )
    # Join on index → (sample_id, features, label)
    return features_rdd.join(labels_rdd).map(
        lambda x: (x[0], x[1][0], x[1][1])
    )


# ---------------------------------------------------------------------------
# Phase 2 – KNN inference  (R2, R9)
# ---------------------------------------------------------------------------
def euclidean_distance(v1, v2):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(v1, v2)))


def classify_sample(test_record, broadcast_train, k, weighted):
    """
    Classify one test record against the broadcast training set.
    Returns (sample_id, true_label, predicted_label).
    """
    sample_id, features, true_label = test_record
    train_data = broadcast_train.value

    # Compute Euclidean distance to every training sample
    distances = [
        (euclidean_distance(features, tr_feat), tr_label)
        for _, tr_feat, tr_label in train_data
    ]
    distances.sort(key=lambda x: x[0])
    k_nearest = distances[:k]

    # Vote: majority (default) or distance-weighted (R9)
    votes = {}
    if weighted:
        for dist, label in k_nearest:
            weight = 1.0 / (dist + 1e-9)          # avoid division by zero
            votes[label] = votes.get(label, 0.0) + weight
    else:
        for _, label in k_nearest:
            votes[label] = votes.get(label, 0) + 1

    predicted = max(votes, key=votes.get)
    return (sample_id, true_label, predicted)


def run_knn(sc, train_rdd, eval_rdd, k, weighted=False):
    """
    Broadcast training data to all executors; classify every record in eval_rdd.
    Returns a list of (sample_id, true_label, predicted_label).
    """
    train_list = train_rdd.collect()           # pull training data to driver
    broadcast_train = sc.broadcast(train_list) # ship once to every executor

    results = (
        eval_rdd
        .map(lambda rec: classify_sample(rec, broadcast_train, k, weighted))
        .collect()
    )
    broadcast_train.unpersist()
    return results


# ---------------------------------------------------------------------------
# Phase 3 – Metrics  (R3)
# ---------------------------------------------------------------------------
def compute_metrics(predictions):
    """
    Compute overall accuracy, per-class P/R/F1, and macro-averaged F1.
    predictions: list of (sample_id, true_label, predicted_label)
    """
    total = len(predictions)
    correct = sum(1 for _, t, p in predictions if t == p)
    accuracy = correct / total if total > 0 else 0.0

    per_class = {}
    for c in range(1, NUM_CLASSES + 1):
        tp = sum(1 for _, t, p in predictions if t == c and p == c)
        fp = sum(1 for _, t, p in predictions if t != c and p == c)
        fn = sum(1 for _, t, p in predictions if t == c and p != c)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0 else 0.0
        )
        per_class[c] = {
            "precision": precision, "recall": recall, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn,
        }

    macro_f1 = sum(m["f1"] for m in per_class.values()) / NUM_CLASSES
    return accuracy, per_class, macro_f1


def build_confusion_matrix(predictions):
    """Build a {(true, pred): count} dict."""
    cm = {}
    for _, t, p in predictions:
        cm[(t, p)] = cm.get((t, p), 0) + 1
    return cm


# ---------------------------------------------------------------------------
# Output helpers  (R6, R7)
# ---------------------------------------------------------------------------
def print_metrics(accuracy, per_class, macro_f1, k, timings):
    sep = "=" * 62
    print(f"\n{sep}")
    print(f"  HARSC Results  (K = {k})")
    print(sep)
    print(f"  Overall Accuracy  : {accuracy * 100:.2f}%")
    print(f"  Macro-averaged F1 : {macro_f1:.4f}")
    print("-" * 62)
    print(f"  {'Class':<24} {'Precision':>9} {'Recall':>9} {'F1':>9}")
    print("-" * 62)
    for c in range(1, NUM_CLASSES + 1):
        m = per_class[c]
        print(
            f"  {ACTIVITY_LABELS[c]:<24}"
            f" {m['precision']:>9.4f} {m['recall']:>9.4f} {m['f1']:>9.4f}"
        )
    print(sep)
    print("\nPhase timing summary  (R7):")
    for phase, secs in timings.items():
        print(f"  {phase:<22}: {secs:.2f}s")
    print(f"  {'TOTAL':<22}: {sum(timings.values()):.2f}s\n")


def _copy_local_file_to_cloud(sc, local_path, cloud_path):
    """
    Copy a local file to cloud object storage using Hadoop FileSystem.
    Works for schemes such as s3:// on EMR and gs:// on Dataproc when the
    corresponding connectors are available on the cluster.
    """
    uri = sc._jvm.java.net.URI(cloud_path)
    conf = sc._jsc.hadoopConfiguration()
    fs = sc._jvm.org.apache.hadoop.fs.FileSystem.get(uri, conf)
    src = sc._jvm.org.apache.hadoop.fs.Path(str(local_path))
    dst = sc._jvm.org.apache.hadoop.fs.Path(cloud_path)
    fs.copyFromLocalFile(False, True, src, dst)


def _prepare_output_target(path):
    """
    Returns (local_path, is_cloud_path). Cloud outputs are first written to a
    temporary local file and then uploaded through Hadoop FileSystem.
    """
    parsed = urlparse(path)
    is_cloud_path = parsed.scheme in {"s3", "s3a", "gs"}
    if is_cloud_path:
        suffix = Path(parsed.path).suffix or ".tmp"
        fd, tmp_path = tempfile.mkstemp(suffix=suffix)
        os.close(fd)
        return tmp_path, True
    return path, False


def save_predictions_csv(predictions, path, sc=None):
    """Write per-sample predictions to CSV  (R6)."""
    rows = [["sample_id", "true_label", "true_activity",
             "predicted_label", "predicted_activity"]]
    for sid, t, p in sorted(predictions, key=lambda x: x[0]):
        rows.append([sid, t, ACTIVITY_LABELS[t], p, ACTIVITY_LABELS[p]])

    local_path, is_cloud_path = _prepare_output_target(path)
    with open(local_path, "w", newline="") as f:
        csv.writer(f).writerows(rows)
    if is_cloud_path:
        if sc is None:
            raise ValueError("SparkContext is required for cloud output paths.")
        _copy_local_file_to_cloud(sc, local_path, path)
        os.remove(local_path)
    print(f"  Predictions CSV saved → {path}")


def save_confusion_matrix_png(cm, path, sc=None):
    """Render a 6x6 confusion matrix and save as PNG  (R6)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        labels = [ACTIVITY_LABELS[c] for c in range(1, NUM_CLASSES + 1)]
        matrix = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
        for (t, p), count in cm.items():
            matrix[t - 1][p - 1] = count

        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(matrix, cmap="Blues")
        ax.set_xticks(range(NUM_CLASSES))
        ax.set_yticks(range(NUM_CLASSES))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
        ax.set_yticklabels(labels, fontsize=9)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.set_title("HARSC – Confusion Matrix")
        plt.colorbar(im, ax=ax)

        threshold = matrix.max() * 0.5
        for i in range(NUM_CLASSES):
            for j in range(NUM_CLASSES):
                color = "white" if matrix[i][j] > threshold else "black"
                ax.text(j, i, str(matrix[i][j]),
                        ha="center", va="center", fontsize=8, color=color)

        plt.tight_layout()
        local_path, is_cloud_path = _prepare_output_target(path)
        plt.savefig(local_path, dpi=150)
        plt.close()
        if is_cloud_path:
            if sc is None:
                raise ValueError("SparkContext is required for cloud output paths.")
            _copy_local_file_to_cloud(sc, local_path, path)
            os.remove(local_path)
        print(f"  Confusion matrix PNG saved → {path}")
    except ImportError:
        print("  Warning: matplotlib/numpy not found – skipping confusion matrix PNG.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="HARSC – KNN Activity Recognition on Apache Spark"
    )
    parser.add_argument("--train-features", required=True,
                        help="Path to X_train.txt (local or s3a:// / gs://)")
    parser.add_argument("--train-labels", required=True,
                        help="Path to y_train.txt")
    parser.add_argument("--test-features", required=True,
                        help="Path to X_test.txt")
    parser.add_argument("--test-labels", required=True,
                        help="Path to y_test.txt")
    parser.add_argument("--output-dir", default="./output",
                        help="Directory for output files (default: ./output)")
    parser.add_argument("--k-values", default="1,3,5,7,11",
                        help="Comma-separated K values to sweep (default: 1,3,5,7,11)")
    parser.add_argument("--val-ratio", type=float, default=0.2,
                        help="Fraction of training data held out as validation (default: 0.2)")
    parser.add_argument("--train-ratio", type=float, default=1.0,
                        help="Fraction of training data to use – for scalability analysis (R8)")
    parser.add_argument("--weighted", action="store_true",
                        help="Use distance-weighted voting instead of majority vote (R9)")
    args = parser.parse_args()

    k_values = [int(k) for k in args.k_values.split(",")]

    # ── Spark initialisation ────────────────────────────────────────────────
    conf = SparkConf().setAppName("HARSC-KNN")
    sc = SparkContext(conf=conf)
    sc.setLogLevel("WARN")

    print("\n" + "=" * 62)
    print("  HARSC – Human Activity Recognition using Spark Classification")
    print("=" * 62)

    timings = {}

    # ── Phase 1: Data loading  (R1) ─────────────────────────────────────────
    t0 = time.time()
    print("\n[1/4] Loading data...")

    train_rdd = load_dataset(sc, args.train_features, args.train_labels).cache()
    test_rdd  = load_dataset(sc, args.test_features,  args.test_labels ).cache()

    n_train_full = train_rdd.count()
    n_test       = test_rdd.count()
    print(f"      Training samples : {n_train_full}")
    print(f"      Test samples     : {n_test}")

    # Optional: subsample training data for scalability experiments  (R8)
    if args.train_ratio < 1.0:
        train_rdd = train_rdd.sample(False, args.train_ratio, seed=42).cache()
        n_train = train_rdd.count()
        print(f"      Using {args.train_ratio*100:.0f}% of training → {n_train} samples")
    else:
        n_train = n_train_full

    # Split training into sub-train / validation  (R5)
    val_n = int(n_train * args.val_ratio)
    indexed     = train_rdd.zipWithIndex()
    val_rdd     = indexed.filter(lambda x: x[1] < val_n      ).map(lambda x: x[0]).cache()
    subtrain_rdd= indexed.filter(lambda x: x[1] >= val_n     ).map(lambda x: x[0]).cache()

    print(f"      Sub-train: {subtrain_rdd.count()}  |  Validation: {val_rdd.count()}")
    timings["Data loading"] = time.time() - t0

    # ── Phase 2: K sweep on validation set  (R5) ────────────────────────────
    t0 = time.time()
    print(f"\n[2/4] Sweeping K ∈ {{{','.join(map(str,k_values))}}} on validation subset...")

    best_k, best_val_f1 = None, -1.0
    for k in k_values:
        val_preds = run_knn(sc, subtrain_rdd, val_rdd, k, args.weighted)
        _, _, val_f1 = compute_metrics(val_preds)
        marker = "  ← best" if val_f1 > best_val_f1 else ""
        print(f"      K = {k:2d}  val macro-F1 = {val_f1:.4f}{marker}")
        if val_f1 > best_val_f1:
            best_val_f1, best_k = val_f1, k

    print(f"      → Selected K = {best_k}  (val macro-F1 = {best_val_f1:.4f})")
    timings["K sweep (validation)"] = time.time() - t0

    # ── Phase 3: Final inference on held-out test set  (R2) ─────────────────
    t0 = time.time()
    print(f"\n[3/4] Final KNN inference (K = {best_k}) on test set...")

    test_preds = run_knn(sc, train_rdd, test_rdd, best_k, args.weighted)
    timings["KNN inference"] = time.time() - t0
    print(f"      Classified {len(test_preds)} test samples.")

    # ── Phase 4: Evaluate and save outputs  (R3, R6, R7) ────────────────────
    t0 = time.time()
    print("\n[4/4] Computing metrics and saving outputs...")

    accuracy, per_class, macro_f1 = compute_metrics(test_preds)
    cm = build_confusion_matrix(test_preds)

    os.makedirs(args.output_dir, exist_ok=True)
    save_predictions_csv(
        test_preds,
        os.path.join(args.output_dir, "predictions.csv"),
        sc=sc
    )
    save_confusion_matrix_png(
        cm,
        os.path.join(args.output_dir, "confusion_matrix.png"),
        sc=sc
    )
    timings["Evaluation + output"] = time.time() - t0

    print_metrics(accuracy, per_class, macro_f1, best_k, timings)
    sc.stop()


if __name__ == "__main__":
    main()
