# HARSC – Human Activity Recognition using Spark Classification

**MET CS 777 – Big Data Analytics | Boston University**

**Team:** Michael Yeh & Jai Sharma

---

## What This Project Does

HARSC classifies six physical activities (Walking, Walking Upstairs, Walking Downstairs, Sitting, Standing, Laying) from smartphone inertial sensor features. The classifier is a **K-Nearest Neighbors (KNN) algorithm implemented entirely from scratch** using Apache Spark RDD operations — no MLlib, scikit-learn, or any external ML library is used.

## Results

| Metric | Value |
|--------|-------|
| Overall Accuracy | **90.53%** |
| Macro-F1 Score | **0.9024** |
| Best K | **11** (selected via validation sweep) |

All proposal targets exceeded (macro-F1 ≥ 0.80, accuracy ≥ 85%).

## Dataset

[UCI Human Activity Recognition Dataset](https://archive.ics.uci.edu/ml/datasets/Human+Activity+Recognition+Using+Smartphones) (Anguita et al., 2013)

- 7,352 training samples × 561 features
- 2,947 test samples × 561 features
- 6 activity classes
- Licensed CC BY 4.0

The dataset is **not included** in this repo due to size. Download it from the link above and place the files as shown in the [code README](code/harsc/README.md).

## Repository Structure

```
harsc-cs777-final-project/
├── README.md                          # this file
├── code/
│   └── harsc/
│       ├── harsc.py                   # main PySpark KNN implementation
│       ├── README.md                  # detailed run instructions
│       └── requirements.txt           # python dependencies
├── results/
│   ├── predictions.csv                # per-sample predictions (2,947 rows)
│   └── confusion_matrix.png           # 6×6 confusion matrix heatmap
├── docs/
│   ├── HARSC_Proposal_Michael_final.docx   # original project proposal
│   ├── HARSC_Results_Report.docx           # final results report
│   ├── HARSC_Cloud_Run_Addendum.docx       # AWS EMR execution evidence
│   └── HARSC_Presentation.pptx             # 10-minute class presentation
├── evidence/
│   ├── 1.png                          # EMR cluster screenshot
│   ├── 2.png                          # EMR step completed screenshot
│   └── 3.png                          # Spark SUCCEEDED + S3 output
└── scripts/
    ├── run_local_harsc.sh             # run the project locally
    └── emr_submit_template.sh         # AWS EMR submission template
```

## How to Run

### Prerequisites

```bash
pip install pyspark matplotlib numpy
```

### Run Locally

```bash
spark-submit code/harsc/harsc.py \
  --train-features "data/UCI HAR Dataset/train/X_train.txt" \
  --train-labels   "data/UCI HAR Dataset/train/y_train.txt" \
  --test-features  "data/UCI HAR Dataset/test/X_test.txt"  \
  --test-labels    "data/UCI HAR Dataset/test/y_test.txt"  \
  --output-dir     ./output
```

### Run on AWS EMR

See [code/harsc/README.md](code/harsc/README.md) for full EMR instructions.

## Requirements Covered

| Req | Description | Status |
|-----|-------------|--------|
| R1 | Load UCI HAR data into PySpark RDDs | ✅ |
| R2 | KNN with Euclidean distance via Spark primitives only | ✅ |
| R3 | Accuracy, per-class precision/recall/F1 | ✅ |
| R4 | Run on AWS EMR cloud cluster | ✅ |
| R5 | K sweep, select best validation F1 | ✅ |
| R6 | Confusion matrix PNG + predictions CSV | ✅ |
| R7 | Wall-clock timing per phase | ✅ |
| R8 | Configurable training subset ratio | ✅ |
| R9 | Distance-weighted voting option | ✅ |

## References

1. D. Anguita et al., "A Public Domain Dataset for Human Activity Recognition Using Smartphones," ESANN, 2013.
2. Apache Software Foundation, "RDD Programming Guide," Spark Documentation, 2024.
3. T. M. Cover and P. E. Hart, "Nearest Neighbor Pattern Classification," IEEE Trans. Info. Theory, 1967.
4. Amazon Web Services, "Amazon EMR Documentation," 2024.

## Academic Integrity

All code is original. External references are cited in the proposal and code comments. No more than two lines of code were taken from any external source.
