# HARSC – Human Activity Recognition using Spark Classification
**MET CS 777 Term Project** | Author: Michael Yeh

KNN classifier implemented from scratch with PySpark RDD operations.
No MLlib or built-in ML library is used at any stage.

---

## 1. Dataset Setup

Download the UCI HAR dataset and place the four required files:

```bash
# Option A – Direct download
wget https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.zip
unzip "UCI HAR Dataset.zip"

# Files you need:
#   UCI HAR Dataset/train/X_train.txt
#   UCI HAR Dataset/train/y_train.txt
#   UCI HAR Dataset/test/X_test.txt
#   UCI HAR Dataset/test/y_test.txt
```

---

## 2. Dependencies

```bash
pip install pyspark matplotlib numpy
```

Or install from the requirements file:

```bash
pip install -r requirements.txt
```

---

## 3. Run Locally (laptop / single node)

```bash
spark-submit harsc.py \
  --train-features "UCI HAR Dataset/train/X_train.txt" \
  --train-labels   "UCI HAR Dataset/train/y_train.txt" \
  --test-features  "UCI HAR Dataset/test/X_test.txt"  \
  --test-labels    "UCI HAR Dataset/test/y_test.txt"  \
  --output-dir     ./output
```

Outputs written to `./output/`:
- `predictions.csv` – per-sample true vs predicted labels
- `confusion_matrix.png` – 6×6 confusion matrix heatmap
- `per_class_f1.png` – per-class F1 bar chart

---

## 4. Run on AWS EMR

### 4a. Upload data to S3

```bash
aws s3 cp "UCI HAR Dataset/train/X_train.txt" s3://YOUR-BUCKET/har/train/X_train.txt
aws s3 cp "UCI HAR Dataset/train/y_train.txt" s3://YOUR-BUCKET/har/train/y_train.txt
aws s3 cp "UCI HAR Dataset/test/X_test.txt"   s3://YOUR-BUCKET/har/test/X_test.txt
aws s3 cp "UCI HAR Dataset/test/y_test.txt"   s3://YOUR-BUCKET/har/test/y_test.txt
aws s3 cp harsc.py                             s3://YOUR-BUCKET/har/harsc.py
```

### 4b. Create EMR cluster and submit

```bash
aws emr create-cluster \
  --name "HARSC-KNN" \
  --release-label emr-6.15.0 \
  --applications Name=Spark \
  --instance-groups \
      InstanceGroupType=MASTER,InstanceType=m5.xlarge,InstanceCount=1 \
      InstanceGroupType=CORE,InstanceType=m5.xlarge,InstanceCount=2 \
  --steps Type=Spark,Name="HARSC",\
ActionOnFailure=CONTINUE,\
Args=[--deploy-mode,cluster,\
      --py-files,s3://YOUR-BUCKET/har/harsc.py,\
      s3://YOUR-BUCKET/har/harsc.py,\
      --train-features,s3://YOUR-BUCKET/har/train/X_train.txt,\
      --train-labels,s3://YOUR-BUCKET/har/train/y_train.txt,\
      --test-features,s3://YOUR-BUCKET/har/test/X_test.txt,\
      --test-labels,s3://YOUR-BUCKET/har/test/y_test.txt,\
      --output-dir,s3://YOUR-BUCKET/har/output] \
  --auto-terminate \
  --region us-east-1
```

> **Important:** Always terminate your cluster when done to avoid charges.

---

## 5. Command-line Arguments

| Argument | Default | Description |
|---|---|---|
| `--train-features` | *(required)* | Path to `X_train.txt` |
| `--train-labels` | *(required)* | Path to `y_train.txt` |
| `--test-features` | *(required)* | Path to `X_test.txt` |
| `--test-labels` | *(required)* | Path to `y_test.txt` |
| `--output-dir` | `./output` | Where to save outputs |
| `--k-values` | `1,3,5,7,11` | K values to sweep |
| `--val-ratio` | `0.2` | Fraction of training data used as validation |
| `--train-ratio` | `1.0` | Fraction of training data to use (scalability analysis) |
| `--weighted` | *(flag)* | Enable distance-weighted voting |

---

## 6. Example Output

```
==============================================================
  HARSC – Human Activity Recognition using Spark Classification
==============================================================

[1/4] Loading data...
      Training samples : 7352
      Test samples     : 2947
      Sub-train: 5882  |  Validation: 1470

[2/4] Sweeping K ∈ {1,3,5,7,11} on validation subset...
      ...
      → Selected K = 11  (val macro-F1 = 0.9872)

[3/4] Final KNN inference (K = 11) on test set...
      Classified 2947 test samples.

[4/4] Computing metrics and saving outputs...

==============================================================
  HARSC Results  (K = 11)
==============================================================
  Overall Accuracy  : 90.53%
  Macro-averaged F1 : 0.9024
  ----------------------------------------------------------
  Class                    Precision    Recall        F1
  ----------------------------------------------------------
  WALKING                    0.8599    0.9778    0.9151
  WALKING_UPSTAIRS           0.9030    0.9087    0.9058
  WALKING_DOWNSTAIRS         0.9490    0.7976    0.8668
  SITTING                    0.9131    0.7923    0.8484
  STANDING                   0.8339    0.9342    0.8812
  LAYING                     1.0000    0.9944    0.9972
==============================================================
```

---

## 7. Project Structure

```
harsc/
├── harsc.py          # Main PySpark job (single file, all requirements)
├── README.md         # This file
└── requirements.txt  # Python dependencies
```

---

## 8. Blackboard Submission Checklist

Before final submission, make sure the package includes:

- `HARSC_Results_Report.docx` – final report with results
- `predictions.csv` – final model output
- `confusion_matrix.png` – final visualization
- source code files or a `.zip` archive of the code
- Spark History screenshots from EMR or GCP for the job(s) you ran in the cloud
- terminal output copied into the final results document, as requested by the assignment
- your GitHub repository URL in the report or a submission note

Notes:

- The project was developed and tested on a Unix-like environment (macOS).
- Use `.zip` if you compress code or documents for Blackboard.
- The grade is based on the files uploaded to Blackboard, so keep the uploaded package consistent with the final report.

---

## 9. Academic Integrity

All code is original. External references are cited in the proposal.
No more than two lines of code were taken from any external source.
