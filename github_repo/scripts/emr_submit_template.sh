#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <s3-bucket-name>"
  exit 1
fi

BUCKET="$1"
REGION="${AWS_REGION:-us-east-1}"

cd "$ROOT_DIR"

echo "Uploading HARSC files to s3://$BUCKET in region $REGION"

if ! aws s3api head-bucket --bucket "$BUCKET" --region "$REGION" >/dev/null 2>&1; then
  echo "Bucket does not exist yet. Creating s3://$BUCKET"
  aws s3 mb "s3://$BUCKET" --region "$REGION"
fi

if ! aws iam get-role --role-name EMR_DefaultRole >/dev/null 2>&1; then
  echo "Creating EMR default roles"
  aws emr create-default-roles
fi

aws s3 cp "跑之前用的Data/UCI HAR Dataset/train/X_train.txt" "s3://$BUCKET/har/train/X_train.txt" --region "$REGION"
aws s3 cp "跑之前用的Data/UCI HAR Dataset/train/y_train.txt" "s3://$BUCKET/har/train/y_train.txt" --region "$REGION"
aws s3 cp "跑之前用的Data/UCI HAR Dataset/test/X_test.txt" "s3://$BUCKET/har/test/X_test.txt" --region "$REGION"
aws s3 cp "跑之前用的Data/UCI HAR Dataset/test/y_test.txt" "s3://$BUCKET/har/test/y_test.txt" --region "$REGION"
aws s3 cp "Code/robot_motion/harsc/harsc.py" "s3://$BUCKET/har/code/harsc.py" --region "$REGION"

echo "Submitting EMR cluster"

aws emr create-cluster \
  --name "HARSC-KNN" \
  --release-label emr-6.15.0 \
  --applications Name=Spark \
  --instance-groups \
      InstanceGroupType=MASTER,InstanceType=m5.xlarge,InstanceCount=1 \
      InstanceGroupType=CORE,InstanceType=m5.xlarge,InstanceCount=2 \
  --use-default-roles \
  --region "$REGION" \
  --log-uri "s3://$BUCKET/logs/" \
  --steps "[{\"Type\":\"Spark\",\"Name\":\"HARSC\",\"ActionOnFailure\":\"CONTINUE\",\"Args\":[\"--deploy-mode\",\"cluster\",\"s3://$BUCKET/har/code/harsc.py\",\"--train-features\",\"s3://$BUCKET/har/train/X_train.txt\",\"--train-labels\",\"s3://$BUCKET/har/train/y_train.txt\",\"--test-features\",\"s3://$BUCKET/har/test/X_test.txt\",\"--test-labels\",\"s3://$BUCKET/har/test/y_test.txt\",\"--output-dir\",\"s3://$BUCKET/har/output\",\"--k-values\",\"1,3,5,7,11\",\"--val-ratio\",\"0.2\"]}]" \
  --auto-terminate

echo "Done. Open AWS EMR console and wait for the cluster step to complete."
echo "After completion, capture Spark History screenshots and download the S3 outputs."
