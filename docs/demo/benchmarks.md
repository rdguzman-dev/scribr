# Demo workload benchmarks

This runbook reproduces the Phase 1 measurements for issue #156:

- **CPU evaluation benchmark:** pYIN transcription, log-mel CNN inference,
  and prediction-audio rendering on the selected worker instance. It reports
  per-stage latency, peak worker RSS, throughput, and scaling across worker
  process counts.
- **Offline reference-asset benchmark:** reference synthesis, ground-truth
  score rendering, static log-mel spectrogram rendering, and direct-to-S3
  writes on the temporary EC2 build instance. It reports per-stage latency,
  peak RSS, and an extrapolation to all 88,240 example + preset combinations.

Both commands write a JSON report and a Markdown report to
`outputs/benchmarks/` by default. The Markdown report is intended to be
attached to the benchmark PR or copied into the cost/architecture review.

## Commands

Run from the repository root after `uv sync` and with a SoundFont available
through `SCRIBR_SOUNDFONT` or `--soundfont`.

### CPU evaluation benchmark

```bash
uv run python -m scripts.benchmark_demo evaluation \
  --soundfont GeneralUser-GS.sf2 \
  --examples 64 \
  --workers 1 2 \
  --warmup-rounds 2 \
  --output-dir outputs/benchmarks \
  --label t4g.medium
```

The sample is the leading `--examples` official test-split records with the
four demo presets assigned round-robin. Reference audio for the sample is
synthesized once into a temporary fixture before timing, matching the
production path where evaluation reads pre-rendered reference audio. Each
worker loads the tuned pYIN parameters
(`experiments/algorithmic/artifacts/tuning/best_parameters.json`) and the
pinned CNN checkpoint plus adjacent `config.json`. Prediction audio is timed
without writing cache objects.

The report's worker-cap recommendation accepts a tested concurrency level when
the aggregate peak RSS of its worker processes is at most 70% of host memory
and parallel efficiency relative to one worker is at least 60%. The largest
accepted tested level is reported. This recommendation covers CPU and memory
only; GPT-6.3 Astra provider latency and queue waiting must be assessed
separately against the 2–4 minute total evaluation target.

### Offline reference-asset benchmark

The offline command needs the optional `verovio` package for MusicXML
engraving. Direct-to-S3 measurements also need `boto3` and AWS credentials:

```bash
uv run --with verovio --with boto3 python -m scripts.benchmark_demo \
  offline-assets \
  --soundfont GeneralUser-GS.sf2 \
  --examples 32 \
  --s3-bucket "$BUCKET" \
  --s3-prefix benchmarks/reference-assets \
  --s3-region ca-central-1 \
  --output-dir outputs/benchmarks \
  --label c7g.xlarge
```

Omit `--s3-bucket` only for a local compute-only smoke run. The report
extrapolates measured means to 22,060 unique ground-truth scores, 88,240 WAVs,
88,240 spectrogram PNGs, and 198,540 total objects. The 2- and 4-worker wall
time estimates assume linear scaling from the single-process measurement; the
actual build should parallelize across the build instance's vCPUs.

## EC2 benchmark runbook

The commands below launch an Ubuntu 24.04 arm64 instance, upload the local
SoundFont and model artifacts, run one benchmark, copy the reports back, and
terminate the instance. Run them from the repository root with AWS credentials
configured. For the evaluation benchmark, use the selected `t4g.medium`
worker instance, whose memory supports two concurrent benchmark workers. For
the offline build benchmark, use a 4-vCPU instance (`c7g.xlarge`). Keep the
instance running if a remote command fails so the console log can be
inspected.

### 1. Common prerequisites

```bash
export AWS_REGION=ca-central-1
export AWS_ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
export BUCKET="scribr-benchmark-${AWS_ACCOUNT_ID}"
export REPO_URL="https://github.com/rdguzman-dev/scribr.git"
export BRANCH="feat/benchmark-demo-workloads"
export KEY_NAME="scribr-benchmark"
export KEY_PATH="$HOME/.ssh/${KEY_NAME}.pem"
export ROLE_NAME="scribr-benchmark-role"
export PROFILE_NAME="scribr-benchmark-profile"
export SG_NAME="scribr-benchmark-sg"

aws s3 mb "s3://${BUCKET}" --region "$AWS_REGION"

cat > /tmp/scribr-benchmark-trust.json <<'EOF'
{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"ec2.amazonaws.com"},"Action":"sts:AssumeRole"}]}
EOF
aws iam create-role --role-name "$ROLE_NAME" \
  --assume-role-policy-document file:///tmp/scribr-benchmark-trust.json

cat > /tmp/scribr-benchmark-s3-policy.json <<EOF
{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Action":["s3:GetObject","s3:PutObject","s3:ListBucket"],"Resource":["arn:aws:s3:::${BUCKET}","arn:aws:s3:::${BUCKET}/*"]}]}
EOF
aws iam put-role-policy --role-name "$ROLE_NAME" \
  --policy-name scribr-benchmark-s3 \
  --policy-document file:///tmp/scribr-benchmark-s3-policy.json
aws iam create-instance-profile --instance-profile-name "$PROFILE_NAME"
aws iam add-role-to-instance-profile \
  --instance-profile-name "$PROFILE_NAME" --role-name "$ROLE_NAME"

mkdir -p "$HOME/.ssh"
aws ec2 create-key-pair --region "$AWS_REGION" --key-name "$KEY_NAME" \
  --query KeyMaterial --output text > "$KEY_PATH"
chmod 600 "$KEY_PATH"

export VPC_ID=$(aws ec2 describe-vpcs --region "$AWS_REGION" \
  --filters Name=isDefault,Values=true --query 'Vpcs[0].VpcId' --output text)
export SUBNET_ID=$(aws ec2 describe-subnets --region "$AWS_REGION" \
  --filters Name=vpc-id,Values="$VPC_ID" \
  --query 'Subnets[0].SubnetId' --output text)
export SG_ID=$(aws ec2 create-security-group --region "$AWS_REGION" \
  --group-name "$SG_NAME" --description "Scribr benchmark SSH" \
  --vpc-id "$VPC_ID" --query GroupId --output text)
export MY_IP=$(curl -s https://checkip.amazonaws.com | tr -d '\n')
aws ec2 authorize-security-group-ingress --region "$AWS_REGION" \
  --group-id "$SG_ID" --protocol tcp --port 22 --cidr "${MY_IP}/32"

export AMI_ID=$(aws ec2 describe-images --region "$AWS_REGION" \
  --owners 099720109477 \
  --filters "Name=name,Values=ubuntu/images/hvm-ssd-gp3/ubuntu-noble-24.04-arm64-server-*" \
            "Name=state,Values=available" \
  --query 'sort_by(Images, &CreationDate)[-1].ImageId' --output text)
export ROOT_DEVICE=$(aws ec2 describe-images --region "$AWS_REGION" \
  --image-ids "$AMI_ID" --query 'Images[0].RootDeviceName' --output text)
```

If the key pair, security group, role, or bucket already exists from a prior
attempt, skip its creation command and reuse the existing resource.

### 2. CPU evaluation benchmark on `t4g.medium`

```bash
export EVAL_TYPE=t4g.medium
export EVAL_ID=$(aws ec2 run-instances --region "$AWS_REGION" \
  --image-id "$AMI_ID" --instance-type "$EVAL_TYPE" \
  --key-name "$KEY_NAME" --security-group-ids "$SG_ID" \
  --subnet-id "$SUBNET_ID" --associate-public-ip-address \
  --iam-instance-profile Name="$PROFILE_NAME" \
  --block-device-mappings "DeviceName=$ROOT_DEVICE,Ebs={VolumeSize=20,VolumeType=gp3,DeleteOnTermination=true}" \
  --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=scribr-eval-benchmark}]' \
  --query 'Instances[0].InstanceId' --output text)
aws ec2 wait instance-status-ok --region "$AWS_REGION" --instance-ids "$EVAL_ID"
export EVAL_IP=$(aws ec2 describe-instances --region "$AWS_REGION" \
  --instance-ids "$EVAL_ID" \
  --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)

ssh -i "$KEY_PATH" -o StrictHostKeyChecking=accept-new \
  "ubuntu@$EVAL_IP" "mkdir -p ~/benchmark-assets"
scp -i "$KEY_PATH" GeneralUser-GS.sf2 \
  "ubuntu@$EVAL_IP:~/benchmark-assets/GeneralUser-GS.sf2"
scp -i "$KEY_PATH" experiments/algorithmic/artifacts/tuning/best_parameters.json \
  "ubuntu@$EVAL_IP:~/benchmark-assets/best_parameters.json"
scp -i "$KEY_PATH" \
  experiments/deep_learning/logmel_cnn/artifacts/logmel-cnn-tuning-20261203-233435/final/best.pt \
  "ubuntu@$EVAL_IP:~/benchmark-assets/best.pt"
scp -i "$KEY_PATH" \
  experiments/deep_learning/logmel_cnn/artifacts/logmel-cnn-tuning-20261203-233435/final/config.json \
  "ubuntu@$EVAL_IP:~/benchmark-assets/config.json"

ssh -i "$KEY_PATH" -o StrictHostKeyChecking=accept-new \
  "ubuntu@$EVAL_IP" "BRANCH='$BRANCH' LABEL='$EVAL_TYPE' bash -s" <<'REMOTE'
set -euxo pipefail
sudo apt-get update
sudo apt-get install -y git curl libfluidsynth3 libgomp1
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
git clone --branch "$BRANCH" --single-branch \
  https://github.com/rdguzman-dev/scribr.git "$HOME/scribr"
cd "$HOME/scribr"
uv sync
uv run python scripts/download_dataset.py --splits test
uv run python -m scripts.benchmark_demo evaluation \
  --examples 64 --workers 1 2 --warmup-rounds 2 \
  --soundfont "$HOME/benchmark-assets/GeneralUser-GS.sf2" \
  --parameters "$HOME/benchmark-assets/best_parameters.json" \
  --checkpoint "$HOME/benchmark-assets/best.pt" \
  --cnn-config "$HOME/benchmark-assets/config.json" \
  --output-dir "$HOME/benchmarks" --report-name evaluation \
  --label "$LABEL"
REMOTE

mkdir -p outputs/benchmarks
scp -i "$KEY_PATH" "ubuntu@$EVAL_IP:~/benchmarks/evaluation.json" \
  outputs/benchmarks/evaluation.json
scp -i "$KEY_PATH" "ubuntu@$EVAL_IP:~/benchmarks/evaluation.md" \
  outputs/benchmarks/evaluation.md
aws ec2 terminate-instances --region "$AWS_REGION" --instance-ids "$EVAL_ID"
```

### 3. Offline reference-asset benchmark on `c7g.xlarge`

```bash
export BUILD_TYPE=c7g.xlarge
export BUILD_ID=$(aws ec2 run-instances --region "$AWS_REGION" \
  --image-id "$AMI_ID" --instance-type "$BUILD_TYPE" \
  --key-name "$KEY_NAME" --security-group-ids "$SG_ID" \
  --subnet-id "$SUBNET_ID" --associate-public-ip-address \
  --iam-instance-profile Name="$PROFILE_NAME" \
  --block-device-mappings "DeviceName=$ROOT_DEVICE,Ebs={VolumeSize=20,VolumeType=gp3,DeleteOnTermination=true}" \
  --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=scribr-offline-benchmark}]' \
  --query 'Instances[0].InstanceId' --output text)
aws ec2 wait instance-status-ok --region "$AWS_REGION" --instance-ids "$BUILD_ID"
export BUILD_IP=$(aws ec2 describe-instances --region "$AWS_REGION" \
  --instance-ids "$BUILD_ID" \
  --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)

ssh -i "$KEY_PATH" -o StrictHostKeyChecking=accept-new \
  "ubuntu@$BUILD_IP" "mkdir -p ~/benchmark-assets"
scp -i "$KEY_PATH" GeneralUser-GS.sf2 \
  "ubuntu@$BUILD_IP:~/benchmark-assets/GeneralUser-GS.sf2"

ssh -i "$KEY_PATH" -o StrictHostKeyChecking=accept-new \
  "ubuntu@$BUILD_IP" \
  "BRANCH='$BRANCH' BUCKET='$BUCKET' REGION='$AWS_REGION' LABEL='$BUILD_TYPE' bash -s" <<'REMOTE'
set -euxo pipefail
sudo apt-get update
sudo apt-get install -y git curl libfluidsynth3 libgomp1 fonts-dejavu-core
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
git clone --branch "$BRANCH" --single-branch \
  https://github.com/rdguzman-dev/scribr.git "$HOME/scribr"
cd "$HOME/scribr"
uv sync
uv run python scripts/download_dataset.py --splits test
uv run --with verovio --with boto3 python -m scripts.benchmark_demo \
  offline-assets --examples 32 \
  --soundfont "$HOME/benchmark-assets/GeneralUser-GS.sf2" \
  --s3-bucket "$BUCKET" --s3-prefix benchmarks/reference-assets \
  --s3-region "$REGION" --output-dir "$HOME/benchmarks" \
  --report-name offline-assets --label "$LABEL"
REMOTE

scp -i "$KEY_PATH" "ubuntu@$BUILD_IP:~/benchmarks/offline-assets.json" \
  outputs/benchmarks/offline-assets.json
scp -i "$KEY_PATH" "ubuntu@$BUILD_IP:~/benchmarks/offline-assets.md" \
  outputs/benchmarks/offline-assets.md
aws ec2 terminate-instances --region "$AWS_REGION" --instance-ids "$BUILD_ID"
```

### 4. Cleanup

Terminate both instances before deleting shared resources:

```bash
aws ec2 wait instance-terminated --region "$AWS_REGION" --instance-ids "$EVAL_ID"
aws ec2 wait instance-terminated --region "$AWS_REGION" --instance-ids "$BUILD_ID"
aws s3 rm "s3://$BUCKET/benchmarks/" --recursive --region "$AWS_REGION"
aws iam remove-role-from-instance-profile \
  --instance-profile-name "$PROFILE_NAME" --role-name "$ROLE_NAME"
aws iam delete-instance-profile --instance-profile-name "$PROFILE_NAME"
aws iam delete-role-policy --role-name "$ROLE_NAME" \
  --policy-name scribr-benchmark-s3
aws iam delete-role --role-name "$ROLE_NAME"
aws ec2 delete-security-group --region "$AWS_REGION" --group-id "$SG_ID"
aws ec2 delete-key-pair --region "$AWS_REGION" --key-name "$KEY_NAME"
aws s3 rb "s3://$BUCKET" --region "$AWS_REGION"
```

## Measured AWS results

Recorded from the operational runs on 2026-12-27 (UTC) at commit
`a2bd6d70a04d2a1d00b0322c7481f48e6d9d807c` on Ubuntu 24.04 arm64 with Python
3.13.18. The commands above produce the full reports in `outputs/benchmarks/`.

### CPU evaluation benchmark (`t4g.medium`)

Environment: 2 logical CPUs, 3823.9 MiB RAM. Sample: 64 examples, 2 warmup
rounds, 1 torch thread per worker, fixture preparation 4.557 s.

| Workers | Tasks | Wall (s) | Work wall (s) | Startup max (s) | Jobs/s | Mean job CPU (s) | Max worker RSS (MiB) | Sum worker RSS (MiB) | Speedup | Efficiency |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 64 | 150.812 | 126.269 | 1.921 | 0.507 | 1.9725 | 1072.2 | 1072.2 | 1.00 | 1.00 |
| 2 | 64 | 78.576 | 69.918 | 0.277 | 0.915 | 2.0442 | 957.6 | 1914.8 | 1.81 | 0.90 |

| Workers | Workload | Count | Mean (ms) | Median (ms) | p95 (ms) | Max (ms) | Total (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | pyin | 64 | 1750.125 | 1703.158 | 2279.758 | 2434.790 | 112.008 |
| 1 | cnn_inference | 64 | 150.925 | 150.367 | 152.767 | 178.517 | 9.659 |
| 1 | prediction_audio_render | 64 | 71.452 | 71.837 | 79.401 | 82.020 | 4.573 |
| 2 | pyin | 64 | 1780.247 | 1736.959 | 2356.867 | 2511.357 | 113.936 |
| 2 | cnn_inference | 64 | 196.081 | 190.860 | 220.052 | 220.922 | 12.549 |
| 2 | prediction_audio_render | 64 | 67.844 | 66.233 | 73.432 | 104.116 | 4.342 |

Recommended initial global evaluation-worker cap: **2** concurrent workers.
Both tested levels satisfy the 70% host-memory limit (2676.8 MiB) and the 60%
parallel-efficiency minimum: two workers use 1914.8 MiB aggregate peak RSS
(50.1% of host memory) with 0.90 parallel efficiency. Per-job CPU work is
about 1.97–2.04 s and is dominated by pYIN (~1.75–1.78 s mean). Two workers
peak at 1914.8 MiB aggregate RSS, so the previously proposed `t4g.small`
(2 GiB) would be limited to one worker (1072.2 MiB measured, ~52% of its
memory); retaining `t4g.medium` supports the measured cap of two.

### Offline reference-asset benchmark (`c7g.xlarge`)

Environment: 4 logical CPUs, 7755.7 MiB RAM. Sample: 32 examples and 128
example + preset combinations across the four presets, sequentially in one
process. Direct-to-S3 writes used
`s3://scribr-benchmark-932839655705/benchmarks/reference-assets` in
`us-east-1`.

| Stage | Count | Mean (ms) | Median (ms) | p95 (ms) | Max (ms) | Total (s) |
| --- | --- | --- | --- | --- | --- | --- |
| reference_synthesis | 128 | 50.423 | 48.445 | 58.950 | 160.193 | 6.454 |
| score_render | 32 | 12.200 | 9.990 | 18.500 | 54.964 | 0.390 |
| spectrogram_render | 128 | 292.076 | 272.388 | 282.271 | 2489.883 | 37.386 |
| s3_write | 288 | 34.327 | 33.126 | 48.277 | 71.506 | 9.886 |
| s3_write_wav | 128 | 36.511 | 34.756 | 52.447 | 60.276 | 4.673 |
| s3_write_png | 128 | 33.092 | 31.553 | 41.422 | 71.506 | 4.236 |
| s3_write_svg | 32 | 30.534 | 29.625 | 33.701 | 58.061 | 0.977 |

| Metric | Value |
| --- | --- |
| Example + preset combinations | 88240 |
| Unique ground-truth scores | 22060 |
| Expected objects (WAV + PNG + SVG) | 198540 |
| Compute CPU hours (synthesis + score + spectrogram) | 8.47 |
| Direct-to-S3 write time (h, sequential) | 1.89 |
| Total single-process time (h) | 10.36 |
| Wall time with 2 workers (h, linear estimate) | 5.18 |
| Wall time with 4 workers (h, linear estimate) | 2.59 |
| Estimated WAV storage (GiB) | 30.81 |
| Estimated PNG storage (GiB) | 21.13 |
| Estimated SVG storage (GiB) | 0.72 |
| Estimated total storage (GiB) | 52.66 |

Memory: 663.6 MiB peak RSS after imports and synthesizer setup; 1094.3 MiB
peak RSS after the workload. The 2- and 4-worker wall-time estimates assume
linear scaling from the single-process measurement with no contention, and
the direct-to-S3 timings omit manifest writes. The offline run wrote to
`us-east-1` rather than the runbook default `ca-central-1`, so S3 write
latency should be revalidated if the build runs in `ca-central-1`.

## Recording the results

After a rerun, attach `outputs/benchmarks/evaluation.{json,md}` and
`outputs/benchmarks/offline-assets.{json,md}` to the issue and copy the key
measurements into `docs/demo/cost-estimate.md` and the worker-cap decision in
`docs/demo/architecture-decisions.md`. The evaluation report contains a
worker-cap recommendation based on measured worker throughput and memory. The
offline report contains measured per-stage latency, peak RSS, extrapolated
full-build CPU/wall hours, and estimated reference-asset storage.
