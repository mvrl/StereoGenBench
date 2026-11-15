#!/bin/bash
set -euo pipefail

ROOT=/storage1/fs1/jacobsn/Active/user_f.qiao
UNSEEN_ROOT=${ROOT}/benchmark_model_evaluation/image_models/unseen
RUNNER=${UNSEEN_ROOT}/sbatch_run_unseen_model.sh
MANIFEST=${MANIFEST:-${UNSEEN_ROOT}/GenStereo/manifests/unseen_left_right_views.csv}
NUM_SHARDS=${NUM_SHARDS:-4}
DEPENDENCY=${DEPENDENCY:-}
MODELS_TEXT=${MODELS:-"GenStereo StereoDiffusion ZeroStereo Mono2Stereo StereoSpace SVG StereoCrafter StereoCrafter-Zero ImmersePro StereoPilot StereoFromMono"}
REPORT_DIR=${UNSEEN_ROOT}/logs/submissions

mkdir -p "${REPORT_DIR}" "${UNSEEN_ROOT}/logs/slurm"

if [[ ! -f "${MANIFEST}" ]]; then
  echo "Missing manifest: ${MANIFEST}" >&2
  exit 1
fi

MODELS_TEXT=${MODELS_TEXT//,/ }
read -r -a MODEL_LIST <<< "${MODELS_TEXT}"
STAMP=$(date +%Y%m%d_%H%M%S)
REPORT_TSV=${REPORT_DIR}/primary_inference_jobs_${STAMP}.tsv
REPORT_JSONL=${REPORT_DIR}/primary_inference_jobs_${STAMP}.jsonl

printf 'model\tjob_id\tdependency\tmanifest\tnum_shards\n' > "${REPORT_TSV}"
for model in "${MODEL_LIST[@]}"; do
  safe_model=${model//[^A-Za-z0-9]/_}
  export_arg="ALL,MODEL=${model},MANIFEST=${MANIFEST},NUM_SHARDS=${NUM_SHARDS}"
  cmd=(sbatch --parsable --array=0-$((NUM_SHARDS - 1)) --job-name="unseen_${safe_model}" --export="${export_arg}")
  if [[ -n "${DEPENDENCY}" ]]; then
    cmd+=(--dependency="${DEPENDENCY}")
  fi
  cmd+=("${RUNNER}")
  job_id=$("${cmd[@]}")
  printf '%s\t%s\t%s\t%s\t%s\n' "${model}" "${job_id}" "${DEPENDENCY}" "${MANIFEST}" "${NUM_SHARDS}" | tee -a "${REPORT_TSV}"
  printf '{"model":"%s","job_id":"%s","dependency":"%s","manifest":"%s","num_shards":%s}\n' \
    "${model}" "${job_id}" "${DEPENDENCY}" "${MANIFEST}" "${NUM_SHARDS}" >> "${REPORT_JSONL}"
done

echo "Report TSV: ${REPORT_TSV}"
echo "Report JSONL: ${REPORT_JSONL}"
