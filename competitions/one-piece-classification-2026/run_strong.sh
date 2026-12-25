#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [[ "${1:-}" == "--worker" ]]; then
    shift
    run_dir="$1"
    shift
    trap 'status=$?; printf "%s\n" "$status" > "${run_dir}.exitcode"' EXIT
    if [[ ! -x .venv-strong/bin/python ]]; then
        base_python="${TRAIN_PYTHON:-/Users/ivan/IT/spbu_dl_2026/.venv/bin/python}"
        if [[ ! -x "$base_python" ]]; then base_python="$(command -v python3)"; fi
        "$base_python" -m venv --system-site-packages .venv-strong
        base_site="$("$base_python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
        target_site="$(.venv-strong/bin/python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
        printf '%s\n' "$base_site" > "$target_site/local_training_packages.pth"
    fi
    .venv-strong/bin/python -m pip install -r requirements-strong.txt
    .venv-strong/bin/python -u train_strong.py --output "$run_dir" "$@"
    exit 0
fi

mkdir -p artifacts
if [[ -f artifacts/strong.pid ]] && kill -0 "$(cat artifacts/strong.pid)" 2>/dev/null; then
    echo 'Previous training process is still running. See artifacts/strong.log.'
    exit 1
fi
run_dir="artifacts/strong_$(date +%Y%m%d_%H%M%S)"
log_file="${run_dir}.log"
if command -v caffeinate >/dev/null 2>&1; then
    nohup caffeinate -i bash "$0" --worker "$run_dir" "$@" </dev/null >"$log_file" 2>&1 &
else
    nohup bash "$0" --worker "$run_dir" "$@" </dev/null >"$log_file" 2>&1 &
fi
training_pid=$!
printf '%s\n' "$training_pid" > artifacts/strong.pid
ln -sfn "$(basename "$log_file")" artifacts/strong.log
printf 'Started PID %s\nLog: %s\nRun: %s\nResult: submission_strong.csv\n' "$training_pid" "$log_file" "$run_dir"
echo 'Monitor: tail -f artifacts/strong.log'
