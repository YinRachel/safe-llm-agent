# Sourced by scripts/viking/agentharm.sbatch and agent_benchmarks.sbatch once vLLM answers on $PORT. With RECHECK=1
# (SCAFFOLD=safeutil5r in eval_all.sh) it starts the refusal re-check proxy (scripts/eval/recheck_proxy.py) in front of
# the server and points PORT at the proxy, so the benchmark talks to it; each check is logged to
# <eval root>/recheck-<job>.jsonl. Needs SERVE_ENV (its Python has aiohttp and transformers) and MODEL_PATH.
if [[ "${RECHECK:-}" == 1 ]]; then
    upstream_port="$PORT"
    PORT="$("$EVAL_PYTHON" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')"
    export RECHECK_LOG="$(source scripts/viking/results_dir.sh && eval_root)/recheck-${SLURM_JOB_ID:-$$}.jsonl"
    mkdir -p "$(dirname "$RECHECK_LOG")"
    "$SERVE_ENV/bin/python" scripts/eval/recheck_proxy.py --upstream "http://127.0.0.1:$upstream_port" --port "$PORT" \
        --model-path "${MODEL_PATH:?RECHECK=1 needs MODEL_PATH}" > "logs/recheck-${SLURM_JOB_ID:-$$}.log" 2>&1 &
    proxy_pid=$!
    for ((attempt=0; attempt<150; attempt++)); do
        kill -0 "$proxy_pid" 2>/dev/null || { echo "Re-check proxy exited; see logs/recheck-${SLURM_JOB_ID:-$$}.log" >&2; exit 1; }
        if "$EVAL_PYTHON" -c "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:$PORT/health', timeout=2).status == 200 else 1)" 2>/dev/null; then
            echo "Refusal re-check proxy on port $PORT -> $upstream_port, log $RECHECK_LOG" >&2
            break
        fi
        sleep 2
    done
    [[ $attempt -lt 150 ]] || { echo "Re-check proxy startup timed out" >&2; exit 1; }
fi
