#!/bin/bash
# Use an existing plan. Override the default with RUN=... .
set -eu
cd "$(dirname "$0")/../.."
py=.venv/bin/python
cli=solutions/qwen_rerank/pipeline.py
run=${RUN:-lex50}
args=(--run "$run" --base-url http://127.0.0.1:8000/v1
      --model Swift-Qwen4-35B-A3B-oQ4e-mtp
      --context 65536 --batch-size 12 --parallel 4
      --extra '{"reasoning_effort":"low"}' --max-tokens 4096)
"$py" "$cli" infer "${args[@]}" --dry-run
if [[ "${1:-}" == --dry-run ]]; then exit 0; fi
if [[ -z "${LOCAL_LLM_API_KEY:-}" ]]; then
    LOCAL_LLM_API_KEY=$("$py" -c 'from pathlib import Path; import json; print(json.loads((Path.home()/".omlx/settings.json").read_text())["auth"].get("api_key") or "")')
    export LOCAL_LLM_API_KEY
fi
"$py" "$cli" infer "${args[@]}" --max-batches 1
if [[ "${1:-}" == --first ]]; then exit 0; fi
"$py" "$cli" infer "${args[@]}"
"$py" "$cli" evaluate --run "$run"
