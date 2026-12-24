#!/usr/bin/env bash
# Serve Qwen3-4B locally with llama.cpp (the study used build b13683, Vulkan backend).
#   https://github.com/ggml-org/llama.cpp/releases
set -euo pipefail

MODEL=${MODEL:-.local/models/Qwen3-4B-Q4_K_M.gguf}
SERVER=${LLAMA_SERVER:-llama-server}
URL=https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf

if [ ! -f "$MODEL" ]; then
  mkdir -p "$(dirname "$MODEL")"
  curl -fL -C - -o "$MODEL.part" "$URL"
  mv "$MODEL.part" "$MODEL"
fi

exec "$SERVER" -m "$MODEL" --alias qwen3-4b --host 127.0.0.1 --port "${PORT:-8080}" \
  -ngl 99 -np "${SLOTS:-2}" -c "${CONTEXT:-8192}" -ub 256 -fa on -ctk q8_0 -ctv q8_0 "$@"
