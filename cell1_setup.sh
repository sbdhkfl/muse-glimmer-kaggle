%%bash
set -e
mkdir -p /tmp/models /tmp/llama

echo "=== 1. cloudflared ==="
if [ ! -x /usr/local/bin/cloudflared ] || [ $(stat -c%s /usr/local/bin/cloudflared 2>/dev/null || echo 0) -lt 1000000 ]; then
  curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o /usr/local/bin/cloudflared
  chmod +x /usr/local/bin/cloudflared
fi
/usr/local/bin/cloudflared --version

echo "=== 2. llama.cpp b13526 ==="
if find /tmp/llama -name llama-server -type f | grep -q .; then
  echo "llama-server already present"
elif nvidia-smi -L >/dev/null 2>&1; then
  echo "GPU detected: downloading CUDA 12.8 build"
  curl -fsSL https://github.com/ggml-org/llama.cpp/releases/download/b13526/llama-b13526-bin-ubuntu-cuda-12.8-x64.tar.gz | tar -xz -C /tmp/llama
  curl -fsSL https://github.com/ggml-org/llama.cpp/releases/download/b13526/cudart-llama-b13526-bin-ubuntu-cuda-12.8-x64.tar.gz | tar -xz -C /tmp/llama
else
  echo "No GPU: downloading CPU build"
  curl -fsSL https://github.com/ggml-org/llama.cpp/releases/download/b13526/llama-b13526-bin-ubuntu-x64.tar.gz | tar -xz -C /tmp/llama
fi
find /tmp/llama -name llama-server -type f

echo "=== 3. Download Muse-Glimmer-1.5-30B-abliterated INT4-Q4_K ==="
pip install -q -U huggingface_hub
hf download mrfakename/Muse-Glimmer-1.5-30B-abliterated-GGUF \
  --include "Muse-Glimmer-1.5-30B-abliterated-INT4-Q4_K.gguf" \
  --local-dir /tmp/models
ls -lh /tmp/models/
