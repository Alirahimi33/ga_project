#!/data/data/com.termux/files/usr/bin/bash
set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

echo "[1/2] Configuring Master Project..."
mkdir -p build && cd build
cp ../config.json . 2>/dev/null || true
cp ../dataset.csv . 2>/dev/null || true
cp ../corpus.txt . 2>/dev/null || true
export LD_PRELOAD=/system/lib64/liblzma.so
cmake .. -DCMAKE_BUILD_TYPE=Release

echo "[2/2] Building with OpenMP & Vulkan..."
make -j$(nproc)

echo "[+] Master Build complete."
echo "[+] Binary: build/ga_hybrid"
echo "[+] Running Engine..."
./ga_hybrid
