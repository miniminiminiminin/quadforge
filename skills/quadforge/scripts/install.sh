#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"
echo "[QuadForge] Building optimized release binary..."
cargo build --release
DEST_DIR="${HOME}/.local/bin"
mkdir -p "$DEST_DIR"
cp "$REPO_ROOT/target/release/quadforge" "$DEST_DIR/quadforge"
chmod +x "$DEST_DIR/quadforge"
echo "[QuadForge] Installed -> $DEST_DIR/quadforge"
"$DEST_DIR/quadforge" doctor
