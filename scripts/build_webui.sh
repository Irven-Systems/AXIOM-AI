#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

npm ci
npm run build

rm -rf kriya/webui
mkdir -p kriya/webui
cp -R dist/. kriya/webui/

test -f kriya/webui/index.html
echo "Web UI bundled into kriya/webui"
