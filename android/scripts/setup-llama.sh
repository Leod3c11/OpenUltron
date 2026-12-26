#!/usr/bin/env bash
set -euo pipefail

TAG="b13721"
EXPECTED_SHA256="9e90a833fc0f54b0fa29fd51b6589048c8566c303c1bc4f559c4147dc101a482"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST_DIR="${ROOT_DIR}/third_party/llama.cpp"

if [[ -f "${DEST_DIR}/CMakeLists.txt" && -f "${DEST_DIR}/.ultron_tag" ]]; then
  if [[ "$(cat "${DEST_DIR}/.ultron_tag")" == "${TAG}" ]]; then
    echo "llama.cpp (${TAG}) already present at ${DEST_DIR}"
    exit 0
  fi
fi

TMP_TAR="$(mktemp /tmp/llama-cpp-XXXXXX.tar.gz)"
TMP_EXTRACT="$(mktemp -d /tmp/llama-cpp-extract-XXXXXX)"
trap 'rm -rf "${TMP_TAR}" "${TMP_EXTRACT}"' EXIT

URL="https://github.com/ggml-org/llama.cpp/archive/refs/tags/${TAG}.tar.gz"
echo "Downloading llama.cpp ${TAG} from ${URL}..."
curl -fsSL "${URL}" -o "${TMP_TAR}"

ACTUAL_SHA256="$(sha256sum "${TMP_TAR}" | awk '{print $1}')"
if [[ "${ACTUAL_SHA256}" != "${EXPECTED_SHA256}" ]]; then
  echo "SHA256 mismatch for llama.cpp ${TAG}: expected ${EXPECTED_SHA256}, got ${ACTUAL_SHA256}" >&2
  exit 1
fi

tar -xzf "${TMP_TAR}" -C "${TMP_EXTRACT}"
rm -rf "${DEST_DIR}"
mkdir -p "$(dirname "${DEST_DIR}")"
mv "${TMP_EXTRACT}/llama.cpp-${TAG}" "${DEST_DIR}"
printf '%s\n' "${TAG}" > "${DEST_DIR}/.ultron_tag"
echo "llama.cpp (${TAG}) ready at ${DEST_DIR}"
