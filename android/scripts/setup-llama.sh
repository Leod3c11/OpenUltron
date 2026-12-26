#!/usr/bin/env bash
set -euo pipefail

TAG="b13721"
EXPECTED_SHA256="9e90a833fc0f54b0fa29fd51b6589048c8566c303c1bc4f559c4147dc101a482"

VK_TAG="v1.3.275"
VK_EXPECTED_SHA256="f5e67d90979296664a733e14efdedae2198dc11f888f7569b84bf71775d79909"
SPIRV_REV="04fd3caa1e8267e4d95c806cad901181728e1006"
SPIRV_EXPECTED_SHA256="392f4801409aad9c4f1b77745f179952fd6264e4c8bd0fc1bc45dfa6807bf6d0"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST_DIR="${ROOT_DIR}/third_party/llama.cpp"
VK_DIR="${ROOT_DIR}/third_party/vulkan-hpp"

if [[ -f "${DEST_DIR}/CMakeLists.txt" && -f "${DEST_DIR}/.ultron_tag" && "$(cat "${DEST_DIR}/.ultron_tag")" == "${TAG}" ]]; then
  echo "llama.cpp (${TAG}) already present at ${DEST_DIR}"
else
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
fi

if [[ -f "${VK_DIR}/include/vulkan/vulkan.hpp" && -f "${VK_DIR}/include/spirv/unified1/spirv.hpp" && -f "${VK_DIR}/.ultron_tag" && "$(cat "${VK_DIR}/.ultron_tag")" == "${VK_TAG}+${SPIRV_REV}" ]]; then
  echo "Vulkan-Hpp (${VK_TAG}) + SPIRV-Headers already present at ${VK_DIR}"
else
  TMP_VK_TAR="$(mktemp /tmp/vk-hpp-XXXXXX.tar.gz)"
  TMP_SPV_TAR="$(mktemp /tmp/spirv-headers-XXXXXX.tar.gz)"
  TMP_VK_EXTRACT="$(mktemp -d /tmp/vk-hpp-extract-XXXXXX)"
  trap 'rm -rf "${TMP_VK_TAR}" "${TMP_SPV_TAR}" "${TMP_VK_EXTRACT}"' EXIT

  VK_URL="https://github.com/KhronosGroup/Vulkan-Hpp/archive/refs/tags/${VK_TAG}.tar.gz"
  echo "Downloading Vulkan-Hpp ${VK_TAG} from ${VK_URL}..."
  curl -fsSL "${VK_URL}" -o "${TMP_VK_TAR}"
  VK_ACTUAL_SHA256="$(sha256sum "${TMP_VK_TAR}" | awk '{print $1}')"
  if [[ "${VK_ACTUAL_SHA256}" != "${VK_EXPECTED_SHA256}" ]]; then
    echo "SHA256 mismatch for Vulkan-Hpp ${VK_TAG}: expected ${VK_EXPECTED_SHA256}, got ${VK_ACTUAL_SHA256}" >&2
    exit 1
  fi

  SPIRV_URL="https://codeload.github.com/KhronosGroup/SPIRV-Headers/tar.gz/${SPIRV_REV}"
  echo "Downloading SPIRV-Headers from ${SPIRV_URL}..."
  curl -fsSL "${SPIRV_URL}" -o "${TMP_SPV_TAR}"
  SPIRV_ACTUAL_SHA256="$(sha256sum "${TMP_SPV_TAR}" | awk '{print $1}')"
  if [[ "${SPIRV_ACTUAL_SHA256}" != "${SPIRV_EXPECTED_SHA256}" ]]; then
    echo "SHA256 mismatch for SPIRV-Headers: expected ${SPIRV_EXPECTED_SHA256}, got ${SPIRV_ACTUAL_SHA256}" >&2
    exit 1
  fi

  tar -xzf "${TMP_VK_TAR}" -C "${TMP_VK_EXTRACT}" "Vulkan-Hpp-${VK_TAG#v}/vulkan"
  tar -xzf "${TMP_SPV_TAR}" -C "${TMP_VK_EXTRACT}" "SPIRV-Headers-${SPIRV_REV}/include/spirv"
  rm -rf "${VK_DIR}"
  mkdir -p "${VK_DIR}/include"
  mv "${TMP_VK_EXTRACT}/Vulkan-Hpp-${VK_TAG#v}/vulkan" "${VK_DIR}/include/vulkan"
  mv "${TMP_VK_EXTRACT}/SPIRV-Headers-${SPIRV_REV}/include/spirv" "${VK_DIR}/include/spirv"
  printf '%s\n' "${VK_TAG}+${SPIRV_REV}" > "${VK_DIR}/.ultron_tag"
  echo "Vulkan-Hpp (${VK_TAG}) + SPIRV-Headers ready at ${VK_DIR}/include"
fi
