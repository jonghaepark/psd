#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 3 ]; then
  echo "Usage: $0 <variant-dir> <entry-dir> <entry-script> [args...]" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

VARIANT_DIR="${ROOT_DIR}/$1"
ENTRY_DIR="$2"
ENTRY_SCRIPT="$3"
shift 3

if [ ! -d "${VARIANT_DIR}" ]; then
  echo "Missing variant directory: ${VARIANT_DIR}" >&2
  exit 2
fi

if [ ! -f "${VARIANT_DIR}/${ENTRY_DIR}/${ENTRY_SCRIPT}" ]; then
  echo "Missing entry script: ${VARIANT_DIR}/${ENTRY_DIR}/${ENTRY_SCRIPT}" >&2
  exit 2
fi

export PYTHONPATH="${VARIANT_DIR}:${VARIANT_DIR}/${ENTRY_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

PYTHON_BIN="${PYTHON:-python}"

cd "${VARIANT_DIR}"
exec "${PYTHON_BIN}" "${ENTRY_DIR}/${ENTRY_SCRIPT}" "$@"
