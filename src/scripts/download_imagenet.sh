#!/usr/bin/env bash
set -e

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
ROOT_DIR="$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)"
DATA_DIR="$ROOT_DIR/data"

export COLORED_TRAIN="$DATA_DIR/imagenet/train"
export COLORED_TEST="$DATA_DIR/imagenet/test"

python3 "$SCRIPT_DIR/download_imagenet.py"
