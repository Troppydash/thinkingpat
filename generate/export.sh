#!/usr/bin/env bash

set -euo pipefail

cargo run -r -- "cfr export ./data $2 ./builds/$1/inference.bin" "quit"