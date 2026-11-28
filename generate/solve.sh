#!/usr/bin/env bash

set -euo pipefail

cargo run -r -- "cfr solve ./data ./checkpoints/$1/"