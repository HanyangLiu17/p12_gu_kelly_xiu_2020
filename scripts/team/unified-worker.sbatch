#!/usr/bin/env bash
set -euo pipefail
exec "$1" -u "$2" worker "$3" "$4" array
