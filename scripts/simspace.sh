set -euo pipefail
cd "$(dirname "$0")/.."
python -m spatial_rsi.simspace "$@"
