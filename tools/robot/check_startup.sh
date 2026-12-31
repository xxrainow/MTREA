#!/usr/bin/env bash
# Start both servers in fake mode, check the API through the frontend, then stop them.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

log=$(mktemp)
MTREA_HARDWARE=fake bash tools/dev/bootstrap.sh run --robot >"$log" 2>&1 &
wrapper=$!

ready=0
for _ in $(seq 60); do
    if grep -q 'Both servers are ready' "$log"; then ready=1; break; fi
    kill -0 "$wrapper" 2>/dev/null || break
    sleep 1
done
health=''
if [[ "$ready" == 1 ]]; then health=$(curl -fsS http://127.0.0.1:8080/api/health || true); fi

helper=$(tools/robot/.venv/bin/python - "$wrapper" <<'PY'
import sys
import psutil
try:
    children = psutil.Process(int(sys.argv[1])).children(recursive=True)
    print(next((p.pid for p in children
                if "tools/dev/dev.py" in p.cmdline() and "python" in p.name().lower()), ""))
except psutil.NoSuchProcess:
    pass
PY
)
if [[ -n "$helper" ]]; then kill -TERM "$helper"; fi
wait "$wrapper" || true
cat "$log"
rm -f "$log"

[[ "$health" == *'"ok"'* ]] || { echo 'Error: the servers did not become ready.' >&2; exit 1; }
if curl -fsS --max-time 2 http://127.0.0.1:8080/ >/dev/null 2>&1; then
    echo 'Error: the frontend is still running after stop.' >&2
    exit 1
fi
echo 'Startup and stop: ok'
