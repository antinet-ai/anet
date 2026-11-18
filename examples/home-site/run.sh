#!/usr/bin/env bash
# Starts the home example: the anet service on its site, the agent and the
# screen at http://127.0.0.1:3000. Ctrl-C stops all three.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
site="$here/site"
socket="$site/run/anet.sock"

[ -f "$site/secrets.env" ] || { echo "run setup-site.sh first" >&2; exit 1; }
[ -f "$site/devices.env" ] || { echo "copy devices.env.example to site/devices.env and fill it in" >&2; exit 1; }
set -a
source "$site/secrets.env"
source "$site/devices.env"
set +a
export HOME_SITE_DIR="$site"

children=()
stop() { kill "${children[@]}" 2>/dev/null || true; }
trap stop EXIT INT TERM

if [ ! -S "$socket" ]; then
	mkdir -p "$site/run" && chmod 700 "$site/run"
	"$repo/engine/target/release/anet" serve --home "$site/home" --socket "$socket" \
		--vendor-keys "$site/keys/vendor/public-key.json=inference-runtime,sensor-pattern,object-detection" \
		--memory-mib 9216 >>"$site/serve.log" 2>&1 &
	children+=($!)
	for _ in $(seq 1 50); do [ -S "$socket" ] && break; sleep 0.2; done
	[ -S "$socket" ] || { echo "anet did not start; see $site/serve.log" >&2; exit 1; }
fi

if [ ! -f "$here/web/.next/BUILD_ID" ]; then
	(cd "$here/web" && npm ci --no-audit --no-fund && npx next build)
fi

(cd "$here/agent" && exec uv run --locked home-agent) &
children+=($!)
(cd "$here/web" && exec npx next start --hostname 127.0.0.1 --port 3000) &
children+=($!)
echo "open http://127.0.0.1:3000"
wait
