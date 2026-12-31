#!/usr/bin/env bash
# Keep downloaded tools private to this checkout, without changing shell profiles.

bootstrap_error() {
    printf 'Error: %s\n' "$*" >&2
    return 1
}

bootstrap_version() {
    [[ "$1" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || bootstrap_error "Invalid pinned version: $1"
}

bootstrap_platform() {
    case "$(uname -s) $(uname -m)" in
        'Darwin arm64') printf '%s\n' darwin-arm64 aarch64-apple-darwin ;;
        'Darwin x86_64') printf '%s\n' darwin-x64 x86_64-apple-darwin ;;
        'Linux aarch64') printf '%s\n' linux-arm64 aarch64-unknown-linux-gnu ;;
        'Linux x86_64') printf '%s\n' linux-x64 x86_64-unknown-linux-gnu ;;
        *) bootstrap_error "Unsupported system: $(uname -s) $(uname -m). Use bootstrap.ps1 on Windows."; return 1 ;;
    esac
}

bootstrap_download() {
    printf 'Downloading %s\n' "$1" >&2
    curl --proto '=https' --proto-redir '=https' --tlsv1.2 \
        --fail --location --silent --show-error --retry 2 --connect-timeout 20 \
        --output "$2" "$1"
}

bootstrap_verify() {
    local expected actual
    expected=$(awk -v name="$3" '$2 == name || $2 == "*" name {print $1}' "$2")
    [[ "$expected" =~ ^[[:xdigit:]]{64}$ ]] || {
        bootstrap_error "No unique SHA-256 checksum for $3."
        return 1
    }
    # Ubuntu always has sha256sum; macOS always has shasum.
    if command -v sha256sum >/dev/null; then actual=$(sha256sum "$1"); else actual=$(shasum -a 256 "$1"); fi
    actual=${actual%% *}
    [[ "$actual" == "$expected" ]] || bootstrap_error "Checksum mismatch for $3."
}

bootstrap_unpack() (
    set -e
    local url="$1" manifest_url="$2" filename="$3" directory="$4" destination="$5" stage
    stage=$(mktemp -d "$TOOLS/.staging.XXXXXX")
    trap 'rm -rf "$stage"' EXIT
    bootstrap_download "$url" "$stage/archive.tar.gz"
    bootstrap_download "$manifest_url" "$stage/checksums.txt"
    bootstrap_verify "$stage/archive.tar.gz" "$stage/checksums.txt" "$filename"
    tar -xzf "$stage/archive.tar.gz" -C "$stage"
    [[ -d "$stage/$directory" ]] || { bootstrap_error 'Unexpected archive layout.'; exit 1; }
    [[ ! -e "$destination" ]] || { bootstrap_error "Tool directory already exists: $destination"; exit 1; }
    mv "$stage/$directory" "$destination"
)

bootstrap_node_engines() {
    "$NODE_BIN" -e '
const fs = require("node:fs");
const engines = JSON.parse(fs.readFileSync(process.argv[1], "utf8")).engines;
if (engines.node !== process.argv[2] || !/^\d+\.\d+\.\d+$/.test(engines.npm)) {
  console.error("Error: Invalid package.json engines or mismatched .node-version.");
  process.exit(1);
}
console.log(engines.npm);
' "$ROOT/lab/web/package.json" "$NODE_VERSION"
}

bootstrap_node() {
    local candidate version npm_version node_home filename cli
    candidate=$(command -v node || true)
    if [[ -n "$candidate" ]] && [[ "$("$candidate" --version 2>/dev/null)" == "v$NODE_VERSION" ]]; then
        NODE_BIN="$candidate"
        NPM_VERSION=$(bootstrap_node_engines) || return 1
        npm_version=$(npm --version 2>/dev/null || true)
        if [[ "$npm_version" == "$NPM_VERSION" ]]; then
            printf 'Reusing Node.js %s and npm %s.\n' "$NODE_VERSION" "$NPM_VERSION"
            return 0
        fi
    fi
    node_home="$TOOLS/node-v$NODE_VERSION-$NODE_PLATFORM"
    filename="node-v$NODE_VERSION-$NODE_PLATFORM.tar.gz"
    if [[ ! -d "$node_home" ]]; then
        bootstrap_unpack "https://nodejs.org/dist/v$NODE_VERSION/$filename" \
            "https://nodejs.org/dist/v$NODE_VERSION/SHASUMS256.txt" \
            "$filename" "node-v$NODE_VERSION-$NODE_PLATFORM" "$node_home"
    fi
    export PATH="$node_home/bin:$PATH"
    hash -r
    NODE_BIN="$node_home/bin/node"
    version=$("$NODE_BIN" --version) || {
        # Minimal Ubuntu installs lack a library the official Node.js build links to.
        [[ "$NODE_PLATFORM" != linux-* ]] || \
            bootstrap_error 'Node.js could not start. On Ubuntu: sudo apt install -y libatomic1, then retry.' || return 1
        bootstrap_error "Could not run $NODE_BIN."
        return 1
    }
    [[ "$version" == "v$NODE_VERSION" ]] || { bootstrap_error "Invalid cached Node.js: $node_home"; return 1; }
    NPM_VERSION=$(bootstrap_node_engines) || return 1
    cli="$node_home/lib/node_modules/npm/bin/npm-cli.js"
    npm_version=$("$NODE_BIN" "$cli" --version)
    if [[ "$npm_version" != "$NPM_VERSION" ]]; then
        printf 'Installing npm %s in %s.\n' "$NPM_VERSION" "$node_home"
        "$NODE_BIN" "$cli" install --global --prefix "$node_home" \
            --ignore-scripts --no-audit --no-fund --registry=https://registry.npmjs.org "npm@$NPM_VERSION"
    fi
    [[ "$("$NODE_BIN" "$cli" --version)" == "$NPM_VERSION" ]] || {
        bootstrap_error "Could not prepare npm $NPM_VERSION."
        return 1
    }
    printf 'Using project-local Node.js %s and npm %s.\n' "$NODE_VERSION" "$NPM_VERSION"
}

bootstrap_uv() {
    local candidate uv_home filename version
    candidate=$(command -v uv || true)
    version=''
    if [[ -n "$candidate" ]]; then version=$("$candidate" --version 2>/dev/null || true); fi
    if [[ "$version" == "uv $UV_VERSION" || "$version" == "uv $UV_VERSION "* ]]; then
        UV_BIN="$candidate"
        printf 'Reusing uv %s.\n' "$UV_VERSION"
        return 0
    fi
    uv_home="$TOOLS/uv-$UV_VERSION-$UV_TARGET"
    filename="uv-$UV_TARGET.tar.gz"
    if [[ ! -d "$uv_home" ]]; then
        bootstrap_unpack "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/$filename" \
            "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/$filename.sha256" \
            "$filename" "uv-$UV_TARGET" "$uv_home"
    fi
    UV_BIN="$uv_home/uv"
    version=$("$UV_BIN" --version)
    [[ "$version" == "uv $UV_VERSION" || "$version" == "uv $UV_VERSION "* ]] || {
        bootstrap_error "Invalid cached uv: $uv_home"
        return 1
    }
    export PATH="$uv_home:$PATH"
    printf 'Using project-local uv %s.\n' "$UV_VERSION"
}

bootstrap_main() {
    local action="${1:-setup}" platform candidate robot=0
    if [[ $# -gt 0 ]]; then shift; fi
    case "$action" in setup|run|tools) ;; *) bootstrap_error 'Usage: bootstrap.sh [setup [--robot]|run [--fake|--robot]|tools]' || return 2 ;; esac
    if [[ $# -eq 1 && "$1" == --robot && "$action" != tools ]]; then
        robot=1
        shift
    elif [[ $# -gt 0 ]] && ! [[ "$action" == run && $# -eq 1 && "$1" == --fake ]]; then
        bootstrap_error 'Only run accepts --fake; setup and run accept --robot; use one option.' || return 2
    fi
    ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
    TOOLS="$ROOT/.dev-tools"
    NODE_VERSION=$(tr -d '\r\n' < "$ROOT/.node-version")
    UV_VERSION=$(tr -d '\r\n' < "$ROOT/.uv-version")
    bootstrap_version "$NODE_VERSION"
    bootstrap_version "$UV_VERSION"
    platform=$(bootstrap_platform) || return 1
    NODE_PLATFORM=${platform%%$'\n'*}
    UV_TARGET=${platform#*$'\n'}
    for candidate in curl tar; do
        command -v "$candidate" >/dev/null || {
            bootstrap_error "Missing system tool: $candidate. On Ubuntu: sudo apt install -y $candidate"
            return 1
        }
    done
    command -v sha256sum >/dev/null || command -v shasum >/dev/null || {
        bootstrap_error 'Missing system tool: sha256sum or shasum.'
        return 1
    }
    mkdir -p "$TOOLS"
    bootstrap_node
    bootstrap_uv
    if [[ "$action" == tools ]]; then
        printf 'Tools are ready. Use this wrapper for setup/run; the parent terminal is unchanged.\n'
        return 0
    fi
    cd "$ROOT"
    if [[ "$robot" == 1 ]]; then
        # uv does not look for the root .python-version from a nested project.
        "$UV_BIN" run --locked --project tools/robot --python "$(tr -d '\r\n' < .python-version)" \
            python tools/dev/dev.py "$action"
        if [[ "$action" == setup ]]; then
            printf 'Robot PC setup complete. Start with: bash tools/dev/bootstrap.sh run --robot\n'
        fi
        return 0
    fi
    "$UV_BIN" run --locked --extra server python tools/dev/dev.py "$action" "$@"
    if [[ "$action" == setup ]]; then
        printf 'Bootstrap setup complete. Start with: bash tools/dev/bootstrap.sh run\n'
        printf 'For existing fake hardware mode: bash tools/dev/bootstrap.sh run --fake\n'
    fi
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    set -euo pipefail
    bootstrap_main "$@"
fi
