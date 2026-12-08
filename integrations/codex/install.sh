#!/usr/bin/env bash
set -euo pipefail
source_dir=$(cd -- "$(dirname -- "$0")" && pwd)
install_dir="$HOME/.local/share/gb10-codex"
launcher="$HOME/.local/bin/gb10-codex"
proxy_args=()
if [[ -n "${GB10_INSTALL_PROXY:-}" ]]; then
    proxy_args=(--proxy="$GB10_INSTALL_PROXY" --https-proxy="$GB10_INSTALL_PROXY")
fi
if [[ -e "$launcher" || -L "$launcher" ]]; then
    [[ "$(readlink -f -- "$launcher")" == "$source_dir/gb10-codex" ]] || {
        echo "已有其他入口 $launcher" >&2
        exit 1
    }
fi
install -d -m 700 "$install_dir" "$install_dir/runtime" "$install_dir/state"
npm install --global --prefix "$install_dir/runtime" --cache "$install_dir/npm-cache" \
    --registry=https://registry.npmjs.org "${proxy_args[@]}" --no-audit --no-fund --ignore-scripts \
    @openai/codex@0.173.0
if [[ ! -e "$install_dir/state/config.toml" ]]; then
    install -m 600 "$source_dir/config.toml" "$install_dir/state/config.toml"
fi
mkdir -p "$(dirname -- "$launcher")"
[[ -L "$launcher" ]] || ln -s "$source_dir/gb10-codex" "$launcher"
"$launcher" --version
