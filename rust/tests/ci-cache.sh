#!/usr/bin/env bash
set -euo pipefail

case "$1" in
  key)
    # Registry checksums and Git sources change with dependencies, but a bump of
    # the six local package versions alone must not allocate another cache.
    key=$(grep -E '^(source|checksum) = ' rust/Cargo.lock | sha256sum | cut -d' ' -f1)
    echo "key=$key" >> "$GITHUB_OUTPUT"
    ;;
  clean)
    shift
    cargo clean --locked --manifest-path rust/Cargo.toml "$@" \
      -p experiment-redact -p ml-exp-core -p ml-exp-io -p ml-exp-client \
      -p ml-exp-server -p ml-exp-worker
    ;;
  *) exit 1 ;;
esac
