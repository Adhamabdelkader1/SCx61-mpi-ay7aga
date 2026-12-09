#!/usr/bin/env bash
# Container entrypoint: runs as root before sshd takes over as PID 1.
#
# Its only job is the results/ folder. A bind mount's ownership comes from the
# HOST side, not from the image, so on a machine whose UID is not 1000 the
# `student` account can be unable to write there. The chown is deliberately
# non-fatal: on some Docker Desktop backends (Windows/WSL2, macOS) a chown on a
# bind mount is refused, and killing the entrypoint there would mean no
# cluster at all instead of a warning.
set -euo pipefail

if [ -d /home/student/app ]; then
    mkdir -p /home/student/app/results
    chown -R student:student /home/student/app/results \
        || echo "WARN: could not chown results/ (read-only or unsupported bind mount) - results may be written as root"
fi

exec "$@"
