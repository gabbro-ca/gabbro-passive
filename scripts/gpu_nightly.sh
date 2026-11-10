#!/usr/bin/env bash
# the cpu/gpu agreement gate, run nightly on the machine with the card, its result posted to github.
#
# Written by Aaron Girard, Center for Wave Phenomena,
# Colorado School of Mines, November 2026.
#
# Copyright 2026 The gabbro authors
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 The gabbro authors
# Provenance: original work.

## github's free runners carry no card, and a self-hosted runner
## attached to a public repository runs whatever workflow a fork's
## pull request brings. so once the repository is public the
## agreement gate leaves ci.yml for this script: cron starts it on
## the machine with the card, it builds only this repository's main
## (which only a maintainer can push) at the core pin, as ci.yml's
## agreement job does, and posts the result on that commit as the
## commit status "gpu agreement", shown beside ci's checks. github
## never reaches the machine; the machine reaches github.
##
## install, once, on the card's machine:
##     git clone <this repository> ~/gpu-nightly/passive
##     git clone <the core>        ~/gpu-nightly/passive/build-core
##     mkdir -p ~/.config/gpu-nightly
##     (umask 077; cat > ~/.config/gpu-nightly/token)    # paste, ^D
##     crontab -e, one line (cron's PATH carries nvcc and a numpy):
##     30 4 * * * PATH=/usr/local/cuda/bin:<venv>/bin:/usr/bin:/bin <clone>/scripts/gpu_nightly.sh <clone>
##
## the token is a fine-grained personal access token on this
## repository alone with "commit statuses: read and write" and no
## other permission. without the file the gate still runs and logs,
## and posts nothing.
##
## usage:
##     gpu_nightly.sh [--force] [--token FILE] [--state DIR] [--keep N] CLONE
##
##     CLONE           the clone above; main is fetched into it and
##                     checked out, and every untracked file but
##                     build-core/ is removed first
##     --force         run even when main and the pin are the ones
##                     the last run tested
##     --token FILE    default ~/.config/gpu-nightly/token
##     --state DIR     the logs, the lock and the last tested pair,
##                     default ~/.local/state/gpu-nightly
##     --keep N        logs kept, newest first, default 30
##
## exits 0 when the gate passed or main was already tested, 1 when the
## gate failed, 2 on a usage error or when main could not be fetched.

## the body is one function, read whole before it runs: the checkout
## below rewrites this very file.
main() {
    local force=0 keep=30
    local token="$HOME/.config/gpu-nightly/token"
    local state="${XDG_STATE_HOME:-$HOME/.local/state}/gpu-nightly"
    local clone=""
    while [ $# -gt 0 ]; do
        case "$1" in
            --force) force=1 ;;
            --token) token="$2"; shift ;;
            --state) state="$2"; shift ;;
            --keep)  keep="$2";  shift ;;
            -h|--help) sed -n '/^## usage:/,/^## exits/p' "$0"; return 0 ;;
            -*) echo "gpu_nightly: unknown option $1" >&2; return 2 ;;
            *)  clone="$1" ;;
        esac
        shift
    done
    if [ -z "$clone" ] || [ ! -d "$clone/build-core/.git" ]; then
        echo "gpu_nightly: CLONE must be a clone holding build-core/ (see the header)" >&2
        return 2
    fi

    mkdir -p "$state/logs"
    exec 9> "$state/lock"
    flock -n 9 || { echo "gpu_nightly: another run holds $state/lock" >&2; return 0; }

    ## main and the core at its pin
    git -C "$clone" fetch -q origin main || return 2
    local sha
    sha=$(git -C "$clone" rev-parse origin/main)
    git -C "$clone" checkout -q --detach "$sha"
    git -C "$clone" clean -xfdq -e build-core
    local tag core
    read -r tag core < "$clone/meta/CORE_PIN"
    git -C "$clone/build-core" fetch -q --tags origin || return 2
    git -C "$clone/build-core" checkout -q --detach "$core"

    local pair="$sha $core"
    if [ $force -eq 0 ] && [ "$(cat "$state/last" 2>/dev/null)" = "$pair" ]; then
        echo "gpu_nightly: main ${sha:0:7} at $tag was tested already"
        return 0
    fi

    local slug host log
    slug=$(git -C "$clone" remote get-url origin | sed -e 's#.*github\.com[:/]##' -e 's#\.git$##')
    host=$(hostname -s)
    log="$state/logs/$(date +%Y-%m-%d_%H%M)_${sha:0:7}.log"

    post "$token" "$slug" "$sha" pending "running on $host at $tag"
    local t0=$SECONDS rc=0
    (
        echo "main $sha, core $tag $core, on $host, $(date '+%Y-%m-%d %H:%M %Z')"
        cd "$clone" \
            && make core-pin \
            && nvcc --version | tail -n 1 \
            && nvidia-smi -L \
            && make GB_WITH_CUDA=1 WERROR=1 \
            && make agreement
    ) > "$log" 2>&1 || rc=1
    local mins=$(( (SECONDS - t0 + 59) / 60 ))

    if [ $rc -eq 0 ]; then
        post "$token" "$slug" "$sha" success "passed on $host in $mins min at $tag"
    else
        post "$token" "$slug" "$sha" failure "failed on $host after $mins min; log $log there"
    fi
    echo "$pair" > "$state/last"
    echo "gpu_nightly: main ${sha:0:7} $([ $rc -eq 0 ] && echo passed || echo failed), $log"

    ls -1t "$state"/logs/*.log | tail -n +$((keep + 1)) | xargs -r rm -f
    return $rc
}

## one commit status; the token goes to curl on stdin, never on its
## command line, where ps would show it.
post() {
    local token="$1" slug="$2" sha="$3" st="$4" desc="$5"
    [ -r "$token" ] || { echo "gpu_nightly: no token at $token, status $st not posted" >&2; return 0; }
    printf 'header = "Authorization: Bearer %s"\n' "$(tr -d '[:space:]' < "$token")" \
        | curl -fsS -o /dev/null -K - \
            -H 'Accept: application/vnd.github+json' \
            -X POST "https://api.github.com/repos/$slug/statuses/$sha" \
            -d "{\"state\":\"$st\",\"context\":\"gpu agreement\",\"description\":\"${desc:0:140}\"}" \
        || echo "gpu_nightly: posting status $st failed" >&2
}

## one line, so the exit is read before the checkout rewrites this file.
main "$@"; exit $?
