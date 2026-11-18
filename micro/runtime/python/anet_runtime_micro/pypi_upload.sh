#!/bin/sh

set -e

USAGE="$(basename $0) [--test-pypi] <whl>...

Upload the given Python wheels to PyPI using the program twine. Requires an
authentication token in the environment variable TWINE_PASSWORD. TWINE_USERNAME
is set to \`__token__\` if not set in the environment.
"

die () {
    echo "$*" >&2
    exit 1
}

case "$1" in
    --test-pypi)
        export TWINE_REPOSITORY=testpypi
        shift
        ;;
    -h|--help)
        echo "$USAGE"
        exit
esac

if [ ! "$#" -ge 1 ]; then
    die "$USAGE"
fi

if [ ! -x $(command -v twine) ]; then
    die "error: twine not found. On Debian and derivatives, try \`apt install twine\`."
fi

if [ ! "$TWINE_PASSWORD" ]; then
    die "error: TWINE_PASSWORD is not set"
fi

: ${TWINE_USERNAME:="__token__"}

export TWINE_PASSWORD
export TWINE_USERNAME
twine upload "$@"
