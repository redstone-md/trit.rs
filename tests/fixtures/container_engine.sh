#!/bin/sh
# A container "engine" for tests: runs the command in the project, without a container.
[ "$1" = run ] || exit 0
while [ "$1" != no-image ]; do
    case "$1" in type=bind,source=*) dir=${1#type=bind,source=}; dir=${dir%,target=/work};; esac
    shift
done
shift
cd "$dir" && exec "$@"
