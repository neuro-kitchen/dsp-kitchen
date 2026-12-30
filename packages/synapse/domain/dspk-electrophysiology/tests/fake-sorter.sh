#!/bin/sh
# A sorter program for the tests of `sorting::calls` and of `dspk mcp`: it speaks as the real ones
# do, and "finds" the sorting kept beside it (made.sorting.zarr). A test calls it by a link of its
# own: nobody writes a program that another test may be starting.
here=$(dirname "$0")
printf '%s\n' "$@" > "$here/args"
out=
while [ $# -gt 0 ]; do
  if [ "$1" = -o ]; then out=$2; fi
  shift
done
echo '{"event":"progress","stage":"Finding spikes","step":1,"steps":1,"done":1,"total":2,"unit":"windows"}'
if [ -e "$here/slow" ]; then
  mkdir "$out"
  exec sleep 60
fi
if [ -e "$here/broken" ]; then
  echo '{"event":"error","message":"no probe"}'
  exit 3
fi
cp -r "$here/made.sorting.zarr" "$out"
echo '{"event":"done","units":3,"spikes":19,"seconds":0.5}'
