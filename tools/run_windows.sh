#!/bin/sh
# Runs a Windows executable under wine with a clean environment.
# Usage: tools/run_windows.sh program.exe [arguments...]
exec env -i HOME="$HOME" PATH="$PATH" WINEDEBUG=-all wine "$@" 2>&1
