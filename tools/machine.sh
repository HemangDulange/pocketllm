#!/bin/sh
# One line that names the machine, for benchmark files.
echo "$(sed -n 's/^model name[^:]*: //p' /proc/cpuinfo | head -1), $(nproc) cores, $(awk '/MemTotal/{printf "%.0f GB RAM", $2/1e6}' /proc/meminfo), $(uname -s), cloud workspace"
