#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Makes the simulator's settings, for the WebAssembly build and for ../gpgpu-sim-linux.
#
#   config.sh GPGPU-SIM/configs/tested-cfgs/SM80_A100/gpgpusim.config OUT
set -euo pipefail

# The configuration, without its comment lines (they hold only prose and
# links; the option parser ignores them). The original describes 108 cores and
# 40 memory channels, which took 748 MB of memory. With two of each, Python
# and the simulator together took 72 MB, and the programs that we compared
# printed the same.
#
# For launches in the timing model (gpgpusim_timing_mode) four more changes:
# no 5,000 cycles of waiting before each kernel, which would hide what the
# kernel does; the simulator's statistics printed every 10^9 cycles, not
# every 500 (0 would divide by zero); no latency histograms and no statistics
# file; and an L2 of 32 KB in each of its 8 parts, 256 KB in all, so that the
# small arrays of a lesson can show what happens when the data does not fit.
# Functional launches use none of these.
grep -v '^[[:space:]]*#' "$1" |
  sed -E 's/^(-gpgpu_n_clusters) 108$/\1 2/; s/^(-gpgpu_n_mem) 40$/\1 2/
          s/^(-gpgpu_kernel_launch_latency)[[:space:]]+5000$/\1 0/
          s/^(-gpgpu_runtime_stat)[[:space:]]+500$/\1 1000000000/
          s/^(-gpgpu_memlatency_stat)[[:space:]]+14$/\1 0/
          s/^(-enable_ptx_file_line_stats)[[:space:]]+1$/\1 0/
          s/^(-gpgpu_cache:dl2)[[:space:]]+S:128:128:16,/\1 S:32:128:8,/' >"$2"
for o in gpgpu_n_clusters gpgpu_n_mem; do grep -qx -- "-$o 2" "$2"; done
for o in "gpgpu_kernel_launch_latency 0" "gpgpu_runtime_stat 1000000000" "gpgpu_memlatency_stat 0" \
         "enable_ptx_file_line_stats 0" "gpgpu_cache:dl2 S:32:128:8,L:B:m:L:X,A:192:4,32:0,32"; do
  grep -qx -- "-$o" "$2"
done
