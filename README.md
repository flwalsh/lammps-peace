Moved from https://github.com/flwalsh/lammps-umc

# Performant and expressive atomic cluster expansions (PEACE)

This repository contains the LAMMPS implementation of the Atomic Cluster Expansion (ACE) models described in "Overcoming speed-accuracy trade-offs with medium-sized interatomic potentials" (https://arxiv.org/abs/2611.11544).

ML-PACE/ contain the PEACE CPU implementation, with some shared code in pair_peace_impl.h. This folder is used to borrow the cmake configuration for PACE's yaml library.

KOKKOS/ contains the PEACE Kokkos implementation (GPU only).

These directories can be recursively copied into a copy of the LAMMPS source from https://github.com/lammps/lammps. We have primarily tested with the 30Mar2026 release.

Example cmake configurations for an AMD MI300A, NVIDIA H100 (LLNL, Clang, AVX512), and NVIDIA A100 (NERSC, GCC, AVX2) are provided in build/.

PEACE (pair_style peace) runs the GRACE FS yaml format with optional additions like polynomial-specific radial functions. The two optional arguments are the chunksize and timing, which displays kernel/phase timings at every step.

## peacemaker
An example script for generating models with new features is provided in python/peacemaker.py. This script works just like gracemaker with pytorch replacing tensorflow and similar other dependencies (ase, numpy, scipy, pandas 2, matscipy, and pyyaml).

In addition to "radial: linear_max" mixing and learned FS embeddings (fs_parameters: 8), the script can provide a ZBL baseline with a clamped beam basis. It also parallelizes full BFGS over an arbitrary number of GPUs with minimal precision loss while keeping data on device for much faster fits. Export to .yaml format as "peacemaker.py export path/to/checkpoint". An example input.yaml and parallel fitting jobs are provided in python/. 
