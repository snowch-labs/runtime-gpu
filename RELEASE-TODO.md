# What is still open

Remove a line in the pull request that does it.

## With the next version

- `licences/numpy.txt`: add the notice of `mem_overlap.c`, copyright 2015 Pauli Virtanen.
- `runtime/tools/cut_down.py`: Numba's two files taken out are NVIDIA's own files, not made from them.
- The notices page says "what the course teaches". A reader there may not know of a course.

## Things that only GitHub can show

- The Pages site and its status page, and a real takedown.
- Whether Pages compresses the `.so` and `.whl` files. If not, the first download is larger than 15 MB.
- Whether files that are already stored start the runtime on a phone with a bad network.

## Before a course that uses it goes public

- Try it on a phone with little memory, on Safari, with a true first download on a phone, and with a screen reader.
- The course must say that NVIDIA did not make, sponsor or endorse it.

## Before v0.1.0

- A review of the final candidate, as published.
- Check python.org's own archive of Python 3.12.7 against the one from GitHub that we publish. python.org was not reachable from the build
  machine.
- Pyodide itself is not built from source here. The release publishes its source, and takes the built files of Pyodide's own release.
