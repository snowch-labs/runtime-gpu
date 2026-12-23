# What is still open

There is no release yet. Remove a line in the pull request that does it.

## Before the first prerelease, v0.1.0-rc.1

- Put this repository's number on GitHub in place of `0`: in `tools/release/pipeline.py`, `tools/release/test_pipeline.py`,
  `tests/tree.test.mjs` and the three workflows `release.yml`, `pages.yml` and `weekly.yml`. Until then no release job runs.
- Record in the shared release contract that a source archive may have files taken out, when a list names them.
- Settings on GitHub: Pages from Actions, with the environment `github-pages` for `main` only; rules that protect `main` and
  the tags; `preflight` and `build` as required checks; immutable releases.
- See `checks.yml` pass. Nobody has run the build on GitHub's computers yet. The compiler alone may need hours, and a job ends
  after 350 minutes.

## At the first prerelease: things that only GitHub can show

- The attestation, the anonymous download of every file, the Pages site and its status page, and a real takedown.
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
- Test more GPU instructions, `bar.warp.sync` first: `cuda.reduce` needs it.
