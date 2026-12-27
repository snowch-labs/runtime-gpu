# Carrying the simulated GPU in runtime-linux: a plan

A plan, not a change. Nothing of it is in runtime-linux. It needs a passed licensing review of the exact
files and the owner's yes first.

## What a lesson needs

| File | Bytes, about | With gzip |
| --- | --- | --- |
| `libsimulated-gpu.so` | 2,640,000 | 1,120,000 |
| `gpu-direct.o`, `gpu.h`, `gpucc`, `gpgpusim.config` | 40,000 | 12,000 |

And Clang, for a program that the learner changes: the add-on set `clang`, which is there today.

## The way: files beside the runtime, not a new disk

The files become an add-on set `gpu`, as the owner's brief asks, so no other lesson loads them. There
are two ways to carry it:

| | A. Files in the version folder | B. Files on the C disk |
| --- | --- | --- |
| How they get into Linux | the frame fetches five files, with `LICENSE` and the notices, when a lesson asks, and copies them to `/opt/gpu` | they are there after the start |
| Disk, `c-dev.json`, blocks, packs | unchanged | a new disk image. All blocks after the change differ |
| Snapshot | a new capture and its review, as for every new version: a snapshot is bound to its version's address | the same, and the capture tools must accept the new disk |
| `sets.json` | one more set, of files | made again from the new disk |
| Later changes to the simulator | new files and a new version | a new disk as well |

**A is the plan.** It saves the new disk, not the capture. The disk of runtime-linux is still the one of
RC.4, and the add-on is 1.1 MB. For the licences A and B are the same: the library is handed on either way.
`tests/linux/browser.mjs` already does what A does, in the released v0.2.0-rc.3.

## What changes in runtime-linux

1. **`gpu/` in the version folder.** `tools/release/make.py` takes the five files, `LICENSE` and the notices from a release of
   runtime-gpu, by pinned size and SHA-256, and adds them after the carry, like the offline files. Never
   commit them. This is outside the capture paths (`runtime/`, `tools/base/`, `tools/capture/`,
   `tools/supplement/`, `release/site.json` and the capture workflow).
2. **`release/sets.json` and `offline_files.py`.** A set is a list of disk blocks today. Let a set name
   files too: `"gpu": {"title": "Simulated GPU", "files": ["gpu/libsimulated-gpu.so", ...]}`. Its
   notices go into core, as the rules ask. `sets_from_disk.py` must keep such a set when it writes the file again.
3. **`offline/frame.mjs`.** A command `add({set: 'gpu'})`: fetch the files with the frame's own time
   limits and retries, check each SHA-256 against `offline-manifest.json`, put them into Linux with
   `vm.create_file`, and run a script that copies them to `/opt/gpu`, the notices too. The agent's limit of 48 KB for a
   file must be lifted in that script (`ulimit -f unlimited`), and `gpucc` made executable. A second
   call does nothing. After a new start of Linux the files are gone, so the frame does it again when asked. `hello`
   names the command in `features`. Offline, without the set saved, the command fails with a message that names the set.
4. **`release/components.json` and `licences.json`.** Rows for the simulator, the parsers and scanners, zlib,
   GCC's and glibc's pieces, and our own files, with the texts of `notices-draft/`, and identifiers for Zlib,
   the Bison exception and BSL-1.0, which are not in the list today. Source files for the release: see
   "Conditions for a release" in [`notices-draft/README.md`](notices-draft/README.md).
5. **Tests.** The programs of `tests/linux/programs` through the new command in `offline/check.cjs`: with a
   network, saved and offline, and offline without the set.
6. **Release notes, `offline/README.md`,** and the courses' block "Source and licences", which gets the new
   source files. The save button of the add-on gets the link "Source and licences" beside it, the save panel and the
   introduction at the first start list the new source files, and the offline archive holds them.
7. **The release contract** names three source files for each release of runtime-linux. It must allow these, in
   the shared repository, first.

## What changes in runtime-gpu

- A release that carries the library with its source and notices, so that runtime-linux can pin it. Or
  runtime-linux builds the library itself from this repository's source. The first is simpler: one build. Both releases then hand on the library, so each carries the full
  source and notices, and each needs its review.
- Merge this branch. It holds the work of v0.1.0-rc.3 already, and the WebAssembly build keeps the bytes
  of that release.

## Order

1. A passed review of the exact files, and the owner's yes to a release of runtime-gpu with them.
2. Draft pull request in runtime-linux with points 1 to 7, checks, and its own licensing review.
3. The owner's yes to that version.

## Costs measured

`tests/linux/browser.mjs` in headless Chromium on a computer, in v0.2.0-rc.3, on 2026-12-27,
with the library of commit `09fcd68`:

| | Time |
| --- | --- |
| Start of Linux | 3.2 s |
| First build with `gpucc`, which also loads Clang | 29.5 s |
| A later build of a small program | about 5 s |
| A run of a small program | 0.3 to 2.5 s |

The computer was building something else at the same time. On an idle one, with the library before v0.1.0-rc.3, Linux
started in 1.5 s and the first build took 22.6 s. These are times of an emulated processor. They say nothing about a real GPU. The memory of the tab was
not measured again: the trial had 548 MB for a ready-made program and over 1,000 MB with Clang. No phone was tried.
