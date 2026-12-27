# Carrying the simulated GPU in runtime-linux: a plan

A plan. No version of runtime-linux holds these files. That needs a passed licensing review of the exact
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

Written, as a draft pull request in that repository. It changes nothing for a version without such a set:

- A set of `release/sets.json` can name files beside the runtime, with their notices and a folder in Linux.
- The frame's command `add({set: 'gpu'})` fetches the files, checks each SHA-256, and copies them and the
  notices to `/opt/gpu`. It works from a saved copy without a network.
- `release/off.json` leaves such a set out of a deploy. Linux, the other sets, the notices and the source stay.
- `offline/addon-check.cjs` tried all of this in headless Chromium with the files of this recipe.

Still to do, when a release of runtime-gpu holds the files (v0.1.0-rc.4 is made for that):

1. The build takes `linux/`, `licences/linux/` and `licences/MIT.txt` of that version, each file by size and SHA-256, and
   puts them into `gpu/` and `licences/gpu/`. Never commit them. The site serves them while the version is hosted. After
   that they are in the offline archive on the release, a plain tar.
2. The set itself in `release/sets.json`.
3. Rows in `release/components.json` and `licences.json`: the simulator, the parsers and scanners, zlib, the pieces
   of GCC and glibc, and our files, with identifiers for Zlib, the Bison exception, BSL-1.0 and MIT-0.
4. The source files of [`NOTICES.md`](NOTICES.md) on the release, and the add-on's own
   source, a few MB without GCC and glibc, in the version folder too, beside the files, with links.
5. The programs of `tests/linux/programs` in the checks of the release.
6. The courses' block "Source and licences", the save panel and the introduction at the first start name the new source files.

## What changes in runtime-gpu

- A release that carries the library with its source and notices, so that runtime-linux can pin it. Or
  runtime-linux builds the library itself from this repository's source. The first is simpler: one build. Both releases then hand on the library, so each carries the full
  source and notices, and each needs its review.
- Patch 0024 changes `simulated-gpu.so`, so v0.1.0-rc.4 has other bytes than v0.1.0-rc.3 and needs its own review.

## Order

1. The release contract allows such a set and its source files (draft pull request in the shared repository).
2. A passed review of the exact files, and the owner's yes to a release of runtime-gpu with them.
3. Points 1 to 6 above in runtime-linux, a new capture, checks and a licensing review.
4. The owner's yes to that version.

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
