# Releases

`make.py` turns the built runtime and its source files into the files of one release, as
section 2 of the
[runtime release contract](https://github.com/snowch-labs/course-and-lab-shared/blob/main/docs/design/runtime-release-contract.md)
asks. It writes only into its output folder.

```sh
runtime/build.sh
runtime/tools/collect-source.sh
python3 -B tools/release/make.py release out/runtime out/source VERSION COMMIT SIMULATOR_SHA256 SIMULATOR_SIZE OUTPUT
```

`SIMULATOR_SHA256` and `SIMULATOR_SIZE` are those of the reviewed `simulated-gpu.so`. Any other
simulator stops it. So does any built file that is not the one in `release/assets.json`, and any source
archive that is not the one in `runtime/sources.json`.

| Output | What |
|---|---|
| `site/runtime-gpu/<version>/` | The version folder as Pages serves it |
| `sources/` | Every source file |
| `release/` | `inventory.json`, `SHA256SUMS` and the offline archive |

In the version folder, `index.html` is the notices page: each part with its files, licences
and source files. It is static. `offline-manifest.json` lists every other file, so that the
frame can keep and check them. The folder's `SHA256SUMS` lists every file but itself and
`offline-manifest.json`: the manifest holds the SHA-256 of `SHA256SUMS`, so `SHA256SUMS`, written
first, cannot hold the manifest's. `inventory.json` and `SHA256SUMS` on the release list both. Each module, and `sw.js`, starts with a comment that gives
the addresses of the notices and of the release.

The offline archive holds all of it in one folder, with `OFFLINE.md`, a start page and a
small preview server. The same inputs give the same bytes.

`release/components.json` says what each part is. The build fails when a served file is in
no part, a licence has no text, a pattern matches nothing or a source file is missing.
`linux/` in the version folder is a set of its own in `offline-manifest.json`: the simulator for C programs, which
runtime-linux takes from the release. No page of this runtime loads it. Its notices are in `licences/linux/`.
The build also fails when an archive with files taken out still holds one of them, and when a
component whose licence asks for the full source (GPL, LGPL, AGPL or MPL) names such an archive.

`make.py folder` makes only the version folder, for the browser check. It takes the size
and SHA-256 of the publishers' archives from `runtime/sources.json`.

These tools were ported from
[runtime-riscv](https://github.com/snowch-labs/runtime-riscv). Two things differ. A source archive
may have files taken out, with a list beside it. And rule 7 of the contract, on files carried over from an earlier release, has
nothing to check, because every release builds every file from the source beside it.

## Publish a release

**Merging a reviewed pull request is the approval.** Nobody dispatches or uploads anything.

1. In a pull request, set the version in `release/site.json`. Run `runtime/build.sh`, and then
   `node runtime/tools/assets.mjs`, which writes `release/assets.json`. Write the
   notes, and name the release in `release/manifest.json`:

   ```json
   {"version": "v0.1.0-rc.1", "title": "GPU runtime v0.1.0-rc.1", "notes": "notes/v0.1.0-rc.1.md",
    "expect": {"simulator": {"sha256": "...", "size": 0}}}
   ```

   `expect.simulator` is the reviewed `simulated-gpu.so`, as in `release/assets.json`. `preflight` compares it, and the version,
   and `build` then fails unless its build gave exactly the listed bytes.
2. After the merge, `release.yml` waits for the checks of `main`. It builds everything on a clean
   machine with the exact tools in `runtime/tools/versions.txt`, and stops on any other byte. It attests
   every file, publishes binaries and source together as a prerelease, and downloads each file
   again without signing in. If a download is wrong, it removes the offline archive, never a source file.
3. In a second pull request, add the version to `release/hosted.json` and set
   `release/manifest.json` back to `null`. Look again after the branch took in `main`: git then keeps the old
   manifest without a conflict, and `preflight` refuses it. After the merge, `pages.yml` checks every source file
   again, and then serves the version. At most two versions are served. Between the two merges the
   site says that the version is not hosted yet.

When Ubuntu offers a newer compiler, step 2 stops with "Install the pinned versions". Then a new
round is needed: new versions in `runtime/tools/versions.txt`, a new build and its review.

## Take a version down

Run `pages.yml` by hand and name the version. Only the site changes: the release and its source stay.
**See that the run ends green.** A newer deploy that waits at the same moment can cancel it. If the run is
cancelled or red, start a new one. Then record the takedown in `release/suspended.json` in a pull request,
before you merge anything else.

A takedown only takes down. It serves what the site serves at that time, without the versions you name. A change of
`hosted.json` that is merged but not deployed yet waits for its own deploy, which asks the consumers and checks every source file.

Pages can serve an old `status.json` for 10 to 15 minutes. So a deploy also reads which takedowns
GitHub lists for the last 30 minutes, from the names of their runs. It looks at that, at the live site and at
the head of `main` when it plans, after the build, and right before it goes live. **It stops, red, when `main`
has moved on or when it would bring a version back.** That is meant: do not run it again. A run that
takes a version down goes on when `main` moves, unless a pull request changed meanwhile what else is to be served, or another
deploy changed the site. Then it stops too: start a new one. An old one cannot be run again. If you take a version down within
15 minutes of another deploy, look at the site afterwards: Pages may still have told the takedown what it served before.

A new head of `main` is deployed only after its `Checks` and `Release` runs pass. If one of them hangs or is red, a
deploy that you need waits, and nothing tries again by itself: run that one again, or fix `main`. Taking a version down by
hand works meanwhile.

To bring a version back, take it out of `suspended.json` in a pull request, an hour or more after the takedown.

## Take everything down

Use this when all versions must go at once, for example after a concern about rights. Coming down needs no
approval. **Files come back only when the owner decides.**

1. **The site.** Run `pages.yml` by hand and name every version of `release/hosted.json`, with a space between them. The site then
   serves no version folder. The page and `status.json` stay and say that the versions are suspended.
2. **The record.** In a pull request, put the versions in `release/suspended.json`. When the reason is a concern about
   rights, also give each version a short notice in `release/rights.json`: a copy that someone saved in a browser then
   does not start any more while that browser has a network.
3. **The release files.** The steps above leave the release page as it is, with the source. When the release files must go too, turn
   each release back into a draft: `gh release edit TAG --draft --repo snowch-labs/runtime-gpu`. A draft is not public,
   and its files stay for the owner. Turn off `weekly.yml` first ("Disable workflow"), or the check reports the
   missing files. While a release is a draft, no page may serve its built files, because their source is not public.
4. **The pages that use the runtime.** Each one in `release/consumers.json` pins a version. They stop working when the
   version folder is gone. Take them down or show a notice in the same hour.
5. **Look.** Open the version folder, `status.json`, one release file and each consumer in a private window. Pages can serve a removed
   file for 10 to 15 minutes more.

A copy that somebody downloaded or saved stays with that person. Nothing here can reach it.

`python3 -B tools/release/takedown_dry_run.py SITE` tries steps 1 and 2 on this computer, on a copy of the files. It changes
nothing on GitHub.

## The hosting check

`weekly.yml` fetches every source file of every release, and every file that the site serves,
each week from Wednesday 10:00 UTC, and every few hours while something is wrong: it asks for a run each hour, and
GitHub starts one every 4 to 8 hours. It opens an issue, and closes it when all is well
again. It takes a version down at once when a file is missing or has other bytes.

Passing faults take a version down only after 24 hours of failed checks of that version, one after the other. The issue's
body keeps since when, in a hidden last line. Leave that line as it is: without it, the hours start again. They also start again
when no check ran for 12 hours. When two such issues are open, the check goes on with the oldest, and a check that passes
closes both. A suspension that is not recorded has an issue of its own, "Record a suspension".

When GitHub refuses a read or a write, the report tries again for about a minute. A check is done only when its report
has ended. After a report that failed, the next scheduled run checks again. To check again, start a new run. Do not run
an old report again.

**GitHub stops scheduled workflows in a public repository after 60 days without activity.** The check
then no longer runs, and nothing here can notice. To start it again, open
[the workflow's page](https://github.com/snowch-labs/runtime-gpu/actions/workflows/weekly.yml) and choose
"Enable workflow".

## The tools

| File | What |
|---|---|
| `make.py` | The files of a release, with `inventory.py`, `notices.py`, `offline_files.py`, `archive.py`, `common.py` |
| `pipeline.py` | The jobs of `release.yml` |
| `hosting.py` | The jobs of `pages.yml`, and the hosting check |
| `watch.py` | What the hosting check does with its result |
| `fetch.py` | Downloads without signing in, only from GitHub's hosts |
| `release_state.py` | The form of the state files in `release/` |
| `lc28_counts.py` | The shared sorting tool of LC-28, pinned by commit and SHA-256, the check that the NVIDIA text record's counts are what it gives, and the check of the SHA-256s it gives for served files |
| `lc29_record.py` | The NVIDIA text record made again from where its runs are: each run's start, the served files' SHA-256s, the counts and the totals |
| `upstream.py` | The upstream check: a Pyodide with a fixed Python |

```sh
python3 -B -m unittest discover -s tools/release
```

The tests use a stand-in for GitHub. They cannot prove a real release, attestation or deploy.

## The NVIDIA text record

The record of runs of six or more words in the served files that match NVIDIA's documentation
(shared's LC-28 and LC-29) is four files in `release/nvidia-text/`, none of which holds a word:

| File | What |
|---|---|
| `<version>.json` | The record: what was measured, the copies and their files, the covering files, the decisions, the answers, the counts per served file and the totals. `runs_file` names the runs file by size and SHA-256 |
| `<version>.runs.json` | The listed runs, one per line, in the form the record's `runs_fields` gives |
| `<version>.listed.json` | Where each listed run is in the served files |
| `<version>.counted.json` | Where each counted run is, for `lc28_counts.py count` |

`lc28_counts.record()` reads the record with its runs, and stops when the runs file is not the one the
record names. The tree test checks that too. Each file stays under the tree test's 200,000 bytes. `lc29_record.py` works out from those
places, the version folder and the source archives where each run starts in its copy's source, and writes
the record again; `check` says whether the record is what it gives:

```sh
python3.12 -B tools/release/lc29_record.py write FOLDER SOURCES [--copy NEW=ORIGINAL]... [--measured FILE]
python3.12 -B tools/release/lc29_record.py check FOLDER SOURCES
python3 -B tools/release/lc28_counts.py count FOLDER
python3 -B tools/release/lc28_counts.py served FOLDER SOURCES --built
```

A new release measures its changed files first, and that is not done here: the measurement needs the
NVIDIA pages, which are NVIDIA's documentation and are not stored in this repository, and its working
files hold the matched words. It gives `--measured` places and hashes only. Finding the open NVIDIA file
that covers a run is also done outside: it needs NVIDIA's repositories. Runs that neither covers are
answered P, pending, until the owner decides them. `lc29_record.py --help` says the rest.

## Upstream check

`upstream.py` looks for a Pyodide release whose Python has the fixes that org task tracker issue 95
waits for. The runtime takes Python, bzip2 and zlib from Pyodide's built files. `upstream.yml` runs it
each Monday and opens or updates one issue, "Pyodide release with a fixed Python", when there is one.
Only the workflow's own issues count. The issue names every fixed Python line. A closed issue stays closed
until a line that no closed issue named is fixed, and nothing is reported once the runtime's own Python is fixed. GitHub turns off a scheduled
workflow after 60 days without activity in the repository, this one too.
`python3 -B tools/release/upstream.py check` prints what it finds and changes nothing.
