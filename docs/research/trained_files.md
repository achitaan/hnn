# Trained files that are not in the repository, and how to make them again

Raised brains and their parts are kept out of git: an ear alone is about 120 MB, above GitHub's limit of 100 MB for one file, and all of them together are about 3 GB. Everything is raised from a seed, so it can be made again. Only `checkpoints/` holds a trained brain.

Tuning uses seeds 1-4 and reports use 1001-1008. Times are for one core, with up to four jobs side by side (three for a whole mind, two or three for ears).

| What | Size for each seed | How to make it | Time | Where it goes |
|---|---|---|---|---|
| Whole minds with every skill | about 23 MB | `python3 -m neurogenesis.mind.benchmark --dir <dir>` | 15 minutes, half an hour on a new machine | `<dir>/minds/<seed>-all.*` |
| Taught listener for everyday wordings | 2 MB | trained by `mind.benchmark` and loaded by `mind.free_talk_benchmark` | 3 to 4 minutes | `<dir>/minds/<seed>-all.mind.npz` |
| Practised choosers of help | small | `benchmarks.choosing_benchmark`, `benchmarks.goal_benchmark` | minutes | `<dir>/choosing/`, `<dir>/goal-choosing/` |
| Circuits that tell stories | 1 MB | `speaking.fuller_benchmark --dir <dir>` | 2 minutes | `<dir>/telling/` |
| Word order (sentence circuit) | 3 MB | `python3 -m neurogenesis.language.size_benchmark --sizes 1 --heard 100000 --dir <dir>` | 20 to 25 minutes | `<dir>/order-<seed>-x1-100000.npz` |
| Ears | 94 to 129 MB | `hearing.benchmark`, `hearing.whole_benchmark` | 35 to 60 minutes and up to 4.3 GB of memory | `<speech folder>/ears/ear_<seed>.npz` |
| Sight for photos, and its talker | 22 MB and 2 MB | `photos.benchmark`, `photos.talking_benchmark` | 70 to 80 minutes | the folder given to the benchmark |
| Readers for the library | small; lessons 17 to 28 MB | `library.benchmark` | over an hour of reading the first time | `<dir>/readers/`, `~/.cache/neurogenesis/library/` |

`python3 -m neurogenesis.<name> --help` lists the options. Files saved by older code may not load: ears from before the six groups, listeners from before PR 60 and readers from before the second reader need to be made again. A brain in the wrong folder is not found, and a new one is raised without a word.
