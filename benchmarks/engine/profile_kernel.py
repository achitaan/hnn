"""Sample native instructions on Linux/glibc without privileged perf counters.

Build the library with -g in addition to its usual optimization flags. Run
in a separate, single-threaded process because profil(3) owns ITIMER_PROF.
"""

from __future__ import annotations

import argparse
import ctypes as ct
from collections import Counter
import json
from pathlib import Path
import re
import subprocess
import time

import numpy as np

if __package__:
    from .bench import Trial, load
else:
    from bench import Trial, load


def text_section(library, func):
    """Find the runtime and link-time addresses of the library's .text."""
    symbols = subprocess.check_output(["nm", "-D", str(library)], text=True)
    offset = next(int(line.split()[0], 16) for line in symbols.splitlines()
                  if line.endswith(" run_event_driven_sim"))
    base = ct.cast(func, ct.c_void_p).value - offset
    sections = subprocess.check_output(["objdump", "-h", str(library)], text=True)
    text = next(line.split() for line in sections.splitlines() if line.split()[1:2] == [".text"])
    size, start = int(text[2], 16), int(text[3], 16)
    return base + start, start, (ct.c_uint16 * ((size + 1) // 2))()


def locations(library, start, bins):
    """Resolve inlined operations to both inner and outer source lines."""
    samples = {hex(start + i * 2): count for i, count in enumerate(bins) if count}
    if not samples:
        raise RuntimeError("No in-library samples. Increase --seconds.")
    output = subprocess.check_output(
        ["addr2line", "-a", "-p", "-C", "-f", "-i", "-e", str(library), *samples], text=True)
    inner, outer = Counter(), Counter()
    groups = re.split(r"(?m)^0x([a-fA-F0-9]+): ", output)[1:]
    for address, stack in zip(groups[::2], groups[1::2]):
        count = samples[hex(int(address, 16))]
        frames = re.findall(r" at (?:.*/)?([^/\n:]+\.cpp:\d+)", stack)
        inner[frames[0] if frames else "other"] += count
        outer[frames[-1] if frames else "other"] += count
    if len(outer) <= 1 and "other" in outer:
        raise RuntimeError("Missing native source lines. Rebuild with -g.")
    return dict(samples=sum(samples.values()), inner=dict(inner.most_common()), outer=dict(outer.most_common()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--seconds", type=float, default=3., help="CPU seconds per workload")
    args = parser.parse_args()
    if not 0 < args.seconds <= 60:
        parser.error("Use 0 < --seconds <= 60")
    func = load(args.library)
    address, start, bins = text_section(args.library, func)
    profil = ct.CDLL(None, use_errno=True).profil
    profil.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_size_t, ct.c_uint]
    rows = []
    for pattern, learning, n, k, activity, bursts in [
        ("sorted", False, 1024, 64, .125, 4), ("sorted", True, 1024, 64, .125, 4),
        ("shuffled", False, 512, 64, .75, 4), ("gapped", False, 512, 8, .25, 16),
        ("probes", False, 256, 8, .125, 16),
    ]:
        trial = Trial(n, k, activity, 0., bursts, pattern, learning, 1)
        trial.run(func)
        trial.check(learning)
        ct.memset(bins, 0, ct.sizeof(bins))
        calls = 0
        if profil(bins, ct.sizeof(bins), address, 65536):
            raise OSError(ct.get_errno(), "profil failed")
        try:
            begin = time.process_time()
            while time.process_time() - begin < args.seconds:
                if learning:
                    np.copyto(trial.weight, trial.initial)
                trial.run(func)
                calls += 1
        finally:
            profil(None, 0, 0, 0)
        rows.append(dict(pattern=pattern, learning=learning, neurons=n, fanout=k, activity=activity,
                         bursts=bursts, calls=calls, **locations(args.library, start, bins)))
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
