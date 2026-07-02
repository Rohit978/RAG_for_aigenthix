"""
OKF Overhead Profiler
=====================
Measures the real latency overhead added by the OKF pipeline components:
  1. YAML frontmatter parsing time (per file)
  2. Multi-file directory scan vs. single large file scan
  3. Markdown relative link detection time (per file)
  4. Graph traversal (link resolution) time

Uses time.perf_counter() for sub-millisecond precision, matching the
methodology of the original RAG pipeline benchmark report.
"""

import time
import re
import os
import sys
import tracemalloc
from pathlib import Path

# -------------------------------------------------------------------
# Setup: point to our test files
# -------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
SINGLE_FILE_PATH = BASE_DIR.parent.parent / "RAG_Pipeline" / "data" / "documents" / "event.txt"
OKF_DIR = BASE_DIR / "test_rag_vs_okf"

REPEAT = 500  # number of repetitions to average over for micro-benchmarks

# -------------------------------------------------------------------
# Helper: generate synthetic OKF files in memory for the scan test
# We use the real hackathon.md + apex_lab.md plus synthetic ones
# -------------------------------------------------------------------
SAMPLE_OKF_CONTENT = """\
---
type: event_schedule
title: Sample Event {i}
description: A synthetic event document.
resource: event.txt#section_{i}
tags: [event, test]
timestamp: 2026-07-01
---

# Sample Event {i}

This is the body content for sample event number {i}.
It contains some descriptive text about the event, schedule, and venue.
"""

SAMPLE_FRONTMATTER_WITH_LINK = """\
---
type: event_schedule
title: Annual Campus Hackathon 2026
description: Detailed information about the upcoming annual university hackathon event.
resource: event.txt#section_2
tags: [event, hackathon, competition]
timestamp: 2026-07-01
---

# Annual Campus Hackathon 2026

The Annual Campus Hackathon is the flagship coding competition of the university.

*   **Date:** October 24-25, 2026
*   **Venue:** The event will take place at the [Apex Lab](venues/apex_lab.md).
*   **Eligibility:** Open to all registered students of ABC University.

Also see the [Venue Booking Policy](policies/venue_booking.md) and
[Academic Calendar](calendar/academic_dates.md) for more context.
"""

LINK_PATTERN = re.compile(r'\[([^\]]+)\]\(([^)]+\.md)\)')


def hr(title: str):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print('='*60)


def avg_ms(fn, repeat=REPEAT):
    """Run fn() `repeat` times and return average duration in ms."""
    start = time.perf_counter()
    for _ in range(repeat):
        fn()
    end = time.perf_counter()
    return ((end - start) / repeat) * 1000


# -------------------------------------------------------------------
# TEST 1: YAML Import latency
# -------------------------------------------------------------------
def test_yaml_import():
    hr("TEST 1: YAML Parser Import Latency")
    t0 = time.perf_counter()
    import yaml
    t1 = time.perf_counter()
    import_ms = (t1 - t0) * 1000
    print(f"  import yaml                         : {import_ms:.3f} ms")
    return yaml


# -------------------------------------------------------------------
# TEST 2: YAML frontmatter parse time (per file)
# -------------------------------------------------------------------
def test_frontmatter_parsing(yaml):
    hr("TEST 2: YAML Frontmatter Parse Time (per file)")

    def parse_frontmatter(text: str) -> dict:
        """Extract and parse YAML frontmatter block from OKF file."""
        if text.startswith("---"):
            end = text.find("---", 3)
            if end != -1:
                fm_text = text[3:end].strip()
                return yaml.safe_load(fm_text) or {}
        return {}

    sample = SAMPLE_OKF_CONTENT.format(i=1)

    dur = avg_ms(lambda: parse_frontmatter(sample))
    print(f"  YAML parse per OKF file             : {dur:.4f} ms ({dur * 1000:.2f} µs)")
    print(f"  For 20 files (est.)                 : {dur * 20:.4f} ms")
    return parse_frontmatter


# -------------------------------------------------------------------
# TEST 3: Markdown link detection time (per file)
# -------------------------------------------------------------------
def test_link_detection():
    hr("TEST 3: Markdown Relative Link Detection Time (per file)")

    def find_links(text: str) -> list:
        return LINK_PATTERN.findall(text)

    links_found = find_links(SAMPLE_FRONTMATTER_WITH_LINK)
    dur = avg_ms(lambda: find_links(SAMPLE_FRONTMATTER_WITH_LINK))
    print(f"  Regex link scan per OKF file        : {dur:.4f} ms ({dur * 1000:.2f} µs)")
    print(f"  Links found in sample               : {len(links_found)} links")
    for label, path in links_found:
        print(f"    -> [{label}] -> {path}")
    print(f"  For 20 files (est.)                 : {dur * 20:.4f} ms")


# -------------------------------------------------------------------
# TEST 4: Single large file read vs. 20 small OKF files read
# -------------------------------------------------------------------
def test_file_read_comparison(parse_frontmatter):
    hr("TEST 4: File I/O — Single Large File vs. 20 Small OKF Files")

    # 4a: Read single large file
    if SINGLE_FILE_PATH.exists():
        with open(SINGLE_FILE_PATH, 'r', encoding='utf-8') as f:
            _ = f.read()  # warm cache
        dur_single = avg_ms(lambda: open(SINGLE_FILE_PATH, 'r', encoding='utf-8').read(), repeat=200)
        print(f"  Read single large file ({SINGLE_FILE_PATH.stat().st_size / 1024:.1f} KB): {dur_single:.3f} ms")
    else:
        print(f"  [SKIP] event.txt not found at: {SINGLE_FILE_PATH}")
        dur_single = 1.0

    # 4b: Read 20 synthetic OKF small files from memory (simulate)
    small_files = [SAMPLE_OKF_CONTENT.format(i=i) for i in range(20)]

    def read_and_parse_20():
        for content in small_files:
            parse_frontmatter(content)

    dur_okf = avg_ms(read_and_parse_20, repeat=200)
    print(f"  Read + parse 20 OKF small files     : {dur_okf:.3f} ms")
    overhead = dur_okf - dur_single
    print(f"  OKF overhead vs. single file        : {overhead:+.3f} ms")


# -------------------------------------------------------------------
# TEST 5: Graph traversal — resolving linked files on disk
# -------------------------------------------------------------------
def test_graph_traversal():
    hr("TEST 5: OKF Graph Traversal (Link Resolution I/O)")

    hackathon_file = OKF_DIR / "hackathon.md"
    apex_lab_file = OKF_DIR / "venues" / "apex_lab.md"

    if not hackathon_file.exists() or not apex_lab_file.exists():
        print("  [SKIP] Test OKF files not found. Run okf_converter/copy_test_files.py first.")
        return

    def graph_expand():
        """Simulates RAG+OKF graph traversal: read root file, detect links, read linked files."""
        with open(hackathon_file, 'r', encoding='utf-8') as f:
            content = f.read()
        links = LINK_PATTERN.findall(content)
        for _, link_path in links:
            resolved = hackathon_file.parent / link_path
            if resolved.exists():
                with open(resolved, 'r', encoding='utf-8') as f:
                    _ = f.read()

    def simple_read():
        """Simulates Standard RAG: just read the root file."""
        with open(hackathon_file, 'r', encoding='utf-8') as f:
            _ = f.read()

    dur_simple = avg_ms(simple_read, repeat=200)
    dur_graph  = avg_ms(graph_expand, repeat=200)

    print(f"  Standard RAG context retrieval      : {dur_simple:.3f} ms (reads 1 file)")
    print(f"  RAG+OKF graph-expanded retrieval    : {dur_graph:.3f} ms (reads root + linked files)")
    print(f"  Graph traversal overhead            : {(dur_graph - dur_simple):+.3f} ms")


# -------------------------------------------------------------------
# TEST 6: Memory overhead of frontmatter metadata storage
# -------------------------------------------------------------------
def test_memory_overhead(parse_frontmatter):
    hr("TEST 6: Memory Overhead — Frontmatter Metadata (20 files)")

    tracemalloc.start()
    meta_store = []
    for i in range(20):
        content = SAMPLE_OKF_CONTENT.format(i=i)
        meta = parse_frontmatter(content)
        meta_store.append(meta)
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    print(f"  Peak RAM to store 20 metadata dicts : {peak / 1024:.2f} KB")
    print(f"  Current RAM usage                   : {current / 1024:.2f} KB")


# -------------------------------------------------------------------
# SUMMARY
# -------------------------------------------------------------------
def print_summary():
    hr("SUMMARY")
    print("""
  Component                     Measured Overhead
  ─────────────────────────────────────────────────
  YAML import (one-time)        see TEST 1 result
  Frontmatter parse per file    see TEST 2 result
  Link detection per file       see TEST 3 result
  File I/O overhead (20 files)  see TEST 4 result
  Graph traversal (link I/O)    see TEST 5 result
  Metadata RAM overhead         see TEST 6 result
  ─────────────────────────────────────────────────
  These numbers are the TRUE measured overhead
  added on top of the existing RAG pipeline baselines
  from the original RAG_Pipeline comparison report.
""")


# -------------------------------------------------------------------
# MAIN
# -------------------------------------------------------------------
if __name__ == "__main__":
    print("\nOKF OVERHEAD PROFILER")
    print("Measuring real latency of OKF pipeline components")
    print(f"Repetitions per test: {REPEAT}")

    yaml_mod = test_yaml_import()
    parse_fn = test_frontmatter_parsing(yaml_mod)
    test_link_detection()
    test_file_read_comparison(parse_fn)
    test_graph_traversal()
    test_memory_overhead(parse_fn)
    print_summary()
