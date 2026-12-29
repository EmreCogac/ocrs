#!/usr/bin/env python3

"""
Measure OCR accuracy and speed on a set of images with known text.

Two sources of ground truth are supported:

- A directory of images, each with an `{image_name}.expected.txt` file. This is
  the same layout that `test-e2e.py` uses.
- A directory of images from the HierText dataset [1], plus the JSONL (or
  gzipped JSONL) file containing the annotations, passed via `--hiertext`.

Reported metrics:

- Word precision, recall and F1. Words are compared as an unordered collection,
  so these metrics do not depend on reading order. They are aggregated over all
  images. Matching is exact, including case and punctuation.
- Character Error Rate (CER). This is the edit distance between the actual and
  expected text, divided by the length of the expected text. It does depend on
  reading order, so it is not reported for HierText, which does not specify one.
- Time per image. This includes process startup and model loading.

To compare against another OCR tool, use `--command` to specify a command that
prints the recognized text. For example:

    tools/benchmark.py images/ --command "tesseract {image} -"

[1] https://github.com/google-research-datasets/hiertext. The annotations are
    licensed under CC-BY-SA 4.0.
"""

from argparse import ArgumentParser, Namespace, RawDescriptionHelpFormatter
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import gzip
import json
import os
import shlex
from subprocess import run
import sys
import time
from typing import Iterator, Optional

IMAGE_EXTS = (".jpeg", ".jpg", ".png", ".webp")

DEFAULT_COMMAND = "target/release/ocrs {image}"


@dataclass
class TestCase:
    name: str
    image_path: str

    words: list[str]
    """Words that should be found in the image."""

    ignored_words: list[str]
    """
    Words which are not counted as errors if found, but aren't required either.
    """

    text: Optional[str]
    """Expected text in reading order, or None if the order is unknown."""


@dataclass
class Result:
    name: str
    matched: int
    predicted: int
    expected: int
    char_errors: Optional[int]
    char_count: int
    seconds: float


def load_text_cases(image_dir: str) -> Iterator[TestCase]:
    """Load test cases which have an `{image_name}.expected.txt` file."""
    for fname in sorted(os.listdir(image_dir)):
        basename, ext = os.path.splitext(fname)
        expected_path = os.path.join(image_dir, f"{basename}.expected.txt")
        if ext.lower() not in IMAGE_EXTS or not os.path.exists(expected_path):
            continue
        with open(expected_path, encoding="utf-8") as fp:
            text = fp.read()
        yield TestCase(
            name=fname,
            image_path=os.path.join(image_dir, fname),
            words=text.split(),
            ignored_words=[],
            text=text,
        )


def load_hiertext_cases(image_dir: str, gt_path: str) -> Iterator[TestCase]:
    """
    Load test cases from the HierText dataset.

    Annotations for images that don't exist in `image_dir` are skipped, so this
    can be used with a subset of the dataset.
    """
    open_file = gzip.open if gt_path.endswith(".gz") else open
    with open_file(gt_path, "rt", encoding="utf-8") as fp:
        # The files have a "jsonl" extension, but contain a single JSON object.
        annotations = json.load(fp)["annotations"]

    for item in sorted(annotations, key=lambda item: item["image_id"]):
        fname = item["image_id"] + ".jpg"
        image_path = os.path.join(image_dir, fname)
        if not os.path.exists(image_path):
            continue

        words = []
        ignored_words = []
        for para in item["paragraphs"]:
            for line in para["lines"]:
                for word in line["words"]:
                    # Entries can contain spaces, whereas predicted text is
                    # split on whitespace.
                    parts = word["text"].split()
                    if para["legible"] and line["legible"] and word["legible"]:
                        words += parts
                    else:
                        ignored_words += parts
        yield TestCase(
            name=fname,
            image_path=image_path,
            words=words,
            ignored_words=ignored_words,
            text=None,
        )


def count_matches(
    actual: list[str], expected: list[str], ignored: list[str]
) -> tuple[int, int]:
    """
    Compare words, ignoring order.

    Returns a tuple of `(matched, predicted)` where `matched` is the number of
    words in both `actual` and `expected`, and `predicted` is the number of
    words in `actual`, excluding those that match `ignored`.
    """
    actual_counts = Counter(actual)
    matches = actual_counts & Counter(expected)
    unmatched = actual_counts - matches
    unmatched -= Counter(ignored)
    return matches.total(), matches.total() + unmatched.total()


def edit_distance(a: str, b: str) -> int:
    """Return the Levenshtein distance between two strings."""
    prev = list(range(len(b) + 1))
    for i, char_a in enumerate(a, 1):
        row = [i]
        for j, char_b in enumerate(b, 1):
            row.append(
                min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + (char_a != char_b))
            )
        prev = row
    return prev[-1]


def run_case(case: TestCase, command: str) -> Result:
    # Split before substituting the path, so that paths may contain spaces.
    args = [arg.replace("{image}", case.image_path) for arg in shlex.split(command)]

    start = time.perf_counter()
    output = run(args, check=True, capture_output=True, encoding="utf-8").stdout
    seconds = time.perf_counter() - start

    actual_words = output.split()
    matched, predicted = count_matches(actual_words, case.words, case.ignored_words)

    char_errors = None
    char_count = 0
    if case.text is not None:
        # Normalize whitespace, so only the order of words matters.
        expected_text = " ".join(case.words)
        char_errors = edit_distance(" ".join(actual_words), expected_text)
        char_count = len(expected_text)

    return Result(
        name=case.name,
        matched=matched,
        predicted=predicted,
        expected=len(case.words),
        char_errors=char_errors,
        char_count=char_count,
        seconds=seconds,
    )


def summarize(results: list[Result]) -> dict[str, float]:
    matched = sum(r.matched for r in results)
    predicted = sum(r.predicted for r in results)
    expected = sum(r.expected for r in results)

    summary = {
        "images": len(results),
        "words": expected,
        "precision": matched / predicted if predicted else 0.0,
        "recall": matched / expected if expected else 0.0,
        "f1": 2 * matched / (predicted + expected) if predicted + expected else 0.0,
    }
    char_count = sum(r.char_count for r in results)
    if char_count:
        summary["cer"] = sum(r.char_errors or 0 for r in results) / char_count
    summary["mean_seconds"] = sum(r.seconds for r in results) / len(results)
    return summary


def parse_args() -> Namespace:
    parser = ArgumentParser(
        description=__doc__, formatter_class=RawDescriptionHelpFormatter
    )
    parser.add_argument("dir", help="Directory containing test images")
    parser.add_argument(
        "--hiertext", metavar="PATH", help="HierText annotations (.jsonl or .jsonl.gz)"
    )
    parser.add_argument(
        "--command",
        default=DEFAULT_COMMAND,
        help="Command to run. {image} is replaced by the image path. "
        "(default: '%(default)s')",
    )
    parser.add_argument(
        "--limit", type=int, metavar="N", help="Only test the first N images"
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        metavar="N",
        help="Number of images to process at once. Values above 1 are faster, "
        "but make the reported times unreliable. (default: %(default)s)",
    )
    parser.add_argument(
        "--json", metavar="PATH", help="Write per-image results to a JSON file"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.command == DEFAULT_COMMAND:
        run(["cargo", "build", "--release", "-p", "ocrs-cli"], check=True)

    if args.hiertext:
        cases = list(load_hiertext_cases(args.dir, args.hiertext))
    else:
        cases = list(load_text_cases(args.dir))
    cases = cases[: args.limit]
    if not cases:
        sys.exit(f"No images with expected text found in {args.dir}")

    results = []
    with ThreadPoolExecutor(args.jobs) as executor:
        for result in executor.map(lambda case: run_case(case, args.command), cases):
            results.append(result)
            print(f"[{len(results)}/{len(cases)}] {result.name}", file=sys.stderr)

    summary = summarize(results)
    for name, value in summary.items():
        formatted = f"{value:.4f}" if isinstance(value, float) else value
        print(f"{name:>12}: {formatted}")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as fp:
            json.dump(
                {"summary": summary, "results": [asdict(r) for r in results]},
                fp,
                indent=2,
            )


if __name__ == "__main__":
    main()
