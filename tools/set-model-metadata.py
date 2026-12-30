#!/usr/bin/env python3

"""
Add settings used by ocrs to the metadata of an ONNX model.

ocrs reads these settings when it loads a model, so users of a custom model
don't have to specify them. Requires the `onnx` package.

Examples:

    tools/set-model-metadata.py recognition.onnx out.onnx --alphabet-file alphabet.txt
    tools/set-model-metadata.py detection.onnx out.onnx --detection-threshold 0.5
"""

from argparse import ArgumentParser, RawDescriptionHelpFormatter
import sys

import onnx

# These must match the field names in `ocrs/src/model.rs`.
ALPHABET_FIELD = "ocrs.alphabet"
DETECTION_THRESHOLD_FIELD = "ocrs.detection_threshold"


def set_field(model: onnx.ModelProto, name: str, value: str) -> None:
    """Set a metadata field, replacing any existing value."""
    for prop in model.metadata_props:
        if prop.key == name:
            prop.value = value
            return
    model.metadata_props.add(key=name, value=value)


def main() -> None:
    parser = ArgumentParser(
        description=__doc__, formatter_class=RawDescriptionHelpFormatter
    )
    parser.add_argument("input", help="Path to ONNX model")
    parser.add_argument("output", help="Path to write updated model to")
    alphabet_group = parser.add_mutually_exclusive_group()
    alphabet_group.add_argument(
        "--alphabet",
        help="Characters that a recognition model can produce, in the order of "
        "the model's output classes, excluding the CTC blank",
    )
    alphabet_group.add_argument(
        "--alphabet-file",
        metavar="PATH",
        help="UTF-8 file containing the alphabet. A trailing newline is ignored",
    )
    parser.add_argument(
        "--detection-threshold",
        type=float,
        help="Default threshold for a detection model, between 0 and 1",
    )
    args = parser.parse_args()

    alphabet = args.alphabet
    if args.alphabet_file:
        with open(args.alphabet_file, encoding="utf-8") as fp:
            alphabet = fp.read().removesuffix("\n")

    if alphabet is None and args.detection_threshold is None:
        parser.error("no settings specified")
    if alphabet == "":
        parser.error("alphabet is empty")

    model = onnx.load(args.input)

    if alphabet is not None:
        # The last dimension of the output is the number of classes. It is not
        # always recorded in the model.
        dims = model.graph.output[0].type.tensor_type.shape.dim
        n_classes = dims[-1].dim_value if dims else 0
        if n_classes and n_classes != len(alphabet) + 1:
            sys.exit(
                f"Model requires an alphabet with {n_classes - 1} characters, "
                f"but it has {len(alphabet)}"
            )
        set_field(model, ALPHABET_FIELD, alphabet)

    if args.detection_threshold is not None:
        if not 0 <= args.detection_threshold <= 1:
            parser.error("detection threshold must be between 0 and 1")
        set_field(model, DETECTION_THRESHOLD_FIELD, str(args.detection_threshold))

    onnx.save(model, args.output)


if __name__ == "__main__":
    main()
