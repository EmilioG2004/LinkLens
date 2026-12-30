"""Build the fixed offline NoCloud ISO for a disposable ARM64 boot.

AI attribution: OpenAI Codex assisted with the builder and seed configuration.
"""

from __future__ import annotations

import argparse
import hashlib
import time
from contextlib import closing
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

SEED = Path(__file__).with_name("seed")
# Linux reads the exact lowercase NoCloud names via Rock Ridge.
FILES = {
    "meta-data": "/METADATA.;1",
    "network-config": "/NETWORK.;1",
    "user-data": "/USERDATA.;1",
}


def build_iso() -> bytes:
    """Materialize only the three repository inputs, never arbitrary adjacent files."""
    from pycdlib import PyCdlib, dates, headervd, pycdlib

    # pycdlib 1.23.0 writes local wall time into both the volume and directory
    # records. Give only those modules a fixed UTC clock during this CLI build.
    clock = SimpleNamespace(time=lambda: 1704067200, localtime=time.gmtime, strftime=time.strftime)
    image = BytesIO()
    with (
        patch.object(headervd, "time", clock),
        patch.object(pycdlib, "time", clock),
        patch.object(dates, "time", clock),
        closing(PyCdlib()) as iso,
    ):
        iso.new(vol_ident="CIDATA", rock_ridge="1.09")
        for name, path in FILES.items():
            source = SEED / name
            if source.is_symlink() or not source.is_file():
                raise ValueError(f"Expected a regular seed file for {name}")
            content = source.read_bytes()
            iso.add_fp(BytesIO(content), len(content), iso_path=path, rr_name=name)
        iso.write_fp(image)
    return image.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output", type=Path, required=True, help="New ISO in an existing directory"
    )
    output = parser.parse_args().output
    try:
        image = build_iso()
        with output.open("xb") as stream:
            stream.write(image)
    except ImportError:
        parser.error("Install deploy/kvm/requirements-seed.txt before building")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"{hashlib.sha256(image).hexdigest()}  {output}")


if __name__ == "__main__":
    main()
