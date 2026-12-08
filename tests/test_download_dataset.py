"""Regression tests for archive validation before replacement.

AI attribution: OpenAI Codex wrote these tests.
"""

import hashlib
from io import BytesIO
from zipfile import ZipFile

import pytest

from data import download_dataset


def test_small_buffered_zip_is_verified_after_close(tmp_path, monkeypatch) -> None:
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        archive.writestr("fixture.csv", "URL,label\nexample.test,1\n")
    payload = buffer.getvalue()
    monkeypatch.setattr(download_dataset, "urlopen", lambda *_args, **_kwargs: BytesIO(payload))

    path = download_dataset.download(tmp_path, expected_sha256=hashlib.sha256(payload).hexdigest())

    assert path.read_bytes() == payload
    with pytest.raises(ValueError, match="SHA-256"):
        download_dataset.download(tmp_path, force=True, expected_sha256="0" * 64)
    assert path.read_bytes() == payload
    assert list(tmp_path.iterdir()) == [path]
