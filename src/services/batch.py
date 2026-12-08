"""Bounded CSV batch processing with spreadsheet-safe export.

AI attribution: this module was generated with OpenAI Codex assistance and must
be reviewed and understood by the submitting student before submission.
"""

from __future__ import annotations

import csv
from collections.abc import Mapping
from io import StringIO
from typing import BinaryIO

from .contracts import (
    BatchAnalysisResult,
    BatchInputError,
    BatchRow,
    BatchSummary,
    LinkLensServiceError,
)
from .prediction import PredictionService

_DANGEROUS_SPREADSHEET_PREFIXES = ("=", "+", "-", "@")
_CSV_FIELD_LIMIT = csv.field_size_limit()


def safe_spreadsheet_cell(value: object) -> str:
    """Neutralize CSV formula injection while preserving visible input text."""

    text = "" if value is None else str(value)
    if text.lstrip().startswith(_DANGEROUS_SPREADSHEET_PREFIXES):
        return f"'{text}"
    return text


class BatchProcessor:
    """Apply a :class:`PredictionService` to a bounded, in-memory CSV upload."""

    def __init__(
        self,
        service: PredictionService,
        *,
        max_bytes: int = 2_000_000,
        max_rows: int = 10_000,
        accepted_columns: tuple[str, ...] = ("url", "uri", "link"),
    ) -> None:
        self._service = service
        self.max_bytes = max_bytes
        self.max_rows = max_rows
        self._accepted_columns = tuple(name.casefold() for name in accepted_columns)

    def analyze_csv(
        self, source: bytes | bytearray | BinaryIO, *, model_name: str | None = None
    ) -> BatchAnalysisResult:
        """Validate a CSV first, then analyze every row without partial overflow."""

        payload = self._read_bounded(source)
        try:
            text = payload.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise BatchInputError("CSV must use UTF-8 encoding.") from exc
        reader = csv.DictReader(StringIO(text, newline=""), strict=True)
        try:
            if not reader.fieldnames:
                raise BatchInputError("CSV must include a header row.")
            column = self._find_url_column(reader.fieldnames)
            records = list(reader)
        except csv.Error as exc:
            raise BatchInputError(
                "CSV could not be parsed. Check that quotes are balanced and keep "
                f"each field under {_CSV_FIELD_LIMIT:,} characters."
            ) from exc
        if len(records) > self.max_rows:
            raise BatchInputError(f"CSV exceeds the {self.max_rows:,}-row limit.")
        if not records:
            raise BatchInputError("CSV contains no data rows.")

        rows: list[BatchRow] = []
        for index, record in enumerate(records, start=2):
            raw_url = record.get(column) or ""
            try:
                prediction = self._service.scan(raw_url, model_name)
                rows.append(
                    BatchRow(
                        row_number=index,
                        url=raw_url,
                        classification=prediction.predicted_label,
                        phishing_score=prediction.phishing_score,
                        risk_category=prediction.risk_category,
                        model_name=prediction.model_name,
                        latency_ms=prediction.latency_ms,
                    )
                )
            except LinkLensServiceError as exc:
                rows.append(
                    BatchRow(
                        row_number=index,
                        url=raw_url,
                        classification=None,
                        phishing_score=None,
                        risk_category=None,
                        model_name=model_name,
                        latency_ms=None,
                        error=str(exc),
                    )
                )
        analyzed = [row for row in rows if row.error is None]
        phishing = sum(row.classification == "phishing" for row in analyzed)
        summary = BatchSummary(
            total_rows=len(rows),
            analyzed_rows=len(analyzed),
            invalid_rows=len(rows) - len(analyzed),
            phishing_rows=phishing,
            legitimate_rows=len(analyzed) - phishing,
        )
        return BatchAnalysisResult(tuple(rows), summary)

    def to_safe_csv(self, result: BatchAnalysisResult) -> bytes:
        """Serialize results with every text cell protected from formulas."""

        output = StringIO(newline="")
        fieldnames = [
            "row_number",
            "url",
            "classification",
            "phishing_score",
            "risk_category",
            "model_name",
            "latency_ms",
            "error",
        ]
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        for row in result.rows:
            values: Mapping[str, object] = row.as_dict()
            writer.writerow({key: safe_spreadsheet_cell(values.get(key, "")) for key in fieldnames})
        return output.getvalue().encode("utf-8")

    def _read_bounded(self, source: bytes | bytearray | BinaryIO) -> bytes:
        if isinstance(source, (bytes, bytearray)):
            payload = bytes(source)
        else:
            payload = source.read(self.max_bytes + 1)
        if len(payload) > self.max_bytes:
            raise BatchInputError(
                f"CSV exceeds the {self.max_bytes / 1_000_000:g} MB upload limit."
            )
        if not payload:
            raise BatchInputError("CSV file is empty.")
        return payload

    def _find_url_column(self, fieldnames: list[str]) -> str:
        for original in fieldnames:
            if original.strip().casefold() in self._accepted_columns:
                return original
        accepted = ", ".join(self._accepted_columns)
        raise BatchInputError(f"CSV needs a URL column (accepted names: {accepted}).")
