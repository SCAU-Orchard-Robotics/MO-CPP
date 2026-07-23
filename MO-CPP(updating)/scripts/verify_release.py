from __future__ import annotations

import argparse
import codecs
import csv
import hashlib
import importlib.metadata as metadata
import ipaddress
import json
import lzma
import math
import os
import platform
import re
import shutil
import stat
import struct
import tempfile
import warnings
import zipfile
import zlib
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath, PureWindowsPath
from urllib.parse import urlsplit


ManifestInput = Path | str | Sequence[str]

CSV_FLOAT_TOLERANCE = 1e-6
GOLDEN_RESULTS_NAME = "golden_results.json"
REFERENCE_OUTPUTS_NAME = "reference_outputs.json"
CSV_FIELD_TYPES = {"string", "integer", "float"}

CANONICAL_PLATFORM = "Windows"
CANONICAL_WINDOWS_RELEASES = {"10", "11"}
CANONICAL_PYTHON = "3.12.5"
CANONICAL_PACKAGES = {
    "matplotlib": "3.9.2",
    "numpy": "2.1.2",
    "Pillow": "10.4.0",
    "pytest": "9.0.1",
}

ZIP_MAX_MEMBERS = 256
ZIP_MAX_MEMBER_UNCOMPRESSED_BYTES = 20 * 1024 * 1024
ZIP_MAX_TOTAL_UNCOMPRESSED_BYTES = 100 * 1024 * 1024
ZIP_MAX_COMPRESSION_RATIO = 200
# Allow bounded ZIP framing over the 100 MiB reviewed-content ceiling.
ZIP_MAX_ARCHIVE_BYTES = ZIP_MAX_TOTAL_UNCOMPRESSED_BYTES + 1024 * 1024
ZIP_MAX_CENTRAL_DIRECTORY_BYTES = 2 * 1024 * 1024
ZIP_EOCD_MIN_BYTES = 22
ZIP64_LOCATOR_BYTES = 20
ZIP_EOCD_TAIL_BYTES = ZIP_EOCD_MIN_BYTES + 0xFFFF + ZIP64_LOCATOR_BYTES
ZIP_EOCD_SIGNATURE = b"PK" + bytes((5, 6))
ZIP64_LOCATOR_SIGNATURE = b"PK" + bytes((6, 7))
ZIP_CENTRAL_DIRECTORY_SIGNATURE = b"PK" + bytes((1, 2))
ZIP_CENTRAL_DIRECTORY_FIXED_BYTES = 46
ZIP_PROCESSING_ERRORS = (
    OSError,
    RuntimeError,
    EOFError,
    zipfile.BadZipFile,
    zipfile.LargeZipFile,
    lzma.LZMAError,
    zlib.error,
)
RESERVED_HOST_SUFFIXES = {
    "corp",
    "example",
    "home.arpa",
    "internal",
    "invalid",
    "local",
    "localhost",
    "onion",
    "test",
}

FORBIDDEN_DIRECTORIES = {
    ".git",
    ".cache",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "__pycache__",
    "cache",
}
COMPILED_SUFFIXES = {
    ".a",
    ".class",
    ".com",
    ".dll",
    ".dylib",
    ".exe",
    ".jar",
    ".lib",
    ".node",
    ".o",
    ".obj",
    ".pyd",
    ".pyc",
    ".pyo",
    ".scr",
    ".so",
    ".wasm",
    ".whl",
}
TEMPORARY_SUFFIXES = {".bak", ".orig", ".rej", ".swo", ".swp", ".temp", ".tmp"}
POINT_CLOUD_SUFFIXES = {".las", ".laz", ".pcd", ".ply"}
DOCUMENT_SUFFIXES = {".doc", ".docx", ".pdf", ".ppt", ".pptx", ".xls", ".xlsx"}

PRIVATE_KEY_RE = re.compile(
    r"-{5}BEGIN[ \t]+[A-Z0-9 ]*PRIVATE\s+KEY-{5}", re.IGNORECASE
)
EMAIL_RE = re.compile(
    r"(?<![A-Z0-9._%+-])[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}(?![A-Z0-9._%+-])",
    re.IGNORECASE,
)
WINDOWS_ABSOLUTE_PATH_RE = re.compile(
    r"(?<![A-Z0-9])[A-Z]:[\\/]+[^\s\"'<>]+", re.IGNORECASE
)
UNC_PATH_RE = re.compile(
    r"(?<![\\/])(?:\\\\|//)[A-Z0-9._-]+[\\/]+[^\s\"'<>]+",
    re.IGNORECASE,
)
POSIX_ABSOLUTE_PATH_RE = re.compile(
    r"(?<![A-Z0-9:/\\])/(?!/)[A-Z0-9._~-]+(?:/[A-Z0-9._~-]+)*",
    re.IGNORECASE,
)
USER_HOME_PATH_RE = re.compile(
    r"/(?:" + "home" + r"|" + "users" + r")/", re.IGNORECASE
)
PARENT_TRAVERSAL_RE = re.compile(
    r"(?<![A-Z0-9.])\.\.[\\/]|[\\/]\.\.[\\/]", re.IGNORECASE
)
COORDINATE_LABEL_RE = re.compile(
    r"\b(?:" + "lati" + r"tude|" + "longi" + r"tude)\b",
    re.IGNORECASE,
)
COORDINATE_LABEL_DESCRIPTION = "lati" + "tude/" + "longi" + "tude label"
URL_RE = re.compile(
    r"\b(?P<scheme>[A-Z][A-Z0-9+.-]*):(?P<body>[^\s<>\"']+)", re.IGNORECASE
)
PYTHON_IDENTIFIER_RE = re.compile(r"[A-Z_][A-Z0-9_]*", re.IGNORECASE)
PYTHON_SLICE_BODY_RE = re.compile(
    r"(?:[A-Z_][A-Z0-9_]*)?(?:,|\])", re.IGNORECASE
)
PYTHON_FORMAT_FIELD_RE = re.compile(
    r"[A-Z_][A-Z0-9_]*(?:\.[A-Z_][A-Z0-9_]*)*", re.IGNORECASE
)
PYTHON_FORMAT_BODY_RE = re.compile(r"(?:\.\d+%|0\d+x)}(?:[,.)\]]*)", re.IGNORECASE)
PYTHON_RAW_STRING_PREFIX_RE = re.compile(
    r"(?:^|[^A-Z0-9_])r(?P<quote>['\"])[^'\"]*$", re.IGNORECASE
)
PYTHON_ENV_PATH = "/" + "usr" + "/" + "bin" + "/" + "env"
PYTHON_ENV_SHEBANG_RE = re.compile(
    r"\A#!"
    + re.escape(PYTHON_ENV_PATH)
    + r"[ \t]+(?:-S[ \t]+)?python(?:3(?:\.\d+)?)?(?=[ \t\r\n]|$)"
)
TOKEN_PREFIXES = (
    "".join(("s", "k", "-")),
    "".join(("g", "h", "p", "_")),
    "".join(("github", "_pat", "_")),
    "".join(("A", "K", "I", "A")),
    "".join(("x", "o", "x", "b", "-")),
    "".join(("x", "o", "x", "p", "-")),
    "".join(("x", "o", "x", "a", "-")),
    "".join(("x", "o", "x", "r", "-")),
    "".join(("A", "I", "z", "a")),
)
TOKEN_RE = re.compile(
    r"(?:" + "|".join(re.escape(prefix) for prefix in TOKEN_PREFIXES) + r")[A-Za-z0-9_-]{8,}"
)
WINDOWS_RESERVED_NAMES = {
    "AUX",
    "CON",
    "NUL",
    "PRN",
    *(f"COM{number}" for number in range(1, 10)),
    *(f"LPT{number}" for number in range(1, 10)),
}
WINDOWS_INVALID_COMPONENT_CHARACTERS = frozenset('<>:"|?*')


def _ascii_control_reason(value: str) -> str | None:
    for character in value:
        codepoint = ord(character)
        if codepoint < 0x20 or codepoint == 0x7F:
            return f"ASCII control character 0x{codepoint:02x}"
    return None


def _windows_unsafe_path_reason(path: str) -> str | None:
    control_reason = _ascii_control_reason(path)
    if control_reason is not None:
        return control_reason
    for component in path.replace("\\", "/").split("/"):
        if component in ("", ".", ".."):
            continue
        if component.endswith((".", " ")):
            return f"component has a trailing dot or space: {component!r}"
        invalid = WINDOWS_INVALID_COMPONENT_CHARACTERS.intersection(component)
        if invalid:
            return f"component contains invalid character or ADS colon: {component!r}"
        device_stem = component.split(".", 1)[0].rstrip(". ").upper()
        if device_stem in WINDOWS_RESERVED_NAMES:
            return f"component uses a reserved device name: {component!r}"
    return None


def _normalize_manifest_entry(raw_entry: str) -> str:
    if not raw_entry:
        raise ValueError("manifest entries must not be blank")
    control_reason = _ascii_control_reason(raw_entry)
    if control_reason is not None:
        raise ValueError(
            f"Windows-unsafe manifest entry {raw_entry!r}: {control_reason}"
        )
    if not raw_entry.strip():
        raise ValueError("manifest entries must not be blank")
    if raw_entry != raw_entry.strip():
        raise ValueError(
            f"Windows-unsafe manifest entry has surrounding whitespace: {raw_entry!r}"
        )
    entry = raw_entry

    forward = entry.replace("\\", "/")
    windows_path = PureWindowsPath(entry)
    if forward.startswith("/") or windows_path.is_absolute() or windows_path.drive:
        raise ValueError(f"manifest entry must be relative: {entry!r}")

    raw_parts = forward.split("/")
    if ".." in raw_parts:
        raise ValueError(f"manifest entry contains parent traversal: {entry!r}")
    windows_unsafe_reason = _windows_unsafe_path_reason(forward)
    if windows_unsafe_reason is not None:
        raise ValueError(
            f"Windows-unsafe manifest entry {entry!r}: {windows_unsafe_reason}"
        )

    parts = [part for part in raw_parts if part not in ("", ".")]
    if not parts:
        raise ValueError(f"manifest entry has no file path: {entry!r}")
    return "/".join(parts)


def _normalize_manifest_entries(entries: Sequence[str]) -> tuple[str, ...]:
    normalized: list[str] = []
    seen: set[str] = set()
    casefold_seen: dict[str, str] = {}
    for index, entry in enumerate(entries, start=1):
        try:
            clean = _normalize_manifest_entry(entry)
        except (AttributeError, TypeError) as exc:
            raise ValueError(f"manifest entry {index} is not text") from exc
        if clean in seen:
            raise ValueError(f"duplicate manifest entry: {clean}")
        folded = clean.casefold()
        previous = casefold_seen.get(folded)
        if previous is not None:
            raise ValueError(
                "case-insensitive manifest path collision: "
                f"{previous!r} and {clean!r}"
            )
        seen.add(clean)
        casefold_seen[folded] = clean
        normalized.append(clean)
    return tuple(normalized)


def read_manifest(path: Path) -> tuple[str, ...]:
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    return _normalize_manifest_entries(tuple(line for line in lines if line.strip()))


def _manifest_entries(manifest: ManifestInput) -> tuple[str, ...]:
    if isinstance(manifest, (str, os.PathLike)):
        return read_manifest(Path(manifest))
    return _normalize_manifest_entries(tuple(manifest))


def _relative_path(root: Path, path: Path) -> str:
    return path.relative_to(root).as_posix()


def _forbidden_file_reason(path: Path) -> str | None:
    name = path.name.lower()
    suffix = path.suffix.lower()
    if name == ".git":
        return "Git metadata file"
    if suffix in COMPILED_SUFFIXES:
        return "compiled artifact"
    if suffix in TEMPORARY_SUFFIXES or name.endswith("~") or name.startswith("~$"):
        return "temporary file"
    if suffix in POINT_CLOUD_SUFFIXES:
        return "point-cloud file"
    if suffix in DOCUMENT_SUFFIXES:
        return "office/document file"
    return None


def _nonempty_png_text_keys(path: Path) -> tuple[str, ...]:
    from PIL import Image

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path) as image:
                image.load()
                text = getattr(image, "text", {})
                return tuple(
                    str(key)
                    for key, value in text.items()
                    if value is not None
                    and (
                        bool(value.strip())
                        if isinstance(value, (str, bytes))
                        else bool(value)
                    )
                )
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ValueError(f"Pillow decompression bomb: {exc}") from exc


def _decode_reviewable_text(data: bytes) -> str | None:
    if data.startswith(codecs.BOM_UTF8):
        encoding = "utf-8-sig"
    elif data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        encoding = "utf-16"
    else:
        if b"\x00" in data:
            return None
        encoding = "utf-8"

    try:
        text = data.decode(encoding)
    except UnicodeDecodeError:
        return None
    return None if "\x00" in text else text


def _is_public_https_url(value: str) -> bool:
    candidate = value.rstrip(".,);]")
    try:
        parsed = urlsplit(candidate)
        host = parsed.hostname
        port = parsed.port
    except ValueError:
        return False
    if parsed.scheme.lower() != "https" or not parsed.netloc or host is None:
        return False
    if parsed.username is not None or parsed.password is not None or port is not None and port <= 0:
        return False

    normalized_host = host.rstrip(".").lower()
    if not normalized_host:
        return False
    try:
        address = ipaddress.ip_address(normalized_host)
    except ValueError:
        if len(normalized_host) > 253 or "." not in normalized_host:
            return False
        if any(
            normalized_host == suffix or normalized_host.endswith("." + suffix)
            for suffix in RESERVED_HOST_SUFFIXES
        ):
            return False
        labels = normalized_host.split(".")
        return all(
            len(label) <= 63
            and re.fullmatch(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?", label)
            is not None
            for label in labels
        )
    return address.is_global


def _path_is_junction(path: Path) -> bool:
    probe = getattr(path, "is_junction", None)
    return bool(probe()) if callable(probe) else False


def _casefold_collision(seen: dict[str, str], value: str) -> str | None:
    folded = value.casefold()
    previous = seen.get(folded)
    if previous is None:
        seen[folded] = value
        return None
    return previous if previous != value else None


def _is_python_slice_token(text: str, match: re.Match[str]) -> bool:
    if PYTHON_IDENTIFIER_RE.fullmatch(match.group("scheme")) is None:
        return False
    if PYTHON_SLICE_BODY_RE.fullmatch(match.group("body")) is None:
        return False

    line_start = text.rfind("\n", 0, match.start()) + 1
    prefix = text[line_start : match.start()]
    return prefix.rfind("[") > prefix.rfind("]")


def _is_python_format_token(text: str, match: re.Match[str]) -> bool:
    if match.start() == 0 or text[match.start() - 1] != "{":
        return False
    return (
        PYTHON_FORMAT_FIELD_RE.fullmatch(match.group("scheme")) is not None
        and PYTHON_FORMAT_BODY_RE.fullmatch(match.group("body")) is not None
    )


def _is_python_escaped_label(text: str, match: re.Match[str]) -> bool:
    slash = chr(92)
    if match.group("body") not in (slash + "n", slash + "r" + slash + "n"):
        return False
    if match.end() >= len(text) or text[match.end()] not in ("'", '"'):
        return False

    line_start = text.rfind("\n", 0, match.start()) + 1
    prefix = text[line_start : match.start()]
    return "'" in prefix or '"' in prefix


def _is_python_regex_character_class(text: str, match: re.Match[str]) -> bool:
    colon = match.start("body") - 1
    line_start = text.rfind("\n", 0, colon) + 1
    line_end = text.find("\n", colon)
    if line_end < 0:
        line_end = len(text)

    class_open = text.rfind("[", line_start, colon)
    class_close = text.find("]", colon, line_end)
    if class_open < 0 or class_close < 0:
        return False
    return PYTHON_RAW_STRING_PREFIX_RE.search(text[line_start:class_open]) is not None


def _is_allowed_code_colon(
    relative: str, text: str, match: re.Match[str]
) -> bool:
    if not relative.lower().endswith(".py"):
        return False
    return (
        _is_python_slice_token(text, match)
        or _is_python_format_token(text, match)
        or _is_python_escaped_label(text, match)
        or _is_python_regex_character_class(text, match)
    )


def _url_policy_violations(relative: str, text: str) -> tuple[list[str], str]:
    violations: list[str] = []
    public_spans: list[tuple[int, int]] = []
    for match in URL_RE.finditer(text):
        scheme = match.group("scheme")
        body = match.group("body")
        if len(scheme) == 1 and body.startswith(("/", "\\")):
            continue
        if _is_allowed_code_colon(relative, text, match):
            continue
        is_hierarchical_url = body.startswith("//")
        if scheme.lower() != "https":
            violations.append(
                f"text policy: {relative}: non-HTTPS URL scheme: {scheme}"
            )
        elif is_hierarchical_url and _is_public_https_url(match.group(0)):
            public_spans.append(match.span())
        else:
            violations.append(f"text policy: {relative}: URL is not public HTTPS")

    characters = list(text)
    for start, end in public_spans:
        characters[start:end] = " " * (end - start)
    return violations, "".join(characters)


def _mask_allowed_python_shebang(text: str) -> str:
    if PYTHON_ENV_SHEBANG_RE.match(text) is None:
        return text
    start = 2
    end = start + len(PYTHON_ENV_PATH)
    return text[:start] + " " * len(PYTHON_ENV_PATH) + text[end:]


def _text_violations(relative: str, path: Path) -> list[str]:
    try:
        data = path.read_bytes()
    except OSError as exc:
        return [f"cannot read {relative}: {exc}"]
    text = _decode_reviewable_text(data)
    if text is None:
        return [f"unexpected binary or NUL content: {relative}"]

    violations: list[str] = []
    if PRIVATE_KEY_RE.search(text):
        violations.append(f"text policy: {relative}: private-key header")
    if TOKEN_RE.search(text):
        violations.append(f"text policy: {relative}: common API-token prefix")
    if EMAIL_RE.search(text):
        violations.append(f"text policy: {relative}: email address")
    url_violations, path_text = _url_policy_violations(relative, text)
    violations.extend(url_violations)
    path_text = _mask_allowed_python_shebang(path_text)
    if WINDOWS_ABSOLUTE_PATH_RE.search(path_text):
        violations.append(f"text policy: {relative}: Windows absolute path")
    if UNC_PATH_RE.search(path_text):
        violations.append(f"text policy: {relative}: UNC absolute path")
    if POSIX_ABSOLUTE_PATH_RE.search(path_text):
        violations.append(f"text policy: {relative}: POSIX absolute path")
    if USER_HOME_PATH_RE.search(path_text):
        violations.append(f"text policy: {relative}: absolute user path")
    if PARENT_TRAVERSAL_RE.search(text):
        violations.append(f"text policy: {relative}: parent traversal")
    if COORDINATE_LABEL_RE.search(text):
        violations.append(f"text policy: {relative}: {COORDINATE_LABEL_DESCRIPTION}")
    return violations


def _reference_document(
    root: Path, reference_path: Path | str | None, default_name: str, section: str
) -> tuple[Path, Mapping[str, object] | None, list[str]]:
    root = Path(root)
    if reference_path is None:
        path = root / default_name
    else:
        path = Path(reference_path)
        if not path.is_absolute():
            path = root / path
    try:
        document = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        return path, None, [f"cannot read {default_name}: {exc}"]
    if not isinstance(document, Mapping):
        return path, None, [f"invalid {default_name}: top-level value must be an object"]
    if document.get("version") != 1:
        return path, None, [f"invalid {default_name}: version must be integer 1"]
    outputs = document.get(section)
    if not isinstance(outputs, list):
        return path, None, [f"invalid {default_name}: {section} must be a list"]
    return path, document, []


def _reference_output_path(
    root: Path, raw_path: object, kind: str, expected_suffix: str
) -> tuple[str | None, Path | None, str | None]:
    if not isinstance(raw_path, str):
        return None, None, f"invalid {kind} reference: path must be text"
    try:
        relative = _normalize_manifest_entry(raw_path)
    except ValueError as exc:
        return None, None, f"invalid {kind} reference path {raw_path!r}: {exc}"
    if not relative.lower().endswith(expected_suffix):
        return (
            None,
            None,
            f"invalid {kind} reference path {relative}: expected {expected_suffix}",
        )
    path = Path(root).joinpath(*PurePosixPath(relative).parts)
    return relative, path, None


def _expected_csv_value(
    value: object, field_type: str, context: str
) -> tuple[object | None, str | None]:
    if field_type == "string":
        if isinstance(value, str):
            return value, None
        return None, f"{context} must be a string"
    if field_type == "integer":
        if isinstance(value, int) and not isinstance(value, bool):
            return value, None
        return None, f"{context} must be an integer"
    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    ):
        return float(value), None
    return None, f"{context} must be a finite float"


def _actual_csv_value(
    value: str, field_type: str, context: str
) -> tuple[object | None, str | None]:
    if field_type == "string":
        return value, None
    if field_type == "integer":
        if re.fullmatch(r"[+-]?\d+", value) is None:
            return None, f"{context} must be an integer, found {value!r}"
        try:
            return int(value), None
        except ValueError:
            return None, f"{context} must be an integer, found {value!r}"
    try:
        number = float(value)
    except ValueError:
        return None, f"{context} must be a float, found {value!r}"
    if not math.isfinite(number):
        return None, f"{context} must be finite, found {value!r}"
    return number, None


def _csv_field_mismatch(
    actual: object, expected: object, field_type: str
) -> bool:
    if field_type == "float":
        return not math.isclose(
            float(actual),
            float(expected),
            rel_tol=0.0,
            abs_tol=CSV_FLOAT_TOLERANCE,
        )
    return actual != expected


def _describe_row_key(columns: Sequence[str], key: tuple[object, ...]) -> str:
    return ", ".join(
        f"{column}={value!r}" for column, value in zip(columns, key, strict=True)
    )


def _verify_csv_output(root: Path, specification: object, index: int) -> list[str]:
    label = f"golden CSV entry {index}"
    if not isinstance(specification, Mapping):
        return [f"invalid {label}: entry must be an object"]

    relative, csv_path, path_error = _reference_output_path(
        root, specification.get("path"), label, ".csv"
    )
    if path_error is not None:
        return [path_error]
    assert relative is not None and csv_path is not None
    violations: list[str] = []

    raw_schema = specification.get("schema")
    if not isinstance(raw_schema, list) or not raw_schema:
        return [f"invalid {label} {relative}: schema must be a non-empty list"]
    schema: list[tuple[str, str]] = []
    seen_columns: set[str] = set()
    for column_index, raw_column in enumerate(raw_schema, start=1):
        if not isinstance(raw_column, Mapping):
            violations.append(
                f"invalid {label} {relative}: schema column {column_index} must be an object"
            )
            continue
        name = raw_column.get("name")
        field_type = raw_column.get("type")
        if not isinstance(name, str) or not name:
            violations.append(
                f"invalid {label} {relative}: schema column {column_index} has no valid name"
            )
            continue
        if name in seen_columns:
            violations.append(
                f"invalid {label} {relative}: duplicate schema column {name!r}"
            )
            continue
        if field_type not in CSV_FIELD_TYPES:
            violations.append(
                f"invalid {label} {relative}: column {name!r} has unsupported type {field_type!r}"
            )
            continue
        seen_columns.add(name)
        schema.append((name, str(field_type)))
    if violations:
        return violations

    column_names = [name for name, _ in schema]
    field_types = dict(schema)
    raw_keys = specification.get("key_columns")
    key_columns: list[str] = []
    if raw_keys is not None:
        if (
            not isinstance(raw_keys, list)
            or not raw_keys
            or any(not isinstance(name, str) for name in raw_keys)
        ):
            return [
                f"invalid {label} {relative}: key_columns must be a non-empty list of names"
            ]
        key_columns = list(raw_keys)
        if len(key_columns) != len(set(key_columns)):
            return [f"invalid {label} {relative}: duplicate key column"]
        unknown_keys = [name for name in key_columns if name not in field_types]
        if unknown_keys:
            return [
                f"invalid {label} {relative}: unknown key column(s): "
                + ", ".join(unknown_keys)
            ]
        float_keys = [name for name in key_columns if field_types[name] == "float"]
        if float_keys:
            return [
                f"invalid {label} {relative}: float key column(s) are unstable: "
                + ", ".join(float_keys)
            ]

    raw_expected_rows = specification.get("rows")
    if not isinstance(raw_expected_rows, list):
        return [f"invalid {label} {relative}: rows must be a list"]
    expected_rows: list[dict[str, object]] = []
    for row_index, raw_row in enumerate(raw_expected_rows, start=1):
        context = f"invalid {label} {relative} row {row_index}"
        if not isinstance(raw_row, Mapping):
            violations.append(f"{context}: row must be an object")
            continue
        missing = [name for name in column_names if name not in raw_row]
        extra = [str(name) for name in raw_row if name not in field_types]
        if missing:
            violations.append(f"{context}: missing column(s): {', '.join(missing)}")
        if extra:
            violations.append(f"{context}: extra column(s): {', '.join(extra)}")
        if missing or extra:
            continue
        expected_row: dict[str, object] = {}
        row_valid = True
        for name, field_type in schema:
            expected, error = _expected_csv_value(
                raw_row[name], field_type, f"{context} column {name!r}"
            )
            if error is not None:
                violations.append(error)
                row_valid = False
            else:
                expected_row[name] = expected
        if row_valid:
            expected_rows.append(expected_row)
    if violations:
        return violations

    try:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            csv_rows = list(csv.reader(handle, strict=True))
    except (OSError, UnicodeError, csv.Error) as exc:
        return [f"cannot read golden CSV output {relative}: {exc}"]
    if not csv_rows:
        return [f"CSV schema mismatch for {relative}: file is empty"]

    actual_header = csv_rows[0]
    missing_columns = [name for name in column_names if name not in actual_header]
    extra_columns = [name for name in actual_header if name not in field_types]
    if missing_columns or extra_columns:
        if missing_columns:
            violations.append(
                f"CSV missing column(s) for {relative}: {', '.join(missing_columns)}"
            )
        if extra_columns:
            violations.append(
                f"CSV extra column(s) for {relative}: {', '.join(extra_columns)}"
            )
        return violations
    if actual_header != column_names:
        return [
            f"CSV schema order mismatch for {relative}: expected {column_names!r}, "
            f"found {actual_header!r}"
        ]

    actual_rows: list[dict[str, object]] = []
    for row_index, raw_row in enumerate(csv_rows[1:], start=1):
        context = f"CSV {relative} row {row_index}"
        if len(raw_row) != len(schema):
            violations.append(
                f"{context} has {len(raw_row)} values; expected {len(schema)}"
            )
            continue
        actual_row: dict[str, object] = {}
        row_valid = True
        for (name, field_type), raw_value in zip(schema, raw_row, strict=True):
            actual, error = _actual_csv_value(
                raw_value, field_type, f"{context} column {name!r}"
            )
            if error is not None:
                violations.append(error)
                row_valid = False
            else:
                actual_row[name] = actual
        if row_valid:
            actual_rows.append(actual_row)
    if violations:
        return violations

    if len(actual_rows) != len(expected_rows):
        violations.append(
            f"CSV row count mismatch for {relative}: expected {len(expected_rows)}, "
            f"found {len(actual_rows)}"
        )

    row_pairs: list[tuple[str, dict[str, object], dict[str, object]]] = []
    if key_columns:
        expected_by_key: dict[tuple[object, ...], dict[str, object]] = {}
        actual_by_key: dict[tuple[object, ...], dict[str, object]] = {}
        for source_name, rows, destination in (
            ("golden", expected_rows, expected_by_key),
            ("CSV", actual_rows, actual_by_key),
        ):
            for row in rows:
                key = tuple(row[name] for name in key_columns)
                if key in destination:
                    violations.append(
                        f"duplicate key in {source_name} rows for {relative}: "
                        + _describe_row_key(key_columns, key)
                    )
                else:
                    destination[key] = row
        expected_keys = set(expected_by_key)
        actual_keys = set(actual_by_key)
        for key in sorted(expected_keys - actual_keys, key=repr):
            violations.append(
                f"missing row in {relative}: " + _describe_row_key(key_columns, key)
            )
        for key in sorted(actual_keys - expected_keys, key=repr):
            violations.append(
                f"extra row in {relative}: " + _describe_row_key(key_columns, key)
            )
        for key in sorted(expected_keys & actual_keys, key=repr):
            row_pairs.append(
                (
                    _describe_row_key(key_columns, key),
                    actual_by_key[key],
                    expected_by_key[key],
                )
            )
    else:
        row_pairs.extend(
            (f"row {index}", actual, expected)
            for index, (actual, expected) in enumerate(
                zip(actual_rows, expected_rows), start=1
            )
        )

    for row_label, actual_row, expected_row in row_pairs:
        for name, field_type in schema:
            if _csv_field_mismatch(actual_row[name], expected_row[name], field_type):
                tolerance = (
                    f" (tolerance {CSV_FLOAT_TOLERANCE:g})"
                    if field_type == "float"
                    else ""
                )
                violations.append(
                    f"CSV value mismatch for {relative} {row_label} column {name!r}: "
                    f"expected {expected_row[name]!r}, found {actual_row[name]!r}{tolerance}"
                )
    return violations


def _expected_generated_output_paths(
    root: Path,
    manifest: ManifestInput | None,
    *,
    output_type: str,
) -> tuple[set[str] | None, list[str]]:
    try:
        entries = (
            read_manifest(Path(root) / "release_manifest.txt")
            if manifest is None
            else _manifest_entries(manifest)
        )
    except (OSError, ValueError) as exc:
        return None, [f"reference manifest: {exc}"]

    if output_type == "csv":
        expected = {
            entry
            for entry in entries
            if PurePosixPath(entry).suffix.lower() == ".csv"
            and PurePosixPath(entry).parts[0].casefold()
            in {"raw_results", "tables"}
        }
    else:
        expected = {
            entry
            for entry in entries
            if PurePosixPath(entry).suffix.lower() == ".png"
        }
    return expected, []


def verify_golden_results(
    root: Path,
    golden_path: Path | str | None = None,
    *,
    manifest: ManifestInput | None = None,
) -> list[str]:
    _, document, violations = _reference_document(
        root, golden_path, GOLDEN_RESULTS_NAME, "csv_outputs"
    )
    if document is None:
        return violations
    expected_paths, manifest_violations = _expected_generated_output_paths(
        Path(root), manifest, output_type="csv"
    )
    violations.extend(manifest_violations)
    seen_paths: dict[str, str] = {}
    declared_paths: set[str] = set()
    for index, specification in enumerate(document["csv_outputs"], start=1):
        if isinstance(specification, Mapping) and isinstance(
            specification.get("path"), str
        ):
            raw_path = str(specification["path"])
            relative, _, path_error = _reference_output_path(
                Path(root), raw_path, f"golden CSV entry {index}", ".csv"
            )
            if path_error is None and relative is not None:
                folded = relative.casefold()
                previous = seen_paths.get(folded)
                if previous is not None:
                    violations.append(
                        f"duplicate golden CSV output path: {previous!r} and {raw_path!r}"
                    )
                    continue
                seen_paths[folded] = relative
                declared_paths.add(relative)
        violations.extend(_verify_csv_output(Path(root), specification, index))
    if expected_paths is not None:
        for relative in sorted(expected_paths - declared_paths):
            violations.append(
                f"missing golden CSV reference entry for manifest output: {relative}"
            )
        for relative in sorted(declared_paths - expected_paths):
            violations.append(
                f"extra golden CSV reference entry not in manifest: {relative}"
            )
    return violations


def verify_reference_outputs(
    root: Path,
    reference_path: Path | str | None = None,
    *,
    canonical: bool = False,
    manifest: ManifestInput | None = None,
) -> list[str]:
    _, document, violations = _reference_document(
        root, reference_path, REFERENCE_OUTPUTS_NAME, "png_outputs"
    )
    if document is None:
        return violations
    expected_paths, manifest_violations = _expected_generated_output_paths(
        Path(root), manifest, output_type="png"
    )
    violations.extend(manifest_violations)
    try:
        from PIL import Image
    except ImportError as exc:
        return [f"cannot validate PNG references: {exc}"]

    seen_paths: dict[str, str] = {}
    declared_paths: set[str] = set()
    for index, specification in enumerate(document["png_outputs"], start=1):
        label = f"PNG reference entry {index}"
        if not isinstance(specification, Mapping):
            violations.append(f"invalid {label}: entry must be an object")
            continue
        relative, png_path, path_error = _reference_output_path(
            Path(root), specification.get("path"), label, ".png"
        )
        if path_error is not None:
            violations.append(path_error)
            continue
        assert relative is not None and png_path is not None
        folded = relative.casefold()
        previous = seen_paths.get(folded)
        if previous is not None:
            violations.append(
                f"duplicate PNG reference path: {previous!r} and {relative!r}"
            )
            continue
        seen_paths[folded] = relative
        declared_paths.add(relative)

        width = specification.get("width")
        height = specification.get("height")
        digest = specification.get("sha256")
        if (
            not isinstance(width, int)
            or isinstance(width, bool)
            or width <= 0
            or not isinstance(height, int)
            or isinstance(height, bool)
            or height <= 0
        ):
            violations.append(
                f"invalid {label} {relative}: dimensions must be positive integers"
            )
            continue
        if canonical and (
            not isinstance(digest, str)
            or re.fullmatch(r"[0-9a-f]{64}", digest) is None
        ):
            violations.append(
                f"invalid {label} {relative}: SHA-256 must be 64 lowercase hex characters"
            )
            continue

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(png_path) as image:
                    image.load()
                    actual_format = image.format
                    actual_dimensions = image.size
        except (
            OSError,
            ValueError,
            Image.DecompressionBombError,
            Image.DecompressionBombWarning,
        ) as exc:
            violations.append(f"cannot decode PNG reference {relative}: {exc}")
            continue
        if actual_format != "PNG":
            violations.append(
                f"cannot decode PNG reference {relative}: decoded format is {actual_format!r}"
            )
            continue
        if actual_dimensions != (width, height):
            violations.append(
                f"PNG dimensions mismatch for {relative}: expected {(width, height)}, "
                f"found {actual_dimensions}"
            )
        if canonical:
            try:
                actual_digest = _sha256_file(png_path)
            except OSError as exc:
                violations.append(f"cannot hash PNG reference {relative}: {exc}")
            else:
                if actual_digest != digest:
                    violations.append(f"SHA-256 mismatch for PNG reference: {relative}")
    if expected_paths is not None:
        for relative in sorted(expected_paths - declared_paths):
            violations.append(
                f"missing PNG reference entry for manifest output: {relative}"
            )
        for relative in sorted(declared_paths - expected_paths):
            violations.append(f"extra PNG reference entry not in manifest: {relative}")
    return violations


def verify_tree(
    root: Path, manifest: ManifestInput, *, canonical: bool = False
) -> list[str]:
    try:
        expected_entries = _manifest_entries(manifest)
    except (OSError, ValueError) as exc:
        return [f"manifest: {exc}"]

    root = Path(root)
    if root.is_symlink():
        return [f"symlink root is forbidden: {root}"]
    if _path_is_junction(root):
        return [f"junction root is forbidden: {root}"]
    if not root.is_dir():
        return [f"release root is not a directory: {root}"]

    violations: list[str] = []
    actual_files: set[str] = set()
    casefold_paths: dict[str, str] = {}

    def record_walk_error(error: OSError) -> None:
        violations.append(f"cannot scan release tree: {error}")

    for current, directory_names, file_names in os.walk(
        root, topdown=True, followlinks=False, onerror=record_walk_error
    ):
        current_path = Path(current)
        for directory_name in sorted(directory_names):
            directory = current_path / directory_name
            relative = _relative_path(root, directory)
            collision = _casefold_collision(casefold_paths, relative)
            if collision is not None:
                violations.append(
                    "case-insensitive tree path collision: "
                    f"{collision} and {relative}"
                )
            windows_unsafe_reason = _windows_unsafe_path_reason(relative)
            if windows_unsafe_reason is not None:
                violations.append(
                    f"Windows-unsafe tree path: {relative}: {windows_unsafe_reason}"
                )
                directory_names.remove(directory_name)
                continue
            if directory_name.lower() in FORBIDDEN_DIRECTORIES:
                violations.append(f"forbidden directory: {relative}")
                directory_names.remove(directory_name)
                continue
            if directory.is_symlink():
                violations.append(f"symlink is forbidden: {relative}")
                actual_files.add(relative)
                directory_names.remove(directory_name)
                continue
            if _path_is_junction(directory):
                violations.append(f"junction is forbidden: {relative}")
                directory_names.remove(directory_name)

        for file_name in sorted(file_names):
            path = current_path / file_name
            relative = _relative_path(root, path)
            actual_files.add(relative)
            collision = _casefold_collision(casefold_paths, relative)
            if collision is not None:
                violations.append(
                    "case-insensitive tree path collision: "
                    f"{collision} and {relative}"
                )
            windows_unsafe_reason = _windows_unsafe_path_reason(relative)
            if windows_unsafe_reason is not None:
                violations.append(
                    f"Windows-unsafe tree path: {relative}: {windows_unsafe_reason}"
                )
                continue
            if path.is_symlink():
                violations.append(f"symlink is forbidden: {relative}")
                continue
            if _path_is_junction(path):
                violations.append(f"junction is forbidden: {relative}")
                continue

            reason = _forbidden_file_reason(path)
            if reason is not None:
                violations.append(f"{reason} is forbidden: {relative}")
                continue

            if path.suffix.lower() == ".png":
                try:
                    keys = _nonempty_png_text_keys(path)
                except (ImportError, OSError, ValueError) as exc:
                    violations.append(f"cannot inspect PNG {relative}: {exc}")
                else:
                    if keys:
                        violations.append(
                            f"non-empty PNG text metadata is forbidden: {relative}: "
                            + ", ".join(sorted(keys))
                        )
                continue

            violations.extend(_text_violations(relative, path))

    expected = set(expected_entries)
    for relative in sorted(expected - actual_files):
        violations.append(f"missing manifest path: {relative}")
    for relative in sorted(actual_files - expected):
        violations.append(f"extra path not in manifest: {relative}")
    golden_path = root / GOLDEN_RESULTS_NAME
    if golden_path.is_file() and not golden_path.is_symlink():
        violations.extend(verify_golden_results(root, manifest=expected_entries))
    reference_path = root / REFERENCE_OUTPUTS_NAME
    if reference_path.is_file() and not reference_path.is_symlink():
        violations.extend(
            verify_reference_outputs(
                root, canonical=canonical, manifest=expected_entries
            )
        )
    return violations


def _unsafe_zip_reason(name: str) -> str | None:
    if not name:
        return "empty entry name"
    control_reason = _ascii_control_reason(name)
    if control_reason is not None:
        return f"Windows-unsafe ZIP path: {control_reason}"
    if "\\" in name:
        return "backslashes are not valid ZIP path separators"
    try:
        normalized = _normalize_manifest_entry(name)
    except ValueError as exc:
        return str(exc)
    if normalized != name:
        return "entry name is not normalized"
    return None


def _zip_info_is_symlink(info: zipfile.ZipInfo) -> bool:
    if info.create_system != 3:
        return False
    mode = (info.external_attr >> 16) & 0xFFFF
    return stat.S_IFMT(mode) == stat.S_IFLNK


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_zip_member(archive: zipfile.ZipFile, info: zipfile.ZipInfo) -> str:
    digest = hashlib.sha256()
    with archive.open(info, "r") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _raw_central_directory_preflight(
    zip_path: Path,
    central_directory_offset: int,
    central_directory_size: int,
    declared_entries: int,
) -> str | None:
    if central_directory_size > ZIP_MAX_CENTRAL_DIRECTORY_BYTES:
        return (
            "central-directory size exceeds limit "
            f"{ZIP_MAX_CENTRAL_DIRECTORY_BYTES} bytes: {central_directory_size}"
        )
    try:
        with Path(zip_path).open("rb") as archive:
            archive.seek(central_directory_offset)
            central_directory = archive.read(central_directory_size)
    except OSError as exc:
        return f"cannot read central-directory region: {exc}"

    if len(central_directory) != central_directory_size:
        return "central-directory region is truncated"

    cursor = 0
    actual_entries = 0
    while cursor < central_directory_size:
        remaining = central_directory_size - cursor
        if remaining < ZIP_CENTRAL_DIRECTORY_FIXED_BYTES:
            return "central-directory record bounds exceed declared region"
        if (
            central_directory[cursor : cursor + 4]
            != ZIP_CENTRAL_DIRECTORY_SIGNATURE
        ):
            return "invalid central-directory file-header signature"

        filename_length, extra_length, comment_length = struct.unpack_from(
            "<HHH", central_directory, cursor + 28
        )
        record_size = (
            ZIP_CENTRAL_DIRECTORY_FIXED_BYTES
            + filename_length
            + extra_length
            + comment_length
        )
        if record_size > remaining:
            return "central-directory record bounds exceed declared region"

        cursor += record_size
        actual_entries += 1
        if actual_entries > ZIP_MAX_MEMBERS:
            return (
                "actual central-directory record count exceeds limit "
                f"{ZIP_MAX_MEMBERS}: {actual_entries}"
            )

    if actual_entries != declared_entries:
        return (
            "declared/actual entry count mismatch: "
            f"{declared_entries} declared, {actual_entries} actual"
        )
    return None


def _raw_zip_preflight(zip_path: Path) -> str | None:
    path = Path(zip_path)
    try:
        archive_size = path.stat().st_size
        if archive_size > ZIP_MAX_ARCHIVE_BYTES:
            return (
                "compressed archive file size exceeds limit "
                f"{ZIP_MAX_ARCHIVE_BYTES} bytes: {archive_size}"
            )
        if archive_size < ZIP_EOCD_MIN_BYTES:
            return "missing or truncated EOCD"

        tail_size = min(archive_size, ZIP_EOCD_TAIL_BYTES)
        with path.open("rb") as archive:
            archive.seek(archive_size - tail_size)
            tail = archive.read(tail_size)
    except OSError as exc:
        return f"cannot read archive: {exc}"

    if len(tail) != tail_size:
        return "could not read the complete bounded EOCD tail"

    eocd = tail.rfind(ZIP_EOCD_SIGNATURE)
    while eocd >= 0:
        if eocd + ZIP_EOCD_MIN_BYTES <= len(tail):
            comment_length = struct.unpack_from("<H", tail, eocd + 20)[0]
            if eocd + ZIP_EOCD_MIN_BYTES + comment_length == len(tail):
                break
        eocd = tail.rfind(ZIP_EOCD_SIGNATURE, 0, eocd)
    if eocd < 0:
        return "missing or corrupt EOCD"

    if (
        eocd >= ZIP64_LOCATOR_BYTES
        and tail[
            eocd - ZIP64_LOCATOR_BYTES : eocd - ZIP64_LOCATOR_BYTES + 4
        ]
        == ZIP64_LOCATOR_SIGNATURE
    ):
        return "Zip64 archives are forbidden"

    (
        _signature,
        disk_number,
        central_directory_disk,
        entries_on_disk,
        total_entries,
        central_directory_size,
        central_directory_offset,
        _comment_length,
    ) = struct.unpack_from("<4s4H2LH", tail, eocd)

    if (
        entries_on_disk == 0xFFFF
        or total_entries == 0xFFFF
        or central_directory_size == 0xFFFFFFFF
        or central_directory_offset == 0xFFFFFFFF
    ):
        return "Zip64 EOCD sentinel values are forbidden"
    if total_entries > ZIP_MAX_MEMBERS:
        return (
            f"declared entry count exceeds limit {ZIP_MAX_MEMBERS}: "
            f"{total_entries}"
        )
    if (
        disk_number != 0
        or central_directory_disk != 0
        or entries_on_disk != total_entries
    ):
        return "multi-disk or inconsistent EOCD is forbidden"

    eocd_offset = archive_size - len(tail) + eocd
    if central_directory_offset + central_directory_size > eocd_offset:
        return "corrupt EOCD central-directory bounds"
    return _raw_central_directory_preflight(
        path,
        central_directory_offset,
        central_directory_size,
        total_entries,
    )


def _zip_resource_violations(infos: Sequence[zipfile.ZipInfo]) -> list[str]:
    violations: list[str] = []
    if len(infos) > ZIP_MAX_MEMBERS:
        violations.append(
            f"ZIP member count exceeds limit {ZIP_MAX_MEMBERS}: {len(infos)}"
        )

    total_uncompressed = 0
    for info in infos:
        name = getattr(info, "orig_filename", info.filename)
        uncompressed = info.file_size
        compressed = info.compress_size
        total_uncompressed += uncompressed
        if uncompressed > ZIP_MAX_MEMBER_UNCOMPRESSED_BYTES:
            violations.append(
                "ZIP member uncompressed size exceeds limit "
                f"{ZIP_MAX_MEMBER_UNCOMPRESSED_BYTES} bytes: {name}: {uncompressed}"
            )
        if uncompressed > 0 and (
            compressed <= 0
            or uncompressed > ZIP_MAX_COMPRESSION_RATIO * compressed
        ):
            violations.append(
                "ZIP member compression ratio exceeds limit "
                f"{ZIP_MAX_COMPRESSION_RATIO}: {name}"
            )

    if total_uncompressed > ZIP_MAX_TOTAL_UNCOMPRESSED_BYTES:
        violations.append(
            "ZIP total uncompressed size exceeds limit "
            f"{ZIP_MAX_TOTAL_UNCOMPRESSED_BYTES} bytes: {total_uncompressed}"
        )
    return violations


def verify_zip(
    zip_path: Path,
    source_root: Path,
    manifest: ManifestInput,
    *,
    canonical: bool = False,
) -> list[str]:
    try:
        expected_entries = _manifest_entries(manifest)
    except (OSError, ValueError) as exc:
        return [f"manifest: {exc}"]

    source_root = Path(source_root)
    violations = [
        f"source tree: {violation}"
        for violation in verify_tree(
            source_root, expected_entries, canonical=canonical
        )
    ]

    preflight_reason = _raw_zip_preflight(Path(zip_path))
    if preflight_reason is not None:
        violations.append(f"ZIP preflight failed for {zip_path}: {preflight_reason}")
        return violations

    try:
        archive = zipfile.ZipFile(zip_path, "r")
    except ZIP_PROCESSING_ERRORS as exc:
        violations.append(f"cannot open ZIP {zip_path}: {exc}")
        return violations

    try:
        with archive:
            try:
                infos = archive.infolist()
            except ZIP_PROCESSING_ERRORS as exc:
                violations.append(f"cannot read ZIP directory: {exc}")
                return violations

            resource_violations = _zip_resource_violations(infos)
            if resource_violations:
                violations.extend(resource_violations)
                return violations

            names = [
                getattr(info, "orig_filename", info.filename) for info in infos
            ]
            expected = set(expected_entries)
            seen: set[str] = set()
            casefold_names: dict[str, str] = {}
            safe_infos: list[tuple[zipfile.ZipInfo, str]] = []

            for info, name in zip(infos, names, strict=True):
                if name in seen:
                    violations.append(f"duplicate ZIP entry: {name}")
                    continue
                seen.add(name)

                collision = _casefold_collision(casefold_names, name)
                if collision is not None:
                    violations.append(
                        "case-insensitive ZIP path collision: "
                        f"{collision} and {name}"
                    )
                    continue

                unsafe_reason = _unsafe_zip_reason(name)
                if unsafe_reason is not None:
                    violations.append(f"unsafe ZIP entry: {name}: {unsafe_reason}")
                    continue
                if info.is_dir():
                    violations.append(f"ZIP directory entry is forbidden: {name}")
                    continue
                if _zip_info_is_symlink(info):
                    violations.append(f"symlink-like ZIP entry is forbidden: {name}")
                    continue
                if name in expected:
                    safe_infos.append((info, name))

            actual = set(names)
            for name in sorted(expected - actual):
                violations.append(f"missing ZIP entry: {name}")
            for name in sorted(actual - expected):
                violations.append(f"extra ZIP entry: {name}")

            for info, name in safe_infos:
                source_path = source_root.joinpath(*PurePosixPath(name).parts)
                if (
                    not source_path.is_file()
                    or source_path.is_symlink()
                    or _path_is_junction(source_path)
                ):
                    violations.append(
                        f"ZIP member has no reviewed source file: {name}"
                    )
                    continue
                try:
                    source_digest = _sha256_file(source_path)
                    archive_digest = _sha256_zip_member(archive, info)
                except ZIP_PROCESSING_ERRORS as exc:
                    violations.append(f"cannot hash ZIP member {name}: {exc}")
                    continue
                if source_digest != archive_digest:
                    violations.append(f"SHA-256 mismatch for ZIP member: {name}")

            try:
                with tempfile.TemporaryDirectory(prefix="mocpp-release-") as temporary:
                    extracted_root = Path(temporary)
                    for info, name in safe_infos:
                        destination = extracted_root.joinpath(
                            *PurePosixPath(name).parts
                        )
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        with archive.open(info, "r") as source, destination.open(
                            "wb"
                        ) as output:
                            shutil.copyfileobj(source, output)

                    violations.extend(
                        f"extracted tree: {violation}"
                        for violation in verify_tree(
                            extracted_root, expected_entries, canonical=canonical
                        )
                    )
            except ZIP_PROCESSING_ERRORS as exc:
                violations.append(f"cannot extract and verify ZIP: {exc}")
    except ZIP_PROCESSING_ERRORS as exc:
        violations.append(f"cannot process ZIP {zip_path}: {exc}")

    return violations


def verify_canonical_environment(
    *,
    platform_name: str | None = None,
    platform_release: str | None = None,
    platform_version: str | None = None,
    python_version: str | None = None,
    package_versions: Mapping[str, str] | None = None,
) -> list[str]:
    actual_platform = platform.system() if platform_name is None else platform_name
    actual_release = platform.release() if platform_release is None else platform_release
    actual_platform_version = (
        platform.version() if platform_version is None else platform_version
    )
    actual_python = platform.python_version() if python_version is None else python_version
    violations: list[str] = []

    if actual_platform != CANONICAL_PLATFORM:
        violations.append(
            f"canonical environment requires Windows, found {actual_platform}"
        )
    else:
        release_generation = actual_release.split(".", 1)[0]
        kernel_generation = actual_platform_version.split(".", 1)[0]
        if (
            release_generation not in CANONICAL_WINDOWS_RELEASES
            or kernel_generation != "10"
        ):
            violations.append(
                "canonical environment requires Windows 10 or 11, "
                f"found release {actual_release}, version {actual_platform_version}"
            )
    if actual_python != CANONICAL_PYTHON:
        violations.append(
            f"canonical environment requires Python {CANONICAL_PYTHON}, "
            f"found {actual_python}"
        )

    for package, expected_version in CANONICAL_PACKAGES.items():
        try:
            if package_versions is None:
                actual_version = metadata.version(package)
            else:
                actual_version = package_versions[package]
        except (KeyError, metadata.PackageNotFoundError):
            violations.append(
                f"canonical environment package is not installed: {package}"
            )
            continue
        if actual_version != expected_version:
            violations.append(
                f"canonical environment requires {package} {expected_version}, "
                f"found {actual_version}"
            )
    return violations


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Verify the MO-CPP public release")
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--zip", dest="zip_path", type=Path)
    parser.add_argument("--canonical", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    root = args.root
    manifest_path = args.manifest
    if not manifest_path.is_absolute():
        manifest_path = root / manifest_path

    canonical_violations = (
        verify_canonical_environment() if args.canonical else []
    )
    violations: list[str] = list(canonical_violations)
    enforce_canonical_hashes = args.canonical and not canonical_violations
    try:
        manifest = read_manifest(manifest_path)
    except (OSError, ValueError) as exc:
        violations.append(f"manifest: {exc}")
    else:
        if args.zip_path is None:
            violations.extend(
                verify_tree(
                    root, manifest, canonical=enforce_canonical_hashes
                )
            )
        else:
            violations.extend(
                verify_zip(
                    args.zip_path,
                    root,
                    manifest,
                    canonical=enforce_canonical_hashes,
                )
            )

    for violation in violations:
        print(f"VIOLATION: {violation}")
    return 1 if violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
