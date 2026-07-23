from __future__ import annotations

import hashlib
import importlib.util
import json
import stat
import struct
import warnings
import zipfile
import zlib
from pathlib import Path

import pytest


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
VERIFIER_PATH = PACKAGE_ROOT / "scripts" / "verify_release.py"
MANIFEST_PATH = PACKAGE_ROOT / "release_manifest.txt"
FORWARD_SLASH = chr(47)
BACKSLASH = chr(92)
COLON = chr(58)
ASCII_CONTROL_CODEPOINTS = tuple(range(0x20)) + (0x7F,)
ZIP_EOCD_SIGNATURE = b"PK" + bytes((5, 6))
ZIP64_LOCATOR_SIGNATURE = b"PK" + bytes((6, 7))
ZIP_CENTRAL_DIRECTORY_SIGNATURE = b"PK" + bytes((1, 2))


def load_verifier():
    spec = importlib.util.spec_from_file_location("mocpp_verify_release", VERIFIER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


verifier = load_verifier()


EXPECTED_RELEASE_PATHS = (
    ".gitignore",
    "LICENSE",
    "README.md",
    "requirements.txt",
    "release_manifest.txt",
    "reference_outputs.json",
    "main.py",
    "metrics.py",
    "real_map_builder.py",
    "mo_cpp_experiment_runner.py",
    "configs/figure_cases.csv",
    "coverage-path-planning-main/coverage_planner.py",
    "coverage-path-planning-main/CCP+MO_Astar/coverage_planner_ma_v3.py",
    "scripts/_common.py",
    "scripts/render_fig6.py",
    "scripts/render_fig9.py",
    "scripts/render_fig10.py",
    "scripts/run_rq4_ablation.py",
    "scripts/verify_release.py",
    "tests/test_run.py",
    "tests/test_images_only_outputs.py",
    "tests/test_release_verification.py",
    "figures/fig6/fig6_coverage_methods.png",
    "figures/fig6/cases/A1_comparison.png",
    "figures/fig6/cases/A4_comparison.png",
    "figures/fig9/fig9_representative_scenarios.png",
    "figures/fig10/rq4_ablation/A2_rq4_ablation.png",
    "figures/fig10/rq4_ablation/A3_rq4_ablation.png",
    "figures/fig10/rq4_ablation/A5_rq4_ablation.png",
)


def write_files(root: Path, files: dict[str, str | bytes]) -> tuple[str, ...]:
    for relative, content in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(content, encoding="utf-8", newline="")
    return tuple(files)


@pytest.fixture
def csv_golden_fixture(tmp_path: Path) -> dict[str, object]:
    root = tmp_path / "release"
    root.mkdir()
    csv_path = root / "raw_results" / "results.csv"
    csv_path.parent.mkdir()
    golden_path = root / "golden_results.json"
    golden = {
        "version": 1,
        "csv_outputs": [
            {
                "path": "raw_results/results.csv",
                "schema": [
                    {"name": "case_id", "type": "string"},
                    {"name": "method", "type": "string"},
                    {"name": "status", "type": "string"},
                    {"name": "steps", "type": "integer"},
                    {"name": "score", "type": "float"},
                ],
                "key_columns": ["case_id", "method"],
                "rows": [
                    {
                        "case_id": "A1",
                        "method": "PSC + A*",
                        "status": "ok",
                        "steps": 7,
                        "score": 1.25,
                    },
                    {
                        "case_id": "A1",
                        "method": "MO-CPP",
                        "status": "ok",
                        "steps": 9,
                        "score": 2.5,
                    },
                ],
            }
        ],
    }
    csv_path.write_text(
        "case_id,method,status,steps,score\n"
        "A1,MO-CPP,ok,9,2.5000009\n"
        "A1,PSC + A*,ok,7,1.2500009\n",
        encoding="utf-8",
        newline="",
    )
    golden_path.write_text(
        json.dumps(golden, indent=2) + "\n", encoding="utf-8", newline=""
    )
    (root / "release_manifest.txt").write_text(
        "release_manifest.txt\ngolden_results.json\nraw_results/results.csv\n",
        encoding="utf-8",
        newline="",
    )
    return {
        "root": root,
        "csv_path": csv_path,
        "golden_path": golden_path,
        "golden": golden,
    }


@pytest.fixture
def png_reference_fixture(tmp_path: Path) -> dict[str, object]:
    from PIL import Image

    root = tmp_path / "release"
    root.mkdir()
    png_path = root / "plot.png"
    reference_path = root / "reference_outputs.json"
    Image.new("RGB", (3, 2), color=(25, 50, 75)).save(png_path, format="PNG")
    digest = hashlib.sha256(png_path.read_bytes()).hexdigest()
    references = {
        "version": 1,
        "png_outputs": [
            {
                "path": "plot.png",
                "width": 3,
                "height": 2,
                "sha256": digest,
            }
        ],
    }
    reference_path.write_text(
        json.dumps(references, indent=2) + "\n", encoding="utf-8", newline=""
    )
    (root / "release_manifest.txt").write_text(
        "release_manifest.txt\nreference_outputs.json\nplot.png\n",
        encoding="utf-8",
        newline="",
    )
    return {
        "root": root,
        "png_path": png_path,
        "reference_path": reference_path,
        "references": references,
    }


def write_archive(path: Path, files: dict[str, str | bytes]) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for relative, content in files.items():
            archive.writestr(relative, content)


class MetadataOnlyArchive:
    def __init__(self, infos: tuple[zipfile.ZipInfo, ...]):
        self.infos = infos
        self.opened: list[str] = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False

    def infolist(self) -> list[zipfile.ZipInfo]:
        return list(self.infos)

    def open(self, info, *args, **kwargs):
        name = getattr(info, "filename", str(info))
        self.opened.append(name)
        raise AssertionError(f"ZIP payload accessed before metadata rejection: {name}")


def zip_info_with_sizes(
    name: str, *, uncompressed: int, compressed: int
) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name)
    info.file_size = uncompressed
    info.compress_size = compressed
    return info


def zip_limit_cases() -> tuple[tuple[str, tuple[zipfile.ZipInfo, ...], str], ...]:
    mib = 1024 * 1024
    return (
        (
            "members",
            tuple(
                zip_info_with_sizes(f"entry-{index}.txt", uncompressed=0, compressed=0)
                for index in range(257)
            ),
            "member count exceeds limit 256",
        ),
        (
            "single-size",
            (
                zip_info_with_sizes(
                    "large.txt", uncompressed=20 * mib + 1, compressed=20 * mib + 1
                ),
            ),
            "member uncompressed size exceeds limit",
        ),
        (
            "total-size",
            tuple(
                zip_info_with_sizes(
                    f"part-{index}.txt", uncompressed=20 * mib, compressed=20 * mib
                )
                for index in range(6)
            ),
            "total uncompressed size exceeds limit",
        ),
        (
            "ratio",
            (zip_info_with_sizes("ratio.txt", uncompressed=201, compressed=1),),
            "compression ratio exceeds limit 200",
        ),
    )


def install_forbidden_zipfile_open(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    opened: list[bool] = []

    def forbidden_open(*args, **kwargs):
        opened.append(True)
        raise AssertionError("ZipFile must not open a preflight-rejected archive")

    monkeypatch.setattr(verifier.zipfile, "ZipFile", forbidden_open)
    return opened


def assert_violation_contains(violations: list[str], *parts: str) -> None:
    lowered_parts = tuple(part.lower() for part in parts)
    matches = [
        violation
        for violation in violations
        if all(part in violation.lower() for part in lowered_parts)
    ]
    assert len(matches) == 1, (
        f"expected exactly one violation containing {parts!r}; "
        f"found {len(matches)} in {violations!r}"
    )


def test_assert_violation_contains_requires_one_message_with_all_parts():
    with pytest.raises(AssertionError):
        assert_violation_contains(
            ["first violation: shared marker", "second violation: shared marker"],
            "shared marker",
        )
    with pytest.raises(AssertionError):
        assert_violation_contains(
            ["first violation: alpha", "second violation: beta"], "alpha", "beta"
        )


def sensitive_payloads() -> tuple[tuple[str, str, str], ...]:
    token_suffix = "A1b2C3d4E5f6G7h8J9k0"
    return (
        (
            "key-header",
            "-" * 5 + "BEGIN " + "PRIVATE" + " KEY" + "-" * 5,
            "private-key header",
        ),
        ("token-a", "".join(("s", "k", "-")) + token_suffix, "common API-token prefix"),
        ("token-b", "".join(("g", "h", "p", "_")) + token_suffix, "common API-token prefix"),
        ("token-c", "".join(("github", "_pat", "_")) + token_suffix, "common API-token prefix"),
        (
            "token-d",
            "".join(("A", "K", "I", "A")) + token_suffix[:16].upper(),
            "common API-token prefix",
        ),
        ("token-e", "".join(("x", "o", "x", "b", "-")) + token_suffix, "common API-token prefix"),
        ("token-f", "".join(("A", "I", "z", "a")) + token_suffix, "common API-token prefix"),
        ("mail", "researcher" + chr(64) + "example.org", "email address"),
        (
            "win-user",
            "C:" + BACKSLASH + "Users" + BACKSLASH + "alice" + BACKSLASH + "data.csv",
            "Windows absolute path",
        ),
        (
            "linux-user",
            FORWARD_SLASH + "home" + FORWARD_SLASH + "alice/data.csv",
            "absolute user path",
        ),
        (
            "mac-user",
            FORWARD_SLASH + "Users" + FORWARD_SLASH + "alice/data.csv",
            "absolute user path",
        ),
        (
            "geo-north",
            ("lati" + "tude") + ": 31.2",
            ("lati" + "tude") + FORWARD_SLASH + ("longi" + "tude") + " label",
        ),
        (
            "geo-east",
            ("longi" + "tude") + " = 121.5",
            ("lati" + "tude") + FORWARD_SLASH + ("longi" + "tude") + " label",
        ),
    )


def unsafe_path_and_url_payloads() -> tuple[tuple[str, str, str], ...]:
    scheme_separator = COLON + FORWARD_SLASH * 2
    return (
        ("drive", "D:" + BACKSLASH + "projects" + BACKSLASH + "results.csv", "absolute"),
        (
            "unc",
            BACKSLASH * 2 + "server" + BACKSLASH + "share" + BACKSLASH + "data.csv",
            "unc",
        ),
        ("posix", FORWARD_SLASH + "etc" + FORWARD_SLASH + "release.conf", "absolute"),
        (
            "home-case",
            FORWARD_SLASH + "HOME" + FORWARD_SLASH + "owner/data.csv",
            "absolute user path",
        ),
        (
            "users-case",
            FORWARD_SLASH + "uSeRs" + FORWARD_SLASH + "owner/data.csv",
            "absolute user path",
        ),
        (
            "parent-posix",
            "docs" + FORWARD_SLASH + ".." + FORWARD_SLASH + "private.txt",
            "parent traversal",
        ),
        (
            "parent-win",
            "docs" + BACKSLASH + ".." + BACKSLASH + "private.txt",
            "parent traversal",
        ),
        ("plain-http", "http" + scheme_separator + "example.org/data", "non-https"),
        ("file-url", "file" + scheme_separator + FORWARD_SLASH + "tmp/data", "non-https"),
        ("mail-url", "mailto" + COLON + "owner-at-example.org", "non-https"),
        ("local-https", "https" + scheme_separator + "localhost/data", "public https"),
        (
            "private-https",
            "https" + scheme_separator + "192.168.1.10/data",
            "public https",
        ),
    )


def windows_unsafe_release_paths() -> tuple[str, ...]:
    separator = chr(47)
    colon = chr(58)
    space = chr(32)
    return (
        "CON",
        "prn.txt",
        "folder" + separator + "AUX.csv",
        "COM1.log",
        "com9",
        "LPT1.txt",
        "lpt9",
        "NUL.json",
        "safe.txt" + colon + "stream",
        "folder" + colon + "stream" + separator + "file.txt",
        "folder" + "." + separator + "file.txt",
        "folder" + space + separator + "file.txt",
        "file" + ".",
        "file" + space,
    )


def opaque_non_https_payloads() -> tuple[tuple[str, str], ...]:
    bodies = {
        "http": "example.org/path",
        "ftp": "downloads.example.org/archive",
        "ssh": "host/repository",
        "javascript": "alert(1)",
        "git": "repository",
        "file": "relative/path",
        "data": "text/plain,hello",
        "mailto": "owner-at-example.org",
        "tel": "+12025550123",
        "urn": "isbn" + COLON + "9780000000000",
        "ws": "example.org/socket",
        "wss": "example.org/socket",
        "s3": "private-bucket/path",
        "ldap": "cn=owner,dc=internal",
        "sip": "owner-at-host",
        "geo": "31.2,121.5",
        "customproto": "opaque-value",
    }
    return tuple((scheme, scheme + COLON + body) for scheme, body in bodies.items())


def allowed_code_colon_payloads() -> tuple[tuple[str, str], ...]:
    return (
        ("slice", "subset = characters[start" + COLON + "end]\n"),
        (
            "multi-axis-slice",
            "out[rd0" + COLON + "rd1, cd0" + COLON + "cd1] = source\n",
        ),
        ("annotation", "mapping" + COLON + " dict[str, int] = {}\n"),
        ("dict", "item = {'key'" + COLON + " 'value'}\n"),
        ("label", "ready" + COLON + "\n"),
        (
            "escaped-source-label",
            'message = "Trajectory data' + COLON + BACKSLASH + 'n"\n',
        ),
        (
            "percentage-format",
            'summary = f"{run.coverage' + COLON + '.2%}"\n',
        ),
        ("hex-format", 'value = f"{codepoint' + COLON + '02x}"\n'),
        (
            "regex-fragment",
            "pattern = r'[" + "A-Z0-9" + COLON + FORWARD_SLASH + "]'\n",
        ),
    )


def test_release_manifest_lists_exact_eventual_design_paths():
    entries = verifier.read_manifest(MANIFEST_PATH)

    assert entries == EXPECTED_RELEASE_PATHS
    assert len(entries) == len(set(entries)) == 29
    assert not any(path.endswith(".gitkeep") for path in entries)
    assert not any("coverage_methods_comparison" in path for path in entries)
    assert not any("representative_scenarios_comparison" in path for path in entries)
    assert not any("ablation1" in path for path in entries)


def test_public_release_surface_contains_no_generated_result_files():
    generated_results = {
        entry
        for entry in EXPECTED_RELEASE_PATHS
        if entry.startswith(("raw_results/", "tables/"))
        or entry.endswith(("golden_results.json",))
    }

    assert generated_results == set()


def test_golden_csv_accepts_stable_keys_and_float_tolerance(csv_golden_fixture):
    assert verifier.verify_golden_results(
        csv_golden_fixture["root"], csv_golden_fixture["golden_path"]
    ) == []


@pytest.mark.parametrize(
    ("header", "expected"),
    (
        ("case_id,method,status,steps", "missing column"),
        ("case_id,method,status,steps,score,notes", "extra column"),
        ("method,case_id,status,steps,score", "schema"),
    ),
)
def test_golden_csv_rejects_missing_extra_or_reordered_columns(
    csv_golden_fixture, header: str, expected: str
):
    csv_golden_fixture["csv_path"].write_text(
        header + "\nA1,MO-CPP,ok,9,2.5,unused\n",
        encoding="utf-8",
        newline="",
    )

    violations = verifier.verify_golden_results(
        csv_golden_fixture["root"], csv_golden_fixture["golden_path"]
    )

    assert_violation_contains(violations, "results.csv", expected)


@pytest.mark.parametrize(
    ("rows", "expected"),
    (
        ("A1,MO-CPP,ok,9,2.5\n", "missing row"),
        (
            "A1,MO-CPP,ok,9,2.5\n"
            "A1,PSC + A*,ok,7,1.25\n"
            "A2,MO-CPP,ok,4,1.0\n",
            "extra row",
        ),
        (
            "A1,MO-CPP,ok,9,2.5\n"
            "A1,MO-CPP,ok,9,2.5\n",
            "duplicate key",
        ),
    ),
)
def test_golden_csv_rejects_missing_extra_or_duplicate_keyed_rows(
    csv_golden_fixture, rows: str, expected: str
):
    csv_golden_fixture["csv_path"].write_text(
        "case_id,method,status,steps,score\n" + rows,
        encoding="utf-8",
        newline="",
    )

    violations = verifier.verify_golden_results(
        csv_golden_fixture["root"], csv_golden_fixture["golden_path"]
    )

    assert_violation_contains(violations, "results.csv", expected)


@pytest.mark.parametrize(
    ("row", "expected"),
    (
        ("A1,MO-CPP,not-ok,9,2.5", "status"),
        ("A1,MO-CPP,ok,10,2.5", "steps"),
        ("A1,MO-CPP,ok,9,2.5000011", "score"),
        ("A1,MO-CPP,ok,9,nan", "finite"),
    ),
)
def test_golden_csv_rejects_exact_field_mismatches_and_nonfinite_floats(
    csv_golden_fixture, row: str, expected: str
):
    csv_golden_fixture["csv_path"].write_text(
        "case_id,method,status,steps,score\n"
        f"{row}\n"
        "A1,PSC + A*,ok,7,1.25\n",
        encoding="utf-8",
        newline="",
    )

    violations = verifier.verify_golden_results(
        csv_golden_fixture["root"], csv_golden_fixture["golden_path"]
    )

    assert_violation_contains(violations, "results.csv", expected)


def test_golden_csv_enforces_row_order_without_stable_keys(csv_golden_fixture):
    golden = csv_golden_fixture["golden"]
    del golden["csv_outputs"][0]["key_columns"]
    csv_golden_fixture["golden_path"].write_text(
        json.dumps(golden, indent=2) + "\n", encoding="utf-8", newline=""
    )

    violations = verifier.verify_golden_results(
        csv_golden_fixture["root"], csv_golden_fixture["golden_path"]
    )

    assert_violation_contains(violations, "results.csv", "row 1", "method")


def test_golden_references_report_manifest_output_omissions(csv_golden_fixture):
    golden = csv_golden_fixture["golden"]
    golden["csv_outputs"] = []
    csv_golden_fixture["golden_path"].write_text(
        json.dumps(golden, indent=2) + "\n", encoding="utf-8", newline=""
    )

    violations = verifier.verify_golden_results(
        csv_golden_fixture["root"], csv_golden_fixture["golden_path"]
    )

    assert_violation_contains(
        violations, "missing", "golden", "raw_results/results.csv"
    )


def test_golden_references_report_entries_not_in_manifest(csv_golden_fixture):
    golden = csv_golden_fixture["golden"]
    extra = json.loads(json.dumps(golden["csv_outputs"][0]))
    extra["path"] = "tables/unlisted.csv"
    golden["csv_outputs"].append(extra)
    extra_path = csv_golden_fixture["root"] / "tables" / "unlisted.csv"
    extra_path.parent.mkdir()
    extra_path.write_bytes(csv_golden_fixture["csv_path"].read_bytes())
    csv_golden_fixture["golden_path"].write_text(
        json.dumps(golden, indent=2) + "\n", encoding="utf-8", newline=""
    )

    violations = verifier.verify_golden_results(
        csv_golden_fixture["root"], csv_golden_fixture["golden_path"]
    )

    assert_violation_contains(violations, "extra", "golden", "tables/unlisted.csv")


def test_png_references_decode_and_match_dimensions_and_canonical_hash(
    png_reference_fixture,
):
    assert verifier.verify_reference_outputs(
        png_reference_fixture["root"],
        png_reference_fixture["reference_path"],
        canonical=True,
    ) == []


def test_png_references_ignore_hash_outside_canonical_mode(png_reference_fixture):
    references = png_reference_fixture["references"]
    references["png_outputs"][0]["sha256"] = "not-a-digest"
    png_reference_fixture["reference_path"].write_text(
        json.dumps(references, indent=2) + "\n", encoding="utf-8", newline=""
    )

    assert verifier.verify_reference_outputs(
        png_reference_fixture["root"],
        png_reference_fixture["reference_path"],
        canonical=False,
    ) == []
    assert_violation_contains(
        verifier.verify_reference_outputs(
            png_reference_fixture["root"],
            png_reference_fixture["reference_path"],
            canonical=True,
        ),
        "plot.png",
        "sha-256",
    )


def test_png_references_enforce_dimensions_in_noncanonical_mode(
    png_reference_fixture,
):
    references = png_reference_fixture["references"]
    references["png_outputs"][0]["width"] = 4
    png_reference_fixture["reference_path"].write_text(
        json.dumps(references, indent=2) + "\n", encoding="utf-8", newline=""
    )

    violations = verifier.verify_reference_outputs(
        png_reference_fixture["root"],
        png_reference_fixture["reference_path"],
        canonical=False,
    )

    assert_violation_contains(violations, "plot.png", "dimensions")


def test_png_references_reject_undecodable_files_in_noncanonical_mode(
    png_reference_fixture,
):
    png_reference_fixture["png_path"].write_bytes(b"not a PNG")

    violations = verifier.verify_reference_outputs(
        png_reference_fixture["root"],
        png_reference_fixture["reference_path"],
        canonical=False,
    )

    assert_violation_contains(violations, "plot.png", "decode")


def test_png_references_report_manifest_output_omissions(png_reference_fixture):
    references = png_reference_fixture["references"]
    references["png_outputs"] = []
    png_reference_fixture["reference_path"].write_text(
        json.dumps(references, indent=2) + "\n", encoding="utf-8", newline=""
    )

    violations = verifier.verify_reference_outputs(
        png_reference_fixture["root"],
        png_reference_fixture["reference_path"],
        canonical=False,
    )

    assert_violation_contains(violations, "missing", "PNG", "plot.png")


def test_png_references_report_entries_not_in_manifest(png_reference_fixture):
    references = png_reference_fixture["references"]
    extra = dict(references["png_outputs"][0])
    extra["path"] = "figures/unlisted.png"
    references["png_outputs"].append(extra)
    extra_path = png_reference_fixture["root"] / "figures" / "unlisted.png"
    extra_path.parent.mkdir()
    extra_path.write_bytes(png_reference_fixture["png_path"].read_bytes())
    png_reference_fixture["reference_path"].write_text(
        json.dumps(references, indent=2) + "\n", encoding="utf-8", newline=""
    )

    violations = verifier.verify_reference_outputs(
        png_reference_fixture["root"],
        png_reference_fixture["reference_path"],
        canonical=False,
    )

    assert_violation_contains(
        violations, "extra", "PNG", "figures/unlisted.png"
    )


def test_tree_and_cli_integrate_optional_references(
    png_reference_fixture,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
):
    root = png_reference_fixture["root"]
    references = png_reference_fixture["references"]
    references["png_outputs"][0]["sha256"] = "0" * 64
    png_reference_fixture["reference_path"].write_text(
        json.dumps(references, indent=2) + "\n", encoding="utf-8", newline=""
    )
    manifest = write_files(
        root,
        {
            "release_manifest.txt": (
                "release_manifest.txt\nreference_outputs.json\nplot.png\n"
            ),
        },
    )
    manifest = verifier.read_manifest(root / manifest[0])

    assert verifier.verify_tree(root, manifest, canonical=False) == []
    assert_violation_contains(
        verifier.verify_tree(root, manifest, canonical=True), "plot.png", "sha-256"
    )

    monkeypatch.setattr(verifier, "verify_canonical_environment", lambda: [])
    result = verifier.main(
        [
            "--root",
            str(root),
            "--manifest",
            "release_manifest.txt",
            "--canonical",
        ]
    )
    assert result == 1
    assert "SHA-256" in capsys.readouterr().out


def test_cli_failed_canonical_preflight_skips_hash_but_checks_dimensions(
    png_reference_fixture,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
):
    references = png_reference_fixture["references"]
    references["png_outputs"][0]["width"] = 4
    references["png_outputs"][0]["sha256"] = "0" * 64
    png_reference_fixture["reference_path"].write_text(
        json.dumps(references, indent=2) + "\n", encoding="utf-8", newline=""
    )
    monkeypatch.setattr(
        verifier,
        "verify_canonical_environment",
        lambda: ["canonical environment: test mismatch"],
    )

    result = verifier.main(
        [
            "--root",
            str(png_reference_fixture["root"]),
            "--manifest",
            "release_manifest.txt",
            "--canonical",
        ]
    )

    output = capsys.readouterr().out
    assert result == 1
    assert "canonical environment: test mismatch" in output
    assert "dimensions mismatch" in output
    assert "SHA-256 mismatch" not in output


def test_tree_integrates_optional_references_with_a_relative_root(
    png_reference_fixture,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    root = png_reference_fixture["root"]
    manifest_path = root / "release_manifest.txt"
    manifest_path.write_text(
        "release_manifest.txt\nreference_outputs.json\nplot.png\n",
        encoding="utf-8",
        newline="",
    )
    monkeypatch.chdir(tmp_path)

    violations = verifier.verify_tree(
        Path("release"), verifier.read_manifest(manifest_path)
    )

    assert violations == []


@pytest.mark.parametrize(
    "relative",
    ("scripts/verify_release.py", "tests/test_release_verification.py"),
)
def test_manifest_listed_scanner_files_pass_text_policy_self_scan(relative: str):
    assert relative in verifier.read_manifest(MANIFEST_PATH)

    assert verifier._text_violations(relative, PACKAGE_ROOT / relative) == []


def test_read_manifest_normalizes_relative_paths(tmp_path: Path):
    manifest = tmp_path / "manifest.txt"
    contents = (
        "docs"
        + BACKSLASH
        + "guide.md\n."
        + FORWARD_SLASH
        + "src"
        + FORWARD_SLASH * 2
        + "main.py\n\n"
    )
    manifest.write_text(contents, encoding="utf-8")

    assert verifier.read_manifest(manifest) == ("docs/guide.md", "src/main.py")


@pytest.mark.parametrize(
    "contents",
    (
        "safe"
        + FORWARD_SLASH
        + "file.txt\nsafe"
        + BACKSLASH
        + "file.txt\n",
        FORWARD_SLASH + "etc/settings.ini\n",
        "C:" + BACKSLASH + "Users" + BACKSLASH + "name" + BACKSLASH + "file.txt\n",
        BACKSLASH * 2 + "server" + BACKSLASH + "share" + BACKSLASH + "file.txt\n",
        "safe" + FORWARD_SLASH + ".." + FORWARD_SLASH + "private.txt\n",
    ),
    ids=("duplicate", "posix-absolute", "drive-absolute", "unc", "parent"),
)
def test_read_manifest_rejects_ambiguous_or_unsafe_paths(tmp_path: Path, contents: str):
    manifest = tmp_path / "manifest.txt"
    manifest.write_text(contents, encoding="utf-8")

    with pytest.raises(ValueError):
        verifier.read_manifest(manifest)


def test_read_manifest_rejects_casefold_path_collisions(tmp_path: Path):
    manifest = tmp_path / "manifest.txt"
    manifest.write_text("README.md\nreadme.md\n", encoding="utf-8")

    with pytest.raises(ValueError, match="case-insensitive"):
        verifier.read_manifest(manifest)


@pytest.mark.parametrize("unsafe_path", windows_unsafe_release_paths())
def test_read_manifest_rejects_windows_unsafe_components(
    tmp_path: Path, unsafe_path: str
):
    manifest = tmp_path / "manifest.txt"
    manifest.write_text(unsafe_path + "\n", encoding="utf-8", newline="")

    with pytest.raises(ValueError, match="Windows-unsafe"):
        verifier.read_manifest(manifest)


@pytest.mark.parametrize("unsafe_path", windows_unsafe_release_paths())
def test_verify_tree_rejects_windows_unsafe_manifest_paths(
    tmp_path: Path, unsafe_path: str
):
    violations = verifier.verify_tree(tmp_path, (unsafe_path,))

    assert_violation_contains(violations, "manifest", "windows-unsafe")


@pytest.mark.parametrize("codepoint", ASCII_CONTROL_CODEPOINTS)
def test_verify_tree_rejects_every_ascii_control_in_manifest_components(
    tmp_path: Path, codepoint: int
):
    unsafe_path = "bad" + chr(codepoint) + "name.txt"

    violations = verifier.verify_tree(tmp_path, (unsafe_path,))

    assert_violation_contains(violations, "manifest", "ascii control")


@pytest.mark.parametrize("codepoint", ASCII_CONTROL_CODEPOINTS)
def test_verify_tree_rejects_every_ascii_control_in_discovered_paths(
    tmp_path: Path, codepoint: int, monkeypatch: pytest.MonkeyPatch
):
    unsafe_name = "bad" + chr(codepoint) + "name.txt"

    def fake_walk(*args, **kwargs):
        return iter(((str(tmp_path), [], [unsafe_name]),))

    monkeypatch.setattr(verifier.os, "walk", fake_walk)

    violations = verifier.verify_tree(tmp_path, ())

    assert_violation_contains(violations, "tree path", "ascii control")


def test_verify_tree_accepts_exact_safe_tree_and_public_references(tmp_path: Path):
    content = "Read docs/guide.md and https://example.org/public/spec for details.\n"
    manifest = write_files(tmp_path, {"README.md": content, "src/main.py": "VALUE = 1\n"})

    assert verifier.verify_tree(tmp_path, manifest) == []


def test_verify_tree_reports_missing_manifest_paths(tmp_path: Path):
    write_files(tmp_path, {"present.txt": "safe\n"})

    violations = verifier.verify_tree(tmp_path, ("present.txt", "missing.txt"))

    assert_violation_contains(violations, "missing", "missing.txt")


def test_verify_tree_reports_extra_paths(tmp_path: Path):
    write_files(tmp_path, {"expected.txt": "safe\n", "extra.txt": "safe\n"})

    violations = verifier.verify_tree(tmp_path, ("expected.txt",))

    assert_violation_contains(violations, "extra", "extra.txt")


def test_verify_tree_rejects_symlinks_without_requiring_windows_link_privileges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    target = tmp_path / "linked.txt"
    target.write_text("safe\n", encoding="utf-8")
    original = Path.is_symlink

    def fake_is_symlink(path: Path) -> bool:
        return path == target or original(path)

    monkeypatch.setattr(Path, "is_symlink", fake_is_symlink)

    violations = verifier.verify_tree(tmp_path, ("linked.txt",))

    assert_violation_contains(violations, "symlink", "linked.txt")


def test_path_is_junction_uses_available_path_probe():
    class JunctionProbe:
        def is_junction(self) -> bool:
            return True

    assert verifier._path_is_junction(JunctionProbe()) is True


def test_verify_tree_rejects_junction_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(verifier, "_path_is_junction", lambda path: path == tmp_path)

    violations = verifier.verify_tree(tmp_path, ())

    assert_violation_contains(violations, "junction root", str(tmp_path))


def test_verify_tree_rejects_and_prunes_walked_junctions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    junction = tmp_path / "linked"
    email = "owner" + chr(64) + "example.org"
    manifest = write_files(junction, {"nested.txt": email + "\n"})
    monkeypatch.setattr(verifier, "_path_is_junction", lambda path: path == junction)

    violations = verifier.verify_tree(tmp_path, tuple("linked/" + name for name in manifest))

    assert_violation_contains(violations, "junction", "linked")
    assert not any("nested.txt" in violation and "text policy" in violation for violation in violations)


def test_verify_tree_rejects_casefold_path_collisions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    (tmp_path / "README.md").write_text("safe\n", encoding="utf-8")

    def fake_walk(*args, **kwargs):
        return iter(((str(tmp_path), [], ["README.md", "readme.md"]),))

    monkeypatch.setattr(verifier.os, "walk", fake_walk)

    violations = verifier.verify_tree(tmp_path, ("README.md",))

    assert_violation_contains(
        violations, "case-insensitive tree path collision", "README.md", "readme.md"
    )


@pytest.mark.parametrize(
    "directory",
    (".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".cache", "cache"),
)
def test_verify_tree_rejects_repository_and_cache_directories(tmp_path: Path, directory: str):
    relative = f"{directory}{FORWARD_SLASH}kept.txt"
    manifest = write_files(tmp_path, {relative: "safe\n"})

    violations = verifier.verify_tree(tmp_path, manifest)

    assert_violation_contains(violations, "forbidden directory", directory)


def test_verify_tree_prunes_forbidden_directories_after_reporting(tmp_path: Path):
    email = "owner" + chr(64) + "example.org"
    write_files(tmp_path, {".cache/secret.txt": email + "\n"})

    violations = verifier.verify_tree(tmp_path, ())

    assert_violation_contains(violations, "forbidden directory", ".cache")
    assert not any("secret.txt" in violation for violation in violations)


def test_verify_tree_rejects_git_metadata_file_even_when_manifest_listed(tmp_path: Path):
    manifest = write_files(tmp_path, {".git": "gitdir: relative/worktree\n"})

    violations = verifier.verify_tree(tmp_path, manifest)

    assert_violation_contains(violations, ".git", "git metadata")


FORBIDDEN_FILE_NAMES = tuple(
    ["artifact." + suffix for suffix in ("pyc", "pyo", "tmp", "temp", "bak", "swp")]
    + ["artifact." + suffix for suffix in ("pcd", "ply", "las", "laz")]
    + ["artifact." + suffix for suffix in ("doc", "docx", "pdf", "ppt", "pptx", "xls", "xlsx")]
    + ["editor-file" + "~", "~" + "$draft.txt"]
)


@pytest.mark.parametrize("filename", FORBIDDEN_FILE_NAMES)
def test_verify_tree_rejects_compiled_temporary_point_cloud_and_document_files(
    tmp_path: Path, filename: str
):
    manifest = write_files(tmp_path, {filename: b"safe-looking bytes"})

    violations = verifier.verify_tree(tmp_path, manifest)

    assert_violation_contains(violations, filename)


@pytest.mark.parametrize(
    "suffix",
    tuple("." + value for value in ("pyd", "so", "dll", "exe", "dylib", "a", "lib", "o", "obj", "class")),
)
def test_verify_tree_rejects_native_and_adjacent_compiled_artifacts(
    tmp_path: Path, suffix: str
):
    filename = "artifact" + suffix
    manifest = write_files(tmp_path, {filename: "safe-looking placeholder\n"})

    violations = verifier.verify_tree(tmp_path, manifest)

    assert_violation_contains(violations, filename, "compiled")


@pytest.mark.parametrize(
    "case_id,payload,expected", sensitive_payloads(), ids=lambda value: str(value)
)
def test_verify_tree_rejects_sensitive_text_patterns(
    tmp_path: Path, case_id: str, payload: str, expected: str
):
    manifest = write_files(tmp_path, {"notes.txt": "prefix " + payload + " suffix\n"})

    violations = verifier.verify_tree(tmp_path, manifest)

    assert_violation_contains(violations, "notes.txt", expected)


def test_verify_tree_rejects_nul_obscured_token_content(tmp_path: Path):
    token = "".join(("s", "k", "-")) + "A1b2C3d4E5f6G7h8"
    obscured = b"\x00".join(character.encode("ascii") for character in token)
    manifest = write_files(tmp_path, {"notes.txt": obscured})

    violations = verifier.verify_tree(tmp_path, manifest)

    assert_violation_contains(violations, "notes.txt", "nul")


def test_verify_tree_decodes_utf16_and_scans_email_addresses(tmp_path: Path):
    email = "owner" + chr(64) + "example.org"
    manifest = write_files(tmp_path, {"notes.txt": email.encode("utf-16")})

    violations = verifier.verify_tree(tmp_path, manifest)

    assert_violation_contains(violations, "notes.txt", "email")


def test_verify_tree_decodes_utf8_sig_and_scans_email_addresses(tmp_path: Path):
    email = "owner" + chr(64) + "example.org"
    manifest = write_files(tmp_path, {"notes.txt": email.encode("utf-8-sig")})

    violations = verifier.verify_tree(tmp_path, manifest)

    assert_violation_contains(violations, "notes.txt", "email")


def test_verify_tree_rejects_unexpected_non_text_binary(tmp_path: Path):
    binary = bytes((0x89, 0xFF, 0xFE, 0x81, 0x80))
    manifest = write_files(tmp_path, {"payload.bin": binary})

    violations = verifier.verify_tree(tmp_path, manifest)

    assert_violation_contains(violations, "payload.bin", "binary")


@pytest.mark.parametrize(
    "case_id,payload,expected",
    unsafe_path_and_url_payloads(),
    ids=lambda value: str(value),
)
def test_verify_tree_rejects_absolute_traversal_and_nonpublic_url_text(
    tmp_path: Path, case_id: str, payload: str, expected: str
):
    manifest = write_files(tmp_path, {"notes.txt": "prefix " + payload + " suffix\n"})

    violations = verifier.verify_tree(tmp_path, manifest)

    assert_violation_contains(violations, "notes.txt", expected)


def test_verify_tree_permits_repo_relative_docs_and_public_https(tmp_path: Path):
    content = (
        "See docs/release/guide.md and scripts/render_fig6.py.\n"
        "Public reference: https://example.org/releases/specification.html\n"
    )
    manifest = write_files(tmp_path, {"README.md": content})

    assert verifier.verify_tree(tmp_path, manifest) == []


@pytest.mark.parametrize(
    "host",
    (
        "under_score.example.org",
        "service.corp",
        "service.invalid",
        "service.local",
        "service.localhost",
        "service.internal",
        "service.test",
        "service.example",
        "hidden.onion",
        "home.arpa",
        "device.home.arpa",
        "localhost",
        "127.0.0.1",
        "192.168.1.10",
        "[::1]",
    ),
)
def test_verify_tree_rejects_nonpublic_or_reserved_https_hosts(
    tmp_path: Path, host: str
):
    url = (
        "https"
        + COLON
        + FORWARD_SLASH * 2
        + host
        + FORWARD_SLASH
        + "release"
    )
    manifest = write_files(tmp_path, {"notes.txt": url + "\n"})

    violations = verifier.verify_tree(tmp_path, manifest)

    assert_violation_contains(violations, "notes.txt", "URL is not public HTTPS")


@pytest.mark.parametrize(
    "host", ("example.org", "downloads.example.org", "release-assets.example.com")
)
def test_verify_tree_accepts_syntactically_valid_public_https_hosts(
    tmp_path: Path, host: str
):
    url = (
        "https"
        + COLON
        + FORWARD_SLASH * 2
        + host
        + FORWARD_SLASH
        + "release"
    )
    manifest = write_files(tmp_path, {"notes.txt": url + "\n"})

    assert verifier.verify_tree(tmp_path, manifest) == []


@pytest.mark.parametrize(
    "case_id,code_text", allowed_code_colon_payloads(), ids=lambda value: str(value)
)
def test_verify_tree_permits_code_like_colon_syntax(
    tmp_path: Path, case_id: str, code_text: str
):
    manifest = write_files(tmp_path, {"example.py": code_text})

    assert verifier.verify_tree(tmp_path, manifest) == [], case_id


@pytest.mark.parametrize("scheme,payload", opaque_non_https_payloads())
def test_verify_tree_rejects_common_opaque_non_https_schemes(
    tmp_path: Path, scheme: str, payload: str
):
    manifest = write_files(tmp_path, {"notes.txt": payload + "\n"})

    violations = verifier.verify_tree(tmp_path, manifest)

    assert_violation_contains(violations, "non-https", scheme)


def test_verify_tree_permits_env_path_only_in_line_one_python_shebang(tmp_path: Path):
    env_path = FORWARD_SLASH + "usr" + FORWARD_SLASH + "bin" + FORWARD_SLASH + "env"
    source = "#!" + env_path + " python3\nprint('safe')\n"
    manifest = write_files(tmp_path, {"tool.py": source})

    assert verifier.verify_tree(tmp_path, manifest) == []


@pytest.mark.parametrize(
    "source_factory",
    (
        lambda path: "# comment\n#!" + path + " python3\n",
        lambda path: "#!" + path + " bash\n",
    ),
    ids=("not-line-one", "not-python"),
)
def test_verify_tree_rejects_env_path_outside_line_one_python_shebang(
    tmp_path: Path, source_factory
):
    env_path = FORWARD_SLASH + "usr" + FORWARD_SLASH + "bin" + FORWARD_SLASH + "env"
    manifest = write_files(tmp_path, {"tool.py": source_factory(env_path)})

    violations = verifier.verify_tree(tmp_path, manifest)

    assert_violation_contains(violations, "tool.py", "absolute path")


def test_verify_tree_permits_ordinary_data_label_in_source_text(tmp_path: Path):
    source = (
        "message = \"Trajectory "
        + "data"
        + COLON
        + BACKSLASH
        + "n\"\n"
    )
    manifest = write_files(tmp_path, {"planner.py": source})

    assert verifier.verify_tree(tmp_path, manifest) == []


def test_verify_tree_rejects_real_data_uri(tmp_path: Path):
    uri = "data" + COLON + "text/plain;base64,SGVsbG8="
    manifest = write_files(tmp_path, {"notes.txt": uri + "\n"})

    violations = verifier.verify_tree(tmp_path, manifest)

    assert_violation_contains(violations, "notes.txt", "non-https", "data")


@pytest.mark.parametrize(
    "payload",
    (
        ",".join(("case", "lati" + "tude", "longi" + "tude", "status")),
        "robot " + ("lati" + "tude") + " 31.2 degrees",
        "recorded " + ("longi" + "tude") + " 121.5 degrees",
    ),
    ids=("csv-header", "north-word", "east-word"),
)
def test_verify_tree_rejects_coordinate_labels_in_headers_and_word_contexts(
    tmp_path: Path, payload: str
):
    manifest = write_files(tmp_path, {"data.csv": payload + "\n"})

    violations = verifier.verify_tree(tmp_path, manifest)

    expected = ("lati" + "tude") + "/" + ("longi" + "tude")
    assert_violation_contains(violations, "data.csv", expected)


def test_verify_tree_does_not_treat_near_misses_as_exceptions(tmp_path: Path):
    content = (
        "docs/results/table.csv\n"
        "https://downloads.example.org/releases/data.csv\n"
        "contact: researcher at example dot org\n"
        "latitude_value = synthetic_index\n"
    )
    manifest = write_files(tmp_path, {"README.md": content})

    assert verifier.verify_tree(tmp_path, manifest) == []


def test_verify_tree_rejects_nonempty_png_text_metadata(tmp_path: Path):
    from PIL import Image, PngImagePlugin

    image_path = tmp_path / "figure.png"
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("Description", "synthetic fixture")
    Image.new("RGB", (2, 2), "white").save(image_path, pnginfo=metadata)

    violations = verifier.verify_tree(tmp_path, ("figure.png",))

    assert_violation_contains(violations, "png", "metadata", "figure.png")


def test_verify_tree_accepts_png_without_text_metadata(tmp_path: Path):
    from PIL import Image

    image_path = tmp_path / "figure.png"
    Image.new("RGB", (2, 2), "white").save(image_path)

    assert verifier.verify_tree(tmp_path, ("figure.png",)) == []


@pytest.mark.parametrize("bomb_kind", ("error", "warning"))
def test_verify_tree_reports_pillow_decompression_bombs_as_violations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bomb_kind: str
):
    from PIL import Image

    image_path = tmp_path / "figure.png"
    Image.new("RGB", (2, 2), "white").save(image_path)
    original_open = Image.open

    if bomb_kind == "error":
        def bomb_open(path):
            raise Image.DecompressionBombError("simulated oversized image")
    else:
        def bomb_open(path):
            warnings.warn(
                "simulated oversized image", Image.DecompressionBombWarning
            )
            return original_open(path)

    monkeypatch.setattr(Image, "open", bomb_open)

    violations = verifier.verify_tree(tmp_path, ("figure.png",))

    assert_violation_contains(
        violations, "cannot inspect PNG", "figure.png", "decompression bomb"
    )


@pytest.mark.parametrize(
    "case_id,infos,expected",
    zip_limit_cases(),
    ids=("members", "single-size", "total-size", "ratio"),
)
def test_verify_zip_rejects_resource_limit_violations_before_payload_access(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case_id: str,
    infos: tuple[zipfile.ZipInfo, ...],
    expected: str,
):
    source = tmp_path / "source"
    source.mkdir()
    archive = MetadataOnlyArchive(infos)
    archive_path = tmp_path / "release.zip"
    write_archive(archive_path, {})
    monkeypatch.setattr(verifier.zipfile, "ZipFile", lambda *args, **kwargs: archive)

    violations = verifier.verify_zip(archive_path, source, ())

    assert_violation_contains(violations, expected)
    assert archive.opened == [], case_id


def test_verify_zip_raw_preflight_rejects_real_member_overflow_without_opening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    source = tmp_path / "source"
    source.mkdir()
    archive = tmp_path / "release.zip"
    with zipfile.ZipFile(archive, "w") as output:
        for index in range(257):
            output.writestr(f"entry-{index}.txt", b"")

    opened: list[Path] = []

    def forbidden_open(path, *args, **kwargs):
        opened.append(Path(path))
        raise AssertionError("ZipFile must not open a preflight-rejected archive")

    monkeypatch.setattr(verifier.zipfile, "ZipFile", forbidden_open)

    violations = verifier.verify_zip(archive, source, ())

    assert_violation_contains(
        violations, "ZIP preflight", "declared entry count", "257", "256"
    )
    assert opened == []


def test_verify_zip_raw_preflight_counts_real_central_records_despite_eocd_lie(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    source = tmp_path / "source"
    source.mkdir()
    archive = tmp_path / "release.zip"
    with zipfile.ZipFile(archive, "w") as output:
        for index in range(257):
            output.writestr(f"entry-{index}.txt", b"")

    data = bytearray(archive.read_bytes())
    eocd = data.rfind(ZIP_EOCD_SIGNATURE)
    assert eocd >= 0
    struct.pack_into("<HH", data, eocd + 8, 1, 1)
    archive.write_bytes(data)
    opened = install_forbidden_zipfile_open(monkeypatch)

    violations = verifier.verify_zip(archive, source, ())

    assert_violation_contains(
        violations, "ZIP preflight", "central-directory record count", "256"
    )
    assert opened == []


@pytest.mark.parametrize(
    "malformation,expected",
    (("signature", "header signature"), ("length", "record bounds")),
)
def test_verify_zip_raw_preflight_rejects_malformed_central_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    malformation: str,
    expected: str,
):
    source = tmp_path / "source"
    source.mkdir()
    archive = tmp_path / "release.zip"
    write_archive(archive, {"alpha.txt": "alpha\n"})
    data = bytearray(archive.read_bytes())
    eocd = data.rfind(ZIP_EOCD_SIGNATURE)
    assert eocd >= 0
    central_offset = struct.unpack_from("<L", data, eocd + 16)[0]
    assert data[central_offset : central_offset + 4] == ZIP_CENTRAL_DIRECTORY_SIGNATURE
    if malformation == "signature":
        data[central_offset : central_offset + 4] = b"NOPE"
    else:
        struct.pack_into("<H", data, central_offset + 28, 0xFFFF)
    archive.write_bytes(data)
    opened = install_forbidden_zipfile_open(monkeypatch)

    violations = verifier.verify_zip(archive, source, ())

    assert_violation_contains(violations, "ZIP preflight", expected)
    assert opened == []


def test_verify_zip_raw_preflight_rejects_declared_actual_count_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    source = tmp_path / "source"
    source.mkdir()
    archive = tmp_path / "release.zip"
    write_archive(archive, {"alpha.txt": "alpha\n", "beta.txt": "beta\n"})
    data = bytearray(archive.read_bytes())
    eocd = data.rfind(ZIP_EOCD_SIGNATURE)
    assert eocd >= 0
    struct.pack_into("<HH", data, eocd + 8, 1, 1)
    archive.write_bytes(data)
    opened = install_forbidden_zipfile_open(monkeypatch)

    violations = verifier.verify_zip(archive, source, ())

    assert_violation_contains(
        violations, "ZIP preflight", "declared/actual entry count mismatch", "1", "2"
    )
    assert opened == []


def test_verify_zip_raw_preflight_rejects_central_directory_size_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    source = tmp_path / "source"
    source.mkdir()
    archive = tmp_path / "release.zip"
    write_archive(archive, {"alpha.txt": "alpha\n"})
    data = archive.read_bytes()
    eocd = data.rfind(ZIP_EOCD_SIGNATURE)
    assert eocd >= 0
    central_size = struct.unpack_from("<L", data, eocd + 12)[0]
    monkeypatch.setattr(
        verifier, "ZIP_MAX_CENTRAL_DIRECTORY_BYTES", central_size - 1
    )
    opened = install_forbidden_zipfile_open(monkeypatch)

    violations = verifier.verify_zip(archive, source, ())

    assert_violation_contains(
        violations, "ZIP preflight", "central-directory size exceeds limit"
    )
    assert opened == []


@pytest.mark.parametrize("zip64_kind", ("sentinel", "locator"))
def test_verify_zip_raw_preflight_rejects_zip64_without_opening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, zip64_kind: str
):
    source = tmp_path / "source"
    source.mkdir()
    archive = tmp_path / "release.zip"
    write_archive(archive, {})
    data = bytearray(archive.read_bytes())
    eocd = data.rfind(ZIP_EOCD_SIGNATURE)
    assert eocd >= 0
    if zip64_kind == "sentinel":
        struct.pack_into("<HH", data, eocd + 8, 0xFFFF, 0xFFFF)
    else:
        locator = struct.pack("<4sLQL", ZIP64_LOCATOR_SIGNATURE, 0, 0, 1)
        data[eocd:eocd] = locator
    archive.write_bytes(data)

    opened = False

    def forbidden_open(*args, **kwargs):
        nonlocal opened
        opened = True
        raise AssertionError("ZipFile must not open a Zip64 archive")

    monkeypatch.setattr(verifier.zipfile, "ZipFile", forbidden_open)

    violations = verifier.verify_zip(archive, source, ())

    assert_violation_contains(violations, "ZIP preflight", "Zip64")
    assert opened is False


def test_verify_zip_raw_preflight_rejects_compressed_file_size_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    source = tmp_path / "source"
    source.mkdir()
    archive = tmp_path / "release.zip"
    write_archive(archive, {})
    monkeypatch.setattr(verifier, "ZIP_MAX_ARCHIVE_BYTES", archive.stat().st_size - 1)
    opened = False

    def forbidden_open(*args, **kwargs):
        nonlocal opened
        opened = True
        raise AssertionError("ZipFile must not open an oversized archive")

    monkeypatch.setattr(verifier.zipfile, "ZipFile", forbidden_open)

    violations = verifier.verify_zip(archive, source, ())

    assert_violation_contains(violations, "ZIP preflight", "file size exceeds limit")
    assert opened is False


def test_verify_zip_accepts_exact_entries_and_hashes(tmp_path: Path):
    source = tmp_path / "source"
    source.mkdir()
    files = {"alpha.txt": "alpha\n", "nested/beta.txt": b"beta\n"}
    manifest = write_files(source, files)
    archive = tmp_path / "release.zip"
    write_archive(archive, files)

    assert verifier.verify_zip(archive, source, manifest) == []


def test_verify_zip_never_opens_unexpected_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    source = tmp_path / "source"
    source.mkdir()
    manifest = write_files(source, {"alpha.txt": "alpha\n"})
    archive = tmp_path / "release.zip"
    write_archive(archive, {"alpha.txt": "alpha\n", "extra.txt": "extra\n"})
    original_open = verifier.zipfile.ZipFile.open
    opened: list[str] = []

    def tracking_open(zip_file, member, *args, **kwargs):
        opened.append(getattr(member, "filename", str(member)))
        return original_open(zip_file, member, *args, **kwargs)

    monkeypatch.setattr(verifier.zipfile.ZipFile, "open", tracking_open)

    violations = verifier.verify_zip(archive, source, manifest)

    assert_violation_contains(violations, "extra ZIP entry", "extra.txt")
    assert "extra.txt" not in opened


@pytest.mark.parametrize(
    "archive_files,expected",
    (
        ({}, "missing ZIP entry"),
        ({"alpha.txt": "alpha\n", "extra.txt": "safe\n"}, "extra ZIP entry"),
    ),
    ids=("missing", "extra"),
)
def test_verify_zip_requires_exact_entry_names(
    tmp_path: Path, archive_files: dict[str, str], expected: str
):
    source = tmp_path / "source"
    source.mkdir()
    manifest = write_files(source, {"alpha.txt": "alpha\n"})
    archive = tmp_path / "release.zip"
    write_archive(archive, archive_files)

    violations = verifier.verify_zip(archive, source, manifest)

    assert_violation_contains(violations, expected)


@pytest.mark.parametrize(
    "unsafe_name",
    (
        ".." + FORWARD_SLASH + "escape.txt",
        FORWARD_SLASH + "absolute.txt",
        "nested" + BACKSLASH + "file.txt",
        "C:" + FORWARD_SLASH + "rooted.txt",
    ),
    ids=("parent", "posix-absolute", "backslash", "drive"),
)
def test_verify_zip_rejects_unsafe_entry_paths(
    tmp_path: Path, unsafe_name: str, monkeypatch: pytest.MonkeyPatch
):
    source = tmp_path / "source"
    source.mkdir()
    manifest = write_files(source, {"safe.txt": "safe\n"})
    archive = tmp_path / "release.zip"
    if chr(92) in unsafe_name:
        with monkeypatch.context() as patch:
            patch.setattr(zipfile.os, "sep", "/")
            write_archive(archive, {unsafe_name: "safe\n"})
    else:
        write_archive(archive, {unsafe_name: "safe\n"})

    violations = verifier.verify_zip(archive, source, manifest)

    assert_violation_contains(violations, "unsafe", unsafe_name)


@pytest.mark.parametrize("unsafe_name", windows_unsafe_release_paths())
def test_verify_zip_rejects_windows_unsafe_components(
    tmp_path: Path, unsafe_name: str
):
    source = tmp_path / "source"
    source.mkdir()
    manifest = write_files(source, {"safe.txt": "safe\n"})
    archive = tmp_path / "release.zip"
    write_archive(archive, {unsafe_name: "safe\n"})

    violations = verifier.verify_zip(archive, source, manifest)

    assert_violation_contains(violations, "unsafe zip entry", "windows-unsafe")


def test_zip_path_validator_rejects_every_ascii_control_character():
    for codepoint in ASCII_CONTROL_CODEPOINTS:
        unsafe_name = "bad" + chr(codepoint) + "name.txt"

        reason = verifier._unsafe_zip_reason(unsafe_name)

        assert reason is not None
        assert "ASCII control" in reason


@pytest.mark.parametrize("codepoint", (0x01, 0x09, 0x1F, 0x7F))
def test_verify_zip_rejects_ascii_control_entry_names(
    tmp_path: Path, codepoint: int
):
    source = tmp_path / "source"
    source.mkdir()
    manifest = write_files(source, {"safe.txt": "safe\n"})
    unsafe_name = "bad" + chr(codepoint) + "name.txt"
    archive = tmp_path / "release.zip"
    write_archive(archive, {unsafe_name: "safe\n"})

    violations = verifier.verify_zip(archive, source, manifest)

    assert_violation_contains(violations, "unsafe zip entry", "ascii control")


def test_verify_zip_rejects_duplicate_entry_names(tmp_path: Path):
    source = tmp_path / "source"
    source.mkdir()
    manifest = write_files(source, {"alpha.txt": "alpha\n"})
    archive = tmp_path / "release.zip"
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr("alpha.txt", "alpha\n")
        with pytest.warns(UserWarning, match="Duplicate name"):
            output.writestr("alpha.txt", "alpha\n")

    violations = verifier.verify_zip(archive, source, manifest)

    assert_violation_contains(violations, "duplicate", "alpha.txt")


def test_verify_zip_rejects_casefold_path_collisions(tmp_path: Path):
    source = tmp_path / "source"
    source.mkdir()
    manifest = write_files(source, {"README.md": "reviewed\n"})
    archive = tmp_path / "release.zip"
    write_archive(archive, {"README.md": "reviewed\n", "readme.md": "other\n"})

    violations = verifier.verify_zip(archive, source, manifest)

    assert_violation_contains(
        violations, "case-insensitive ZIP path collision", "README.md", "readme.md"
    )


def test_verify_zip_rejects_symlink_like_entries(tmp_path: Path):
    source = tmp_path / "source"
    source.mkdir()
    manifest = write_files(source, {"link.txt": "target.txt"})
    archive = tmp_path / "release.zip"
    info = zipfile.ZipInfo("link.txt")
    info.create_system = 3
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr(info, "target.txt")

    violations = verifier.verify_zip(archive, source, manifest)

    assert_violation_contains(violations, "symlink", "link.txt")


def test_verify_zip_rejects_same_names_with_safe_looking_mutated_content(tmp_path: Path):
    source = tmp_path / "source"
    source.mkdir()
    manifest = write_files(source, {"result.txt": "reviewed result: 42\n"})
    archive = tmp_path / "release.zip"
    write_archive(archive, {"result.txt": "reviewed result: 43\n"})

    violations = verifier.verify_zip(archive, source, manifest)

    assert_violation_contains(violations, "sha-256", "result.txt")


def test_verify_zip_rechecks_extracted_tree_content(tmp_path: Path):
    source = tmp_path / "source"
    source.mkdir()
    manifest = write_files(source, {"notes.txt": "reviewed notes\n"})
    archive = tmp_path / "release.zip"
    unsafe_text = "owner" + chr(64) + "example.org"
    write_archive(archive, {"notes.txt": unsafe_text})

    violations = verifier.verify_zip(archive, source, manifest)

    assert_violation_contains(violations, "extracted tree", "email", "notes.txt")


def test_verify_zip_requires_the_source_tree_to_pass_review(tmp_path: Path):
    source = tmp_path / "source"
    source.mkdir()
    unsafe_text = FORWARD_SLASH + "home" + FORWARD_SLASH + "owner/results.txt"
    manifest = write_files(source, {"notes.txt": unsafe_text})
    archive = tmp_path / "release.zip"
    write_archive(archive, {"notes.txt": unsafe_text})

    violations = verifier.verify_zip(archive, source, manifest)

    assert_violation_contains(violations, "source tree", "user path", "notes.txt")


def test_verify_zip_reports_corrupt_archive_without_raising(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    source = tmp_path / "source"
    source.mkdir()
    archive = tmp_path / "release.zip"
    archive.write_bytes(b"not a ZIP archive")
    opened = False

    def forbidden_open(*args, **kwargs):
        nonlocal opened
        opened = True
        raise AssertionError("ZipFile must not open an archive without EOCD")

    monkeypatch.setattr(verifier.zipfile, "ZipFile", forbidden_open)

    violations = verifier.verify_zip(archive, source, ())

    assert_violation_contains(violations, "ZIP preflight", "EOCD", "release.zip")
    assert opened is False


def test_verify_zip_reports_decompression_error_while_hashing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    source = tmp_path / "source"
    source.mkdir()
    files = {"alpha.txt": "alpha\n"}
    manifest = write_files(source, files)
    archive = tmp_path / "release.zip"
    write_archive(archive, files)

    def corrupt_member(*args, **kwargs):
        raise zlib.error("simulated corrupt compressed data")

    monkeypatch.setattr(verifier, "_sha256_zip_member", corrupt_member)

    violations = verifier.verify_zip(archive, source, manifest)

    assert_violation_contains(violations, "cannot hash ZIP member", "alpha.txt", "corrupt")


def test_verify_zip_reports_decompression_error_while_extracting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    source = tmp_path / "source"
    source.mkdir()
    files = {"alpha.txt": "alpha\n"}
    manifest = write_files(source, files)
    archive = tmp_path / "release.zip"
    write_archive(archive, files)

    def corrupt_copy(*args, **kwargs):
        raise EOFError("simulated truncated compressed data")

    monkeypatch.setattr(verifier.shutil, "copyfileobj", corrupt_copy)

    violations = verifier.verify_zip(archive, source, manifest)

    assert_violation_contains(violations, "cannot extract and verify ZIP", "truncated")


CANONICAL_PACKAGES = {
    "matplotlib": "3.9.2",
    "numpy": "2.1.2",
    "Pillow": "10.4.0",
    "pytest": "9.0.1",
}
CANONICAL_WINDOWS_RELEASE = "10"
CANONICAL_WINDOWS_VERSION = "10.0.19045"


def test_canonical_preflight_accepts_exact_injected_environment():
    violations = verifier.verify_canonical_environment(
        platform_name="Windows",
        platform_release=CANONICAL_WINDOWS_RELEASE,
        platform_version=CANONICAL_WINDOWS_VERSION,
        python_version="3.12.5",
        package_versions=CANONICAL_PACKAGES,
    )

    assert violations == []


@pytest.mark.parametrize(
    "platform_name,python_version,packages,expected_parts",
    (
        ("Linux", "3.12.5", CANONICAL_PACKAGES, ("windows",)),
        ("Windows", "3.12.4", CANONICAL_PACKAGES, ("python",)),
        (
            "Windows",
            "3.12.5",
            {**CANONICAL_PACKAGES, "matplotlib": "3.9.1"},
            ("matplotlib",),
        ),
        (
            "Windows",
            "3.12.5",
            {**CANONICAL_PACKAGES, "numpy": "2.1.1"},
            ("numpy",),
        ),
        (
            "Windows",
            "3.12.5",
            {**CANONICAL_PACKAGES, "Pillow": "10.3.0"},
            ("pillow",),
        ),
        (
            "Windows",
            "3.12.5",
            {
                package: version
                for package, version in CANONICAL_PACKAGES.items()
                if package != "numpy"
            },
            ("not installed", "numpy"),
        ),
    ),
    ids=("platform", "python", "matplotlib", "numpy", "pillow", "missing-package"),
)
def test_canonical_preflight_reports_each_mismatch(
    platform_name: str,
    python_version: str,
    packages: dict[str, str],
    expected_parts: tuple[str, ...],
):
    violations = verifier.verify_canonical_environment(
        platform_name=platform_name,
        platform_release=CANONICAL_WINDOWS_RELEASE,
        platform_version=CANONICAL_WINDOWS_VERSION,
        python_version=python_version,
        package_versions=packages,
    )

    assert_violation_contains(violations, *expected_parts)


@pytest.mark.parametrize(
    "case_id,pytest_version,expected_parts",
    (
        ("missing", None, ("not installed", "pytest")),
        ("wrong", "9.0.0", ("pytest", "9.0.1", "9.0.0")),
        ("correct", "9.0.1", ()),
    ),
)
def test_canonical_preflight_checks_injected_pytest_version(
    case_id: str, pytest_version: str | None, expected_parts: tuple[str, ...]
):
    packages = dict(CANONICAL_PACKAGES)
    if pytest_version is None:
        packages.pop("pytest")
    else:
        packages["pytest"] = pytest_version

    violations = verifier.verify_canonical_environment(
        platform_name="Windows",
        platform_release=CANONICAL_WINDOWS_RELEASE,
        platform_version=CANONICAL_WINDOWS_VERSION,
        python_version="3.12.5",
        package_versions=packages,
    )

    if expected_parts:
        assert_violation_contains(violations, *expected_parts)
    else:
        assert violations == [], case_id


@pytest.mark.parametrize(
    "release,version",
    (("10", "10.0.19045"), ("11", "10.0.22631")),
    ids=("windows-10", "windows-11"),
)
def test_canonical_preflight_accepts_windows_10_and_11(release: str, version: str):
    violations = verifier.verify_canonical_environment(
        platform_name="Windows",
        platform_release=release,
        platform_version=version,
        python_version="3.12.5",
        package_versions=CANONICAL_PACKAGES,
    )

    assert violations == []


@pytest.mark.parametrize(
    "release,version",
    (("7", "6.1.7601"), ("8.1", "6.3.9600"), ("10", "6.1.7601")),
    ids=("windows-7", "windows-8", "inconsistent-kernel"),
)
def test_canonical_preflight_rejects_older_windows(release: str, version: str):
    violations = verifier.verify_canonical_environment(
        platform_name="Windows",
        platform_release=release,
        platform_version=version,
        python_version="3.12.5",
        package_versions=CANONICAL_PACKAGES,
    )

    assert_violation_contains(violations, "windows 10 or 11", release, version)


def test_canonical_preflight_runtime_probes_are_patchable(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(verifier.platform, "system", lambda: "Windows")
    monkeypatch.setattr(verifier.platform, "release", lambda: CANONICAL_WINDOWS_RELEASE)
    monkeypatch.setattr(verifier.platform, "version", lambda: CANONICAL_WINDOWS_VERSION)
    monkeypatch.setattr(verifier.platform, "python_version", lambda: "3.12.5")
    monkeypatch.setattr(
        verifier.metadata,
        "version",
        lambda name: CANONICAL_PACKAGES[name],
    )

    assert verifier.verify_canonical_environment() == []


def write_cli_fixture(root: Path) -> tuple[Path, tuple[str, ...]]:
    manifest_path = root / "release_manifest.txt"
    manifest_path.write_text("release_manifest.txt\nsafe.txt\n", encoding="utf-8")
    (root / "safe.txt").write_text("safe\n", encoding="utf-8")
    return manifest_path, ("release_manifest.txt", "safe.txt")


def test_cli_returns_zero_only_for_a_clean_tree(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    write_cli_fixture(tmp_path)

    result = verifier.main(
        ["--root", str(tmp_path), "--manifest", "release_manifest.txt"]
    )

    assert result == 0
    assert capsys.readouterr().out == ""


def test_cli_prints_violations_and_returns_one(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    write_cli_fixture(tmp_path)
    (tmp_path / "extra.txt").write_text("safe\n", encoding="utf-8")

    result = verifier.main(
        ["--root", str(tmp_path), "--manifest", "release_manifest.txt"]
    )

    captured = capsys.readouterr()
    assert result == 1
    assert "extra.txt" in captured.out


def test_cli_runs_optional_zip_verification(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    _, manifest = write_cli_fixture(tmp_path)
    archive = tmp_path.parent / "release.zip"
    write_archive(
        archive,
        {relative: (tmp_path / relative).read_bytes() for relative in manifest},
    )

    result = verifier.main(
        [
            "--root",
            str(tmp_path),
            "--manifest",
            "release_manifest.txt",
            "--zip",
            str(archive),
        ]
    )

    assert result == 0
    assert capsys.readouterr().out == ""


def test_cli_runs_optional_canonical_preflight(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
):
    write_cli_fixture(tmp_path)
    monkeypatch.setattr(
        verifier,
        "verify_canonical_environment",
        lambda: ["canonical environment: test mismatch"],
    )

    result = verifier.main(
        [
            "--root",
            str(tmp_path),
            "--manifest",
            "release_manifest.txt",
            "--canonical",
        ]
    )

    assert result == 1
    assert "canonical environment: test mismatch" in capsys.readouterr().out


def test_cli_runs_canonical_preflight_when_manifest_loading_fails(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
):
    calls: list[bool] = []

    def fake_canonical_preflight() -> list[str]:
        calls.append(True)
        return ["canonical environment: independent mismatch"]

    monkeypatch.setattr(
        verifier,
        "verify_canonical_environment",
        fake_canonical_preflight,
    )

    result = verifier.main(
        [
            "--root",
            str(tmp_path),
            "--manifest",
            "missing-manifest.txt",
            "--canonical",
        ]
    )

    output = capsys.readouterr().out
    assert result == 1
    assert calls == [True]
    assert "manifest:" in output
    assert "canonical environment: independent mismatch" in output
