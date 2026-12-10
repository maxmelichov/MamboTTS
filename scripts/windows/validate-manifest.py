#!/usr/bin/env python3
"""Validate the MSIX manifest template against Microsoft's AppxManifest schemas.

MakeAppx validates the manifest on Windows; this catches the same schema
errors (element order, attribute patterns such as the identity name, enum
values) anywhere, so the template can be edited and checked on macOS or Linux.

    uv run scripts/windows/validate-manifest.py

The schemas are the ones microsoft/msix-packaging ships
(resources/AppxPackaging/Manifest/Schema). Without --schemas they are fetched
into ~/.cache/mambotts/msix-packaging with a shallow, sparse git clone.
The {{...}} tokens are filled with the local-test identity, or with the values
given on the command line.
"""

# /// script
# requires-python = ">=3.11"
# dependencies = ["xmlschema==4.1.0"]
# ///

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import xmlschema

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "mambotts-desktop" / "src-tauri" / "msix" / "AppxManifest.xml.in"
ASSETS = TEMPLATE.parent / "Assets"
CACHE = Path.home() / ".cache" / "mambotts" / "msix-packaging"
SCHEMA_SUBDIR = "resources/AppxPackaging/Manifest/Schema"
FOUNDATION_NS = "http://schemas.microsoft.com/appx/manifest/foundation/windows10"


def fetch_schemas() -> Path:
    if not (CACHE / SCHEMA_SUBDIR).is_dir():
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--quiet", "--depth", "1", "--filter=blob:none", "--sparse",
             "https://github.com/microsoft/msix-packaging.git", str(CACHE)],
            check=True,
        )
        subprocess.run(["git", "-C", str(CACHE), "sparse-checkout", "set", SCHEMA_SUBDIR], check=True)
    return CACHE / SCHEMA_SUBDIR


def build_schema(schema_dir: Path) -> xmlschema.XMLSchema:
    locations: list[tuple[str, str]] = []
    foundation = None
    for xsd in sorted(schema_dir.rglob("*.xsd")):
        if "Bundle" in xsd.name:
            continue
        match = re.search(r'targetNamespace="([^"]+)"', xsd.read_text(encoding="utf-8", errors="ignore"))
        if not match:
            continue
        if match.group(1) == FOUNDATION_NS and xsd.name == "FoundationManifestSchema.xsd":
            foundation = xsd
        else:
            locations.append((match.group(1), str(xsd)))
    if foundation is None:
        raise SystemExit(f"FoundationManifestSchema.xsd not found under {schema_dir}")
    return xmlschema.XMLSchema(str(foundation), locations=locations, validation="lax")


def check_assets(manifest: str) -> list[str]:
    """Every logo the manifest names must exist as at least one MakePri variant."""
    problems = []
    for ref in sorted(set(re.findall(r'Assets\\([A-Za-z0-9]+)\.png', manifest))):
        if not list(ASSETS.glob(f"{ref}.scale-*.png")):
            problems.append(f"no Assets/{ref}.scale-*.png for the manifest's Assets\\{ref}.png")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--schemas", type=Path, help="msix-packaging's Manifest/Schema directory")
    parser.add_argument("--identity-name", default="MamboTTS.LocalTest")
    parser.add_argument("--publisher", default="CN=MamboTTS Local Test")
    parser.add_argument("--publisher-display-name", default="MamboTTS Local Test")
    parser.add_argument("--display-name", default="MamboTTS")
    parser.add_argument("--version", default="1.0.0.0")
    args = parser.parse_args()

    text = TEMPLATE.read_text(encoding="utf-8")
    for token, value in {
        "IDENTITY_NAME": args.identity_name,
        "PUBLISHER": args.publisher,
        "PUBLISHER_DISPLAY_NAME": args.publisher_display_name,
        "DISPLAY_NAME": args.display_name,
        "VERSION": args.version,
    }.items():
        text = text.replace("{{" + token + "}}", value)
    body = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    leftover = re.findall(r"\{\{[A-Z_]+\}\}", body)
    if leftover:
        print(f"unfilled tokens: {leftover}")
        return 1

    schema = build_schema(args.schemas or fetch_schemas())
    with tempfile.NamedTemporaryFile("w", suffix=".xml", delete=False, encoding="utf-8") as tmp:
        tmp.write(text)
    errors = [f"{e.path}: {e.reason}" for e in schema.iter_errors(tmp.name)]
    Path(tmp.name).unlink()
    errors += check_assets(text)
    for error in errors:
        print("error:", error)
    print(f"{TEMPLATE.relative_to(ROOT)}: {'OK' if not errors else f'{len(errors)} problem(s)'}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
