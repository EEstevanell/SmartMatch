#!/usr/bin/env python3
"""Convert TM datasets into Pensieve `.pentm` directories using Okapi's Tikal CLI.

The workflow mirrors the official "How to Create a Pensieve TM" guide:
https://okapiframework.org/wiki/index.php?title=How_to_Create_a_Pensieve_TM
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Sequence

from tm_retrieval.dataset import TranslationUnit, XML_LANG_KEY, load_tmx_units, load_units

LOGGER = logging.getLogger("tm_retrieval.scripts.build_pensieve_tm")


@dataclass(slots=True)
class BuildOptions:
    dataset: Path
    source_field: str
    target_field: str
    metadata_fields: List[str] = field(default_factory=list)
    source_language: str = ""
    target_language: str = ""
    tm_directory: Path = Path("outputs/pensieve/sample_tm.pentm")
    tikal_bin: str | None = None
    okapi_home: Path | None = None
    force: bool = False
    verbose: bool = False


def _write_tmx(units: Sequence[TranslationUnit], src_lang: str, trg_lang: str, path: Path) -> None:
    root = ET.Element("tmx", version="1.4")
    header = ET.SubElement(
        root,
        "header",
        srclang=src_lang,
        adminlang="en-us",
        datatype="PlainText",
        creationtool="tm-retrieval",
        creationtoolversion="0.1.0",
    )
    header.set("segtype", "sentence")
    body = ET.SubElement(root, "body")
    for idx, unit in enumerate(units, start=1):
        tu = ET.SubElement(body, "tu", tuid=str(idx))
        tuv_src = ET.SubElement(tu, "tuv")
        tuv_src.set(XML_LANG_KEY, src_lang)
        seg_src = ET.SubElement(tuv_src, "seg")
        seg_src.text = unit.source

        tuv_trg = ET.SubElement(tu, "tuv")
        tuv_trg.set(XML_LANG_KEY, trg_lang)
        seg_trg = ET.SubElement(tuv_trg, "seg")
        seg_trg.text = unit.target

    tree = ET.ElementTree(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(path, encoding="utf-8", xml_declaration=True)


def _resolve_tikal(path_arg: str | None, okapi_home: Path | None) -> str:
    if path_arg:
        candidate = Path(path_arg)
        if not candidate.exists():
            raise SystemExit(f"[ERROR] Provided tikal binary does not exist: {candidate}")
        return str(candidate)

    candidates: Iterable[Path] = []
    if okapi_home:
        candidates = [
            okapi_home / "tikal.sh",
            okapi_home / "tikal.bat",
            okapi_home / "tikal.cmd",
            okapi_home / "tikal",
        ]
        for candidate in candidates:
            if candidate.exists():
                return str(candidate)

    return "tikal"


def _normalize_tm_dir(path: Path) -> tuple[Path, Path]:
    if path.suffix.lower() == ".pentm":
        base = path.with_suffix("")
        target = path
    else:
        base = path
        target = path.with_suffix(".pentm")
    return base, target


def _load_translation_units(options: BuildOptions) -> list[TranslationUnit]:
    dataset_path = options.dataset
    if not dataset_path.exists():
        raise SystemExit(f"[ERROR] Dataset not found: {dataset_path}")
    metadata_fields = options.metadata_fields or []
    if dataset_path.is_dir():
        return load_tmx_units(
            dataset_path,
            source_language=options.source_language,
            target_language=options.target_language,
        )
    suffix = dataset_path.suffix.lower()
    if suffix == ".tmx":
        return load_tmx_units(
            dataset_path,
            source_language=options.source_language,
            target_language=options.target_language,
        )
    if suffix in {".csv", ".tsv", ".jsonl", ".ndjson"}:
        return load_units(
            path=dataset_path,
            source_field=options.source_field,
            target_field=options.target_field,
            metadata_fields=metadata_fields,
        )
    raise SystemExit(f"[ERROR] Unsupported dataset format for Pensieve import: {dataset_path}")


def build_tm(options: BuildOptions) -> Path:
    dataset_path = options.dataset
    units = _load_translation_units(options)
    if not units:
        raise SystemExit("[ERROR] Dataset did not yield any translation units.")

    okapi_home = options.okapi_home
    if isinstance(okapi_home, str):
        okapi_home = Path(okapi_home)
    if okapi_home is not None:
        okapi_home = okapi_home.expanduser()
    tikal_bin = _resolve_tikal(options.tikal_bin, okapi_home)

    LOGGER.info("Loaded %d translation units from %s", len(units), dataset_path)

    base_dir, target_dir = _normalize_tm_dir(options.tm_directory)
    if target_dir.exists():
        if not options.force:
            raise SystemExit(f"[ERROR] Target TM directory already exists: {target_dir}. Use --force to overwrite.")
        LOGGER.info("Removing existing Pensieve directory at %s", target_dir)
        shutil.rmtree(target_dir)
    target_dir.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmx_path = Path(tmpdir) / "dataset.tmx"
        LOGGER.info("Writing temporary TMX to %s", tmx_path)
        _write_tmx(units, options.source_language, options.target_language, tmx_path)

        cmd = [
            tikal_bin,
            "-imp",
            str(base_dir),
            str(tmx_path),
            "-sl",
            options.source_language,
            "-tl",
            options.target_language,
        ]
        LOGGER.info("Running Tikal command: %s", " ".join(cmd))
        try:
            subprocess.run(cmd, check=True)
        except FileNotFoundError as exc:
            raise SystemExit(f"[ERROR] Unable to invoke Tikal binary '{tikal_bin}': {exc}") from exc
        except subprocess.CalledProcessError as exc:
            raise SystemExit(f"[ERROR] Tikal import failed with exit code {exc.returncode}.") from exc

    if not target_dir.exists():
        raise SystemExit(f"[ERROR] Expected Pensieve directory was not created at {target_dir}.")

    LOGGER.info("Pensieve TM ready at %s", target_dir)
    return target_dir


def parse_args(argv: Sequence[str] | None = None) -> BuildOptions:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="Path to the translation memory dataset (CSV or JSONL).")
    parser.add_argument("--source-field", default="source", help="Column name containing source strings.")
    parser.add_argument("--target-field", default="target", help="Column name containing target strings.")
    parser.add_argument(
        "--metadata-field",
        action="append",
        dest="metadata_fields",
        default=[],
        help="Optional metadata column to load (repeat for multiple fields).",
    )
    parser.add_argument("--source-language", required=True, help="Source language code (e.g., en-US).")
    parser.add_argument("--target-language", required=True, help="Target language code (e.g., es-ES).")
    parser.add_argument(
        "--tm-directory",
        required=True,
        help="Destination directory for the Pensieve TM ('.pentm' is appended if missing).",
    )
    parser.add_argument(
        "--tikal-bin",
        help="Path to the Tikal executable. Defaults to $OKAPI_HOME/tikal.sh or the 'tikal' binary on PATH.",
    )
    parser.add_argument("--okapi-home", default=os.environ.get("OKAPI_HOME"), help="Root of the Okapi installation.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing Pensieve directories if present.")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging.")
    ns = parser.parse_args(argv)
    metadata_fields = ns.metadata_fields or []
    okapi_home = Path(ns.okapi_home).expanduser() if ns.okapi_home else None
    return BuildOptions(
        dataset=Path(ns.dataset),
        source_field=ns.source_field,
        target_field=ns.target_field,
        metadata_fields=list(metadata_fields),
        source_language=ns.source_language,
        target_language=ns.target_language,
        tm_directory=Path(ns.tm_directory),
        tikal_bin=ns.tikal_bin,
        okapi_home=okapi_home,
        force=ns.force,
        verbose=ns.verbose,
    )


def main(argv: Sequence[str] | None = None) -> int:
    options = parse_args(argv)
    logging.basicConfig(level=logging.INFO if options.verbose else logging.WARNING, format="%(message)s")
    try:
        build_tm(options)
    except SystemExit:
        raise
    except Exception as exc:  # pragma: no cover - defensive guard
        LOGGER.exception("Unexpected failure while building Pensieve TM")
        print(f"[ERROR] Unexpected failure: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
