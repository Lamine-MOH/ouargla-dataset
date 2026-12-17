"""Command-line entry point for the Ouargla pipeline."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from ouargla import __version__
from ouargla.assemble import run_assemble
from ouargla.benchmark import TASKS, TRACKS, export_manifest
from ouargla.benchmark_eval import run_constant_baseline
from ouargla.benchmark_train import SUPPORTED_MODELS, run_training
from ouargla.clinical import run_clinical
from ouargla.deid import run_deid
from ouargla.imaging import run_imaging
from ouargla.inventory import build_manifest, summarize, write_manifest
from ouargla.linking import link_scans
from ouargla.qc import run_qc

COMMANDS: dict[str, str] = {
    "inventory": "scan raw data and write the manifest",
    "clinical": "extract clinical tables from hospital records",
    "imaging": "extract OCT metadata and crop regions",
    "link": "link scans to visits",
    "deid": "de-identify text and images",
    "assemble": "assemble a dataset release",
    "qc": "run quality checks on a release",
    "benchmark": "export benchmark manifests from a release",
    "benchmark-eval": "run a constant benchmark baseline",
    "benchmark-train": "train a benchmark model",
}


def _run_inventory(args: argparse.Namespace) -> int:
    try:
        records = build_manifest(Path(args.raw), args.snapshot)
    except FileNotFoundError as exc:
        print(f"error: {exc}")
        return 1

    target = write_manifest(records, Path(args.output_dir), args.snapshot)
    summary = summarize(records)
    print(f"files={summary['files']} duplicates={summary['duplicates']}")
    print(f"modalities: {summary['modalities']}")
    print(f"manifest: {target}")
    return 0


def _run_clinical(args: argparse.Namespace) -> int:
    try:
        summary = run_clinical(
            Path(args.raw),
            Path(args.manifest),
            Path(args.output_dir),
            patient_aliases=(
                Path(args.patient_aliases) if args.patient_aliases else None
            ),
        )
    except FileNotFoundError as exc:
        print(f"error: {exc}")
        return 1

    print(
        "patients={patients} visits={visits} diagnoses={diagnoses} "
        "unmapped={unmapped_unique}".format(**summary)
    )
    print(f"output: {summary['output_dir']}")
    return 0


def _run_imaging(args: argparse.Namespace) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    try:
        summary = run_imaging(
            Path(args.raw),
            Path(args.manifest),
            Path(args.output_dir),
            Path(args.templates),
            device=args.device,
            ocr_name=args.ocr,
            ocr_gpu=args.ocr_gpu,
            limit=args.limit,
            offset=args.offset,
            workers=args.workers,
            resume=args.resume,
            redo_no_template=args.redo_no_template,
            progress=args.progress,
            patient_aliases=(
                Path(args.patient_aliases) if args.patient_aliases else None
            ),
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}")
        return 1

    print(
        "reports={reports} completed={reports_completed} "
        "skipped={reports_skipped} failed={failed} scans={scans} "
        "crops={crops} statuses={statuses}".format(**summary)
    )
    print(f"output: {summary['output_dir']}")
    return 0


def _run_link(args: argparse.Namespace) -> int:
    try:
        summary = link_scans(
            Path(args.imaging),
            Path(args.clinical),
            Path(args.output_dir),
            window_days=args.window_days,
            require_label=args.require_label,
        )
    except FileNotFoundError as exc:
        print(f"error: {exc}")
        return 1

    print(
        "scans={scans} linked={linked} unlinked={unlinked} "
        "labelled={labelled} unlabelled_linked={unlabelled_linked}".format(
            **summary
        )
    )
    print(f"output: {summary['output_dir']}")
    return 0


def _run_deid(args: argparse.Namespace) -> int:
    try:
        summary = run_deid(
            Path(args.clinical),
            Path(args.imaging),
            Path(args.links),
            Path(args.output_dir),
            tier=args.tier,
            salt_env=args.salt_env,
            copy_crops=args.copy_crops,
            crops_root=Path(args.crops_root) if args.crops_root else None,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}")
        return 1

    print(
        "patients={patients} visits={visits} diagnoses={diagnoses} "
        "scans={scans} links={links} redactions={redactions} "
        "copied_crops={copied_crops} missing_crops={missing_crops}".format(
            **summary
        )
    )
    print(f"output: {summary['output_dir']}")
    return 0


def _run_assemble(args: argparse.Namespace) -> int:
    try:
        summary = run_assemble(
            Path(args.deid),
            Path(args.output_dir),
            args.release_version,
            snapshot=args.snapshot,
            tier=args.tier,
            seed=args.seed,
            val_fraction=args.val_fraction,
            test_fraction=args.test_fraction,
            parquet=args.parquet,
            copy_images=not args.no_copy_images,
            images_root=Path(args.images_root) if args.images_root else None,
            metadata_only=args.metadata_only,
            link_window_days=args.link_window_days,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}")
        return 1

    print(
        "version={version} tier={tier} patients={patients} visits={visits} "
        "diagnoses={diagnoses} scans={scans} links={links} images={images} "
        "scans_with_images={scans_with_images} "
        "image_label_scans={image_label_scans}".format(**summary)
    )
    print(f"output: {summary['output_dir']}")
    return 0


def _run_qc(args: argparse.Namespace) -> int:
    try:
        summary = run_qc(
            Path(args.release),
            Path(args.output_dir),
            verify_checksums=args.verify_checksums,
            metadata_only=args.metadata_only,
        )
    except FileNotFoundError as exc:
        print(f"error: {exc}")
        return 1

    print("errors={errors} warnings={warnings}".format(**summary))
    print(f"output: {summary['output_dir']}")
    return 0


def _run_benchmark(args: argparse.Namespace) -> int:
    try:
        summary = export_manifest(
            Path(args.release),
            Path(args.output_dir),
            args.task,
            args.track,
            split=args.split,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}")
        return 1

    print(
        "version={version} task={task} track={track} rows={rows} "
        "patients={patients} split={split}".format(**summary)
    )
    print(f"manifest: {summary['manifest']}")
    return 0


def _run_benchmark_eval(args: argparse.Namespace) -> int:
    try:
        summary = run_constant_baseline(
            Path(args.manifest),
            Path(args.release),
            Path(args.output_dir),
            args.task,
            args.track,
            threshold=args.threshold,
            n_boot=args.bootstrap,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}")
        return 1

    print(
        "version={version} task={task} track={track} rows={rows} "
        "predictions={predictions}".format(**summary)
    )
    print(f"output: {summary['output']}")
    return 0


def _run_benchmark_train(args: argparse.Namespace) -> int:
    try:
        summary = run_training(
            Path(args.manifest),
            Path(args.release),
            Path(args.output_dir),
            args.task,
            args.track,
            model_name=args.model,
            seed=args.seed,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            image_size=args.image_size,
            workers=args.workers,
            pretrained=args.pretrained,
            max_crops=args.max_crops,
            patience=args.patience,
            device_name=args.device,
            n_boot=args.bootstrap,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}")
        return 1

    print(
        "version={version} task={task} track={track} model={model} "
        "seed={seed}".format(**summary)
    )
    print(f"output: {summary['output']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ouargla",
        description="Extraction pipeline for the Ouargla dataset.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    inventory = subparsers.add_parser("inventory", help=COMMANDS["inventory"])
    inventory.add_argument("--raw", required=True, help="raw collection directory")
    inventory.add_argument("--snapshot", required=True, help="snapshot tag")
    inventory.add_argument(
        "--output-dir", default="manifest", help="manifest output directory"
    )
    inventory.set_defaults(func=_run_inventory)

    clinical = subparsers.add_parser("clinical", help=COMMANDS["clinical"])
    clinical.add_argument("--manifest", required=True, help="manifest file")
    clinical.add_argument("--raw", default="raw", help="raw collection directory")
    clinical.add_argument(
        "--patient-aliases",
        default=None,
        help="private CSV mapping source patient IDs to canonical IDs",
    )
    clinical.add_argument(
        "--output-dir", default="clinical", help="clinical output directory"
    )
    clinical.set_defaults(func=_run_clinical)

    imaging = subparsers.add_parser("imaging", help=COMMANDS["imaging"])
    imaging.add_argument("--manifest", required=True, help="manifest file")
    imaging.add_argument("--raw", default="raw", help="raw collection directory")
    imaging.add_argument(
        "--patient-aliases",
        default=None,
        help="private CSV mapping source patient IDs to canonical IDs",
    )
    imaging.add_argument(
        "--output-dir", default="imaging", help="imaging output directory"
    )
    imaging.add_argument(
        "--templates",
        default="configs/layouts/optovue.json",
        help="layout template file",
    )
    imaging.add_argument("--device", default="optovue")
    imaging.add_argument(
        "--ocr", default="auto", choices=["auto", "rapidocr", "easyocr", "none"]
    )
    imaging.add_argument("--ocr-gpu", action="store_true")
    imaging.add_argument("--limit", type=int, default=None)
    imaging.add_argument("--offset", type=int, default=0)
    imaging.add_argument("--workers", type=int, default=1)
    imaging.add_argument("--resume", action="store_true")
    imaging.add_argument("--redo-no-template", action="store_true")
    imaging.add_argument(
        "--progress", action=argparse.BooleanOptionalAction, default=True
    )
    imaging.set_defaults(func=_run_imaging)

    link = subparsers.add_parser("link", help=COMMANDS["link"])
    link.add_argument("--imaging", default="imaging/scans.csv")
    link.add_argument("--clinical", default="clinical/visits.csv")
    link.add_argument("--output-dir", default="links")
    link.add_argument("--window-days", type=int, default=7)
    link.add_argument("--require-label", action="store_true")
    link.set_defaults(func=_run_link)

    deid = subparsers.add_parser("deid", help=COMMANDS["deid"])
    deid.add_argument("--clinical", default="clinical")
    deid.add_argument("--imaging", default="imaging/scans.csv")
    deid.add_argument("--links", default="links/links.csv")
    deid.add_argument("--output-dir", default="deid")
    deid.add_argument("--tier", default="internal", choices=["public", "internal"])
    deid.add_argument("--salt-env", default="OUARGLA_DEID_SALT")
    deid.add_argument("--copy-crops", action="store_true")
    deid.add_argument("--crops-root", default="")
    deid.set_defaults(func=_run_deid)

    assemble = subparsers.add_parser("assemble", help=COMMANDS["assemble"])
    assemble.add_argument("--deid", default="deid")
    assemble.add_argument("--output-dir", default="release")
    assemble.add_argument("--version", dest="release_version", required=True)
    assemble.add_argument("--snapshot", default="")
    assemble.add_argument("--tier", default="internal", choices=["public", "internal"])
    assemble.add_argument("--seed", type=int, default=42)
    assemble.add_argument("--val-fraction", type=float, default=0.1)
    assemble.add_argument("--test-fraction", type=float, default=0.2)
    assemble.add_argument("--parquet", action="store_true")
    assemble.add_argument("--no-copy-images", action="store_true")
    assemble.add_argument("--images-root", default="")
    assemble.add_argument("--metadata-only", action="store_true")
    assemble.add_argument("--link-window-days", type=int, default=None)
    assemble.set_defaults(func=_run_assemble)

    qc = subparsers.add_parser("qc", help=COMMANDS["qc"])
    qc.add_argument("--release", default="release")
    qc.add_argument("--output-dir", default="qc")
    qc.add_argument("--verify-checksums", action="store_true")
    qc.add_argument("--metadata-only", action="store_true")
    qc.set_defaults(func=_run_qc)

    benchmark = subparsers.add_parser("benchmark", help=COMMANDS["benchmark"])
    benchmark.add_argument("--release", default="release")
    benchmark.add_argument("--output-dir", default="benchmark")
    benchmark.add_argument("--task", choices=TASKS, required=True)
    benchmark.add_argument("--track", choices=TRACKS, required=True)
    benchmark.add_argument(
        "--split", choices=["train", "val", "test"], default=None
    )
    benchmark.set_defaults(func=_run_benchmark)

    benchmark_eval = subparsers.add_parser(
        "benchmark-eval", help=COMMANDS["benchmark-eval"]
    )
    benchmark_eval.add_argument("--manifest", required=True)
    benchmark_eval.add_argument("--release", default="release")
    benchmark_eval.add_argument("--output-dir", default="results")
    benchmark_eval.add_argument("--task", choices=TASKS, required=True)
    benchmark_eval.add_argument("--track", choices=TRACKS, required=True)
    benchmark_eval.add_argument("--threshold", type=float, default=0.5)
    benchmark_eval.add_argument("--bootstrap", type=int, default=200)
    benchmark_eval.set_defaults(func=_run_benchmark_eval)

    benchmark_train = subparsers.add_parser(
        "benchmark-train", help=COMMANDS["benchmark-train"]
    )
    benchmark_train.add_argument("--manifest", required=True)
    benchmark_train.add_argument("--release", default="release")
    benchmark_train.add_argument("--output-dir", default="results")
    benchmark_train.add_argument("--task", choices=TASKS, required=True)
    benchmark_train.add_argument("--track", choices=TRACKS, required=True)
    benchmark_train.add_argument(
        "--model", choices=SUPPORTED_MODELS, default="resnet18"
    )
    benchmark_train.add_argument("--seed", type=int, default=42)
    benchmark_train.add_argument("--epochs", type=int, default=20)
    benchmark_train.add_argument("--batch-size", type=int, default=8)
    benchmark_train.add_argument("--learning-rate", type=float, default=1e-4)
    benchmark_train.add_argument("--image-size", type=int, default=224)
    benchmark_train.add_argument("--workers", type=int, default=4)
    benchmark_train.add_argument("--pretrained", action="store_true")
    benchmark_train.add_argument("--max-crops", type=int, default=6)
    benchmark_train.add_argument("--patience", type=int, default=5)
    benchmark_train.add_argument("--device", default="auto")
    benchmark_train.add_argument("--bootstrap", type=int, default=200)
    benchmark_train.set_defaults(func=_run_benchmark_train)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
