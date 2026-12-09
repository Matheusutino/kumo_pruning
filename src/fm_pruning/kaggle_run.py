"""Submit and retrieve private FM Pruning notebooks with the official Kaggle CLI."""
import argparse
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


MODULES = ("tabarena_cv", "profile_stages", "context_cache", "analysis")
REF = r"[a-z0-9][a-z0-9-]*/[a-z0-9]+(?:-[a-z0-9]+)*"
REPO = r"https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+"


def validate_experiment(parser, module, arguments):
    if module == "tabarena_cv" and (not arguments or arguments[0] not in (
        "run-global", "capacity", "catalog", "download", "--help", "-h",
    )):
        parser.error("Put a TabArena action first after --, e.g. -- run-global.")
    paths = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    for option in {
        "tabarena_cv": ("--output-root",),
        "profile_stages": ("--output",),
        "context_cache": ("--global-root",),
        "analysis": ("--results", "--output"),
    }[module]:
        paths.add_argument(option, type=PurePosixPath)
    parsed, _ = paths.parse_known_args(arguments)
    for path in vars(parsed).values():
        if path is not None and (path.parts[:1] != ("results",) or ".." in path.parts):
            parser.error("Pass result paths relative to the checkout, under results/.")


def save_payload(folder, args):
    config = {
        "kernel": args.kernel,
        "repo": args.repo,
        "commit": args.commit,
        "github_secret": args.github_secret,
        "module": args.module,
        "arguments": args.experiment_args,
        "resume_from": args.resume_from,
        "work_seconds": args.work_seconds,
    }
    source = Path(__file__).with_name("kaggle_worker.py").read_text()
    notebook = {
        "cells": [{
            "cell_type": "code", "id": "fm-pruning", "execution_count": None,
            "metadata": {}, "outputs": [],
            "source": (source + f"\nrun({config!r})\n").splitlines(keepends=True),
        }],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    metadata = {
        "id": args.kernel,
        "title": args.kernel.split("/")[1].replace("-", " "),
        "code_file": "experiment.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "machine_shape": args.accelerator,
        "kernel_sources": [args.resume_from] if args.resume_from else [],
    }
    for name, content in (("kernel-metadata.json", metadata), ("experiment.ipynb", notebook)):
        (folder / name).write_text(json.dumps(content, indent=2) + "\n")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    experiment_args = []
    if "--" in argv:
        separator = argv.index("--")
        argv, experiment_args = argv[:separator], argv[separator + 1:]

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    submit = commands.add_parser("submit", help="Submit a notebook. Pass experiment arguments after --.")
    submit.add_argument("kernel", metavar="OWNER/SLUG")
    submit.add_argument("--repo", required=True, help="HTTPS GitHub repository URL")
    submit.add_argument("--commit", required=True, help="Full Git SHA of a commit pushed to GitHub")
    submit.add_argument("--github-secret", metavar="LABEL", help="Kaggle Secret label for a private repository")
    submit.add_argument("--module", choices=MODULES, default="tabarena_cv")
    submit.add_argument("--accelerator", choices=("NvidiaTeslaT4", "NvidiaL4"), default="NvidiaTeslaT4")
    submit.add_argument("--timeout", type=int, default=43200, help="Kaggle session limit in seconds")
    submit.add_argument("--work-seconds", type=int, help="Stop subprocesses early to save partial results")
    submit.add_argument("--resume-from", metavar="OWNER/SLUG", help="Mount a previous notebook's published output")
    mode = submit.add_mutually_exclusive_group()
    mode.add_argument("--no-run", action="store_true", help="Save the notebook without using GPU quota")
    mode.add_argument("--dry-run", action="store_true", help="Print metadata and command without contacting Kaggle")

    status = commands.add_parser("status", help="Query Kaggle execution status")
    status.add_argument("kernel", metavar="OWNER/SLUG[/VERSION]")
    download = commands.add_parser("download", help="Download published results, logs and experiment status")
    download.add_argument("kernel", metavar="OWNER/SLUG[/VERSION]")
    download.add_argument("--output", type=Path, required=True)

    args = parser.parse_args(argv)
    ref_pattern = REF if args.command == "submit" else REF + r"(?:/[1-9][0-9]*)?"
    if not re.fullmatch(ref_pattern, args.kernel):
        parser.error("Invalid Kaggle notebook reference.")
    if args.command != "submit" and experiment_args:
        parser.error("Only submit accepts experiment arguments.")
    if args.command == "submit":
        if not re.fullmatch(REPO, args.repo):
            submit.error("--repo must be an HTTPS GitHub repository URL without credentials.")
        if not re.fullmatch(r"[0-9a-fA-F]{40}", args.commit):
            submit.error("--commit must be a 40-character Git SHA.")
        args.commit = args.commit.lower()
        if args.resume_from and (not re.fullmatch(REF, args.resume_from) or args.resume_from == args.kernel):
            submit.error("--resume-from must be the owner/slug of a different notebook.")
        validate_experiment(submit, args.module, experiment_args)
        if args.work_seconds is None:
            args.work_seconds = min(36000, args.timeout - min(args.timeout // 4, 1800))
        if not 0 < args.work_seconds <= args.timeout - 60 <= 43140:
            submit.error("Require 0 < work seconds <= session timeout minus 60 seconds, with timeout <= 43200.")
        args.experiment_args = experiment_args
        with TemporaryDirectory(prefix="fm-pruning-kaggle-") as temporary:
            folder = Path(temporary)
            save_payload(folder, args)
            command = ["push", "-p", str(folder), "--accelerator", args.accelerator, "--timeout", str(args.timeout)]
            if args.no_run:
                command.append("--no-run")
            if args.dry_run:
                print((folder / "kernel-metadata.json").read_text(), end="")
                print("Experiment:", repr([f"fm_pruning.{args.module}", *experiment_args]))
                print("Kaggle:", repr(["kaggle", "kernels", *command]))
                return 0
            return kaggle(command)
    if args.command == "status":
        return kaggle(["status", args.kernel])

    args.output.mkdir(parents=True, exist_ok=True)
    status_path = args.output / "run-status.json"
    if any(args.output.iterdir()):
        parser.error("Download to a fresh directory to avoid mixing notebook versions.")
    code = kaggle(["output", args.kernel, "-p", str(args.output)])
    if code:
        return code
    if not status_path.is_file():
        print("Kaggle did not return run-status.json. Check the notebook status and logs.", file=sys.stderr)
        return 1
    result = json.loads(status_path.read_text())
    print(f"Experiment: {result['state']}. Snapshot: {result.get('snapshot') or 'unavailable'}.")
    return 0 if result["state"] == "completed" else 1


def kaggle(arguments):
    cli = shutil.which("kaggle")
    if not cli:
        sys.exit("Kaggle CLI missing. Install it with uv tool install --python 3.12 --with six kaggle.")
    return subprocess.run([cli, "kernels", *arguments], check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
