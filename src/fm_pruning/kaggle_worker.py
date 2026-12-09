"""Self-contained bootstrap embedded in the submitted Kaggle notebook."""
import argparse
from contextlib import suppress
import json
import os
from pathlib import Path, PurePosixPath
import re
import runpy
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
import traceback


def snapshot_name(kernel):
    return "fm-pruning-" + kernel.replace("/", "--") + ".tar.gz"


def restore(inputs, kernel, repo):
    matches = list(inputs.rglob(snapshot_name(kernel)))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one published snapshot from {kernel}; found {len(matches)}.")

    def only_results(member, destination):
        path = PurePosixPath(member.name)
        if path.parts[:1] != ("results",) or ".." in path.parts or not (member.isdir() or member.isreg()):
            raise ValueError(f"Unexpected archive member {member.name!r}")
        return tarfile.data_filter(member, destination)

    with tarfile.open(matches[0], "r:gz") as archive:
        archive.extractall(repo, filter=only_results)


def publish(repo, output, kernel):
    results = repo / "results"
    if not results.is_dir() or not any(results.iterdir()):
        return None
    snapshot = output / snapshot_name(kernel)
    temporary = snapshot.with_suffix(".part")

    def completed_entries(member):
        if PurePosixPath(member.name).name.endswith((".tmp", ".part", ".lock", ".copying")):
            return None
        return member if member.isdir() or member.isreg() else None

    try:
        with tarfile.open(temporary, "w:gz", compresslevel=1) as archive:
            archive.add(results, arcname="results", filter=completed_entries)
        if temporary.stat().st_size + (output / "run.log").stat().st_size >= 20_000_000_000:
            raise RuntimeError("The result snapshot and log exceed the Kaggle 20 GB output limit.")
        temporary.replace(snapshot)
    finally:
        temporary.unlink(missing_ok=True)
    return snapshot.name


def checkout(command, url, commit, folder, secret_label=None):
    folder.mkdir()
    command(["git", "init", "-q"], cwd=folder)
    command(["git", "remote", "add", "origin", url], cwd=folder)
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_TRACE")}
    env.pop("GIT_CURL_VERBOSE", None)
    env.update(GIT_TERMINAL_PROMPT="0", GIT_ASKPASS="/bin/false")
    fetch = ["git", "-c", "credential.helper=", "-c", "http.followRedirects=false",
             "fetch", "--depth=1", "origin", commit]
    if secret_label:
        from kaggle_secrets import UserSecretsClient

        try:
            token = UserSecretsClient().get_secret(secret_label)
        except Exception:
            raise RuntimeError(f"Grant this notebook access to Kaggle Secret {secret_label!r}.") from None
        if not token:
            raise RuntimeError(f"Kaggle Secret {secret_label!r} is empty.")
        with tempfile.TemporaryDirectory(prefix="fm-pruning-askpass-") as temporary:
            helper = Path(temporary) / "askpass"
            helper.write_text(
                '#!/bin/sh\ncase "$1" in\n'
                '  *Username*) printf "%s\\n" x-access-token ;;\n'
                '  *Password*) printf "%s\\n" "$FM_PRUNING_GIT_TOKEN" ;;\n'
                '  *) exit 1 ;;\nesac\n'
            )
            helper.chmod(0o700)
            command(fetch, cwd=folder, env={**env, "GIT_ASKPASS": str(helper), "FM_PRUNING_GIT_TOKEN": token})
    else:
        command(fetch, cwd=folder, env=env)
    command(["git", "checkout", "-q", "--detach", commit], cwd=folder)


def run(config, *, root=Path("/kaggle")):
    output = root / "working"
    scratch = root / "temp"
    scratch.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    status = {**config, "state": "failed", "exit_code": 1, "hostname": socket.gethostname(), "snapshot": None}

    with tempfile.TemporaryDirectory(dir=scratch, prefix="fm-pruning-") as temporary, \
            (output / "run.log").open("w", buffering=1) as log:
        work = Path(temporary)
        repo = work / "repo"

        def command(argv, *, cwd=None, env=None, capture=False):
            print(shlex.join(argv), file=log, flush=True)
            remaining = config["work_seconds"] - (time.monotonic() - start)
            if remaining <= 0:
                raise subprocess.TimeoutExpired(argv, config["work_seconds"])
            with subprocess.Popen(
                argv, cwd=cwd, env=env, stdout=subprocess.PIPE if capture else log,
                stderr=log, start_new_session=True, text=True,
            ) as process:
                try:
                    stdout, _ = process.communicate(timeout=remaining)
                except subprocess.TimeoutExpired:
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.communicate(timeout=10)
                    except subprocess.TimeoutExpired:
                        with suppress(ProcessLookupError):
                            os.killpg(process.pid, signal.SIGKILL)
                        process.communicate()
                    raise
                if process.returncode:
                    raise subprocess.CalledProcessError(process.returncode, argv)
                if capture:
                    print(stdout, file=log)
                    return stdout.strip()

        can_publish = False
        try:
            print("Checking out pinned repositories", flush=True)
            checkout(command, config["repo"], config["commit"], repo, config["github_secret"])
            if config["resume_from"]:
                print(f"Restoring {config['resume_from']}", flush=True)
                restore(root / "input", config["resume_from"], repo)
            can_publish = True
            inputs = runpy.run_path(str(repo / "src/fm_pruning/fetch_inputs.py"))
            upstream = repo / "structured-data-models"
            checkout(command, "https://github.com/NVIDIA/structured-data-models.git",
                     inputs["KUMO_REPO_REV"], upstream)

            print("Installing the pinned Python and CUDA dependencies", flush=True)
            uv = shutil.which("uv")
            if not uv:
                tools = work / "tools"
                command([sys.executable, "-m", "pip", "install", "--prefix", str(tools), "uv"])
                uv = str(tools / "bin/uv")
            env = {
                **os.environ, "UV_CACHE_DIR": str(work / "uv-cache"), "UV_LINK_MODE": "copy",
                "VIRTUAL_ENV": str(repo / ".venv"), "PYTHONPATH": f"{repo / 'src'}:{upstream}",
                "CUDA_VISIBLE_DEVICES": "0",
            }
            # Kaggle images can default uv to the system Python.
            env.pop("UV_SYSTEM_PYTHON", None)
            command([uv, "venv", "--python", "3.12"], cwd=repo, env=env)
            interpreter = str(repo / ".venv/bin/python")
            command([
                uv, "pip", "install", "--python", interpreter, "-r", "requirements.txt",
                "--extra-index-url", "https://download.pytorch.org/whl/cu128",
                "--index-strategy", "unsafe-best-match",
            ], cwd=repo, env=env)
            shutil.rmtree(env["UV_CACHE_DIR"], ignore_errors=True)
            python = [uv, "run", "--no-project", "--python", interpreter, "python", "-u"]
            gpu = command([*python, "-c",
                           "import torch; print(torch.cuda.get_device_name()); "
                           "print(torch.version.cuda); torch.ones(1, device='cuda').add_(1); "
                           "torch.cuda.synchronize()"], cwd=repo, env=env, capture=True).splitlines()
            driver = command(["nvidia-smi", "-i", "0", "--query-gpu=driver_version",
                              "--format=csv,noheader"], capture=True)
            timing_host = "kaggle-" + re.sub(r"[^a-z0-9]+", "-", f"{gpu[0]}-{driver}".lower()).strip("-")
            status.update(gpu=gpu[0], cuda=gpu[1], driver=driver, timing_host=timing_host)
            env["FM_PRUNING_TIMING_HOST"] = timing_host

            module, arguments = config["module"], config["arguments"]
            parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
            parser.add_argument("--size", choices=inputs["CHECKPOINT_SHA256"], default="medium")
            if module in ("context_cache", "profile_stages") or (
                module == "tabarena_cv" and arguments[0] in ("run-global", "capacity")
            ):
                size = parser.parse_known_args(arguments)[0].size
                command([*python, "-m", "fm_pruning.fetch_inputs", "--size", size], cwd=repo, env=env)
            print(f"Executing fm_pruning.{module} on {gpu[0]}", flush=True)
            command([*python, "-m", f"fm_pruning.{module}", *arguments], cwd=repo, env=env)
            status.update(state="completed", exit_code=0)
        except subprocess.TimeoutExpired:
            status.update(state="timed_out", exit_code=124)
            traceback.print_exc(file=log)
        except subprocess.CalledProcessError as exc:
            status.update(exit_code=exc.returncode)
            traceback.print_exc(file=log)
        except (Exception, SystemExit, KeyboardInterrupt):
            traceback.print_exc(file=log)

        # Finish the notebook normally so that a child failure or soft timeout can publish results.
        if can_publish:
            try:
                print("Saving the result snapshot", flush=True)
                status["snapshot"] = publish(repo, output, config["kernel"])
            except Exception:
                status.update(state="snapshot_failed")
                traceback.print_exc(file=log)
        status["elapsed_seconds"] = round(time.monotonic() - start, 2)
        (output / "run-status.json").write_text(json.dumps(status, indent=2) + "\n")
        print(f"Experiment state: {status['state']}. See run-status.json and run.log.", flush=True)
