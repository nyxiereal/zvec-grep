#!/usr/bin/env python3
"""Build the existing ignored PDF extraction driver from one source checkout."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import time


TEST_NAME = "extraction::pdf::tests::pdf_native_layout_smoke"


def checked_output(command, cwd):
    return subprocess.check_output(command, cwd=cwd, text=True).strip()


def build(source, output, target_dir=None):
    source, output = source.resolve(), output.resolve()
    workspace = source / "rust"
    output.mkdir(parents=True, exist_ok=True)
    command = ["cargo", "test", "--locked", "--release", "-p", "zg-engine",
               "--lib", "--no-run", "--message-format=json"]
    if target_dir is not None:
        command += ["--target-dir", str(target_dir.resolve())]
    # Capture only the active Cargo invocation, never select a stale binary by glob.
    started = time.monotonic()
    with (output / "cargo.jsonl").open("w") as messages, (output / "build.log").open("w") as log:
        subprocess.run(command, cwd=workspace, stdout=messages, stderr=log, check=True)
    elapsed = time.monotonic() - started
    records = [json.loads(line) for line in (output / "cargo.jsonl").read_text().splitlines()
               if line.strip()]
    binaries = [record["executable"] for record in records
                if record.get("reason") == "compiler-artifact"
                and record["target"]["name"] == "zg_engine"
                and record["profile"]["test"] and record.get("executable")]
    if len(binaries) != 1:
        raise RuntimeError(f"Expected one current zg-engine test executable: {binaries}")
    binary = Path(binaries[0]).resolve(strict=True)
    profile = binary.parent.parent
    # Mirror Cargo's test library lookup using active build-script outputs.
    directories = {profile, binary.parent}
    for record in records:
        if record.get("reason") == "build-script-executed":
            for value in record.get("linked_paths", []):
                path = Path(value.split("=", 1)[-1])
                if path.is_dir():
                    directories.add(path.resolve())
    variable = ("PATH" if os.name == "nt" else "DYLD_FALLBACK_LIBRARY_PATH"
                if platform.system() == "Darwin" else "LD_LIBRARY_PATH")
    runtime_env = {variable: os.pathsep.join(map(str, sorted(directories)))}
    ort_name = ("onnxruntime.dll" if os.name == "nt" else "libonnxruntime.1.dylib"
                if platform.system() == "Darwin" else "libonnxruntime.so.1")
    runtime_env["ORT_DYLIB_PATH"] = str((profile / ort_name).resolve(strict=True))
    listing = subprocess.check_output(
        [str(binary), "--list", "--ignored"],
        env={**os.environ, **runtime_env}, text=True,
    )
    if f"{TEST_NAME}: test" not in listing.splitlines():
        raise RuntimeError(f"Source does not expose the existing PDF driver: {TEST_NAME}")
    result = {
        "source_commit": checked_output(["git", "rev-parse", "HEAD"], source),
        "source_diff": checked_output(["git", "diff", "HEAD", "--", "rust"], source),
        "executable": str(binary),
        "executable_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "test_name": TEST_NAME,
        "runtime_env": runtime_env,
        "command": command,
        "toolchain": checked_output(["rustc", "--version", "--verbose"], workspace),
        "wall_seconds": elapsed,
        "platform": platform.platform(),
        "machine": platform.machine(),
    }
    (output / "build.json").write_text(json.dumps(result, indent=2) + "\n")
    print(output / "build.json")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--target-dir", type=Path)
    args = parser.parse_args()
    build(args.source, args.output, args.target_dir)


if __name__ == "__main__":
    main()
