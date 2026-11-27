#!/bin/sh
exec python3 -IB - "$0" "$@" <<'PY'
"""Apply the fixed H4 patch series in memory before changing a working tree."""
import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys
import tempfile


V1 = (
    "patches/01-dl-tail.patch",
    "patches/02-qsa-cta.patch",
    "patches/03-qsa-copy-event.patch",
    "patches/04-dl-bookkeeping.patch",
    "patches/05-recovery-commit.patch",
)
COPY_K = "experimental/06-copy-k.patch"
FILE = re.compile(rb"(?:new file mode 100644\n)?--- ([^\n]+)\n\+\+\+ b/([^\n]+)\n")
HUNK = re.compile(rb"^@@ -(\d+),(\d+) \+(\d+),(\d+) @@\n", re.MULTILINE)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read_sections(data):
    """Read the unified diff format used by the six checksummed patches."""
    prefix, *sections = re.split(rb"(?m)^diff --git [^\n]+\n", data)
    if not sections and prefix.startswith(b"--- "):
        sections = [prefix]  # A single plain unified diff has no diff --git line.
    elif prefix or not sections:
        raise ValueError("invalid patch header")
    for section in sections:
        header = FILE.match(section)
        if not header:
            raise ValueError("invalid file header")
        old, name = (part.decode("ascii") for part in header.groups())
        if old not in ("/dev/null", "a/" + name):
            raise ValueError(f"unexpected old path for {name}")
        fields = HUNK.split(section[header.end():])
        if fields[0] or len(fields) < 6:
            raise ValueError(f"invalid hunk header for {name}")
        hunks = []
        for i in range(1, len(fields), 5):
            a, n, b, m = map(int, fields[i:i + 4])
            body = fields[i + 4].splitlines(keepends=True)
            if any(line[:1] not in (b" ", b"-", b"+") for line in body):
                raise ValueError(f"invalid hunk body for {name}")
            before = [line[1:] for line in body if line[:1] != b"+"]
            after = [line[1:] for line in body if line[:1] != b"-"]
            if len(before) != n or len(after) != m:
                raise ValueError(f"wrong hunk length for {name}")
            hunks.append(((a - 1 if n else a, before), (b - 1 if m else b, after)))
        yield name, old == "/dev/null", hunks


def transform(name, data, creates, hunks, reverse):
    if (data is None) != (creates and not reverse):
        raise ValueError(f"{name}: unexpected file presence")
    lines = (data or b"").splitlines(keepends=True)
    result = []
    cursor = 0
    for left, right in hunks:
        (start, old), (dest, new) = (right, left) if reverse else (left, right)
        if (not cursor <= start <= len(lines) or lines[start:start + len(old)] != old
                or len(result) + start - cursor != dest):
            raise ValueError(f"{name}: hunk does not match exactly at line {start + 1}")
        result.extend(lines[cursor:start])
        result.extend(new)
        cursor = start + len(old)
    result.extend(lines[cursor:])
    if creates and reverse:
        if result:
            raise ValueError(f"{name}: reverse would discard extra content")
        return None
    return b"".join(result)


def load_bundle(bundle, selected):
    sums = {}
    for line in (bundle / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        digest, name = line.split("  ", 1)
        sums[name] = digest

    def checked(name):
        data = (bundle / name).read_bytes()
        if sha256(data) != sums.get(name):
            raise ValueError(f"{name}: bundle SHA-256 mismatch")
        return data

    sources = json.loads(checked("sources.json"))
    edits = [edit for patch in selected for edit in read_sections(checked(patch))]
    return sources, edits


def target_path(tree, name):
    parts = Path(name).parts
    if parts[:2] != ("python", "sglang") or ".." in parts:
        raise ValueError(f"invalid target path: {name}")
    path = tree
    for part in parts:
        path = path / part
        if path.is_symlink():
            raise ValueError(f"{name}: symbolic link in target path")
    return path


def read_target(path):
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return None, 0o644
    if not stat.S_ISREG(mode):
        raise ValueError(f"expected a regular file: {path.name}")
    return path.read_bytes(), stat.S_IMODE(mode)


def check_original(name, data, digest):
    actual = None if data is None else sha256(data)
    if actual != digest:
        raise ValueError(f"{name}: original SHA-256 or expected absence does not match")


def stage(stack, path, data, mode):
    if data is None:
        return None
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".h4trim-", delete=False) as out:
        staged = Path(out.name)
        stack.callback(staged.unlink, missing_ok=True)
        out.write(data)
        os.fchmod(out.fileno(), mode)
    return staged


def replace(path, staged):
    if staged is None:
        path.unlink()
    else:
        os.replace(staged, path)


def write_tree(paths, before, after, sources, reverse):
    with ExitStack() as cleanup:
        backups = {}
        updates = {}
        for name, path in paths.items():
            original, mode = before[name]
            backups[name] = stage(cleanup, path, original, mode)
            updates[name] = stage(cleanup, path, after[name], mode)
        for name, path in paths.items():
            if read_target(path) != before[name]:
                raise ValueError(f"{name}: file changed during preparation")
        written = []
        try:
            for name, path in paths.items():
                replace(path, updates[name])
                written.append(name)
            for name, path in paths.items():
                actual, _ = read_target(path)
                if reverse:
                    check_original(name, actual, sources[name])
                elif actual != after[name]:
                    raise ValueError(f"{name}: written content differs")
        except BaseException:
            for name in reversed(written):
                replace(paths[name], backups[name])
            raise


def main():
    parser = argparse.ArgumentParser(prog="apply.sh", allow_abbrev=False)
    parser.add_argument("tree", type=Path, help="root of the SGLang working tree")
    parser.add_argument("--with-copy-k", action="store_true", help="include experimental patch 06")
    parser.add_argument("--dry-run", action="store_true", help="check the whole operation in memory")
    parser.add_argument("--reverse", action="store_true", help="undo the selected series and verify originals")
    parser.add_argument("--force", action="store_true", help="skip the forward source digest check")
    args = parser.parse_args(sys.argv[2:])
    selected = V1 + ((COPY_K,) if args.with_copy_k else ())
    if args.reverse:
        selected = tuple(reversed(selected))
    sources, edits = load_bundle(Path(sys.argv[1]).parent, selected)
    names = dict.fromkeys(name for name, _, _ in edits)
    # A directory lock serializes installers without creating a lock file.
    fd = os.open(args.tree, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_SH if args.dry_run else fcntl.LOCK_EX)
        paths = {name: target_path(args.tree, name) for name in names}
        before = {name: read_target(path) for name, path in paths.items()}
        after = {name: data for name, (data, _) in before.items()}
        for name in names:
            if name not in sources:
                raise ValueError(f"{name}: missing from the source manifest")
            if not args.reverse and not args.force:
                check_original(name, after[name], sources[name])
        for name, creates, hunks in edits:
            after[name] = transform(name, after[name], creates, hunks, args.reverse)
        if args.reverse:
            for name in names:
                check_original(name, after[name], sources[name])
        if not args.dry_run:
            write_tree(paths, before, after, sources, args.reverse)
    finally:
        os.close(fd)
    direction = "reverse" if args.reverse else "forward"
    action = "checked" if args.dry_run else "completed"
    total = sum(len(hunks) for _, _, hunks in edits)
    print(f"{direction} {action}: {len(selected)} patches, {total} exact hunks, {len(names)} files")
    if args.reverse:
        print("Original SHA-256 digests and absence of added files verified.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        sys.exit(f"apply.sh: {error}")
PY
