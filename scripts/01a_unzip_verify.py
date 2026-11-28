"""Extract the configured archives and verify the original gzip bytes."""

import hashlib
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shutil
import stat
import tempfile
from time import monotonic
import zipfile

from task01_common import StepError, run_step


CHECKSUM_LINE = re.compile(r"([0-9a-fA-F]{64})[ \t]+\*?(.+)")


def member_path(name):
    """Validate the relative path before it can reach the filesystem."""
    relative = PurePosixPath(name)
    if not relative.parts or relative.is_absolute():
        raise StepError("压缩包或校验清单包含无效路径。")
    for part in relative.parts:
        if (
            part == ".."
            or part.endswith((".", " "))
            or PureWindowsPath(part).is_reserved()
            or any(char in '<>:"\\|?*' or ord(char) < 32 for char in part)
        ):
            raise StepError("压缩包或校验清单包含不安全的相对路径。")
    return relative


def is_skipped(path, skip_dirs, skip_files):
    return (
        any(part.casefold() in skip_dirs for part in path.parts)
        or path.name.casefold() in skip_files
    )


def archive_index(archive, skip_dirs, skip_files):
    members = {}
    for info in archive.infolist():
        if info.is_dir() and info.filename in {".", "./"}:
            continue
        path = member_path(info.filename)
        if info.is_dir() or is_skipped(path, skip_dirs, skip_files):
            continue
        if stat.S_ISLNK(info.external_attr >> 16):
            raise StepError("压缩包包含符号链接。")
        key = str(path).casefold()
        if key in members:
            raise StepError("压缩包包含重复的文件路径。")
        members[key] = (path, info)
    return members


def payload_layout(members, settings, payload_suffix):
    modules = {name.casefold() for name in settings["modules"]}
    flatten = settings.get("allow_flat_payload", False)
    locations = set()
    found_modules = set()
    payload_keys = set()
    for key, (path, _) in members.items():
        if not path.name.casefold().endswith(payload_suffix.casefold()):
            continue
        module = path.parent.name.casefold()
        if module in modules:
            locations.add((path.parent.parent, path.parent.name if flatten else None))
            found_modules.add(module)
        elif flatten and len(modules) == 1:
            locations.add((path.parent, None))
            found_modules.update(modules)
        else:
            raise StepError("压缩数据文件的位置与配置指定的模块不一致。")
        payload_keys.add(key)
    if len(locations) != 1 or found_modules != modules:
        raise StepError("无法确定唯一的压缩包数据根目录，或必需模块缺失。")
    (source_root, flattened_module), = locations
    return source_root, flattened_module, payload_keys


def manifest_entries(archive, members, manifests, source_root, skip_dirs, skip_files):
    expected = {}
    missing_entries = set()
    for manifest_key in manifests:
        manifest_path, info = members[manifest_key]
        with archive.open(info) as manifest:
            for index, raw_line in enumerate(manifest):
                encoding = "utf-8-sig" if index == 0 else "utf-8"
                line = raw_line.decode(encoding).rstrip("\r\n")
                if not line.strip():
                    continue
                match = CHECKSUM_LINE.fullmatch(line)
                if match is None:
                    raise StepError("压缩包的 SHA256 校验清单格式无效。")
                digest, filename = match.groups()
                path = member_path(filename)
                if is_skipped(path, skip_dirs, skip_files):
                    continue
                key = str(manifest_path.parent / path).casefold()
                if key not in members:
                    # Some wrappers place a manifest beside the dataset directory.
                    key = str(source_root / path).casefold()
                if key not in members:
                    missing_entries.add(key)
                    continue
                digest = digest.lower()
                if key in expected and expected[key] != digest:
                    raise StepError("压缩包的校验清单对同一文件给出了不同的 SHA256。")
                expected[key] = digest
    return expected, missing_entries


def target_paths(members, selected, source_root, flattened_module):
    paths = {}
    occupied = set()
    for key in selected:
        path, _ = members[key]
        relative = path.relative_to(source_root) if path.is_relative_to(source_root) else path
        if flattened_module and relative.parts[0] == flattened_module:
            relative = PurePosixPath(*relative.parts[1:])
        target_key = str(relative).casefold()
        if target_key in occupied:
            raise StepError("解压路径映射后出现目标文件冲突。")
        occupied.add(target_key)
        paths[key] = relative
    if any(
        str(parent).casefold() in occupied
        for relative in paths.values()
        for parent in relative.parents
    ):
        raise StepError("解压路径映射后出现文件和目录冲突。")
    return paths


def raw_target(raw_root, relative):
    target = raw_root
    for part in relative.parts:
        target = target / part
        try:
            attributes = target.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(attributes.st_mode) or (
            getattr(attributes, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            raise StepError("原始数据目标路径包含符号链接或重解析点。")
    return target


def sha256_of(path, buffer_size):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(buffer_size), b""):
            digest.update(block)
    return digest.hexdigest()


def extract_file(archive, info, target, expected_digest, buffer_size):
    if target.exists():
        if not target.is_file():
            raise StepError("原始数据目录中有文件和目录冲突。")
        return expected_digest is None or sha256_of(target, buffer_size) == expected_digest

    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with (
            archive.open(info) as source,
            tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as destination,
        ):
            temporary = Path(destination.name)
            shutil.copyfileobj(source, destination, length=buffer_size)
        if expected_digest is not None and sha256_of(temporary, buffer_size) != expected_digest:
            return False
        # Windows refuses to rename over another file, preserving existing raw files.
        os.rename(temporary, target)
        return True
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def verify_archive(zip_path, raw_root, settings, options, check_space=None, progress=None):
    if not zip_path.is_file():
        return 0, 0, 1

    skip_dirs = {part.casefold() for part in options["skip_dirs"]}
    skip_files = {part.casefold() for part in options["skip_files"]}
    checksum_name = options["checksum_name"].casefold()
    destination = member_path(settings["destination"])

    with zipfile.ZipFile(zip_path) as archive:
        members = archive_index(archive, skip_dirs, skip_files)
        source_root, flattened_module, payload = payload_layout(
            members, settings, options["payload_suffix"]
        )
        manifests = sorted(
            key
            for key, (path, _) in members.items()
            if path.name.casefold() == checksum_name
            and (path.is_relative_to(source_root) or source_root.is_relative_to(path.parent))
        )
        if not manifests:
            return 0, 0, 1

        expected, missing = manifest_entries(
            archive, members, manifests, source_root, skip_dirs, skip_files
        )
        uncovered = payload.difference(expected)
        if missing or uncovered:
            return 0, 0, len(missing) + len(uncovered)

        selected = set(expected).union(manifests)
        selected.update(key for key, (path, _) in members.items() if path.is_relative_to(source_root))
        paths = target_paths(members, selected, source_root, flattened_module)
        targets = {key: raw_target(raw_root, destination / path) for key, path in paths.items()}
        if check_space is not None:
            check_space(sum(members[key][1].file_size for key, target in targets.items() if not target.exists()))

        passed = 0
        failed = 0
        last_progress = monotonic()
        for key in sorted(paths, key=lambda key: (key not in expected, key)):
            _, info = members[key]
            digest = expected.get(key)
            if not extract_file(archive, info, targets[key], digest, options["buffer_bytes"]):
                failed += 1
            elif digest is not None:
                passed += 1
            if progress is not None and monotonic() - last_progress >= options["progress_interval_seconds"]:
                progress(passed, failed)
                last_progress = monotonic()
        return passed, failed, 0


def action(ctx):
    ctx.details.extend([
        "| 压缩包 | SHA256 通过 | 失败 | 缺失 |",
        "| --- | ---: | ---: | ---: |",
    ])
    for source, settings in ctx.task["archives"].items():
        ctx.log_progress(f"{source} 开始解压和校验。")

        def log_counts(passed, failed):
            ctx.log_progress(f"{source} SHA256 已通过 {ctx.mask(passed)} 项，失败 {ctx.mask(failed)} 项。")

        try:
            passed, failed, missing = verify_archive(
                ctx.paths["zips"][source],
                ctx.paths["raw"],
                settings,
                ctx.task["extraction"],
                check_space=ctx.check_space,
                progress=log_counts,
            )
        except StepError:
            raise
        except (OSError, zipfile.BadZipFile, UnicodeError, RuntimeError):
            raise StepError(f"{source} 压缩包无法解压或读取校验清单。") from None
        ctx.details.append(f"| {source} | {ctx.mask(passed)} | {ctx.mask(failed)} | {ctx.mask(missing)} |")
        ctx.log_progress(f"{source} SHA256 通过 {ctx.mask(passed)} 项，失败 {ctx.mask(failed)} 项，缺失 {ctx.mask(missing)} 项。")
        if failed or missing:
            raise StepError(f"{source} 压缩包的 SHA256 校验失败或材料缺失。")
    ctx.details.extend([
        "",
        "各包 SHA256 校验通过，CSV 保留为原始 gzip 压缩格式。",
    ])


if __name__ == "__main__":
    raise SystemExit(run_step(Path(__file__).name, "1.2 解压与校验", action))
