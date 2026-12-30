"""Workspace glob and RE2 content grep tools."""

from __future__ import annotations

import re
import time
from array import array
from bisect import bisect_right
from collections import deque
from collections.abc import Iterator
from typing import Any, Literal, Protocol, cast

import re2  # type: ignore[import-untyped]

from gewu_agent_runtime.builtins.files.contracts import (
    DEFAULT_FILE_TOOL_DESCRIPTION_PROFILE,
    DEFAULT_GLOB_MAX_RESULTS,
    DEFAULT_GREP_HEAD_LIMIT,
    MAX_COLUMNS,
    MAX_GREP_CONTEXT_LINES,
    MAX_GREP_PATTERN_LENGTH,
    GlobOutput,
    GrepOutput,
    glob_description,
    grep_description,
    workspace_session,
)
from gewu_agent_runtime.tools import ToolContext, ToolResult, tool
from gewu_agent_runtime.workspace import EntryType, WorkspaceError
from gewu_core.blocking import CpuTaskCapacityExceededError, run_cpu_task


def _glob_result(
    filenames: list[str],
    *,
    duration_ms: int = 0,
    truncated: bool = False,
    error: str = "",
) -> ToolResult:
    return ToolResult(
        output=GlobOutput(
            filenames=filenames,
            num_files=len(filenames),
            duration_ms=duration_ms,
            truncated=truncated,
            error=error,
        ),
        is_error=bool(error),
    )


@tool(
    name="glob",
    description=glob_description(DEFAULT_FILE_TOOL_DESCRIPTION_PROFILE),
    category="filesystem",
)
async def glob(pattern: str, path: str | None = None, *, runtime: ToolContext) -> ToolResult:
    """Execute the glob operation against the bound workspace."""

    context = runtime
    started = time.perf_counter()
    normalized_pattern = pattern.replace("\\", "/").strip()
    static_prefix = _static_glob_prefix(normalized_pattern)
    try:
        compiled_pattern = _compile_glob_pattern(normalized_pattern)
        if normalized_pattern.startswith("/"):
            workspace_session(context).resolve_path(static_prefix or normalized_pattern)
        search_path = path or static_prefix or workspace_session(context).default_root
        base_prefix = workspace_session(context).resolve_path(search_path)
        if path and normalized_pattern.startswith("/"):
            pattern_prefix = workspace_session(context).resolve_path(
                static_prefix or normalized_pattern
            )
            if not _is_under_prefix(pattern_prefix, base_prefix):
                return _glob_result(
                    [], error="Absolute glob pattern must be within the provided path."
                )
        entries = await _file_entries(context, search_path)
    except re2.error as exc:
        return _glob_result([], error=f"Invalid glob pattern: {exc}")
    except (WorkspaceError, ValueError) as exc:
        return _glob_result([], error=str(exc))
    matches = []
    for entry in entries:
        candidates = _candidate_paths(
            entry.path,
            base_prefix,
            workspace_session(context).default_root,
        )
        if any(compiled_pattern.fullmatch(candidate) for candidate in candidates):
            matches.append(entry.path)
    matches.sort()
    truncated = len(matches) > DEFAULT_GLOB_MAX_RESULTS
    return _glob_result(
        matches[:DEFAULT_GLOB_MAX_RESULTS],
        duration_ms=int((time.perf_counter() - started) * 1000),
        truncated=truncated,
    )


class _SearchMatch(Protocol):
    def start(self) -> int: ...

    def end(self) -> int: ...


class _SearchRegex(Protocol):
    def search(self, text: str) -> object | None: ...

    def fullmatch(self, text: str) -> object | None: ...

    def finditer(self, text: str) -> Iterator[_SearchMatch]: ...


def _multiline_matches(regex: _SearchRegex, content: str) -> Iterator[_SearchMatch]:
    # Match splitlines() boundaries: a final line break does not create another line.
    ends_with_line_break = bool(content) and content[-1] in "\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029"
    for match in regex.finditer(content):
        if ends_with_line_break and match.start() == match.end() == len(content):
            continue
        yield match


def _multiline_has_match(regex: _SearchRegex, content: str) -> bool:
    return next(_multiline_matches(regex, content), None) is not None


def _multiline_matched_lines(regex: _SearchRegex, content: str) -> tuple[list[str], bytearray]:
    lines = content.splitlines(keepends=True)
    matched = bytearray(len(lines))
    if not lines:
        return lines, matched
    # Character offsets match RE2's Python string spans, including Unicode text.
    starts = array("Q")
    position = 0
    for line in lines:
        starts.append(position)
        position += len(line)
    last_line = len(lines) - 1
    for match in _multiline_matches(regex, content):
        first = min(bisect_right(starts, match.start()) - 1, last_line)
        last_position = max(match.start(), match.end() - 1)
        last = min(bisect_right(starts, last_position) - 1, last_line)
        matched[first : last + 1] = b"\x01" * (last - first + 1)
    return lines, matched


def _display_search_line(line: str) -> str:
    return line[:MAX_COLUMNS] + ("..." if len(line) > MAX_COLUMNS else "")


class _ContentCollector:
    def __init__(self, offset: int, limit: int | None, max_lines: int, max_bytes: int) -> None:
        self.remaining_offset = offset
        self.line_limit = min(limit or max_lines, max_lines)
        self.max_bytes = max_bytes
        self.result_bytes = 0
        self.values: list[str] = []
        self.applied_limit: int | None = None
        self.error = ""

    def append(self, value: str) -> bool:
        if self.remaining_offset:
            self.remaining_offset -= 1
            return True
        if len(self.values) >= self.line_limit:
            self.applied_limit = self.line_limit
            return False
        value_bytes = len(value.encode()) + (1 if self.values else 0)
        if self.result_bytes + value_bytes > self.max_bytes:
            self.applied_limit = len(self.values)
            if not self.values:
                self.error = "A matching row exceeds the server result byte limit."
            return False
        self.values.append(value)
        self.result_bytes += value_bytes
        return True


def _grep_result(mode: str, **values: Any) -> ToolResult:
    output = GrepOutput(mode=mode, **values)
    return ToolResult(output=output, is_error=bool(output.error))


@tool(
    name="grep",
    description=grep_description(DEFAULT_FILE_TOOL_DESCRIPTION_PROFILE),
    category="filesystem",
)
async def grep(
    pattern: str,
    path: str,
    glob: str | None = None,  # noqa
    output_mode: Literal["content", "files_with_matches", "count"] = "files_with_matches",
    context: int | None = None,
    ignore_case: bool = False,
    type: str | None = None,  # noqa
    head_limit: int | None = None,
    offset: int = 0,
    multiline: bool = False,
    *,
    runtime: ToolContext,
) -> ToolResult:
    """Execute content search against the bound workspace."""

    if len(pattern) > MAX_GREP_PATTERN_LENGTH:
        return _grep_result(
            output_mode,
            error=f"grep pattern exceeds the {MAX_GREP_PATTERN_LENGTH}-character limit.",
        )
    if context is not None and context > MAX_GREP_CONTEXT_LINES:
        return _grep_result(
            output_mode,
            error=f"grep context exceeds the {MAX_GREP_CONTEXT_LINES}-line limit.",
        )
    if head_limit is not None and head_limit < 0:
        return _grep_result(output_mode, error="grep head_limit must be at least 0.")
    if not path or not path.strip():
        return _grep_result(
            output_mode,
            error="grep requires a path. Specify a readable file or directory path.",
        )
    options = re2.Options()
    options.case_sensitive = not ignore_case
    options.dot_nl = multiline
    options.log_errors = False
    try:
        regex = re2.compile(pattern, options=options)
    except re2.error as exc:
        return _grep_result(output_mode, error=f"Invalid RE2 pattern: {exc}")
    try:
        suffixes = _type_suffixes(type)
        file_pattern = _compile_glob_pattern(glob.replace("\\", "/").strip()) if glob else None
    except re2.error as exc:
        return _grep_result(output_mode, error=f"Invalid glob pattern: {exc}")
    except ValueError as exc:
        return _grep_result(output_mode, error=str(exc))
    try:
        base_prefix = workspace_session(runtime).resolve_path(path)
        entries = await _file_entries(runtime, path)
    except (WorkspaceError, ValueError) as exc:
        return _grep_result(output_mode, error=str(exc))
    candidates = [
        entry
        for entry in entries
        if (not suffixes or any(entry.path.lower().endswith(suffix) for suffix in suffixes))
        and (
            file_pattern is None
            or any(
                file_pattern.fullmatch(candidate)
                for candidate in _candidate_paths(
                    entry.path,
                    base_prefix,
                    workspace_session(runtime).default_root,
                )
            )
        )
    ]
    total_bytes = sum(entry.size for entry in candidates)
    if len(candidates) > runtime.grep_max_scan_files or total_bytes > runtime.grep_max_scan_bytes:
        return _grep_result(
            output_mode,
            error=(
                "grep search scope is too large, so no file content was scanned. "
                f"Current candidates: {len(candidates)} files / {_format_bytes(total_bytes)}; "
                f"limit: {runtime.grep_max_scan_files} files / "
                f"{_format_bytes(runtime.grep_max_scan_bytes)}. Narrow `path` to a more "
                "specific subdirectory, or add `glob`/`type` before retrying."
            ),
        )
    requested_limit: int | None = DEFAULT_GREP_HEAD_LIMIT if head_limit is None else head_limit
    requested_limit = None if requested_limit == 0 else requested_limit
    safe_offset = max(offset, 0)
    applied_offset = safe_offset or None
    collector = _ContentCollector(
        safe_offset,
        requested_limit,
        runtime.grep_max_result_lines,
        runtime.grep_max_result_bytes,
    )
    files: set[str] = set()
    counts: dict[str, int] = {}
    context_size = max(context or 0, 0)
    if multiline:
        scanned_bytes = 0
        collection_stopped = False
        for entry in candidates:
            try:
                _, content = await workspace_session(runtime).read_text_with_metadata(entry.path)
            except (WorkspaceError, UnicodeDecodeError):
                continue
            if not content:
                continue
            scanned_bytes += len(content.encode("utf-8"))
            if scanned_bytes > runtime.grep_max_scan_bytes:
                return _grep_result(
                    output_mode,
                    error=(
                        "Workspace content scan exceeds the server byte limit. "
                        "Narrow the requested path and retry."
                    ),
                )
            try:
                if output_mode == "files_with_matches":
                    if await run_cpu_task(_multiline_has_match, regex, content):
                        files.add(entry.path)
                    continue
                lines, matched = await run_cpu_task(_multiline_matched_lines, regex, content)
            except CpuTaskCapacityExceededError:
                return _grep_result(output_mode, error="Search processing capacity is exhausted.")
            if output_mode == "count":
                count = sum(matched)
                if count:
                    counts[entry.path] = count
                continue
            emitted_until = -1
            for index, is_match in enumerate(matched):
                if not is_match:
                    continue
                start = max(0, index - context_size, emitted_until + 1)
                end = min(len(lines), index + context_size + 1)
                for current in range(start, end):
                    emitted_until = current
                    current_line = _display_search_line(lines[current].rstrip("\r\n"))
                    marker = ":" if matched[current] else "-"
                    if not collector.append(f"{entry.path}{marker}{current + 1}: {current_line}"):
                        collection_stopped = True
                        break
                if collection_stopped:
                    break
            if collection_stopped:
                break
    else:
        current_file_path = ""
        previous_lines: deque[tuple[int, str]] = deque(maxlen=context_size)
        emitted_lines: set[int] = set()
        remaining_after_context = 0

        def append_streamed_line(
            file_path: str,
            line_number: int,
            line: str,
            *,
            is_match: bool,  # noqa
        ) -> bool:
            if line_number in emitted_lines:
                return True
            emitted_lines.add(line_number)
            marker = ":" if is_match else "-"  # noqa
            return collector.append(
                f"{file_path}{marker}{line_number}: {_display_search_line(line)}"
            )

        def visit_line(entry: Any, line_number: int, line: str) -> bool:
            nonlocal current_file_path, previous_lines, emitted_lines
            nonlocal remaining_after_context
            if entry.path != current_file_path:
                current_file_path = entry.path
                previous_lines = deque(maxlen=context_size)
                emitted_lines = set()
                remaining_after_context = 0
            is_match = regex.search(line) is not None  # noqa
            if is_match and output_mode == "files_with_matches":
                files.add(entry.path)
            elif is_match and output_mode == "count":
                counts[entry.path] = counts.get(entry.path, 0) + 1
            elif output_mode == "content":
                if is_match:
                    for previous_number, previous_line in previous_lines:
                        if not append_streamed_line(
                            entry.path,
                            previous_number,
                            previous_line,
                            is_match=regex.search(previous_line) is not None,
                        ):
                            return False
                    if not append_streamed_line(
                        entry.path,
                        line_number,
                        line,
                        is_match=True,
                    ):
                        return False
                    remaining_after_context = context_size
                elif remaining_after_context:
                    if not append_streamed_line(
                        entry.path,
                        line_number,
                        line,
                        is_match=False,
                    ):
                        return False
                    remaining_after_context -= 1
            previous_lines.append((line_number, line))
            return True

        try:
            await workspace_session(runtime).visit_text_lines(
                candidates,
                visit_line,
                max_total_bytes=runtime.grep_max_scan_bytes,
            )
        except WorkspaceError as exc:
            return _grep_result(output_mode, error=str(exc))
    if output_mode == "files_with_matches":
        for value in sorted(files):
            if not collector.append(value):
                break
        values, applied_limit = collector.values, collector.applied_limit
        return _grep_result(
            output_mode,
            filenames=values,
            num_files=len(values),
            applied_limit=applied_limit,
            applied_offset=applied_offset,
            error=collector.error,
        )
    if output_mode == "count":
        values = [f"{path}: {count}" for path, count in sorted(counts.items())]
        total = sum(counts.values())
        for value in values:
            if not collector.append(value):
                break
        values, applied_limit = collector.values, collector.applied_limit
        return _grep_result(
            output_mode,
            content="\n".join(values),
            num_files=len(values),
            num_matches=total,
            applied_limit=applied_limit,
            applied_offset=applied_offset,
            error=collector.error,
        )
    return _grep_result(
        output_mode,
        content="\n".join(collector.values),
        num_lines=len(collector.values),
        applied_limit=collector.applied_limit,
        applied_offset=applied_offset,
        error=collector.error,
    )


async def _file_entries(context: ToolContext, path: str) -> list[Any]:
    entry = await workspace_session(context).stat(path)
    if entry.entry_type is EntryType.FILE:
        return [entry]
    values = [
        item
        for item in await workspace_session(context).walk(
            path,
            max_entries=context.file_search_max_entries,
        )
        if item.entry_type is EntryType.FILE
    ]
    values.sort(key=lambda item: item.path)
    return values


def _static_glob_prefix(pattern: str) -> str:
    if not pattern or pattern.lower() in {"undefined", "null"}:
        return ""
    normalized = pattern.rstrip("/")
    segments = normalized.split("/")
    prefix: list[str] = []
    for segment in segments:
        if any(char in segment for char in "*?["):
            break
        prefix.append(segment)
    if len(prefix) == len(segments):
        value = normalized.rsplit("/", 1)[0] if "/" in normalized else ""
    else:
        value = "/".join(prefix).rstrip("/")
    return "" if value in {"", "/"} else value


def _candidate_paths(file_path: str, *base_prefixes: str) -> set[str]:
    candidates = {file_path, file_path.lstrip("/"), file_path.rsplit("/", 1)[-1]}
    for base_prefix in base_prefixes:
        prefix = base_prefix.rstrip("/")
        if file_path == prefix or file_path.startswith(f"{prefix}/"):
            relative = file_path[len(prefix) :].lstrip("/")
            if relative:
                candidates.add(relative)
    return candidates


def _is_under_prefix(path: str, prefix: str) -> bool:
    normalized = prefix.rstrip("/")
    return path == normalized or path.startswith(f"{normalized}/")


def _compile_glob_pattern(pattern: str) -> _SearchRegex:
    options = re2.Options()
    options.log_errors = False
    return cast(_SearchRegex, re2.compile(_glob_to_regex(pattern), options=options))


def _glob_to_regex(pattern: str) -> str:
    absolute = pattern.startswith("/")
    segments = pattern.split("/")
    index = 1 if absolute else 0
    regex = "^/" if absolute else "^"
    while index < len(segments):
        segment = segments[index]
        last = index == len(segments) - 1
        if segment == "**":
            regex += "(?:[^/]+(?:/[^/]+)*)?" if last else "(?:[^/]+/)*"
        else:
            regex += _glob_segment_to_regex(segment)
            if not last:
                regex += "/"
        index += 1
    return f"{regex}$"


def _glob_segment_to_regex(segment: str) -> str:
    result = ""
    index = 0
    while index < len(segment):
        char = segment[index]
        if char == "*":
            result += "[^/]*"
        elif char == "?":
            result += "[^/]"
        elif char == "[":
            end = segment.find("]", index + 1)
            if end < 0:
                result += re.escape(char)
            else:
                content = segment[index + 1 : end]
                if content.startswith("!"):
                    content = f"^{content[1:]}"
                result += f"[{content}]"
                index = end
        else:
            result += re.escape(char)
        index += 1
    return result


def _type_suffixes(value: str | None) -> tuple[str, ...]:
    if not value:
        return ()
    types = {
        "md": (".md", ".markdown"),
        "markdown": (".md", ".markdown"),
        "txt": (".txt",),
        "json": (".json",),
    }
    key = value.strip().lower()
    if key not in types:
        raise ValueError(f"Unsupported file type: {value}. Supported types: {', '.join(types)}.")
    return types[key]


def _format_bytes(value: int) -> str:
    if value < 1024:
        return f"{value} B"
    if value < 1024 * 1024:
        return f"{value / 1024:.1f} KiB"
    return f"{value / (1024 * 1024):.1f} MiB"
