"""Workspace read, write, append, edit, delete, and list tools."""

from __future__ import annotations

from typing import Any

from gewu_agent_runtime.builtins.files.contracts import (
    DEFAULT_FILE_TOOL_DESCRIPTION_PROFILE,
    ERROR_EMPTY_OLD_STRING,
    ERROR_EXACT_PATH_REQUIRED,
    ERROR_MODIFIED,
    ERROR_MULTIPLE_MATCHES,
    ERROR_NOT_READ,
    ERROR_SAME_STRING,
    ERROR_STRING_NOT_FOUND,
    FILE_NOT_READABLE_ERROR,
    FILE_UNCHANGED_STUB,
    MAX_LINES_TO_READ,
    MAX_OUTPUT_SIZE,
    SHELL_EXPANSION_CHARS,
    UNREADABLE_FILE_ERRORS,
    WHITESPACE_PATTERN,
    EditOutput,
    ListOutput,
    ReadOutput,
    WriteOutput,
    append_description,
    delete_description,
    edit_description,
    list_description,
    read_description,
    workspace_session,
    write_description,
)
from gewu_agent_runtime.domain import FileState
from gewu_agent_runtime.tools import PersistencePolicy, ToolContext, ToolResult, tool
from gewu_agent_runtime.workspace import (
    EntryType,
    WorkspaceConflictError,
    WorkspaceError,
    WorkspaceNotFoundError,
)


def _read_result(
    type_: str,
    *,
    content: str = "",
    file_path: str = "",
    size: int = 0,
    total_lines: int = 0,
    start_line: int = 0,
    num_lines: int = 0,
    error: str = "",
    unchanged: bool = False,
    truncated: bool = False,
) -> ToolResult:
    output = ReadOutput(
        type=type_,
        content=content,
        file_path=file_path,
        size=size,
        total_lines=total_lines,
        start_line=start_line,
        num_lines=num_lines,
        error=error,
        unchanged=unchanged,
        truncated=truncated,
    )
    persisted = output.model_dump(mode="json", exclude={"content"})
    persisted["content_omitted"] = bool(content)
    return ToolResult(output=output, is_error=bool(error), persistence_payload=persisted)


@tool(
    name="read",
    description=read_description(DEFAULT_FILE_TOOL_DESCRIPTION_PROFILE),
    category="filesystem",
    persistence_policy=PersistencePolicy.REFERENCE,
)
async def read(
    file_path: str,
    offset: int | None = None,
    limit: int | None = None,
    *,
    runtime: ToolContext,
) -> ToolResult:
    """Execute the read operation against the bound workspace."""

    context = runtime
    actual_offset = offset if offset is not None else 0
    actual_limit = limit if limit is not None else MAX_LINES_TO_READ
    if actual_offset < 0 or actual_limit <= 0:
        return _read_result("error", error="offset must be >= 0 and limit > 0.")

    requested_path = file_path
    try:
        selected_range = await workspace_session(context).read_text_range(
            requested_path,
            offset=actual_offset,
            limit=actual_limit,
        )
    except UNREADABLE_FILE_ERRORS:
        compact = WHITESPACE_PATTERN.sub("", requested_path)
        if compact == requested_path:
            selected_range = None
        else:
            try:
                selected_range = await workspace_session(context).read_text_range(
                    compact,
                    offset=actual_offset,
                    limit=actual_limit,
                )
            except UNREADABLE_FILE_ERRORS:
                selected_range = None
            except WorkspaceError as exc:
                return _read_result("error", file_path=file_path, error=str(exc))
    except (WorkspaceError, UnicodeDecodeError) as exc:
        return _read_result("error", file_path=file_path, error=str(exc))

    if selected_range is None:
        if file_path.strip().startswith("/"):
            hint = ""
        elif context.relative_file_not_found_hint:
            hint = context.relative_file_not_found_hint
        else:
            hint = (
                f" Relative paths resolve only under {workspace_session(context).default_root}; "
                "files in other mounted roots require an absolute path."
            )
        return _read_result(
            "error",
            file_path=file_path,
            error=f"{FILE_NOT_READABLE_ERROR}{hint}",
        )

    entry = selected_range.entry
    total_lines = selected_range.total_lines
    if total_lines and actual_offset >= total_lines:
        return _read_result(
            "error",
            size=entry.size,
            total_lines=total_lines,
            start_line=actual_offset,
            error=f"offset ({actual_offset}) exceeds total lines ({total_lines})",
        )
    num_lines = selected_range.num_lines
    state = context.file_state_cache.get(entry.path)
    if (
        state is not None
        and state.offset == actual_offset
        and state.limit == num_lines
        and state.version == entry.version
    ):
        return _read_result(
            "file_unchanged",
            content=FILE_UNCHANGED_STUB,
            file_path=entry.path,
            size=entry.size,
            total_lines=total_lines,
            start_line=actual_offset,
            num_lines=num_lines,
            unchanged=True,
        )

    output = "\n".join(
        f"{number}: {line.rstrip()}"
        for number, line in enumerate(
            selected_range.content.splitlines(keepends=True),
            start=actual_offset + 1,
        )
    )
    truncated = len(output) > MAX_OUTPUT_SIZE
    if truncated:
        end = actual_offset + num_lines
        output = (
            output[:MAX_OUTPUT_SIZE]
            + f"\n...(truncated at {MAX_OUTPUT_SIZE} chars)\n"
            + f"Use offset={end} and limit={actual_limit} to read more."
        )
        context.file_state_cache.delete(entry.path)
    else:
        context.file_state_cache.set(
            entry.path,
            FileState(version=entry.version, offset=actual_offset, limit=num_lines),
        )
    return _read_result(
        "text",
        content=output,
        file_path=entry.path,
        size=entry.size,
        total_lines=total_lines,
        start_line=actual_offset,
        num_lines=num_lines,
        truncated=truncated,
    )


def _write_result(type_: str, path: str, written_bytes: int = 0, error: str = "") -> ToolResult:
    return ToolResult(
        output=WriteOutput(
            type=type_,
            file_path=path,
            written_bytes=written_bytes,
            error=error,
        ),
        is_error=bool(error),
    )


async def _existing_text(context: ToolContext, path: str) -> tuple[Any, str] | None:
    try:
        return await workspace_session(context).read_text_with_metadata(path)
    except WorkspaceNotFoundError:
        return None


async def _validate_file_state(
    context: ToolContext,
    path: str,
) -> tuple[FileState | None, str]:
    state = context.file_state_cache.get(path)
    if state is None:
        return None, ERROR_NOT_READ
    try:
        entry, _ = await workspace_session(context).read_text_with_metadata(path)
    except (WorkspaceError, UnicodeDecodeError):
        return None, ERROR_MODIFIED
    if entry.version != state.version:
        context.file_state_cache.delete(path)
        return None, ERROR_MODIFIED
    return state, ""


async def _save(
    context: ToolContext,
    path: str,
    content: str,
    *,
    expected_version: str | None,
) -> tuple[str, int, str]:
    try:
        entry = await workspace_session(context).write_text(
            path,
            content,
            overwrite=expected_version is not None,
            expected_version=expected_version,
        )
    except FileExistsError as exc:
        raise WorkspaceConflictError("File was created before this write completed.") from exc
    context.file_state_cache.set(entry.path, FileState(version=entry.version))
    return (
        "update" if expected_version is not None else "create",
        len(content.encode()),
        entry.path,
    )


@tool(
    name="write",
    description=write_description(DEFAULT_FILE_TOOL_DESCRIPTION_PROFILE),
    category="filesystem",
    writes_workspace=True,
)
async def write(file_path: str, content: str, *, runtime: ToolContext) -> ToolResult:
    """Execute the write operation against the bound workspace."""

    context = runtime
    try:
        existing = await _existing_text(context, file_path)
    except (WorkspaceError, UnicodeDecodeError) as exc:
        return _write_result("create", file_path, error=str(exc))
    expected = None
    if existing is not None:
        entry, _ = existing
        display_path = entry.path
        state, error = await _validate_file_state(context, display_path)
        if state is None:
            return _write_result("update", display_path, error=error)
        expected = state.version
    try:
        type_, size, normalized = await _save(
            context,
            file_path,
            content,
            expected_version=expected,
        )
        return _write_result(type_, normalized, size)
    except Exception as exc:  # noqa: BLE001
        return _write_result("update" if existing else "create", file_path, error=str(exc))


@tool(
    name="append",
    description=append_description(DEFAULT_FILE_TOOL_DESCRIPTION_PROFILE),
    category="filesystem",
    writes_workspace=True,
)
async def append(file_path: str, content: str, *, runtime: ToolContext) -> ToolResult:
    """Execute the append operation against the bound workspace."""

    context = runtime
    try:
        existing = await _existing_text(context, file_path)
    except (WorkspaceError, UnicodeDecodeError) as exc:
        return _write_result("create", file_path, error=str(exc))
    old_content = ""
    expected = None
    if existing is not None:
        entry, old_content = existing
        display_path = entry.path
        state, error = await _validate_file_state(context, display_path)
        if state is None:
            return _write_result("update", display_path, error=error)
        expected = state.version
    try:
        type_, size, normalized = await _save(
            context,
            file_path,
            old_content + content,
            expected_version=expected,
        )
        return _write_result(type_, normalized, size)
    except Exception as exc:  # noqa: BLE001
        return _write_result("update" if existing else "create", file_path, error=str(exc))


def _edit_result(
    file_path: str,
    old_string: str,
    new_string: str,
    replace_all: bool,
    error: str = "",
) -> ToolResult:
    return ToolResult(
        output=EditOutput(
            file_path=file_path,
            old_string=old_string,
            new_string=new_string,
            replace_all=replace_all,
            error=error,
        ),
        is_error=bool(error),
    )


@tool(
    name="edit",
    description=edit_description(DEFAULT_FILE_TOOL_DESCRIPTION_PROFILE),
    category="filesystem",
    writes_workspace=True,
)
async def edit(
    file_path: str,
    old_string: str,
    new_string: str,
    replace_all: bool = False,
    *,
    runtime: ToolContext,
) -> ToolResult:
    """Execute the edit operation against the bound workspace."""

    context = runtime
    if not old_string:
        return _edit_result(file_path, old_string, new_string, replace_all, ERROR_EMPTY_OLD_STRING)
    if old_string == new_string:
        return _edit_result(file_path, old_string, new_string, replace_all, ERROR_SAME_STRING)
    try:
        existing = await _existing_text(context, file_path)
    except (WorkspaceError, UnicodeDecodeError) as exc:
        return _edit_result(file_path, old_string, new_string, replace_all, str(exc))
    if existing is None:
        return _edit_result(file_path, old_string, new_string, replace_all, "File does not exist.")
    entry, content = existing
    state, error = await _validate_file_state(context, entry.path)
    if state is None:
        return _edit_result(entry.path, old_string, new_string, replace_all, error)
    if old_string not in content:
        return _edit_result(
            entry.path,
            old_string,
            new_string,
            replace_all,
            f"{ERROR_STRING_NOT_FOUND}\nString: {old_string}",
        )
    count = content.count(old_string)
    if count > 1 and not replace_all:
        return _edit_result(
            entry.path,
            old_string,
            new_string,
            replace_all,
            ERROR_MULTIPLE_MATCHES.format(count=count) + f"\nString: {old_string}",
        )
    try:
        replacements = count if replace_all else 1
        projected_size = entry.size + replacements * (
            len(new_string.encode("utf-8")) - len(old_string.encode("utf-8"))
        )
        await workspace_session(context).check_write_size(entry.path, projected_size)
        updated = content.replace(old_string, new_string, -1 if replace_all else 1)
        await _save(context, entry.path, updated, expected_version=state.version)
    except Exception as exc:  # noqa: BLE001
        return _edit_result(entry.path, old_string, new_string, replace_all, str(exc))
    return _edit_result(entry.path, old_string, new_string, replace_all)


@tool(
    name="delete",
    description=delete_description(DEFAULT_FILE_TOOL_DESCRIPTION_PROFILE),
    category="filesystem",
    writes_workspace=True,
)
async def delete(path: str, recursive: bool = False, *, runtime: ToolContext) -> ToolResult:
    """Execute the delete operation against the bound workspace."""

    context = runtime
    if any(char in path for char in SHELL_EXPANSION_CHARS):
        return _write_result("delete", path, error=ERROR_EXACT_PATH_REQUIRED)
    try:
        resolved = workspace_session(context).resolve_path(path)
        if resolved == workspace_session(context).default_root:
            return _write_result("delete", resolved, error="Refusing to delete workspace root.")
        await workspace_session(context).delete(resolved, recursive=recursive)
        if recursive:
            context.file_state_cache.delete_prefix(resolved)
        else:
            context.file_state_cache.delete(resolved)
        return _write_result("delete", resolved)
    except Exception as exc:  # noqa: BLE001
        return _write_result("delete", path, error=str(exc))


@tool(
    name="list",
    description=list_description(DEFAULT_FILE_TOOL_DESCRIPTION_PROFILE),
    category="filesystem",
)
async def list_directory(path: str = ".", *, runtime: ToolContext) -> ToolResult:
    """Execute the list operation against the bound workspace."""

    context = runtime
    try:
        entries = await workspace_session(context).list(path, max_entries=context.list_max_entries)
        values = [
            f"{entry.path}/" if entry.entry_type is EntryType.DIRECTORY else entry.path
            for entry in entries
        ]
        output = ListOutput(entries=values, num_entries=len(values))
        return ToolResult(output=output)
    except (WorkspaceError, ValueError) as exc:
        return ToolResult(output=ListOutput(error=str(exc)), is_error=True)
