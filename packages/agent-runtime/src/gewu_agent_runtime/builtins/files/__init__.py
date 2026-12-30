"""Reference file tools over the subscriber-neutral WorkspaceSession."""

from __future__ import annotations

from gewu_agent_runtime.builtins.files.contracts import (
    DEFAULT_FILE_TOOL_DESCRIPTION_PROFILE,
    DEFAULT_GLOB_MAX_RESULTS,
    DEFAULT_GREP_HEAD_LIMIT,
    ERROR_EMPTY_OLD_STRING,
    ERROR_EXACT_PATH_REQUIRED,
    ERROR_MODIFIED,
    ERROR_MULTIPLE_MATCHES,
    ERROR_NOT_READ,
    ERROR_SAME_STRING,
    ERROR_STRING_NOT_FOUND,
    FILE_NOT_READABLE_ERROR,
    FILE_UNCHANGED_STUB,
    MAX_COLUMNS,
    MAX_GREP_CONTEXT_LINES,
    MAX_GREP_PATTERN_LENGTH,
    MAX_LINES_TO_READ,
    MAX_OUTPUT_SIZE,
    EditOutput,
    FileToolDescriptionProfile,
    GlobOutput,
    GrepOutput,
    ListOutput,
    ReadOutput,
    WriteOutput,
    append_description,
    delete_description,
    edit_description,
    glob_description,
    grep_description,
    list_description,
    read_description,
    write_description,
)
from gewu_agent_runtime.builtins.files.read_write import (
    append,
    delete,
    edit,
    list_directory,
    read,
    write,
)
from gewu_agent_runtime.builtins.files.search import glob, grep
from gewu_agent_runtime.tools import Tool, with_tool_description

FILE_TOOLS = (read, write, append, edit, delete, glob, grep, list_directory)


def build_file_tools(
    profile: FileToolDescriptionProfile = DEFAULT_FILE_TOOL_DESCRIPTION_PROFILE,
) -> tuple[Tool, ...]:
    """Bind model-visible path language without changing file-tool behavior."""

    descriptions = {
        "read": read_description(profile),
        "write": write_description(profile),
        "append": append_description(profile),
        "edit": edit_description(profile),
        "delete": delete_description(profile),
        "list": list_description(profile),
        "glob": glob_description(profile),
        "grep": grep_description(profile),
    }
    return tuple(
        (
            with_tool_description(value, descriptions[value.name])
            if value.name in descriptions
            else value
        )
        for value in FILE_TOOLS
    )


__all__ = [
    "DEFAULT_FILE_TOOL_DESCRIPTION_PROFILE",
    "DEFAULT_GLOB_MAX_RESULTS",
    "DEFAULT_GREP_HEAD_LIMIT",
    "ERROR_EMPTY_OLD_STRING",
    "ERROR_EXACT_PATH_REQUIRED",
    "ERROR_MODIFIED",
    "ERROR_MULTIPLE_MATCHES",
    "ERROR_NOT_READ",
    "ERROR_SAME_STRING",
    "ERROR_STRING_NOT_FOUND",
    "FILE_NOT_READABLE_ERROR",
    "FILE_TOOLS",
    "FILE_UNCHANGED_STUB",
    "MAX_COLUMNS",
    "MAX_GREP_CONTEXT_LINES",
    "MAX_GREP_PATTERN_LENGTH",
    "MAX_LINES_TO_READ",
    "MAX_OUTPUT_SIZE",
    "EditOutput",
    "FileToolDescriptionProfile",
    "GlobOutput",
    "GrepOutput",
    "ListOutput",
    "ReadOutput",
    "WriteOutput",
    "append",
    "build_file_tools",
    "delete",
    "edit",
    "glob",
    "grep",
    "list_directory",
    "read",
    "write",
]
