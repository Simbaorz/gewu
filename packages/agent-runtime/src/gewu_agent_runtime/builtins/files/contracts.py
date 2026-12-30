"""Contracts, constants, and description profiles for built-in file tools."""

from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict, Field

from gewu_agent_runtime.tools import ToolContext
from gewu_agent_runtime.workspace import (
    WorkspaceCapacityError,
    WorkspaceError,
    WorkspaceNotFoundError,
    WorkspaceSession,
)

MAX_OUTPUT_SIZE = 25_000
MAX_LINES_TO_READ = 2_000
DEFAULT_GLOB_MAX_RESULTS = 100
DEFAULT_GREP_HEAD_LIMIT = 250
MAX_GREP_PATTERN_LENGTH = 512
MAX_COLUMNS = 500
MAX_GREP_CONTEXT_LINES = 100
FILE_UNCHANGED_STUB = (
    "File unchanged since last read. The content from the earlier read tool result "
    "in this conversation is still current."
)
FILE_NOT_READABLE_ERROR = "File does not exist or is not readable."
ERROR_NOT_READ = "File has not been read yet. Read it first before writing."
ERROR_MODIFIED = "File has been modified since read. Read it again before writing."
ERROR_SAME_STRING = "No changes to make: old_string and new_string are exactly the same."
ERROR_EMPTY_OLD_STRING = "old_string cannot be empty."
ERROR_STRING_NOT_FOUND = "String to replace not found in file."
ERROR_MULTIPLE_MATCHES = "Found {count} matches of the string to replace, but replace_all is false."
SHELL_EXPANSION_CHARS = frozenset("{}*?[]")
ERROR_EXACT_PATH_REQUIRED = (
    "Delete path must be one exact path. Shell glob or brace expansion is not supported."
)
WHITESPACE_PATTERN = re.compile(r"\s+")
UNREADABLE_FILE_ERRORS = (WorkspaceNotFoundError, WorkspaceCapacityError, UnicodeDecodeError)


def workspace_session(context: ToolContext) -> WorkspaceSession:
    if context.workspace is None:
        raise WorkspaceError("No workspace configured.")
    return context.workspace


class FileToolDescriptionProfile(BaseModel):
    """Subscriber-owned logical-path language for model-visible file tools."""

    model_config = ConfigDict(frozen=True)

    relative_root: str = "the session's default workspace root"
    writable_root: str = "the writable workspace roots"
    read_only_directories_subject: str = "Directories in read-only mounts"
    read_only_files: str = "files in other mounted roots"
    read_only_files_subject: str = "Files in other mounted roots"
    read_only_paths_subject: str = "Read-only mounted paths"
    default_root_name: str = "default root"
    glob_absolute_example: str = "/workspace/mounted/docs/*.md"
    mounted_path_pattern: str = "/workspace/..."
    list_discovery_guidance: str = ""


DEFAULT_FILE_TOOL_DESCRIPTION_PROFILE = FileToolDescriptionProfile()


class ReadOutput(BaseModel):
    type: str
    content: str = ""
    file_path: str = ""
    size: int = 0
    total_lines: int = 0
    start_line: int = 0
    num_lines: int = 0
    error: str = ""
    unchanged: bool = False
    truncated: bool = False


class WriteOutput(BaseModel):
    type: str
    file_path: str
    written_bytes: int = 0
    error: str = ""


class EditOutput(BaseModel):
    file_path: str
    old_string: str
    new_string: str
    replace_all: bool = False
    error: str = ""


class ListOutput(BaseModel):
    entries: list[str] = Field(default_factory=list)
    num_entries: int = 0
    error: str = ""


class GlobOutput(BaseModel):
    filenames: list[str] = Field(default_factory=list)
    num_files: int = 0
    duration_ms: int = 0
    truncated: bool = False
    error: str = ""


class GrepOutput(BaseModel):
    mode: str
    filenames: list[str] = Field(default_factory=list)
    num_files: int = 0
    content: str | None = None
    num_lines: int | None = None
    num_matches: int | None = None
    applied_limit: int | None = None
    applied_offset: int | None = None
    error: str = ""


def read_description(profile: FileToolDescriptionProfile) -> str:
    return f"""Read a file from the current session's workspace.

    You can access files under the workspace root. {profile.read_only_directories_subject} inside
    the workspace are read-only references.
    If the user provides a path to a file, assume that path is valid. It is okay
    to read a file that does not exist; an error will be returned.

    Usage:
    - Use paths exactly as provided by the user or returned by `glob` and `grep`.
    - Relative paths resolve under {profile.relative_root} and never refer to {profile.read_only_files}.
      {profile.read_only_files_subject} require an absolute path under a read-only root listed in the
      system prompt.
    - By default, this reads up to 2000 lines starting from the beginning of the
      file. Use `offset` and `limit` for larger files or when you only need a
      specific section.
    - When you already know which part of the file you need, only read that
      part. This can be important for larger files.
    - Results are returned with line numbers starting at 1.
    - This tool can only read files, not directories. To find files by name, use
      `glob`; to search file contents, use `grep`.

    Notes:
    - Only text files are supported. Binary files, images, archives, and rich
      document formats will return an error.
    - Line numbers in output start at 1, but the `offset` parameter is
      0-indexed.
    - If the file was read before and has not changed, this returns a stub
      instead of re-reading the same content.

    Args:
        file_path: Path to the file to read.
        offset: 0-indexed line offset to start reading from. Omit unless reading
            a large file in chunks.
        limit: Maximum number of lines to read. Omit to read the default chunk.

    Returns:
        A JSON object with type, content, file_path, size, total_lines,
        start_line, num_lines, unchanged, truncated and error.
        size is in bytes; start_line is 0-indexed. When unchanged is true,
        content is a stub referring to the previous read.

    Examples:
        # Read entire file (first 2000 lines by default)
        read("docs/example.md")

        # Read lines 1-500 (offset=0, limit=500)
        read("docs/example.md", offset=0, limit=500)

        # Read from line 100 onward (offset=99 means start at line 100)
        read("docs/example.md", offset=99, limit=500)
    """.strip()


def write_description(profile: FileToolDescriptionProfile) -> str:
    return f"""Write a UTF-8 text file in the workspace root.

    Usage:
    - This tool will overwrite the existing file if there is one at the provided
      path.
    - This tool writes only under {profile.writable_root}. {profile.read_only_paths_subject} are read-only.
    - Relative paths resolve under {profile.relative_root}.
    - If this is an existing file, you MUST use the Read tool first to read the
      file's contents. This tool will fail if you did not read the file first.
    - Prefer the Edit tool for modifying existing files; only use this tool to
      create new files or for complete rewrites.
    - NEVER create documentation files (*.md) or README files unless explicitly
      requested by the user.
    - Only use emojis if the user explicitly requests it. Avoid writing emojis
      to files unless asked.

    Args:
        file_path: Path to the file to write.
        content: The complete UTF-8 text content to write.

    Returns:
        A JSON object with type, file_path, written_bytes and error.
        On success, type is create or update and written_bytes is the number
        of UTF-8 bytes written.
    """.strip()


def append_description(profile: FileToolDescriptionProfile) -> str:
    return f"""Append UTF-8 text to the end of a file in the workspace root.

    Usage:
    - Use this only when appending is semantically correct.
    - This tool writes only under {profile.writable_root}. {profile.read_only_paths_subject} are read-only.
    - Relative paths resolve under {profile.relative_root}.
    - If the file already exists, you MUST use the Read tool first to read the
      file's contents. This tool will fail if you did not read the file first.
    - The content is appended exactly as provided; include any needed newline.

    Args:
        file_path: Path to the file to append to.
        content: Content to append.

    Returns:
        A JSON object with type, file_path, written_bytes and error.
        On success, type is create or update and written_bytes is the total
        UTF-8 file size after appending, not the number of appended bytes.
    """.strip()


def edit_description(profile: FileToolDescriptionProfile) -> str:
    return f"""Perform exact string replacements in a workspace root text file.

    Usage:
    - You must use your Read tool at least once in the conversation before
      editing. This tool will error if you attempt an edit without reading the
      file.
    - This tool modifies files only under {profile.writable_root}. {profile.read_only_paths_subject} are
      read-only.
    - Relative paths resolve under {profile.relative_root}.
    - When editing text from Read tool output, preserve the exact indentation
      after the line number prefix. Never include any part of the line number
      prefix in `old_string` or `new_string`.
    - ALWAYS prefer editing existing files. NEVER write new files unless
      explicitly required.
    - Only use emojis if the user explicitly requests it. Avoid adding emojis to
      files unless asked.
    - The edit will FAIL if `old_string` is not unique in the file. Either
      provide a larger string with more surrounding context to make it unique or
      use `replace_all` to change every instance of `old_string`.
    - Use `replace_all` for replacing and renaming strings across the file.

    Args:
        file_path: The path to the file to modify.
        old_string: The text to replace.
        new_string: The text to replace it with. Must be different from
            `old_string`.
        replace_all: Replace all occurrences of `old_string`.

    Returns:
        A JSON object with file_path, old_string, new_string, replace_all
        and error.
    """.strip()


def delete_description(profile: FileToolDescriptionProfile) -> str:
    return f"""Delete a path from the writable workspace.

    Usage:
    - Only use this when the user explicitly asks to remove a file or directory.
    - This tool only deletes paths under {profile.writable_root}.
    - Relative paths resolve under {profile.relative_root}.
    - {profile.read_only_paths_subject} and the {profile.default_root_name} itself cannot be deleted.
    - Pass one exact path. Shell glob or brace expansion is not supported.
    - Directories require `recursive=true`.

    Args:
        path: File or directory path to delete.
        recursive: Whether to delete a directory tree.

    Returns:
        A JSON object with type, file_path, written_bytes and error.
        type is delete and written_bytes is 0.
    """.strip()


def list_description(profile: FileToolDescriptionProfile) -> str:
    discovery = (
        f"\n    - {profile.list_discovery_guidance}" if profile.list_discovery_guidance else ""
    )
    return f"""List the direct children of a readable workspace directory.

    Usage:
    - Relative paths resolve under {profile.relative_root}.
    - {profile.read_only_directories_subject} require an absolute workspace path.{discovery}

    Args:
        path: Directory to list. Omit it to list {profile.relative_root}.

    Returns:
        A JSON object with entries, num_entries and error.
        entries contains direct child paths in stable order; directory paths
        end with `/`.
    """.strip()


def glob_description(profile: FileToolDescriptionProfile) -> str:
    return f"""Fast file pattern matching tool for readable workspace files.

    Usage:
    - Supports glob patterns like `**/*.md`, `docs/**/*.txt`, or
      `{profile.glob_absolute_example}`.
    - Returns matching file paths in a stable sorted order.
    - Use this tool when you need to find files by name patterns.
    - Omit `path` when `pattern` already includes the directory or mounted
      workspace path to search.
    - Use `path` to set the search root. When `path` is provided, `pattern` is
      matched relative to that root and against full workspace paths.
    - Do not pass `"undefined"` or `"null"` for `path`; omit it for the default
      behavior.

    Args:
        pattern: The glob pattern to match files against. It may be a basename,
            relative path, or mounted `{profile.mounted_path_pattern}` path pattern.
        path: Optional directory or path prefix to search in.
            Relative paths resolve under {profile.relative_root}.
            When omitted, the search directory is derived from the pattern's fixed
            directory prefix, or defaults to {profile.relative_root} if none exists.
            Relative directory prefixes also resolve under {profile.relative_root}.
            {profile.read_only_paths_subject} require an absolute path in path or pattern.

    Returns:
        A JSON object with filenames, num_files, duration_ms, truncated and error.
        num_files counts returned paths, not all possible matches; truncated
        indicates that matching paths were omitted from the result.
    """.strip()


def grep_description(profile: FileToolDescriptionProfile) -> str:
    return rf"""A powerful search tool for readable workspace text files.

    Usage:
    - Always use this tool for content search instead of `grep` or `rg` through
      Bash.
    - This tool requires a `path`. Provide a readable file or directory path
      returned by the user, `glob`, or another tool result.
    - Supports RE2 safe regular expressions, such as `log.*Error` or
      `function\s+\w+`.
    - Backreferences and look-around assertions are not supported.
    - Long displayed lines may be shortened; matching uses the complete text.
    - Filter files with the `glob` parameter, such as `*.md` or `**/*.txt`, or
      the `type` parameter, such as `md`, `txt`, or `json`.
    - Output modes: `content` shows matching lines, `files_with_matches` shows
      only file paths, and `count` shows matching line counts.
    - Pattern syntax uses RE2. Literal braces need escaping, such as
      `interface\{{\}}` to find `interface{{}}`.
    - By default patterns match within single lines only. For cross-line
      patterns, use `multiline: true`.

    Args:
        pattern: The RE2 regular expression pattern to search for in file contents.
        path: Required file or directory path prefix to search in.
            Relative paths resolve under {profile.relative_root}.
            {profile.read_only_paths_subject} require an absolute workspace path.
        glob: Glob pattern to filter files, such as `*.md` or `**/*.txt`.
        output_mode: Output mode. `content` shows matching lines,
            `files_with_matches` shows file paths, and `count` shows matching
            line counts.
        context: Number of context lines to include before and after each match.
            Applies only when `output_mode` is `content`.
        ignore_case: Whether to run a case-insensitive search.
        type: File type to search. Supported values: `md`, `markdown`, `txt`, `json`.
        head_limit: Limit output to first N rows or entries. Defaults to 250.
            Pass 0 to omit the requested limit. Server result limits still apply.
        offset: Skip first N rows or entries before applying `head_limit`.
        multiline: Enable multiline mode where `.` matches newlines.

    Returns:
        A JSON object with mode, filenames, content, num_files, num_lines,
        num_matches, applied_limit, applied_offset and error.
        files_with_matches uses filenames; content and count modes use a
        text string in content. Unused fields may be null, empty or zero.
        In count mode, num_matches is the total matching line count before
        output pagination. applied_limit is populated only when output was
        limited; applied_offset is the requested offset or null when zero.
    """.strip()
