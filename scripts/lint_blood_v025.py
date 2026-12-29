#!/usr/bin/env python3
"""Blood v0.0.26 migration linter and safe deterministic auto-rewriter.

Combines three verification engines:
  1. Toolchain `blood lint --json` (handles both v0.0.26 schema_version=1 findings
     and stage="check" compiler diagnostics such as `view_escapes` and `#8925` `undeclared_dep`).
  2. Toolchain `blood rewrite` dry-run passes (`namespace-semicolon`,
     `explicit-visibility`, `bare-match-variant`, `callable-type`,
     `attribute-syntax`, `drop-batches`, optional `--pass leading-dot`).
  3. Fast, comment/string-aware custom Blood v0.0.25/v0.0.26 AST/lexical rules with
     zero-false-positive safe `--fix` auto-rewrites and `--dry-run` diffs.

Usage:
  python3 lint_blood_v025.py [REPO_ROOT] --check
  python3 lint_blood_v025.py [REPO_ROOT] --fix --dry-run
  python3 lint_blood_v025.py [REPO_ROOT] --fix
  python3 lint_blood_v025.py [REPO_ROOT] --check --skip-blood --json
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


SCHEMA_VERSION = 1
TARGET_TOOLCHAIN = "0.0.26"

SEVERITY_RANK = {
    "error": 4,
    "warning": 3,
    "perf": 2,
    "style": 1,
    "advice": 1,
}

FAST_REWRITE_PASSES = (
    "namespace-semicolon",
    "explicit-visibility",
    "bare-match-variant",
    "callable-type",
    "attribute-syntax",
    "drop-batches",
)

# Stdlib/core functions whose `[u8]` parameter auto-borrows `str` directly.
AUTO_BORROW_SLICE_CALLEES = (
    "std.hash.xxh64",
    "std.hash.blake3",
    "std.sys.Fs.write_atomic",
    "std.sys.Fs.write_all",
    "std.bytes.validate_utf8",
    "std.bytes.find",
    "std.bytes.find_byte",
    "std.bytes.cmp",
    "std.bytes.common_prefix_len",
    "std.json.Cursor.new",
)

# Removed or renamed symbols from the v0.0.24 migration manifest.
REMOVED_V024_SYMBOLS = (
    (r"\bhttp\.Pool\b", "http.Pool removed in v0.0.24; use http.Client.Live or http.Client.Reactor"),
    (r"\bhttp\.Fetch(?:Body|Request|Reply|Error)\b", "http.Fetch* removed in v0.0.24; use http.ClientRequest/ClientResponse/RequestError"),
    (r"\bhttp\.FETCH_(?:TIMEOUT_MS|REDIRECTS)\b", "http.FETCH_* removed in v0.0.24; use http.ClientTimeout / http.RedirectConfig"),
    (r"\bhttp\.POOL_DEFAULT_MAX_TOTAL\b", "removed in v0.0.24; use http.CLIENT_REACTOR_DEFAULT_IDLE_TOTAL"),
    (r"\bhttp\.from_fetch_headers\b", "removed in v0.0.24; use http.ClientResponse.headers / ClientHeaders"),
    (r"\bhttp\.TraceContext\b", "renamed in v0.0.24 to std.log.SpanContext"),
    (r"\bstd\.log\.parse_traceparent\b", "moved in v0.0.24 to std.log.SpanContext.parse_traceparent"),
    (r"\bstd\.sys\.TELEMETRY_CLOCK_PROCESS_CPUTIME_(?:DARWIN|LINUX)\b", "removed in v0.0.24; use std.sys.HostTelemetry.sample().proc_cpu_ns"),
    (r"\bui\.motion\.", "moved in v0.0.24 to pkg/motion (`motion.*`)"),
    (r"\bui\.render_plan\.(?:Texture|Fence|Leases)\b", "moved/removed in v0.0.24; use gpu.ResourceId / gpu.Fence / LeaseTracker"),
    (r"\bui\.srgb_u8_to_linear\b", "renamed in v0.0.24 to color.from_srgb_u8"),
    (r"\bui\.web\.Wakeup\b", "renamed in v0.0.24 to ui.Wakeup"),
    (r"\bui\.engine\.I64_(?:MAX|MIN)\b", "renamed in v0.0.24 to std.i64.MAX / std.i64.MIN"),
    (r"\botel\.(?:TraceId|SpanId|SpanContext|TraceFlags|TRACEPARENT_LEN|format_traceparent|parse_traceparent)\b", "migrated in v0.0.24 to std.log.{TraceId,SpanId,SpanContext} / otel.TraceContext"),
    (r"\bvt\.KITTY_(?:PLACEHOLDER|DIACRITIC_COUNT)\b", "moved in v0.0.24 to ui.tokens.*"),
    (r"\bimage\.png\.(?:GEN_LIT_SIZE|GEN_LIT_CAP|build_gen_lit|build_gen_soa13_pair|try_fast_inflate|try_fast_zlib_inflate)\b", "removed in v0.0.24; use image.png.inflate_rows"),
)

# Removed or renamed symbols from the v0.0.26 migration manifest (`to-0.0.26.blood`).
REMOVED_V026_SYMBOLS = (
    (r"\bstd\.bytes\.Writer\b", "std.bytes.Writer removed in v0.0.26 (#8654); use Vec<u8> directly (push_byte/push_str/push_u64/into_str_lossy)"),
    (r"\bstd\.sys\.FileAdvice\b", "unified in v0.0.26 into std.sys.AccessAdvice"),
    (r"\bstd\.MmapAdvice\b", "unified in v0.0.26 into std.sys.AccessAdvice"),
    (r"\bstd\.compress\.gzip\.Bits\b", "moved in v0.0.26 to std.compress.deflate.Bits"),
    (r"\bpush_subtree_cv\b", "Blake3.push_subtree_cv removed in v0.0.26"),
    (r"\bpal_watch_linux_add_watch_batch\b", "removed in v0.0.26"),
)


@dataclass
class Finding:
    rule: str
    severity: str  # error | warning | perf | style
    source: str  # custom | blood-lint | blood-check | blood-rewrite
    file: str
    line: int
    col: int
    message: str
    suggestion: str = ""
    fixable: bool = False


@dataclass
class TextEdit:
    start: int
    end: int
    replacement: str
    rule: str


# ---------------------------------------------------------------------------
# Comment- and string-aware Blood source masker
# ---------------------------------------------------------------------------

def mask_blood_source(src: str) -> str:
    """Return a same-length string with comments and string/char/raw literals
    replaced by spaces (preserving newlines), so regex/structural checks never
    false-positive on embedded shaders, SQL, JSON, or comments."""
    n = len(src)
    out = list(src)
    i = 0
    while i < n:
        ch = src[i]
        # Line comment // ...
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            out[i] = " "
            out[i + 1] = " "
            i += 2
            while i < n and src[i] != "\n":
                out[i] = " "
                i += 1
            continue
        # Block comment /* ... */ (supports nesting)
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            depth = 1
            out[i] = " "
            out[i + 1] = " "
            i += 2
            while i < n and depth > 0:
                if src[i] == "/" and i + 1 < n and src[i + 1] == "*":
                    depth += 1
                    out[i] = " "
                    out[i + 1] = " "
                    i += 2
                elif src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    depth -= 1
                    out[i] = " "
                    out[i + 1] = " "
                    i += 2
                else:
                    if src[i] != "\n":
                        out[i] = " "
                    i += 1
            continue
        # Raw string r#"..."# or br#"..."# (any number of #): preserve delimiters, blank interior
        if (ch == "r" or (ch == "b" and i + 1 < n and src[i + 1] == "r")) and (
            i == 0 or not (src[i - 1].isalnum() or src[i - 1] == "_")
        ):
            j = i + (2 if ch == "b" else 1)
            hashes = 0
            while j < n and src[j] == "#":
                hashes += 1
                j += 1
            if j < n and src[j] == '"':
                # keep r#" opening delimiter intact
                i = j + 1
                close_seq = '"' + ("#" * hashes)
                while i < n:
                    if src.startswith(close_seq, i):
                        # keep "# closing delimiter intact
                        i += len(close_seq)
                        break
                    if src[i] != "\n":
                        out[i] = " "
                    i += 1
                continue
        # Byte string b"...": preserve b" and " delimiters, blank interior
        if ch == "b" and i + 1 < n and src[i + 1] == '"' and (
            i == 0 or not (src[i - 1].isalnum() or src[i - 1] == "_")
        ):
            i += 2
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    out[i] = " "
                    if src[i + 1] != "\n":
                        out[i + 1] = " "
                    i += 2
                elif src[i] == '"':
                    i += 1
                    break
                else:
                    if src[i] != "\n":
                        out[i] = " "
                    i += 1
            continue
        # Regular string "...": preserve " delimiters, blank interior
        if ch == '"':
            i += 1
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    out[i] = " "
                    if src[i + 1] != "\n":
                        out[i + 1] = " "
                    i += 2
                elif src[i] == '"':
                    i += 1
                    break
                else:
                    if src[i] != "\n":
                        out[i] = " "
                    i += 1
            continue
        # Char / byte literal '...': preserve ' delimiters, blank interior
        if ch == "'" and i + 2 < n:
            if src[i + 1] == "\\" and i + 3 < n:
                end_q = src.find("'", i + 2)
                if end_q != -1 and end_q - i <= 8 and "\n" not in src[i:end_q]:
                    for k in range(i + 1, end_q):
                        out[k] = " "
                    i = end_q + 1
                    continue
            elif src[i + 1] != "'" and src[i + 1] != "\n" and src[i + 2] == "'":
                out[i + 1] = " "
                i += 3
                continue
        i += 1
    return "".join(out)


def offset_to_line_col(src: str, offset: int) -> Tuple[int, int]:
    line = src.count("\n", 0, offset) + 1
    last_nl = src.rfind("\n", 0, offset)
    col = offset - last_nl
    return line, col


def find_matching_paren(masked: str, open_idx: int) -> int:
    """Given masked[open_idx] == '(', return index of matching ')', or -1."""
    depth = 0
    for i in range(open_idx, len(masked)):
        c = masked[i]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return i
    return -1


def find_matching_brace(masked: str, open_idx: int) -> int:
    """Given masked[open_idx] == '{', return index of matching '}', or -1."""
    depth = 0
    for i in range(open_idx, len(masked)):
        c = masked[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i
    return -1


def find_enclosing_block_end(masked: str, pos: int) -> int:
    """Return index of the closing '}' of the block enclosing `pos`, or len(masked)."""
    depth = 0
    for i in range(pos, len(masked)):
        c = masked[i]
        if c == "{":
            depth += 1
        elif c == "}":
            if depth == 0:
                return i
            depth -= 1
    return len(masked)


# ---------------------------------------------------------------------------
# Custom v0.0.25 rules
# ---------------------------------------------------------------------------

RE_TOOLCHAIN_PIN = re.compile(r'(toolchain\s*:\s*)"([0-9]+\.[0-9]+\.[0-9]+)"')
RE_NAMESPACE_SEMI = re.compile(r"(?m)^([ \t]*namespace[ \t]+[A-Za-z0-9_.]+)[ \t]*;")
RE_ATTR_EQ = re.compile(r"(@[A-Za-z_][A-Za-z0-9_.]*\([^)\n]*?)(\b[A-Za-z_][A-Za-z0-9_]*)\s*=\s*([^,)\n]+)")
RE_ATTR_EMPTY = re.compile(r"(@[A-Za-z_][A-Za-z0-9_.]*)\(\s*\)")
RE_CALLABLE_PIPE = re.compile(
    r"(:\s*)\|([^|\n]+)\|(?:\s*->\s*([^\s,)=;{}]+))?"
)
RE_TRY_RECV = re.compile(r"\bmatch\s+(?:move\s+)?([^\n{]*\.try_recv\(\))\s*\{")
RE_OK_MATCH_MOVE = re.compile(r"\.Ok\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)\s*=>\s*match\s+move\s+\1\b")
RE_OF_STR_CALL = re.compile(r"\bstd\.bytes\.of_str\s*\(")
RE_FS_WRITE_CALL = re.compile(r"\bstd\.sys\.Fs\.write\s*\(")
RE_LET_OF_STR = re.compile(r"\blet\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*std\.bytes\.of_str\s*\(")
RE_IDENT_ONLY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
RE_BARE_MATCH_VARIANT = re.compile(r"(?<![A-Za-z0-9_])(\.[A-Z][A-Za-z0-9_]*)\s*\{\s*(?:\.\.\s*)?\}")
RE_STR_BYTE_CALL = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\.byte\s*\(")
RE_TOP_LEVEL_BARE = re.compile(
    r"(?m)^(?:@[A-Za-z_][A-Za-z0-9_.]*(?:\([^)\n]*\))?[ \t]*\n?)*"
    r"(?!(?:pub|priv|test|impl|namespace|use|extern|Batch)\b)"
    r"(?:linear[ \t]+)?(fn|const|struct|enum|type|trait|service|layer)[ \t]+([A-Za-z_][A-Za-z0-9_.]*)"
)
RE_LOOP_HEADER = re.compile(r"\b(?:for\b[^{;\n]*|while\b[^{;\n]*|loop)\s*\{")
RE_V026_VARIANT_OR_STRUCT_OPEN = re.compile(
    r"(?:(?<![A-Za-z0-9_])\.[A-Z][A-Za-z0-9_]*|\b[A-Z][A-Za-z0-9_]*)\s*\{"
)
RE_V026_CONST_SHORTHAND_ITEM = re.compile(r"^[A-Z][A-Z0-9_]{2,}$")
RE_V026_UTF8_LOSSY_VIEW = re.compile(r"\bstd\.text\.from_utf8_lossy\s*\(\s*([A-Za-z_][A-Za-z0-9_.]*)\.view_of\s*\(\s*\)\s*\)")


def parse_semver(v: str) -> Tuple[int, int, int]:
    parts = v.split(".")
    return (int(parts[0]), int(parts[1]), int(parts[2]))


def check_workspace_manifest(
    repo_root: Path,
    enabled: set[str],
) -> Tuple[List[Finding], Dict[Path, List[TextEdit]]]:
    findings: List[Finding] = []
    edits_map: Dict[Path, List[TextEdit]] = {}
    ws_path = repo_root / "workspace.blood"
    if not ws_path.is_file():
        return findings, edits_map
    src = ws_path.read_text(encoding="utf-8")
    masked = mask_blood_source(src)

    if "v025_toolchain_pin" in enabled:
        for m in RE_TOOLCHAIN_PIN.finditer(src):
            # Ensure not inside a comment (the prefix before the string must be unmasked)
            if masked[m.start():m.start() + len("toolchain")].strip() != "toolchain":
                continue
            ver = m.group(2)
            if parse_semver(ver) < parse_semver(TARGET_TOOLCHAIN):
                line, col = offset_to_line_col(src, m.start())
                findings.append(
                    Finding(
                        rule="v025_toolchain_pin",
                        severity="error",
                        source="custom",
                        file="workspace.blood",
                        line=line,
                        col=col,
                        message=f'workspace.blood pins toolchain "{ver}" (< "{TARGET_TOOLCHAIN}")',
                        suggestion=f'update toolchain pin to "{TARGET_TOOLCHAIN}" (or run `blood toolchain use {TARGET_TOOLCHAIN}`)',
                        fixable=True,
                    )
                )
                edits_map.setdefault(ws_path, []).append(
                    TextEdit(
                        start=m.start(2),
                        end=m.end(2),
                        replacement=TARGET_TOOLCHAIN,
                        rule="v025_toolchain_pin",
                    )
                )
    return findings, edits_map


def is_pattern_context_for_bare_variant(masked: str, match_start: int, match_end: int) -> bool:
    """Confirm `.Variant { .. }` / `.Variant {}` sits in a match/is/let pattern
    (not a struct construction expression)."""
    # Look ahead: followed by `=>`, `|`, `)`, `if`, `,`, or end of `is` condition
    tail = masked[match_end:match_end + 80].lstrip()
    head_ctx = masked[max(0, match_start - 160):match_start]

    # Case 1: `expr is .Variant { .. }` or `.Err(.Variant { .. })`
    if re.search(r"\bis\s+(?:\.[A-Z][A-Za-z0-9_]*\(\s*|\|\s*)*$", head_ctx):
        return True
    # Case 2: inside `match` arm before `=>` or `|`
    if tail.startswith("=>") or tail.startswith("|") or tail.startswith("if "):
        # Make sure we aren't constructing a variant inside an arm body after `=>`
        last_arrow = head_ctx.rfind("=>")
        last_sep = max(head_ctx.rfind(","), head_ctx.rfind("{"), head_ctx.rfind("\n"), head_ctx.rfind("|"))
        if last_arrow == -1 or last_sep > last_arrow:
            return True
    # Case 3: nested inside `.Ok(.Variant { .. }) =>` or `.Err(.Variant { .. })` after `is`
    if tail.startswith(")"):
        after_paren = tail[1:].lstrip()
        if after_paren.startswith("=>") or after_paren.startswith("|"):
            return True
        if re.search(r"\bis\b[^;\n]*$", head_ctx):
            return True
    return False


def analyze_blood_file(
    repo_root: Path,
    path: Path,
    enabled: set[str],
) -> Tuple[List[Finding], List[TextEdit]]:
    rel = path.relative_to(repo_root).as_posix()
    src = path.read_text(encoding="utf-8")
    masked = mask_blood_source(src)
    findings: List[Finding] = []
    edits: List[TextEdit] = []

    # 1. Trailing semicolon on namespace declaration
    if "v025_namespace_semicolon" in enabled:
        for m in RE_NAMESPACE_SEMI.finditer(masked):
            line, col = offset_to_line_col(src, m.end() - 1)
            findings.append(
                Finding(
                    rule="v025_namespace_semicolon",
                    severity="warning",
                    source="custom",
                    file=rel,
                    line=line,
                    col=col,
                    message="legacy trailing `;` on `namespace` declaration",
                    suggestion="drop trailing `;` (matches `blood rewrite --pass namespace-semicolon`)",
                    fixable=True,
                )
            )
            edits.append(TextEdit(m.end() - 1, m.end(), "", "v025_namespace_semicolon"))

    # 2. Legacy attribute syntax `@attr(k = v)` or `@attr()`
    if "v025_old_attr_syntax" in enabled:
        for m in RE_ATTR_EMPTY.finditer(masked):
            line, col = offset_to_line_col(src, m.start())
            findings.append(
                Finding(
                    rule="v025_old_attr_syntax",
                    severity="warning",
                    source="custom",
                    file=rel,
                    line=line,
                    col=col,
                    message=f"empty parentheses on attribute `{src[m.start():m.end()]}`",
                    suggestion=f"write `{src[m.start(1):m.end(1)]}`",
                    fixable=True,
                )
            )
            edits.append(TextEdit(m.end(1), m.end(), "", "v025_old_attr_syntax"))
        for m in RE_ATTR_EQ.finditer(masked):
            line, col = offset_to_line_col(src, m.start(2))
            eq_idx = masked.find("=", m.end(2))
            if eq_idx != -1:
                findings.append(
                    Finding(
                        rule="v025_old_attr_syntax",
                        severity="warning",
                        source="custom",
                        file=rel,
                        line=line,
                        col=col,
                        message="legacy `=` in attribute argument; use `:`",
                        suggestion="replace `=` with `:` (matches `blood rewrite --pass attribute-syntax`)",
                        fixable=True,
                    )
                )
                edits.append(TextEdit(eq_idx, eq_idx + 1, ":", "v025_old_attr_syntax"))

    # 3. Legacy pipe callable type syntax `|T| -> R` or `|mut T|`
    if "v025_old_callable_type" in enabled:
        for m in RE_CALLABLE_PIPE.finditer(masked):
            params = src[m.start(2):m.end(2)].strip()
            ret = src[m.start(3):m.end(3)].strip() if m.group(3) else "()"
            # Single plain non-mut parameter `T` -> `T -> R`, else `(params) -> R`
            if "," not in params and not params.startswith(("mut ", "move ")) and " " not in params:
                repl = f"{params} -> {ret}"
            else:
                repl = f"({params}) -> {ret}"
            line, col = offset_to_line_col(src, m.end(1))
            findings.append(
                Finding(
                    rule="v025_old_callable_type",
                    severity="warning",
                    source="custom",
                    file=rel,
                    line=line,
                    col=col,
                    message=f"legacy pipe callable type `{src[m.end(1):m.end()]}`",
                    suggestion=f"rewrite to `{repl}` (matches `blood rewrite --pass callable-type`)",
                    fixable=True,
                )
            )
            edits.append(TextEdit(m.end(1), m.end(), repl, "v025_old_callable_type"))

    # 4. Breaking v0.0.25 ownership trap: `match ...try_recv() { .Ok(d) => match move d { ... } }`
    if "v025_try_recv_match_move" in enabled:
        for m in RE_TRY_RECV.finditer(masked):
            brace_open = m.end() - 1
            brace_close = find_matching_brace(masked, brace_open)
            if brace_close == -1:
                continue
            body_masked = masked[brace_open:brace_close + 1]
            om = RE_OK_MATCH_MOVE.search(body_masked)
            if om:
                abs_pos = brace_open + om.start()
                line, col = offset_to_line_col(src, abs_pos)
                var = om.group(1)
                findings.append(
                    Finding(
                        rule="v025_try_recv_match_move",
                        severity="error",
                        source="custom",
                        file=rel,
                        line=line,
                        col=col,
                        message=(
                            f"v0.0.25 `view_escapes`: `match move {var}` inside `match ...try_recv()` "
                            "borrows the Result payload and rejects moving fields out"
                        ),
                        suggestion=(
                            f"match `{var}` by borrow (`match {var} {{ ... }}`) and pass read-borrowed "
                            "fields directly or `.clone()` owned fields kept past the arm"
                        ),
                        fixable=False,
                    )
                )

    # 5. Removed v0.0.24 APIs (explicit qualified names, zero dot-call false positives)
    if "v025_legacy_v024_apis" in enabled:
        for pat, desc in REMOVED_V024_SYMBOLS:
            for m in re.finditer(pat, masked):
                line, col = offset_to_line_col(src, m.start())
                findings.append(
                    Finding(
                        rule="v025_legacy_v024_apis",
                        severity="error",
                        source="custom",
                        file=rel,
                        line=line,
                        col=col,
                        message=f"removed/renamed v0.0.24 API `{src[m.start():m.end()]}`: {desc}",
                        suggestion=desc,
                        fixable=False,
                    )
                )

    # 6. Exhaustive IoKind match missing `.NotPermitted` (added in v0.0.24)
    if "v025_iokind_exhaustive_not_permitted" in enabled:
        for m in re.finditer(r"\bmatch\b[^{;\n]*\.kind\b[^{;\n]*\{", masked):
            brace_open = m.end() - 1
            brace_close = find_matching_brace(masked, brace_open)
            if brace_close == -1:
                continue
            body = masked[brace_open:brace_close + 1]
            if ".Denied" in body and ".NotFound" in body and ".NotPermitted" not in body:
                if not re.search(r"(?:^|[,{\s])_\s*=>", body):
                    line, col = offset_to_line_col(src, m.start())
                    findings.append(
                        Finding(
                            rule="v025_iokind_exhaustive_not_permitted",
                            severity="warning",
                            source="custom",
                            file=rel,
                            line=line,
                            col=col,
                            message="exhaustive `std.sys.IoKind` match does not cover `.NotPermitted` added in v0.0.24",
                            suggestion="add `.NotPermitted` arm (or pair `.Denied | .NotPermitted`)",
                            fixable=False,
                        )
                    )

    # Track spans already claimed by higher-specificity `of_str` rules
    claimed_of_str_spans: List[Tuple[int, int]] = []

    # 7. `std.sys.Fs.write(path, std.bytes.of_str(text))` -> `std.sys.write_text(path, text)`
    if "v025_fs_write_of_str" in enabled:
        for m in RE_FS_WRITE_CALL.finditer(masked):
            open_p = m.end() - 1
            close_p = find_matching_paren(masked, open_p)
            if close_p == -1:
                continue
            # Find top-level comma splitting arg1 (path) and arg2 (bytes)
            depth = 0
            comma_idx = -1
            for k in range(open_p + 1, close_p):
                c = masked[k]
                if c in "([{":
                    depth += 1
                elif c in ")]}":
                    depth -= 1
                elif c == "," and depth == 0:
                    comma_idx = k
                    break
            if comma_idx == -1:
                continue
            arg2_masked = masked[comma_idx + 1:close_p]
            lead_ws = len(arg2_masked) - len(arg2_masked.lstrip())
            arg2_start = comma_idx + 1 + lead_ws
            om = RE_OF_STR_CALL.match(masked, arg2_start)
            if not om:
                continue
            inner_open = om.end() - 1
            inner_close = find_matching_paren(masked, inner_open)
            if inner_close == -1 or masked[inner_close + 1:close_p].strip() != "":
                continue
            arg1_src = src[open_p + 1:comma_idx].strip()
            inner_src = src[inner_open + 1:inner_close].strip()
            claimed_of_str_spans.append((om.start(), inner_close + 1))
            line, col = offset_to_line_col(src, m.start())
            findings.append(
                Finding(
                    rule="v025_fs_write_of_str",
                    severity="perf",
                    source="custom",
                    file=rel,
                    line=line,
                    col=col,
                    message="`std.sys.Fs.write(..., std.bytes.of_str(...))` allocates a temporary `Vec<u8>` copy",
                    suggestion="use zero-copy `std.sys.write_text(path, text)`",
                    fixable=True,
                )
            )
            edits.append(
                TextEdit(
                    start=m.start(),
                    end=close_p + 1,
                    replacement=f"std.sys.write_text({arg1_src}, {inner_src})",
                    rule="v025_fs_write_of_str",
                )
            )

    # 8. `std.bytes.of_str(expr).view_of()` -> `expr` (str auto-borrows to [u8])
    if "v025_of_str_view_of" in enabled:
        for m in RE_OF_STR_CALL.finditer(masked):
            if any(a <= m.start() < b for a, b in claimed_of_str_spans):
                continue
            open_p = m.end() - 1
            close_p = find_matching_paren(masked, open_p)
            if close_p == -1:
                continue
            if masked.startswith(".view_of()", close_p + 1):
                end_pos = close_p + 1 + len(".view_of()")
                inner_src = src[open_p + 1:close_p].strip()
                claimed_of_str_spans.append((m.start(), end_pos))
                line, col = offset_to_line_col(src, m.start())
                findings.append(
                    Finding(
                        rule="v025_of_str_view_of",
                        severity="perf",
                        source="custom",
                        file=rel,
                        line=line,
                        col=col,
                        message="`std.bytes.of_str(...).view_of()` allocates a `Vec<u8>` solely to borrow `[u8]`",
                        suggestion=f"`str` auto-borrows to `[u8]`; pass `{inner_src}` directly",
                        fixable=True,
                    )
                )
                edits.append(TextEdit(m.start(), end_pos, inner_src, "v025_of_str_view_of"))

    # 9. `std.hash.xxh64(std.bytes.of_str(x), ...)` and other known `[u8]`-taking stdlib calls
    if "v025_of_str_for_slice_arg" in enabled:
        for m in RE_OF_STR_CALL.finditer(masked):
            if any(a <= m.start() < b for a, b in claimed_of_str_spans):
                continue
            open_p = m.end() - 1
            close_p = find_matching_paren(masked, open_p)
            if close_p == -1:
                continue
            prefix = masked[max(0, m.start() - 80):m.start()].rstrip()
            matched_callee = None
            for callee in AUTO_BORROW_SLICE_CALLEES:
                if prefix.endswith(callee + "("):
                    matched_callee = callee
                    break
            if matched_callee:
                inner_src = src[open_p + 1:close_p].strip()
                claimed_of_str_spans.append((m.start(), close_p + 1))
                line, col = offset_to_line_col(src, m.start())
                findings.append(
                    Finding(
                        rule="v025_of_str_for_slice_arg",
                        severity="perf",
                        source="custom",
                        file=rel,
                        line=line,
                        col=col,
                        message=f"`{matched_callee}(std.bytes.of_str(...))` copies `str` into `Vec<u8>` unnecessarily",
                        suggestion=f"`{matched_callee}` accepts `[u8]` (auto-borrows `str`); pass `{inner_src}` directly",
                        fixable=True,
                    )
                )
                edits.append(TextEdit(m.start(), close_p + 1, inner_src, "v025_of_str_for_slice_arg"))

    # 10. `let b = std.bytes.of_str(ident)` where `b` is read-only and never `.view_of()`'d
    #     -> `let b: [u8] = ident` (zero-alloc borrow; catches hot-path `pso_hash_str`, etc.)
    if "v025_let_of_str_borrow" in enabled:
        for m in RE_LET_OF_STR.finditer(masked):
            var = m.group(1)
            open_p = m.end() - 1
            close_p = find_matching_paren(masked, open_p)
            if close_p == -1:
                continue
            if any(a <= m.start() < b for a, b in claimed_of_str_spans):
                continue
            inner_src = src[open_p + 1:close_p].strip()
            # Only auto-fix when argument is a single local/param identifier so the borrow
            # cannot outlive a temporary expression.
            if not RE_IDENT_ONLY.match(inner_src):
                continue
            block_end = find_enclosing_block_end(masked, close_p + 1)
            scope = masked[close_p + 1:block_end]
            # Abort if `var` is mutated, moved, returned, or `.view_of()` is called on it.
            unsafe_rx = re.compile(
                rf"(?:\bmut\s+{re.escape(var)}\b|\bmove\s+{re.escape(var)}\b|"
                rf"\b{re.escape(var)}\s*\.\s*(?:view_of|view_of_mut|push|pop|clear|truncate|resize|reserve|set|insert|remove|into_|items)\b|"
                rf"\b{re.escape(var)}\s*\[[^\]\n]*\]\s*=(?!=)|\breturn\s+{re.escape(var)}\b)"
            )
            if unsafe_rx.search(scope):
                continue
            claimed_of_str_spans.append((m.start(), close_p + 1))
            line, col = offset_to_line_col(src, m.start())
            findings.append(
                Finding(
                    rule="v025_let_of_str_borrow",
                    severity="perf",
                    source="custom",
                    file=rel,
                    line=line,
                    col=col,
                    message=f"`let {var} = std.bytes.of_str({inner_src})` allocates a heap `Vec<u8>` copy for read-only byte access",
                    suggestion=f"borrow directly with `let {var}: [u8] = {inner_src}` (zero allocation)",
                    fixable=True,
                )
            )
            edits.append(
                TextEdit(
                    start=m.start(),
                    end=close_p + 1,
                    replacement=f"let {var}: [u8] = {inner_src}",
                    rule="v025_let_of_str_borrow",
                )
            )

    # 10b. `for x in std.bytes.of_str(s)` allocates a temporary Vec<u8> to iterate bytes
    if "v025_of_str_in_for_loop" in enabled:
        for m in re.finditer(r"\bfor\s+[A-Za-z_][A-Za-z0-9_]*\s+in\s+std\.bytes\.of_str\s*\(", masked):
            open_p = m.end() - 1
            close_p = find_matching_paren(masked, open_p)
            if close_p == -1:
                continue
            inner_src = src[open_p + 1:close_p].strip()
            line, col = offset_to_line_col(src, m.start())
            findings.append(
                Finding(
                    rule="v025_of_str_in_for_loop",
                    severity="perf",
                    source="custom",
                    file=rel,
                    line=line,
                    col=col,
                    message="`for ... in std.bytes.of_str(...)` allocates a heap `Vec<u8>` just to iterate bytes",
                    suggestion=f"bind `let bytes: [u8] = {inner_src}` before the loop and iterate `for c in bytes`",
                    fixable=False,
                )
            )

    # 11. `s.byte(i)` inside a loop (perf guide: re-checks inline/heap str representation per call)
    if "v025_str_byte_in_loop" in enabled:
        loop_spans: List[Tuple[int, int]] = []
        for lm in RE_LOOP_HEADER.finditer(masked):
            bo = lm.end() - 1
            bc = find_matching_brace(masked, bo)
            if bc != -1:
                loop_spans.append((bo, bc))
        reported_lines: set[int] = set()
        for bm in RE_STR_BYTE_CALL.finditer(masked):
            pos = bm.start()
            if any(a < pos < b for a, b in loop_spans):
                line, col = offset_to_line_col(src, pos)
                if line in reported_lines:
                    continue
                reported_lines.add(line)
                var = bm.group(1)
                findings.append(
                    Finding(
                        rule="v025_str_byte_in_loop",
                        severity="perf",
                        source="custom",
                        file=rel,
                        line=line,
                        col=col,
                        message=f"`{var}.byte(...)` inside a loop re-checks inline/heap `str` representation every iteration",
                        suggestion=f"hoist `let {var}_bytes: [u8] = {var}` once before the loop and index `{var}_bytes[i]`",
                        fixable=False,
                    )
                )

    # 12. Bare top-level item visibility (missing explicit `pub` or `priv`)
    if "v025_bare_top_level_vis" in enabled and path.name != "package.blood":
        # Compute brace depth per line start to ensure true top-level items only
        depth = 0
        line_depths: Dict[int, int] = {}
        line_no = 1
        line_depths[1] = 0
        for ch in masked:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth = max(0, depth - 1)
            elif ch == "\n":
                line_no += 1
                line_depths[line_no] = depth
        for m in RE_TOP_LEVEL_BARE.finditer(masked):
            # Find the actual declaration keyword offset
            kw_pos = m.start(1)
            line, col = offset_to_line_col(src, kw_pos)
            if line_depths.get(line, 1) != 0:
                continue
            # Double check line doesn't start with whitespace (must be col 1 or attribute-prefixed)
            line_start = src.rfind("\n", 0, kw_pos) + 1
            prefix_on_line = masked[line_start:kw_pos].strip()
            if prefix_on_line and not prefix_on_line.startswith("@") and prefix_on_line != "linear":
                continue
            kind, name = m.group(1), m.group(2)
            findings.append(
                Finding(
                    rule="v025_bare_top_level_vis",
                    severity="style",
                    source="custom",
                    file=rel,
                    line=line,
                    col=col,
                    message=f"top-level `{kind} {name}` omits explicit `pub` or `priv` visibility",
                    suggestion=f"mark `{kind} {name}` explicitly as `priv {kind}` (if internal) or `pub {kind}` (if exported)",
                    fixable=False,
                )
            )

    # 13. Redundant `{}` / `{ .. }` on leading-dot variant patterns
    if "v025_bare_match_variant" in enabled:
        for m in RE_BARE_MATCH_VARIANT.finditer(masked):
            if not is_pattern_context_for_bare_variant(masked, m.start(), m.end()):
                continue
            variant = m.group(1)
            line, col = offset_to_line_col(src, m.start())
            findings.append(
                Finding(
                    rule="v025_bare_match_variant",
                    severity="style",
                    source="custom",
                    file=rel,
                    line=line,
                    col=col,
                    message=f"redundant `{src[m.end(1):m.end()].strip()}` on leading-dot pattern `{variant}`",
                    suggestion=f"write bare `{variant}` (matches `blood rewrite --pass bare-match-variant`)",
                    fixable=True,
                )
            )
            edits.append(TextEdit(m.start(), m.end(), variant, "v025_bare_match_variant"))

    # 14. Removed/renamed v0.0.26 APIs (`std.bytes.Writer`, `FileAdvice`/`MmapAdvice`, etc.)
    if "v026_legacy_v026_apis" in enabled:
        for pat, desc in REMOVED_V026_SYMBOLS:
            for m in re.finditer(pat, masked):
                line, col = offset_to_line_col(src, m.start())
                findings.append(
                    Finding(
                        rule="v026_legacy_v026_apis",
                        severity="error",
                        source="custom",
                        file=rel,
                        line=line,
                        col=col,
                        message=f"removed/renamed v0.0.26 API `{src[m.start():m.end()]}`: {desc}",
                        suggestion=desc,
                        fixable=False,
                    )
                )

    # 15. Silent v0.0.26 `#7118` pattern trap: `{ CONST }` always binds a local, never matches a const
    if "v026_shorthand_const_pattern" in enabled:
        for m in RE_V026_VARIANT_OR_STRUCT_OPEN.finditer(masked):
            brace_open = m.end() - 1
            brace_close = find_matching_brace(masked, brace_open)
            if brace_close == -1 or brace_close - brace_open > 240:
                continue
            if not is_pattern_context_for_bare_variant(masked, m.start(), brace_close + 1):
                head_ctx = masked[max(0, m.start() - 40):m.start()]
                if not re.search(r"\b(?:let|catch)\s+(?:move\s+)?$", head_ctx):
                    continue
            inner = masked[brace_open + 1:brace_close]
            if any(tok in inner for tok in (";", "+", "-", "*", "/", "(", ")", "[", "]")):
                continue
            cursor = brace_open + 1
            for part in inner.split(","):
                stripped = part.strip()
                if RE_V026_CONST_SHORTHAND_ITEM.match(stripped):
                    off = cursor + part.find(stripped)
                    line, col = offset_to_line_col(src, off)
                    findings.append(
                        Finding(
                            rule="v026_shorthand_const_pattern",
                            severity="warning",
                            source="custom",
                            file=rel,
                            line=line,
                            col=col,
                            message=f"v0.0.26 `#7118`: shorthand `{{ {stripped} }}` binds a new local `{stripped}` instead of matching a constant",
                            suggestion=f"write `{{ {stripped}: {stripped} }}` to match the constant value, or rename the local binding",
                            fixable=False,
                        )
                    )
                cursor += len(part) + 1

    # 16. `std.text.from_utf8_lossy(buf.view_of())` -> check if owned `Vec<u8>.into_str_lossy()` avoids a copy
    if "v026_copying_utf8_lossy_bytes" in enabled:
        for m in RE_V026_UTF8_LOSSY_VIEW.finditer(masked):
            line, col = offset_to_line_col(src, m.start())
            var = m.group(1)
            findings.append(
                Finding(
                    rule="v026_copying_utf8_lossy_bytes",
                    severity="perf",
                    source="custom",
                    file=rel,
                    line=line,
                    col=col,
                    message=f"`std.text.from_utf8_lossy({var}.view_of())` copies bytes; v0.0.26 `Vec<u8>.into_str_lossy()` is zero-copy on valid UTF-8",
                    suggestion=f"if `{var}` is an owned `Vec<u8>` (or `std.mem.take(mut {var})`), call `.into_str_lossy()` directly",
                    fixable=False,
                )
            )

    return findings, edits


def apply_edits(src: str, edits: Sequence[TextEdit]) -> str:
    """Apply non-overlapping TextEdits deterministically from right to left."""
    if not edits:
        return src
    ordered = sorted(edits, key=lambda e: (e.start, e.end))
    # Filter overlapping edits (keep first)
    non_overlapping: List[TextEdit] = []
    last_end = -1
    for e in ordered:
        if e.start >= last_end:
            non_overlapping.append(e)
            last_end = e.end
    out = src
    for e in reversed(non_overlapping):
        out = out[:e.start] + e.replacement + out[e.end:]
    return out


# ---------------------------------------------------------------------------
# Toolchain `blood lint --json` & `blood rewrite` integration
# ---------------------------------------------------------------------------

def resolve_blood_bin() -> Optional[str]:
    env_bin = os.environ.get("BLOOD_BIN")
    if env_bin and os.path.isfile(env_bin) and os.access(env_bin, os.X_OK):
        return env_bin
    candidate = Path.home() / ".blood" / "bin" / "blood"
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate)
    return shutil.which("blood")


def build_blood_env(toolchain: str) -> Dict[str, str]:
    env = os.environ.copy()
    blood_dir = str(Path.home() / ".blood" / "bin")
    if blood_dir not in env.get("PATH", "").split(":"):
        env["PATH"] = f"{blood_dir}:{env.get('PATH', '')}"
    if toolchain:
        env["BLOOD_TOOLCHAIN"] = toolchain
    return env


def run_blood_lint(
    repo_root: Path,
    blood_bin: str,
    toolchain: str,
    db_dir: Optional[str],
    slot: Optional[str],
    offline: bool = False,
) -> Tuple[List[Finding], Dict[str, object]]:
    cmd = [blood_bin, "lint", "--json"]
    if offline:
        cmd.append("--offline")
    if db_dir:
        cmd.extend(["--db", db_dir])
    if slot:
        cmd.extend(["--slot", slot])
    proc = subprocess.run(
        cmd,
        cwd=str(repo_root),
        env=build_blood_env(toolchain),
        capture_output=True,
        text=True,
    )
    findings: List[Finding] = []
    meta: Dict[str, object] = {"exit_code": proc.returncode}
    raw = proc.stdout.strip()
    if not raw:
        if proc.stderr.strip():
            meta["stderr"] = proc.stderr.strip()
        return findings, meta
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        meta["raw_output"] = raw[:1000]
        return findings, meta

    # Case A: v0.0.25 `blood lint --json` schema_version == 1
    if "findings" in data and isinstance(data["findings"], list):
        meta["schema_version"] = data.get("schema_version")
        meta["counts"] = {
            "total": data.get("count", len(data["findings"])),
            "errors": data.get("errors", 0),
            "warnings": data.get("warnings", 0),
            "advice": data.get("advice", 0),
        }
        for item in data["findings"]:
            sp = item.get("span") or {}
            sev = item.get("severity", "advice")
            tier = item.get("tier", "")
            norm_sev = sev if sev in ("error", "warning") else ("perf" if tier == "perf" else "style")
            findings.append(
                Finding(
                    rule=item.get("rule", "blood_lint"),
                    severity=norm_sev,
                    source="blood-lint",
                    file=sp.get("file", ""),
                    line=int(sp.get("line", 0) or 0),
                    col=int(sp.get("col", 0) or 0),
                    message=item.get("message", ""),
                    suggestion=item.get("suggestion", ""),
                    fixable=bool(item.get("fixable", False)),
                )
            )
    # Case B: compiler stage failure (e.g. stage="load" unbound_name or stage="check" view_escapes)
    elif not data.get("ok", True) and isinstance(data.get("diagnostics"), list):
        stage = str(data.get("stage", "check"))
        meta["stage"] = stage
        meta["diagnostics_count"] = len(data.get("diagnostics", []))
        loc_rx = re.compile(r"at ([^\s:]+\.blood):(\d+):(\d+)")
        code_rx = re.compile(r"\[(\w+)\]\s+rejected\s+([a-z0-9_]+)")
        for diag in data.get("diagnostics", []):
            first_line = diag.splitlines()[0] if diag else ""
            lm = loc_rx.search(first_line)
            cm = code_rx.search(first_line)
            rule = cm.group(2) if cm else f"blood_{stage}_error"
            fpath = lm.group(1) if lm else ""
            lno = int(lm.group(2)) if lm else 0
            cno = int(lm.group(3)) if lm else 0
            hint_lines = [l.strip() for l in diag.splitlines() if l.strip().startswith("hint:")]
            findings.append(
                Finding(
                    rule=rule,
                    severity="error",
                    source=f"blood-{stage}",
                    file=fpath,
                    line=lno,
                    col=cno,
                    message=first_line,
                    suggestion=hint_lines[0] if hint_lines else "",
                    fixable=False,
                )
            )
    else:
        meta["raw"] = data
    return findings, meta


def run_blood_rewrite_dry_run(
    repo_root: Path,
    blood_bin: str,
    toolchain: str,
    passes: Sequence[str],
    db_dir: Optional[str],
    slot: Optional[str],
    offline: bool = False,
) -> Tuple[List[Finding], Dict[str, object]]:
    findings: List[Finding] = []
    meta: Dict[str, object] = {}
    env = build_blood_env(toolchain)

    for p in passes:
        cmd = [blood_bin, "rewrite", "--pass", p, "--allow-dirty", "--json"]
        if offline:
            cmd.append("--offline")
        if db_dir:
            cmd.extend(["--db", db_dir])
        if slot:
            cmd.extend(["--slot", slot])
        proc = subprocess.run(cmd, cwd=str(repo_root), env=env, capture_output=True, text=True)
        raw = proc.stdout.strip()
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            meta[p] = {"exit_code": proc.returncode, "error": (proc.stderr or raw)[:300]}
            continue
        files = data.get("files", [])
        meta[p] = {"ok": data.get("ok", False), "files_changed": len(files)}
        sev = "warning" if p in ("callable-type", "namespace-semicolon", "attribute-syntax") else "style"
        for fobj in files:
            fpath = fobj.get("path", "")
            diff = fobj.get("diff", "")
            # Extract first hunk line number from unified diff
            hm = re.search(r"@@ -(\d+)", diff)
            first_line = int(hm.group(1)) if hm else 1
            changed_lines = sum(
                1 for dl in diff.splitlines() if dl.startswith("+") and not dl.startswith("+++")
            )
            findings.append(
                Finding(
                    rule=f"rewrite:{p}",
                    severity=sev,
                    source="blood-rewrite",
                    file=fpath,
                    line=first_line,
                    col=1,
                    message=f"`blood rewrite --pass {p}` would rewrite {changed_lines} line(s)",
                    suggestion=f"run `blood rewrite --pass {p} --apply`",
                    fixable=(p != "explicit-visibility"),
                )
            )
    return findings, meta


# ---------------------------------------------------------------------------
# Workspace discovery & CLI
# ---------------------------------------------------------------------------

ALL_CUSTOM_RULES = {
    "v025_toolchain_pin",
    "v025_namespace_semicolon",
    "v025_old_attr_syntax",
    "v025_old_callable_type",
    "v025_try_recv_match_move",
    "v025_legacy_v024_apis",
    "v025_iokind_exhaustive_not_permitted",
    "v025_fs_write_of_str",
    "v025_of_str_view_of",
    "v025_of_str_for_slice_arg",
    "v025_let_of_str_borrow",
    "v025_of_str_in_for_loop",
    "v025_str_byte_in_loop",
    "v025_bare_top_level_vis",
    "v025_bare_match_variant",
    "v026_legacy_v026_apis",
    "v026_shorthand_const_pattern",
    "v026_copying_utf8_lossy_bytes",
}


def discover_blood_files(repo_root: Path) -> List[Path]:
    out: List[Path] = []
    skip_dirs = {".git", ".blood", "target", "node_modules", "__pycache__"}
    for dirpath, dirnames, filenames in os.walk(repo_root):
        dirnames[:] = sorted(d for d in dirnames if d not in skip_dirs)
        for fn in sorted(filenames):
            if fn.endswith(".blood") and fn != "workspace.blood":
                out.append(Path(dirpath) / fn)
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Blood v0.0.26 migration linter and safe deterministic auto-rewriter."
    )
    ap.add_argument("repo_root", nargs="?", default=".", help="Workspace root directory (default: .)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Report findings and exit non-zero on violations (default)")
    mode.add_argument("--fix", action="store_true", help="Apply safe deterministic auto-rewrites")
    ap.add_argument("--dry-run", action="store_true", help="With --fix, print unified diffs without modifying files")
    ap.add_argument("--json", action="store_true", help="Emit structured JSON report")
    ap.add_argument("--skip-blood", action="store_true", help="Skip invoking `blood lint`/`blood rewrite` (fast static check only)")
    ap.add_argument("--offline", action="store_true", help="Pass `--offline` to v0.0.26 `blood lint`/`blood rewrite` commands")
    ap.add_argument("--with-leading-dot", action="store_true", help="Also run slow type-checked `blood rewrite --pass leading-dot`")
    ap.add_argument("--with-blood-fix", action="store_true", help="With --fix, also run `blood lint --fix` and safe `blood rewrite --apply` passes")
    ap.add_argument("--toolchain", default="local", help="BLOOD_TOOLCHAIN value (default: local)")
    ap.add_argument("--db", default=None, help="Optional --db store path for blood commands")
    ap.add_argument("--slot", default=None, help="Optional --slot name for blood commands")
    ap.add_argument("--isolated", action="store_true", help="Run `blood` against a temporary isolated copy of the workspace so the checkout store is untouched")
    ap.add_argument("--fail-on", choices=("error", "warning", "perf", "style"), default="warning", help="Minimum severity causing non-zero exit in --check mode (default: warning)")
    ap.add_argument("--only", default="", help="Comma-separated custom rule IDs to enable")
    ap.add_argument("--ignore", default="", help="Comma-separated rule IDs to suppress")
    args = ap.parse_args(argv)

    if args.dry_run and not args.fix:
        ap.error("--dry-run requires --fix")

    repo_root = Path(args.repo_root).resolve()
    if not repo_root.is_dir():
        print(f"error: directory not found: {repo_root}", file=sys.stderr)
        return 2

    enabled_custom = set(ALL_CUSTOM_RULES)
    if args.only:
        requested = {r.strip() for r in args.only.split(",") if r.strip()}
        unknown = requested - ALL_CUSTOM_RULES
        if unknown:
            print(f"error: unknown custom rule(s): {', '.join(sorted(unknown))}", file=sys.stderr)
            return 2
        enabled_custom = requested
    ignored = {r.strip() for r in args.ignore.split(",") if r.strip()}
    enabled_custom -= ignored

    # 1. Custom AST/lexical checks across workspace.blood and all *.blood files
    custom_findings: List[Finding] = []
    file_edits: Dict[Path, List[TextEdit]] = {}

    ws_findings, ws_edits = check_workspace_manifest(repo_root, enabled_custom)
    custom_findings.extend(ws_findings)
    for p, eds in ws_edits.items():
        file_edits.setdefault(p, []).extend(eds)

    blood_files = discover_blood_files(repo_root)
    for bf in blood_files:
        f_list, eds = analyze_blood_file(repo_root, bf, enabled_custom)
        custom_findings.extend(f_list)
        if eds:
            file_edits.setdefault(bf, []).extend(eds)

    # 2. Optional --fix mode for custom safe edits
    diffs: Dict[str, str] = {}
    files_modified: List[str] = []
    if args.fix:
        for path, eds in sorted(file_edits.items()):
            old_src = path.read_text(encoding="utf-8")
            new_src = apply_edits(old_src, eds)
            if new_src != old_src:
                rel = path.relative_to(repo_root).as_posix()
                diff_text = "".join(
                    difflib.unified_diff(
                        old_src.splitlines(keepends=True),
                        new_src.splitlines(keepends=True),
                        fromfile=f"a/{rel}",
                        tofile=f"b/{rel}",
                    )
                )
                diffs[rel] = diff_text
                if not args.dry_run:
                    path.write_text(new_src, encoding="utf-8")
                    files_modified.append(rel)

        if args.with_blood_fix:
            blood_bin = resolve_blood_bin()
            if blood_bin:
                env = build_blood_env(args.toolchain)
                for p in ("namespace-semicolon", "bare-match-variant", "callable-type", "attribute-syntax"):
                    cmd = [blood_bin, "rewrite", "--pass", p, "--allow-dirty"]
                    if not args.dry_run:
                        cmd.append("--apply")
                    subprocess.run(cmd, cwd=str(repo_root), env=env, check=False)
                lint_cmd = [blood_bin, "lint", "--fix"]
                if args.dry_run:
                    lint_cmd.append("--dry-run")
                if args.db:
                    lint_cmd.extend(["--db", args.db])
                if args.slot:
                    lint_cmd.extend(["--slot", args.slot])
                subprocess.run(lint_cmd, cwd=str(repo_root), env=env, check=False)

    # 3. Toolchain `blood lint --json` + `blood rewrite` dry-run
    blood_findings: List[Finding] = []
    rewrite_findings: List[Finding] = []
    blood_meta: Dict[str, object] = {}
    rewrite_meta: Dict[str, object] = {}

    if not args.skip_blood and not args.fix:
        blood_bin = resolve_blood_bin()
        if not blood_bin:
            blood_meta["skipped"] = "blood binary not found in PATH or ~/.blood/bin"
        else:
            passes = list(FAST_REWRITE_PASSES)
            if args.with_leading_dot:
                passes.append("leading-dot")

            if args.isolated:
                with tempfile.TemporaryDirectory(prefix="blood_v025_lint_") as td:
                    td_path = Path(td)
                    ws_copy = td_path / "ws"
                    ws_copy.mkdir()
                    for item in ("workspace.blood", "package.lock", "blood-lint.json"):
                        src_item = repo_root / item
                        if src_item.is_file():
                            shutil.copy2(src_item, ws_copy / item)
                    if (repo_root / "crates").is_dir():
                        shutil.copytree(repo_root / "crates", ws_copy / "crates")
                    iso_db = str(td_path / "db")
                    blood_findings, blood_meta = run_blood_lint(ws_copy, blood_bin, args.toolchain, iso_db, None, args.offline)
                    rewrite_findings, rewrite_meta = run_blood_rewrite_dry_run(ws_copy, blood_bin, args.toolchain, passes, iso_db, None, args.offline)
            else:
                blood_findings, blood_meta = run_blood_lint(repo_root, blood_bin, args.toolchain, args.db, args.slot, args.offline)
                rewrite_findings, rewrite_meta = run_blood_rewrite_dry_run(repo_root, blood_bin, args.toolchain, passes, args.db, args.slot, args.offline)

    all_findings = [
        f for f in (custom_findings + blood_findings + rewrite_findings)
        if f.rule not in ignored
    ]

    # Sort deterministically by severity desc, file, line, col
    all_findings.sort(key=lambda f: (-SEVERITY_RANK.get(f.severity, 0), f.file, f.line, f.col, f.rule))

    counts = {
        "total": len(all_findings),
        "error": sum(1 for f in all_findings if f.severity == "error"),
        "warning": sum(1 for f in all_findings if f.severity == "warning"),
        "perf": sum(1 for f in all_findings if f.severity == "perf"),
        "style": sum(1 for f in all_findings if f.severity == "style"),
        "fixable": sum(1 for f in all_findings if f.fixable),
    }

    if args.json:
        payload = {
            "schema_version": SCHEMA_VERSION,
            "target_toolchain": TARGET_TOOLCHAIN,
            "mode": "fix" if args.fix else "check",
            "dry_run": args.dry_run,
            "files_scanned": len(blood_files) + (1 if (repo_root / "workspace.blood").is_file() else 0),
            "counts": counts,
            "blood_lint": blood_meta,
            "blood_rewrite": rewrite_meta,
            "files_with_diffs": sorted(diffs.keys()),
            "files_modified": files_modified,
            "findings": [asdict(f) for f in all_findings],
        }
        print(json.dumps(payload, indent=2))
    else:
        if args.fix:
            if not diffs:
                print("No safe auto-rewrites needed.")
            else:
                if args.dry_run:
                    for rel in sorted(diffs.keys()):
                        print(diffs[rel], end="")
                    print(
                        f"\nDry-run: {len(diffs)} file(s) would be modified "
                        f"({sum(len(v) for v in file_edits.values())} edits). Re-run without --dry-run to apply."
                    )
                else:
                    print(f"Applied safe rewrites to {len(files_modified)} file(s):")
                    for rel in files_modified:
                        print(f"  - {rel}")
        else:
            print(
                f"Blood v{TARGET_TOOLCHAIN} lint summary: "
                f"{counts['error']} error(s), {counts['warning']} warning(s), "
                f"{counts['perf']} perf, {counts['style']} style "
                f"({counts['fixable']} auto-fixable across {len(blood_files)} .blood files)"
            )
            for f in all_findings:
                fix_tag = " [fixable]" if f.fixable else ""
                loc = f"{f.file}:{f.line}:{f.col}" if f.line else f.file
                print(f"  [{f.severity:7s}] ({f.source}) {f.rule}{fix_tag} {loc} — {f.message}")
                if f.suggestion:
                    print(f"            fix: {f.suggestion}")

    if args.fix:
        return 0
    threshold = SEVERITY_RANK[args.fail_on]
    failing = any(SEVERITY_RANK.get(f.severity, 0) >= threshold for f in all_findings)
    return 1 if failing else 0


if __name__ == "__main__":
    raise SystemExit(main())
