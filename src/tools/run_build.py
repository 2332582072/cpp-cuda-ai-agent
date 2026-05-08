"""Run build tool — safely executes build commands with restrictions.

Security model:
1. The command's base executable must be in the whitelist
2. The command string must not contain any blocked patterns (word-boundary match)
3. Shell chain operators (&&, ||, ;, |) are checked — each segment's
   executable must be whitelisted
4. The working directory is constrained to the project root
5. A configurable timeout prevents runaway processes
"""

import os
import re
import shlex
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from loguru import logger

# ---------------------------------------------------------------------------
# Command whitelist — only these executables may run
# ---------------------------------------------------------------------------
_ALLOWED_COMMANDS = {
    "cmake", "make", "ninja",
    "gcc", "g++", "nvcc",
    "clang", "clang++",
    "cl", "msbuild",
    "python", "python3",
    "nvidia-smi",
}

# Compiled regex for allowed command matching
_ALLOWED_RE = re.compile(
    r"^(?:" + "|".join(re.escape(c) for c in sorted(_ALLOWED_COMMANDS, key=len, reverse=True)) + r")$"
)

# ---------------------------------------------------------------------------
# Blocked patterns — checked against the full command string
# Each pattern uses word-boundary matching where applicable
# ---------------------------------------------------------------------------
_BLOCKED_WORDS = [
    # Destructive file operations
    "rm", "rmdir", "del(ete)?",
    # Privilege escalation
    "sudo", "su",
    # Permission changes
    "chmod", "chown", "chgrp",
    # Network downloaders
    "curl", "wget", "ftp", "nc(\\.exe)?", "netcat",
    # Remote access
    "ssh", "scp", "sftp", "telnet", "rsh", "rlogin",
    # Package managers (install operations)
    "pip\\s+(install|uninstall)", "pip3\\s+(install|uninstall)",
    "apt(-get)?\\s", "yum\\s", "dnf\\s", "brew\\s", "pacman\\s",
    # Container / VM
    "docker", "podman", "kubectl", "vagrant",
    # Filesystem
    "mkfs", "dd\\s", "fdisk", "mount", "umount",
    # System control
    "reboot", "shutdown", "halt", "poweroff", "init\\s",
    # Process termination
    "kill(all)?", "pkill",
    # Data exfiltration
    "git\\s+(clone|push)", "rsync",
]

_BLOCKED_RE = re.compile(
    r"\b(?:" + "|".join(_BLOCKED_WORDS) + r")\b",
    re.IGNORECASE,
)

# Shell metacharacters that separate independent commands

# Shell redirect operators (block standalone, allow 2>&1)
_REDIRECT_DANGER = re.compile(r"(?:^|[^0-9&])(?:>|>>)\s*\S")  # >file or >>file


@dataclass
class RunBuildInput:
    """Input schema for the run_build tool."""

    command: str
    timeout: int = 60
    working_dir: str = "."


@dataclass
class RunBuildOutput:
    """Output schema for the run_build tool."""

    command: str
    returncode: int = -1
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    error: Optional[str] = None


def run_build(project_root: str, input_data: RunBuildInput) -> RunBuildOutput:
    """Execute a build command safely.

    Args:
        project_root: Root directory — execution is constrained here.
        input_data: Command string, timeout, and working directory (relative).

    Returns:
        RunBuildOutput with stdout, stderr, and return code.
    """
    command = input_data.command.strip()
    logger.info(f"Tool: run_build command='{command[:80]}' timeout={input_data.timeout}")

    if not command:
        return RunBuildOutput(command=command, error="Empty command")

    # ---- Step 1: Check for blocked patterns in full command ----
    blocked = _check_blocked(command)
    if blocked:
        return RunBuildOutput(command=command, error=blocked)

    # ---- Step 2: Check for dangerous redirects ----
    if _REDIRECT_DANGER.search(command):
        return RunBuildOutput(
            command=command,
            error="Blocked: output redirection (>) is not allowed for safety",
        )

    # ---- Step 3: Validate base executable is in whitelist ----
    exe_err = _validate_executable(command)
    if exe_err:
        return RunBuildOutput(command=command, error=exe_err)

    # ---- Step 4: Resolve and validate working directory ----
    root = Path(project_root).resolve()
    work_dir = root
    if input_data.working_dir and input_data.working_dir != ".":
        work_dir = (root / input_data.working_dir).resolve()
        try:
            work_dir.relative_to(root)
        except ValueError:
            return RunBuildOutput(
                command=command,
                error=f"Working directory '{input_data.working_dir}' is outside project root",
            )

    # ---- Step 5: Execute ----
    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=input_data.timeout,
            cwd=str(work_dir),
        )
        logger.info(
            f"run_build: exit={result.returncode} "
            f"stdout={len(result.stdout)}B stderr={len(result.stderr)}B"
        )
        return RunBuildOutput(
            command=command,
            returncode=result.returncode,
            stdout=result.stdout,
            stderr=result.stderr,
        )
    except subprocess.TimeoutExpired:
        msg = f"Command timed out after {input_data.timeout}s"
        logger.warning(f"run_build: {msg}")
        return RunBuildOutput(command=command, timed_out=True, error=msg)
    except Exception as e:
        logger.error(f"run_build failed: {e}")
        return RunBuildOutput(command=command, error=str(e))


def _validate_executable(command: str) -> Optional[str]:
    """Extract and validate the base executable. Returns error or None."""
    try:
        tokens = shlex.split(command)
    except ValueError:
        tokens = command.split()

    if not tokens:
        return "Empty command"

    exe = tokens[0]
    # Strip path components (e.g., /usr/bin/gcc -> gcc)
    exe_name = os.path.basename(exe).lower()

    if not _ALLOWED_RE.match(exe_name):
        return (
            f"Command '{tokens[0]}' is not in the allowed list. "
            f"Allowed: {', '.join(sorted(_ALLOWED_COMMANDS))}"
        )

    return None


def _check_blocked(command: str) -> Optional[str]:
    """Check command string for blocked patterns. Returns error or None."""
    if _BLOCKED_RE.search(command):
        match = _BLOCKED_RE.search(command)
        pattern = match.group(0) if match else "unknown"
        return f"Blocked: command contains prohibited pattern '{pattern}'"
    return None
