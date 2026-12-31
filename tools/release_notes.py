"""Print the CHANGELOG.md section for one version, as GitHub release notes.

Usage: python tools/release_notes.py VERSION
"""

import re
import sys
from pathlib import Path

CHANGELOG = Path(__file__).resolve().parent.parent / "CHANGELOG.md"
# Lines that start a new block, so they are never joined to the line above.
BLOCK_START = re.compile(r"\s*([-*+] |\d+\. |#|>|\||```)")


def release_notes(changelog: str, version: str) -> str:
    """The body of the `## [version]` section, with wrapped lines rejoined.

    GitHub shows every newline in a release body as a line break.
    """
    heading = re.compile(rf"## \[?{re.escape(version)}(\]|\s|$)")
    lines: list[str] = []
    found = fenced = False
    for line in changelog.splitlines():
        if line.startswith("## "):
            if found:
                break
            found = bool(heading.match(line))
            continue
        if not found:
            continue
        fence = line.lstrip().startswith("```")
        previous = lines[-1] if lines else ""
        if (
            not fenced
            and line.strip()
            and previous.strip()
            and not previous.lstrip().startswith(("#", "```", "|"))
            and not BLOCK_START.match(line)
        ):
            lines[-1] = f"{previous} {line.strip()}"
        else:
            lines.append(line)
        fenced ^= fence
    return "\n".join(lines).strip()


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    version = sys.argv[1]
    notes = release_notes(CHANGELOG.read_text(encoding="utf-8"), version)
    if not notes:
        print(f"CHANGELOG.md has no notes for {version}", file=sys.stderr)
        return 1
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    print(notes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
