"""Step 1.2 + 1.3: download the GitLab Handbook and turn pages into clean Documents.

Read STEP1.md for the walkthrough. Run `pytest -q` to check your work.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import yaml

from .schema import Document

HANDBOOK_REPO = "https://gitlab.com/gitlab-com/content-sites/handbook.git"
# Pin the corpus to one commit so benchmark numbers stay comparable over time.
HANDBOOK_COMMIT = "b39a273a97fe1c5ab687b243b282647b332ca29e"
HANDBOOK_BASE_URL = "https://handbook.gitlab.com"

DEFAULT_SECTIONS = [
    "content/handbook/people-group",
    "content/handbook/total-rewards",
    "content/handbook/finance",
    "content/handbook/engineering/development",
    "content/handbook/security",
]


def fetch_handbook(dest: Path, sections: list[str] = DEFAULT_SECTIONS,
                   commit: str = HANDBOOK_COMMIT) -> Path:
    """Download ONLY `sections` of the handbook repo at `commit` into `dest`.

    If `dest/.git` already exists, do nothing and return `dest`.

    TODO: run these git commands inside `dest` (use subprocess.run(..., check=True)):
        git init
        git remote add origin <HANDBOOK_REPO>
        git sparse-checkout set <sections...>
        git fetch --depth 1 --filter=blob:none origin <commit>
        git checkout FETCH_HEAD
    """
    raise NotImplementedError


def split_front_matter(raw: str) -> tuple[dict, str]:
    """Split a page into (metadata dict, body).

    Pages start with YAML between two `---` lines:
        ---
        title: "Incentives at GitLab"
        ---
        body...
    Return ({}, raw) if there is no front matter or the YAML is broken.
    TODO: a regex anchored at the start of the string + yaml.safe_load.
    """
    raise NotImplementedError


def clean_markdown(body: str) -> str:
    """Remove site markup, keep the words a reader sees.

    Must remove: HTML comments <!-- -->, Hugo shortcodes {{% ... %}} and
    {{< ... >}}, images ![alt](src), HTML tags like <b>, and turn links
    [text](url) into just `text`. Collapse 3+ newlines into 2, strip
    trailing spaces, end with exactly one newline.
    TODO: one compiled regex per thing above. Order matters (why?).
    """
    raise NotImplementedError


def path_to_url(rel_path: str) -> str:
    """content/handbook/a/b.md       -> https://handbook.gitlab.com/handbook/a/b/
    content/handbook/a/_index.md  -> https://handbook.gitlab.com/handbook/a/
    """
    raise NotImplementedError


def load_documents(repo_dir: Path, sections: list[str] = DEFAULT_SECTIONS,
                   min_words: int = 30) -> list[Document]:
    """Read every .md file under each section and build a Document.

    - doc_id: path without "content/" and ".md", e.g. "handbook/finance/expenses"
    - title: front matter `title`, falling back to the file name
    - skip pages with fewer than `min_words` words after cleaning
    - sort paths so the output order is stable between runs
    """
    raise NotImplementedError
