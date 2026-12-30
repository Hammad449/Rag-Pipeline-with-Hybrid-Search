"""Step 1.2 + 1.3: download the GitLab Handbook and turn pages into clean Documents.

Read STEP1.md for the walkthrough. Run `pytest -q` to check your work.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import yaml

from .schema import Document

FRONT_MATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)

HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
SHORTCODE_RE = re.compile(r"\{\{[<%].*?[%>]\}\}", re.DOTALL)
MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]+\)")
MD_LINK_RE = re.compile(r"(?<!!)\[([^\]]+)\]\([^)]+\)")
HTML_TAG_RE = re.compile(r"</?[a-zA-Z][^>\n]*>")
MANY_BLANK_LINES_RE = re.compile(r"\n{3,}")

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
    dest = Path(dest)
    if (dest / ".git").exists():
        return dest                      # already downloaded, skip
    dest.mkdir(parents=True, exist_ok=True)

    def git(*args):
        subprocess.run(["git", *args], cwd=dest, check=True)

    git("init", "-q")
    git("remote", "add", "origin", HANDBOOK_REPO)
    git("sparse-checkout", "set", *sections)
    git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", commit)
    git("checkout", "-q", "FETCH_HEAD")
    return dest

def split_front_matter(raw: str) -> tuple[dict, str]:
    m = FRONT_MATTER_RE.match(raw)
    if not m:
        return {}, raw
    try:
        meta = yaml.safe_load(m.group(1))
    except yaml.YAMLError:
        meta = {}
    if not isinstance(meta, dict):   # empty front matter gives None
        meta = {}
    return meta, raw[m.end():]


def clean_markdown(body: str) -> str:

    text = HTML_COMMENT_RE.sub("", body)
    text = SHORTCODE_RE.sub("", text)
    text = MD_IMAGE_RE.sub("", text)
    text = MD_LINK_RE.sub(r"\1", text)
    text = HTML_TAG_RE.sub("", text)
    text = "\n".join(line.rstrip() for line in text.splitlines())
    text = MANY_BLANK_LINES_RE.sub("\n\n", text)
    return text.strip() + "\n"


def path_to_url(rel_path: str) -> str:
    p = rel_path.removeprefix("content/").removesuffix(".md")
    if p.endswith("/_index") or p.endswith("/index"):
        p = p.rsplit("/", 1)[0]
    return f"{HANDBOOK_BASE_URL}/{p}/"



def load_documents(repo_dir: Path, sections: list[str] = DEFAULT_SECTIONS,
                   min_words: int = 30) -> list[Document]:
    """Read every .md file under each section and build a Document.

    - doc_id: path without "content/" and ".md", e.g. "handbook/finance/expenses"
    - title: front matter `title`, falling back to the file name
    - skip pages with fewer than `min_words` words after cleaning
    - sort paths so the output order is stable between runs
    """
    repo_dir = Path(repo_dir)
    docs = []
    for section in sections:
        for path in sorted((repo_dir / section).rglob("*.md")):
            rel = path.relative_to(repo_dir).as_posix()
            meta, body = split_front_matter(path.read_text(encoding="utf-8"))
            text = clean_markdown(body)
            if len(text.split()) < min_words:
                continue
            doc_id = rel.removeprefix("content/").removesuffix(".md")
            docs.append(Document(
                doc_id=doc_id,
                title=str(meta.get("title") or Path(doc_id).name).strip(),
                url=path_to_url(rel),
                source_path = rel,
                text=text,
                description=str(meta.get("description") or "").strip(),
            ))
    return docs
