"""Keep both documentation paths navigable in the repository browser."""

from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def test_language_navigation():
    pages = [ROOT / "README.md", *(ROOT / "docs").glob("*.md")]
    pages.extend(ROOT / folder / "README.md" for folder in ("archive", "notebooks", "scripts"))
    for en in pages:
        if en.name.endswith(".zh-CN.md"):
            continue
        zh = en.with_suffix(".zh-CN.md")
        for page, other in ((en, zh), (zh, en)):
            body = page.read_text(encoding="utf-8")
            assert f"]({other.name})" in body.splitlines()[0]
            for link in re.findall(r"\]\(([^)]+)\)", body):
                if "://" in link or link.startswith("#"):
                    continue
                filename, _, anchor = link.partition("#")
                path = page.parent / filename
                assert path.exists(), (page.name, link)
                if path.suffix == ".md" and path != other and path.name != "HISTORY.md":
                    assert path.name.endswith(".zh-CN.md") == (page == zh), (page.name, link)
                if anchor:
                    headings = re.findall(r"^#+ (.+)$", path.read_text(encoding="utf-8"), re.M)
                    slugs = {re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-")
                             for title in headings}
                    assert anchor in slugs, (page.name, link)


def test_walkthrough_commands_match():
    def commands(name):
        body = (ROOT / "docs" / name).read_text(encoding="utf-8")
        return re.findall(r"`{3}bash\n(.*?)`{3}", body, re.S)

    english = commands("walkthrough.md")
    assert len(english) == 6
    assert english == commands("walkthrough.zh-CN.md")
