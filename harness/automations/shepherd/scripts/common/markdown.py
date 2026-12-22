"""Markdown of the comments and reports."""

MAX_CODE_LENGTH = 300


def as_code(text):
    """Text of an agent or a script as one line of code, in which no mention, link or markup takes effect."""
    if not text:
        return "-"
    line = " ".join(str(text).split()).replace("`", "'").replace("|", "/")
    return f"`{line[:MAX_CODE_LENGTH]}`"


def table_lines(rows):
    """A table of rows that have the same headings."""
    headings = list(rows[0])
    lines = [headings, ["---"] * len(headings), *(row.values() for row in rows)]
    return [f"| {' | '.join(map(str, cells))} |" for cells in lines]
