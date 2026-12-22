"""Text that an agent or a Worker's script wrote, made safe to show in a comment."""

LONGEST = 300


def as_code(text):
    """The text as one line of code that also fits a table: no mention, link or markup in it takes effect."""
    if not text:
        return "-"
    line = " ".join(str(text).split()).replace("`", "'").replace("|", "/")
    return f"`{line[:LONGEST]}`"
