"""One unit of a Worker's work."""

import re
from dataclasses import asdict, dataclass

ID_PATTERN = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")


@dataclass(frozen=True, kw_only=True)
class Target:
    """A scenario adds its fields in a subclass and checks them in `validate`."""

    id: str

    def __post_init__(self):
        self.validate()

    def validate(self):
        """Raise ValueError when a field is invalid. A subclass calls super().validate() first."""
        if not isinstance(self.id, str) or not ID_PATTERN.fullmatch(self.id):
            raise ValueError(f"target id must be a lowercase slug of at most 64 characters: {self.id!r}")

    @classmethod
    def from_dict(cls, data):
        try:
            return cls(**data)
        except TypeError as error:
            raise ValueError(f"invalid target {data!r}: {error}") from error

    def to_dict(self):
        return asdict(self)
