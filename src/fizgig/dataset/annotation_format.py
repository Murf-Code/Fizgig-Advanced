"""Non-destructive annotation classification. Browser equivalent:
CaptionStudioTags.format. Shared fixtures keep both implementations in sync."""
import re
from dataclasses import dataclass

_VERB = re.compile(r"\b(?:am|is|are|was|were|has|have|had|does|do|did|can|could|will|would|should|must|stands?|sits?|looks?|wears?|holds?|walks?|runs?|poses?|smiles?|rests?|lies?|flies|shows?|depicts?|features?|contains?|appears?|faces?|moves?|turns?|stares?|seems?|leans?|reaches?|hangs?|fills?|covers?)\b", re.I)
_SUBJECT = re.compile(r"^(?:a|an|the|this|that|these|those|he|she|it|they|we|i|there)\s+", re.I)
_BOUNDARY = re.compile(r"""[.!?]+["'”’)]*\s+\S""")
_END = re.compile(r"""[.!?]+["'”’)]*$""")


def _sentence(part):
    return bool((_SUBJECT.search(part) and _VERB.search(part))
                or (_VERB.search(part) and len(part.split()) >= 4 and _END.search(part)))


def _tag_line(line, delimiter):
    parts = [p.strip() for p in line.split(delimiter) if p.strip()]
    if not parts:
        return True
    # Internal sentence boundaries are stronger evidence than short clause length.
    if any(_BOUNDARY.search(p) for p in parts):
        return False
    short = sum(len(p.split()) <= 3 for p in parts)
    # Long descriptive phrases do not invalidate a predominantly tag-shaped list.
    if len(parts) >= 3 and short * 5 >= len(parts) * 4:
        return True
    if any(_BOUNDARY.search(p) or _sentence(p) for p in parts):
        return False
    if len(parts) == 1:
        return len(parts[0].split()) <= 8 and not (
            _END.search(parts[0]) and len(parts[0].split()) > 4)
    return sum(len(p.split()) for p in parts) <= 4 * len(parts)


@dataclass(frozen=True)
class Annotation:
    kind: str
    tags: tuple
    suffix: str
    original: str
    delimiter: str

    @property
    def prose(self):
        return self.original if self.kind == "prose" else self.suffix.lstrip("\r\n")

    def with_tags(self, tags):
        """Replace only the tag line, preserving the original prose and line breaks."""
        if self.kind == "prose":
            return self.original
        return (self.delimiter + " ").join(tags) + self.suffix


def parse_annotation(text, override="auto", delimiter=","):
    text = str(text or "")
    delimiter = delimiter or ","
    match = re.search(r"\r?\n", text)
    line = text[:match.start()] if match else text
    suffix = text[match.start():] if match else ""
    if override == "prose" or (override != "tags" and not _tag_line(line.strip(), delimiter)):
        return Annotation("prose", (), "", text, delimiter)
    tags = tuple(p.strip() for p in line.split(delimiter) if p.strip())
    if not tags and suffix.strip() and override != "tags":
        return Annotation("prose", (), "", text, delimiter)
    return Annotation("hybrid" if suffix.strip() else "tags", tags, suffix, text, delimiter)
