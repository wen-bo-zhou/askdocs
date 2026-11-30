"""Local filesystem storage for uploaded documents.

The database stores paths *relative* to the storage root, so the same
database can later be re-hosted against a different mount. Upload code builds
paths content-addressed (``{knowledge_base_id}/{sha256}{extension}``) and only
ever appends extensions from a fixed whitelist — raw user filenames are never
used as path components, which rules out traversal by construction. The
``resolve`` guard below keeps that invariant cheap to assert.
"""

from pathlib import Path


class LocalFileStorage:
    """Content-addressed object store rooted at one directory."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def absolute_path(self, relative_path: str) -> Path:
        root = self.root.resolve()
        path = (root / relative_path).resolve()
        if path != root and root not in path.parents:
            msg = f"storage path escapes the storage root: {relative_path}"
            raise ValueError(msg)
        return path

    def save(self, relative_path: str, data: bytes) -> Path:
        """Write bytes to a content-addressed path; a re-save of identical
        content is a no-op rather than a duplicate write."""
        path = self.absolute_path(relative_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_bytes(data)
        return path

    def exists(self, relative_path: str) -> bool:
        return self.absolute_path(relative_path).is_file()

    def delete(self, relative_path: str) -> None:
        """Remove the stored bytes; already-gone is fine (idempotent cleanup)."""
        self.absolute_path(relative_path).unlink(missing_ok=True)
