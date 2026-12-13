"""Per-job isolated scratch directory with guaranteed cleanup in try/finally."""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import TracebackType
from uuid import UUID


class ScratchWorkspace:
    """Isolated temporary directory for a single audio job.

    Always removes its directory tree on exit, even when exceptions are raised.
    """

    def __init__(self, job_id: UUID | str, *, base_dir: Path | None = None) -> None:
        self.job_id = str(job_id)
        self._base_dir = base_dir
        self._root: Path | None = None

    @property
    def root(self) -> Path:
        if self._root is None:
            if self._base_dir is not None:
                self._base_dir.mkdir(parents=True, exist_ok=True)
            prefix = f"audio_swarm_{self.job_id}_"
            created = tempfile.mkdtemp(
                prefix=prefix,
                dir=str(self._base_dir) if self._base_dir is not None else None,
            )
            self._root = Path(created).resolve()
            (self._root / "input").mkdir(exist_ok=True)
            (self._root / "stems").mkdir(exist_ok=True)
            (self._root / "output").mkdir(exist_ok=True)
        return self._root

    @property
    def input_dir(self) -> Path:
        return self.root / "input"

    @property
    def stems_dir(self) -> Path:
        return self.root / "stems"

    @property
    def output_dir(self) -> Path:
        return self.root / "output"

    def path(self, *parts: str) -> Path:
        """Resolve a subpath inside the workspace while blocking path traversal."""
        root = self.root
        candidate = (root.joinpath(*parts)).resolve()
        if candidate != root and root not in candidate.parents:
            raise ValueError(f"Path '{candidate}' escapes scratch workspace '{root}'")
        return candidate

    def cleanup(self) -> None:
        """Delete the scratch workspace tree if it exists."""
        if self._root is not None and self._root.exists():
            shutil.rmtree(self._root)
        self._root = None

    def __enter__(self) -> ScratchWorkspace:
        _ = self.root
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        try:
            self.cleanup()
        finally:
            self._root = None

    async def __aenter__(self) -> ScratchWorkspace:
        return self.__enter__()

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.__exit__(exc_type, exc_val, exc_tb)


@contextmanager
def scratch_workspace(
    job_id: UUID | str,
    *,
    base_dir: Path | None = None,
) -> Iterator[ScratchWorkspace]:
    """Context manager wrapper guaranteeing try/finally scratch cleanup."""
    workspace = ScratchWorkspace(job_id, base_dir=base_dir)
    _ = workspace.root
    try:
        yield workspace
    finally:
        workspace.cleanup()
