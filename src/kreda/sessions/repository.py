import os
from pathlib import Path
from threading import Lock

from pydantic import ValidationError

from kreda.contracts import Session


class JsonlSessionRepository:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = Lock()

    def append(self, session: Session) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = session.model_dump_json() + "\n"
        with self._lock, self.path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(line)
            stream.flush()
            os.fsync(stream.fileno())

    def read_all(self) -> list[Session]:
        if not self.path.exists():
            return []

        sessions: list[Session] = []
        with self.path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    sessions.append(Session.model_validate_json(line))
                except ValidationError as error:
                    raise ValueError(
                        f"invalid session JSON at {self.path}, line {line_number}"
                    ) from error
        return sessions

