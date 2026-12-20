"""Optional bulk refresh of all scope entries in document_index.json."""
from __future__ import annotations

from app import DATA_DIR, ROOT as APP_ROOT, db, init_database
from document_memory import refresh_scope
from pathlib import Path


def main() -> None:
    init_database()
    with db() as connection:
        teams = connection.execute("SELECT name, source_folder FROM Assistants ORDER BY display_order, id").fetchall()
    for team in teams:
        folder = Path(team["source_folder"])
        if not folder.is_absolute():
            folder = APP_ROOT / folder
        chunks, error = refresh_scope(team["name"], folder)
        print(f"{team['name']}: {error or f'{len(chunks)} chunks indexed'}")


if __name__ == "__main__":
    main()
