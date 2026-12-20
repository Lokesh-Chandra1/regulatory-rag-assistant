PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS Assistants (
  id INTEGER PRIMARY KEY,
  name TEXT NOT NULL,
  description TEXT NOT NULL,
  architecture_path TEXT NOT NULL,
  source_folder TEXT NOT NULL,
  display_order INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS Assistant_Reports (
  id INTEGER PRIMARY KEY,
  assistant_id INTEGER NOT NULL,
  report_name TEXT NOT NULL,
  description TEXT NOT NULL,
  url TEXT,
  is_know_more INTEGER NOT NULL DEFAULT 0 CHECK (is_know_more IN (0, 1)),
  display_order INTEGER NOT NULL DEFAULT 0,
  FOREIGN KEY (assistant_id) REFERENCES Assistants(id) ON DELETE CASCADE
);
