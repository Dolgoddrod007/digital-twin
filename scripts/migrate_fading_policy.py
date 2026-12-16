"""Preview or apply the additive, idempotent fading schema migration."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sqlalchemy import text
from db.connection import engine

STATEMENTS = (
    "ALTER TABLE twin_profiles ADD COLUMN IF NOT EXISTS fading_policy_json TEXT",
    "ALTER TABLE client_onboarding ADD COLUMN IF NOT EXISTS consented_fading_policy_json TEXT",
    "ALTER TABLE outbox ADD COLUMN IF NOT EXISTS twin_id INTEGER REFERENCES twin_profiles(id) ON DELETE SET NULL",
    "ALTER TABLE outbox ADD COLUMN IF NOT EXISTS is_crisis BOOLEAN NOT NULL DEFAULT FALSE",
    "ALTER TABLE outbox ADD COLUMN IF NOT EXISTS profile_bound BOOLEAN NOT NULL DEFAULT FALSE",
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Additive fading policy schema migration")
    parser.add_argument("--apply", action="store_true", help="Apply schema changes; default is read-only preview")
    args = parser.parse_args()
    with engine.begin() as connection:
        rows = connection.execute(text(
            "SELECT table_name, column_name FROM information_schema.columns "
            "WHERE table_schema = current_schema() AND table_name IN "
            "('twin_profiles', 'client_onboarding', 'outbox')"
        )).all()
        existing = {(row.table_name, row.column_name) for row in rows}
        targets = (("twin_profiles", "fading_policy_json"),
                   ("client_onboarding", "consented_fading_policy_json"),
                   ("outbox", "twin_id"), ("outbox", "is_crisis"), ("outbox", "profile_bound"))
        for table, column in targets:
            print(f"{table}.{column}: {'present' if (table, column) in existing else 'missing'}")
        if args.apply:
            connection.execute(text("SET LOCAL lock_timeout = '5s'"))
            for statement in STATEMENTS:
                connection.execute(text(statement))
            print("migration=applied; existing profile policies were not changed")
        else:
            print("migration=preview; database not modified")


if __name__ == "__main__":
    main()
