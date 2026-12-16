import getpass
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import select

from db.connection import SessionLocal
from db.models import WebAccount
from services.api.web_auth import hash_password


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python scripts/manage_web_account.py <username>")
    username = sys.argv[1].strip().casefold()
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]{2,63}", username):
        raise SystemExit("Username must be 3-64 characters: letters, digits, dot, _ or -.")

    password = getpass.getpass("New password (minimum 12 characters): ")
    confirmation = getpass.getpass("Confirm password: ")
    if len(password) < 12:
        raise SystemExit("Password must contain at least 12 characters.")
    if password != confirmation:
        raise SystemExit("Passwords do not match.")

    with SessionLocal() as session:
        account = session.execute(
            select(WebAccount).where(WebAccount.username == username)
        ).scalar_one_or_none()
        if account is not None:
            raise SystemExit(
                "Account already exists; this command never changes an existing account."
            )
        account = WebAccount(username=username, password_hash=hash_password(password))
        session.add(account)
        session.commit()
        print(f"Account ready: username={account.username}; access key=web:{account.id}")


if __name__ == "__main__":
    main()
