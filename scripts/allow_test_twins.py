"""Grant a specific account access to test twins without exposing other settings."""
import argparse
import re
import sys
from pathlib import Path

from dotenv import dotenv_values, set_key

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--user-id", help="Account identifier, e.g. vk:123456")
    group.add_argument("--telegram-owner-of-profile", type=int)
    args = parser.parse_args()
    user_id = args.user_id
    if args.telegram_owner_of_profile is not None:
        from sqlalchemy import select
        from db.connection import SessionLocal
        from db.models import ClientOnboarding

        with SessionLocal() as db:
            candidates = db.execute(select(ClientOnboarding.user_id).where(
                ClientOnboarding.twin_id == args.telegram_owner_of_profile,
                ClientOnboarding.channel == "telegram",
                ClientOnboarding.consent_signed_at.is_not(None),
            )).scalars().all()
        if len(candidates) != 1:
            raise SystemExit("Cannot uniquely identify a consenting Telegram profile owner")
        user_id = candidates[0]
    if not re.fullmatch(r"(?:tg|vk):[0-9]+", user_id or ""):
        raise SystemExit("Expected tg:<numeric ID> or vk:<numeric ID>")
    env_file = ROOT / ".env"
    if not env_file.is_file():
        raise SystemExit("Project .env was not found")
    allowed = [x.strip() for x in (dotenv_values(env_file).get("TEST_TWIN_ALLOWED_USERS") or "").split(",") if x.strip()]
    if user_id not in allowed:
        allowed.append(user_id)
        set_key(str(env_file), "TEST_TWIN_ALLOWED_USERS", ",".join(allowed))
    print("Access configured for", "Telegram" if user_id.startswith("tg:") else "VK", "account. Restart the bot.")


if __name__ == "__main__":
    main()
