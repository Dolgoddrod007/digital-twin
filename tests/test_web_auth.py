import unittest
from unittest.mock import patch

from fastapi import HTTPException
from fastapi.testclient import TestClient
from starlette.requests import Request

from db.models import WebAccount, WebSession
from services.api.main import ChatRequest, app
from services.api.web_auth import (
    AuthenticatedAccount,
    get_db,
    hash_password,
    hash_token,
    require_csrf,
    verify_password,
)


class _Result:
    def __init__(self, value):
        self.value = value

    def scalar_one_or_none(self):
        return self.value


class _InMemoryDatabase:
    def __init__(self, account):
        self.account = account
        self.sessions = {}
        self.next_account_id = 100

    def execute(self, statement):
        compiled = statement.compile()
        params = compiled.params
        if "web_sessions" in str(statement):
            token_hash_value = next(
                (value for key, value in params.items() if "token_hash" in key),
                None,
            )
            return _Result(self.sessions.get(token_hash_value))
        username = next(
            (value for key, value in params.items() if "username" in key),
            None,
        )
        return _Result(
            self.account
            if self.account is not None and self.account.username == username
            else None
        )

    def get(self, model, key):
        return self.account if model is WebAccount and key == self.account.id else None

    def add(self, item):
        if isinstance(item, WebSession):
            self.sessions[item.token_hash] = item
        elif isinstance(item, WebAccount):
            item.id = self.next_account_id
            self.next_account_id += 1
            self.account = item

    def delete(self, item):
        if isinstance(item, WebSession):
            self.sessions.pop(item.token_hash, None)

    def commit(self):
        pass


class WebAuthenticationTests(unittest.TestCase):
    def test_password_hash_verifies_without_storing_plaintext(self) -> None:
        password = "Synthetic-password-42"
        encoded = hash_password(password)

        self.assertNotIn(password, encoded)
        self.assertTrue(verify_password(password, encoded))
        self.assertFalse(verify_password("incorrect-password", encoded))

    def test_tokens_are_stored_as_one_way_digests(self) -> None:
        token = "synthetic-session-token"

        digest = hash_token(token)

        self.assertNotEqual(token, digest)
        self.assertEqual(len(digest), 64)
        self.assertEqual(hash_token(token), digest)

    def test_csrf_requires_matching_cookie_header_and_session_digest(self) -> None:
        token = "synthetic-csrf-token"
        request = Request({
            "type": "http",
            "method": "POST",
            "path": "/consent",
            "headers": [
                (b"cookie", f"dt_csrf={token}".encode()),
                (b"x-csrf-token", token.encode()),
            ],
            "query_string": b"",
            "server": ("test", 80),
            "client": ("127.0.0.1", 1),
            "scheme": "http",
        })
        account = WebAccount(username="synthetic", password_hash="not-a-real-password")
        session = WebSession(csrf_hash=hash_token(token))
        authenticated = AuthenticatedAccount(account=account, session=session)

        self.assertIs(require_csrf(request, authenticated), authenticated)

        invalid_request = Request({
            "type": "http",
            "method": "POST",
            "path": "/consent",
            "headers": [
                (b"cookie", b"dt_csrf=wrong-token"),
                (b"x-csrf-token", b"wrong-token"),
            ],
            "query_string": b"",
            "server": ("test", 80),
            "client": ("127.0.0.1", 1),
            "scheme": "http",
        })
        with self.assertRaises(HTTPException) as raised:
            require_csrf(invalid_request, authenticated)
        self.assertEqual(raised.exception.status_code, 403)

    def test_chat_request_does_not_accept_client_supplied_user_identity(self) -> None:
        self.assertEqual(set(ChatRequest.model_fields), {"message"})

    def test_web_chat_routes_are_profile_scoped(self) -> None:
        paths = {
            (route.path, method)
            for route in app.routes
            for method in getattr(route, "methods", set())
        }

        self.assertIn(("/twins/{twin_id}/messages", "GET"), paths)
        self.assertIn(("/twins/{twin_id}/messages", "POST"), paths)
        self.assertNotIn(("/chat", "POST"), paths)

    def test_login_session_csrf_and_logout_flow(self) -> None:
        account = WebAccount(
            id=72,
            username="synthetic-user",
            password_hash=hash_password("Synthetic-password-42"),
            is_active=True,
        )
        database = _InMemoryDatabase(account)

        def fake_database():
            yield database

        app.dependency_overrides[get_db] = fake_database
        try:
            with patch.dict("os.environ", {"WEB_COOKIE_SECURE": "false"}):
                with TestClient(app) as client:
                    login = client.post(
                        "/auth/login",
                        json={
                            "username": "SYNTHETIC-USER",
                            "password": "Synthetic-password-42",
                        },
                    )
                    self.assertEqual(login.status_code, 200)
                    self.assertIn("dt_session", client.cookies)
                    csrf = client.cookies.get("dt_csrf")

                    current = client.get("/auth/me")
                    self.assertEqual(current.status_code, 200)
                    self.assertEqual(current.json()["username"], "synthetic-user")
                    self.assertNotIn("user_key", current.json())

                    logout = client.post(
                        "/auth/logout",
                        headers={"X-CSRF-Token": csrf},
                    )
                    self.assertEqual(logout.status_code, 200)
                    self.assertEqual(client.get("/auth/me").status_code, 401)
        finally:
            app.dependency_overrides.pop(get_db, None)

    def test_public_registration_creates_account_and_starts_session(self) -> None:
        database = _InMemoryDatabase(None)

        def fake_database():
            yield database

        app.dependency_overrides[get_db] = fake_database
        try:
            with patch.dict("os.environ", {"WEB_COOKIE_SECURE": "false"}):
                with TestClient(app) as client:
                    response = client.post(
                        "/auth/register",
                        json={
                            "username": "New-User",
                            "password": "Synthetic-password-42",
                        },
                    )

                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(response.json()["username"], "new-user")
                    self.assertIn("dt_session", client.cookies)
                    self.assertTrue(
                        verify_password(
                            "Synthetic-password-42",
                            database.account.password_hash,
                        )
                    )
                    self.assertEqual(client.get("/auth/me").status_code, 200)
        finally:
            app.dependency_overrides.pop(get_db, None)

    def test_public_registration_requires_a_long_password(self) -> None:
        database = _InMemoryDatabase(None)

        def fake_database():
            yield database

        app.dependency_overrides[get_db] = fake_database
        try:
            with TestClient(app) as client:
                response = client.post(
                    "/auth/register",
                    json={"username": "new-user", "password": "short"},
                )

            self.assertEqual(response.status_code, 422)
            self.assertIsNone(database.account)
        finally:
            app.dependency_overrides.pop(get_db, None)


if __name__ == "__main__":
    unittest.main()
