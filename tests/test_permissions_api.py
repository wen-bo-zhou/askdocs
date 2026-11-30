"""API tests for workspace/KB permission boundaries.

The properties under test:
- no token → 401 on every protected route;
- a user with no membership gets the *same* 404 for an existing workspace/KB
  as for a random uuid, so the API cannot be used to probe what exists;
- a member without the required role gets 403 on writes;
- owners/admins/members can do exactly what their role allows.
"""

import uuid
from collections.abc import Callable

from fastapi.testclient import TestClient

from askdocs.models import MembershipRole
from askdocs.repositories.identity import UserRepository, WorkspaceRepository

Bearer = Callable[[str], dict[str, str]]
Register = Callable[..., str]


def create_workspace(client: TestClient, bearer: Bearer, token: str, slug: str) -> dict:
    response = client.post(
        "/api/v1/workspaces",
        json={"name": slug.title(), "slug": slug},
        headers=bearer(token),
    )
    assert response.status_code == 201, response.text
    return response.json()


def create_knowledge_base(
    client: TestClient, bearer: Bearer, token: str, workspace_id: str, name: str
) -> dict:
    response = client.post(
        f"/api/v1/workspaces/{workspace_id}/knowledge-bases",
        json={"name": name, "description": "test kb"},
        headers=bearer(token),
    )
    assert response.status_code == 201, response.text
    return response.json()


def add_member(client: TestClient, email: str, workspace_id: str, role: MembershipRole) -> None:
    """Seed a membership directly (member management endpoints are a later step)."""
    with client.app.state.db.session_scope() as session:  # type: ignore[attr-defined]
        user = UserRepository(session).get_by_email(email)
        workspace = WorkspaceRepository(session).get(uuid.UUID(workspace_id))
        assert user is not None and workspace is not None
        WorkspaceRepository(session).add_member(workspace, user, role=role)


def test_protected_routes_require_authentication(client: TestClient) -> None:
    some_id = uuid.uuid4()
    assert client.get("/api/v1/workspaces").status_code == 401
    assert client.post("/api/v1/workspaces", json={"name": "X", "slug": "x"}).status_code == 401
    assert client.get(f"/api/v1/workspaces/{some_id}").status_code == 401
    assert client.get(f"/api/v1/workspaces/{some_id}/knowledge-bases").status_code == 401
    assert (
        client.post(
            f"/api/v1/workspaces/{some_id}/knowledge-bases", json={"name": "X"}
        ).status_code
        == 401
    )
    assert client.get(f"/api/v1/knowledge-bases/{some_id}").status_code == 401


def test_owner_can_create_and_read_knowledge_bases(
    client: TestClient, register_and_login: Register, bearer: Bearer
) -> None:
    alice = register_and_login("alice@example.com")
    workspace = create_workspace(client, bearer, alice, "acme")
    kb = create_knowledge_base(client, bearer, alice, workspace["id"], "Handbook")

    listing = client.get(
        f"/api/v1/workspaces/{workspace['id']}/knowledge-bases", headers=bearer(alice)
    )
    assert listing.status_code == 200
    assert [item["id"] for item in listing.json()] == [kb["id"]]

    detail = client.get(f"/api/v1/knowledge-bases/{kb['id']}", headers=bearer(alice))
    assert detail.status_code == 200
    assert detail.json()["name"] == "Handbook"


def test_workspace_listing_only_shows_own_workspaces(
    client: TestClient, register_and_login: Register, bearer: Bearer
) -> None:
    alice = register_and_login("alice@example.com")
    bob = register_and_login("bob@example.com")
    create_workspace(client, bearer, alice, "acme")

    alice_list = client.get("/api/v1/workspaces", headers=bearer(alice)).json()
    bob_list = client.get("/api/v1/workspaces", headers=bearer(bob)).json()
    assert [w["slug"] for w in alice_list] == ["acme"]
    assert bob_list == []


def test_non_member_gets_404_indistinguishable_from_missing_workspace(
    client: TestClient, register_and_login: Register, bearer: Bearer
) -> None:
    alice = register_and_login("alice@example.com")
    bob = register_and_login("bob@example.com")
    workspace = create_workspace(client, bearer, alice, "acme")

    existing = client.get(f"/api/v1/workspaces/{workspace['id']}", headers=bearer(bob))
    missing = client.get(f"/api/v1/workspaces/{uuid.uuid4()}", headers=bearer(bob))
    assert existing.status_code == 404
    assert missing.status_code == 404
    assert existing.json() == missing.json()

    # Same guarantee one level down: KB listing under a foreign workspace.
    foreign_listing = client.get(
        f"/api/v1/workspaces/{workspace['id']}/knowledge-bases", headers=bearer(bob)
    )
    missing_listing = client.get(
        f"/api/v1/workspaces/{uuid.uuid4()}/knowledge-bases", headers=bearer(bob)
    )
    assert foreign_listing.status_code == 404
    assert foreign_listing.json() == missing_listing.json()


def test_cross_knowledge_base_access_is_404_without_existence_leak(
    client: TestClient, register_and_login: Register, bearer: Bearer
) -> None:
    alice = register_and_login("alice@example.com")
    bob = register_and_login("bob@example.com")
    workspace = create_workspace(client, bearer, alice, "acme")
    kb = create_knowledge_base(client, bearer, alice, workspace["id"], "Handbook")

    existing = client.get(f"/api/v1/knowledge-bases/{kb['id']}", headers=bearer(bob))
    missing = client.get(f"/api/v1/knowledge-bases/{uuid.uuid4()}", headers=bearer(bob))
    assert existing.status_code == 404
    assert missing.status_code == 404
    assert existing.json() == missing.json()


def test_non_member_cannot_create_knowledge_base_in_foreign_workspace(
    client: TestClient, register_and_login: Register, bearer: Bearer
) -> None:
    alice = register_and_login("alice@example.com")
    bob = register_and_login("bob@example.com")
    workspace = create_workspace(client, bearer, alice, "acme")

    response = client.post(
        f"/api/v1/workspaces/{workspace['id']}/knowledge-bases",
        json={"name": "Intruder KB"},
        headers=bearer(bob),
    )
    assert response.status_code == 404  # not even acknowledged to exist


def test_member_can_read_but_cannot_create_knowledge_base(
    client: TestClient, register_and_login: Register, bearer: Bearer
) -> None:
    alice = register_and_login("alice@example.com")
    bob = register_and_login("bob@example.com")
    workspace = create_workspace(client, bearer, alice, "acme")
    kb = create_knowledge_base(client, bearer, alice, workspace["id"], "Handbook")
    add_member(client, "bob@example.com", workspace["id"], MembershipRole.MEMBER)

    # Reads allowed for members.
    assert (
        client.get(f"/api/v1/workspaces/{workspace['id']}", headers=bearer(bob)).status_code
        == 200
    )
    assert (
        client.get(f"/api/v1/knowledge-bases/{kb['id']}", headers=bearer(bob)).status_code
        == 200
    )

    # Writes require admin — the caller can see the workspace, so 403 is safe.
    response = client.post(
        f"/api/v1/workspaces/{workspace['id']}/knowledge-bases",
        json={"name": "Member KB"},
        headers=bearer(bob),
    )
    assert response.status_code == 403


def test_admin_member_can_create_knowledge_base(
    client: TestClient, register_and_login: Register, bearer: Bearer
) -> None:
    alice = register_and_login("alice@example.com")
    carol = register_and_login("carol@example.com")
    workspace = create_workspace(client, bearer, alice, "acme")
    add_member(client, "carol@example.com", workspace["id"], MembershipRole.ADMIN)

    kb = create_knowledge_base(client, bearer, carol, workspace["id"], "Ops Runbooks")
    assert kb["name"] == "Ops Runbooks"


def test_duplicate_workspace_slug_conflicts(
    client: TestClient, register_and_login: Register, bearer: Bearer
) -> None:
    alice = register_and_login("alice@example.com")
    create_workspace(client, bearer, alice, "acme")
    response = client.post(
        "/api/v1/workspaces", json={"name": "Acme Again", "slug": "acme"}, headers=bearer(alice)
    )
    assert response.status_code == 409


def test_duplicate_knowledge_base_name_conflicts(
    client: TestClient, register_and_login: Register, bearer: Bearer
) -> None:
    alice = register_and_login("alice@example.com")
    workspace = create_workspace(client, bearer, alice, "acme")
    create_knowledge_base(client, bearer, alice, workspace["id"], "Handbook")
    response = client.post(
        f"/api/v1/workspaces/{workspace['id']}/knowledge-bases",
        json={"name": "Handbook"},
        headers=bearer(alice),
    )
    assert response.status_code == 409


def test_same_kb_name_allowed_in_different_workspaces(
    client: TestClient, register_and_login: Register, bearer: Bearer
) -> None:
    alice = register_and_login("alice@example.com")
    bob = register_and_login("bob@example.com")
    ws_a = create_workspace(client, bearer, alice, "acme")
    ws_b = create_workspace(client, bearer, bob, "globex")
    create_knowledge_base(client, bearer, alice, ws_a["id"], "Handbook")
    create_knowledge_base(client, bearer, bob, ws_b["id"], "Handbook")
