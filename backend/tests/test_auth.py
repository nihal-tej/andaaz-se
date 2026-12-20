from __future__ import annotations

from fastapi.testclient import TestClient

import api.app as app_mod
import api.auth_local as auth_mod
from agent.schema import FollowUpQuestion, Ingredient, Recipe


def _setup_isolated_dirs(tmp_path, monkeypatch):
    data_dir = tmp_path / "local_data"
    recipes_dir = data_dir / "recipes"
    audio_dir = data_dir / "audio"
    frames_dir = data_dir / "frames"
    for d in (recipes_dir, audio_dir, frames_dir):
        d.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(auth_mod, "DATA_DIR", data_dir)
    monkeypatch.setattr(auth_mod, "USERS_FILE", data_dir / "users.json")
    monkeypatch.setattr(auth_mod, "SESSIONS_FILE", data_dir / "sessions.json")

    monkeypatch.setattr(app_mod, "DATA_DIR", data_dir)
    monkeypatch.setattr(app_mod, "RECIPES_DIR", recipes_dir)
    monkeypatch.setattr(app_mod, "AUDIO_DIR", audio_dir)
    monkeypatch.setattr(app_mod, "FRAMES_DIR", frames_dir)
    app_mod._EPHEMERAL_RESULTS.clear()


def test_register_login_visibility_ownership_and_search(tmp_path, monkeypatch):
    _setup_isolated_dirs(tmp_path, monkeypatch)
    client = TestClient(app_mod.app)

    # Register Alice & Bob
    r_alice = client.post(
        "/api/auth/register",
        json={"username": "alice", "password": "secret", "displayName": "Alice Kitchen"},
    )
    assert r_alice.status_code == 200
    alice_headers = {"Authorization": f"Bearer {r_alice.json()['token']}"}

    r_bob = client.post(
        "/api/auth/register",
        json={"username": "bob", "password": "secret", "displayName": "Bob Chef"},
    )
    assert r_bob.status_code == 200
    bob_headers = {"Authorization": f"Bearer {r_bob.json()['token']}"}

    # Duplicate username rejected
    r_dup = client.post(
        "/api/auth/register",
        json={"username": "alice", "password": "other", "displayName": "Fake"},
    )
    assert r_dup.status_code == 400

    # Wrong password rejected
    r_bad = client.post("/api/auth/login", json={"username": "alice", "password": "wrong"})
    assert r_bad.status_code == 401

    # Create Alice's DRAFT/NEEDS_ANSWERS recipe & Bob's READY recipe matching "alice" in title
    alice_draft = Recipe(
        recipeId="rec-alice-1",
        status="NEEDS_ANSWERS",
        title="Masala Chai",
        audioKey="uploads/a.m4a",
        ownerUsername="alice",
        ownerName="Alice Kitchen",
        ingredients=[
            Ingredient(name="milk", quantity=None, heardAs="doodh", segmentId=0, start="1.0", state="UNCLEAR")
        ],
        questions=[
            FollowUpQuestion(id="q1", text="How much milk?", targetType="ingredient", targetIndex=0)
        ],
    )
    app_mod._save_recipe(alice_draft)

    alice_ready = Recipe(
        recipeId="rec-alice-2",
        status="READY",
        title="Dal Tadka",
        audioKey="uploads/a2.m4a",
        ownerUsername="alice",
        ownerName="Alice Kitchen",
        ingredients=[
            Ingredient(name="lentils", quantity="1 cup", heardAs="1 cup dal", segmentId=0, start="0.0", state="HEARD")
        ],
    )
    app_mod._save_recipe(alice_ready)

    bob_ready = Recipe(
        recipeId="rec-bob-1",
        status="READY",
        title="Alice Style Paneer",
        audioKey="uploads/b1.m4a",
        ownerUsername="bob",
        ownerName="Bob Chef",
        ingredients=[
            Ingredient(name="paneer", quantity="200 g", heardAs="200 g paneer", segmentId=0, start="0.0", state="HEARD")
        ],
    )
    app_mod._save_recipe(bob_ready)

    # Clear cookies so only explicit Bearer headers decide identity
    client.cookies.clear()

    # Alice sees both her own recipes (including NEEDS_ANSWERS) + Bob's READY recipe
    alice_list = client.get("/api/recipes", headers=alice_headers).json()
    assert {r["recipeId"] for r in alice_list} == {"rec-alice-1", "rec-alice-2", "rec-bob-1"}

    # Bob CANNOT see Alice's NEEDS_ANSWERS recipe in list or detail
    bob_list = client.get("/api/recipes", headers=bob_headers).json()
    assert {r["recipeId"] for r in bob_list} == {"rec-alice-2", "rec-bob-1"}
    assert client.get("/api/recipes/rec-alice-1", headers=bob_headers).status_code == 403

    # Bob CANNOT modify or delete Alice's recipes
    assert (
        client.post(
            "/api/recipes/rec-alice-1/answers",
            json={"questionId": "q1", "answer": "2 cups"},
            headers=bob_headers,
        ).status_code
        == 403
    )
    assert client.delete("/api/recipes/rec-alice-2", headers=bob_headers).status_code == 403

    # Search ranking: "alice" matches Bob's recipe TITLE (recipe match) FIRST,
    # then Alice's READY recipe by OWNER NAME (user match)
    search_res = client.get("/api/recipes?q=alice", headers=bob_headers).json()
    assert [r["recipeId"] for r in search_res] == ["rec-bob-1", "rec-alice-2"]
    assert search_res[0]["matchedBy"] == "recipe"
    assert search_res[1]["matchedBy"] == "user"

    # Owner filter: Bob filters only Alice's READY recipes
    owner_res = client.get("/api/recipes?owner=alice", headers=bob_headers).json()
    assert [r["recipeId"] for r in owner_res] == ["rec-alice-2"]

    # Alice answers her own question -> recipe becomes READY -> now visible to Bob!
    r_ans = client.post(
        "/api/recipes/rec-alice-1/answers",
        json={"questionId": "q1", "answer": "2 cups"},
        headers=alice_headers,
    )
    assert r_ans.status_code == 200
    assert r_ans.json()["status"] == "READY"
    assert client.get("/api/recipes/rec-alice-1", headers=bob_headers).status_code == 200

    # Bob CANNOT rename Alice's recipe; anonymous user gets 401
    assert (
        client.patch(
            "/api/recipes/rec-alice-1",
            json={"title": "Hacked Title"},
            headers=bob_headers,
        ).status_code
        == 403
    )
    assert (
        client.patch("/api/recipes/rec-alice-1", json={"title": "Anon Title"}).status_code
        == 401
    )

    # Empty title is rejected; Alice can rename her own recipe at any time (and curatedRecipe stays in sync)
    assert (
        client.patch(
            "/api/recipes/rec-alice-1",
            json={"title": "   "},
            headers=alice_headers,
        ).status_code
        == 400
    )
    r_rename = client.patch(
        "/api/recipes/rec-alice-1",
        json={"title": "Grandma's Ginger Masala Chai"},
        headers=alice_headers,
    )
    assert r_rename.status_code == 200
    renamed = r_rename.json()
    assert renamed["title"] == "Grandma's Ginger Masala Chai"
    if isinstance(renamed.get("curatedRecipe"), dict):
        assert renamed["curatedRecipe"]["title"] == "Grandma's Ginger Masala Chai"

    # Alice can delete her own recipe
    assert client.delete("/api/recipes/rec-alice-2", headers=alice_headers).status_code == 200

    # Anonymous user cannot create or modify recipes
    assert client.post("/api/recipes/rec-alice-1/answers", json={"questionId": "q1", "answer": "x"}).status_code == 401
