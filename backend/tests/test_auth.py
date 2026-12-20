from __future__ import annotations

import json
import types
from pathlib import Path
from typing import Any

import pytest
from botocore.exceptions import ClientError

import agent.handler as agent_handler
import api.app as app_mod
import api.auth_local as auth_mod
from agent.schema import FollowUpQuestion, Ingredient, Recipe


def _setup_isolated_auth_files(tmp_path, monkeypatch):
    data_dir = tmp_path / "local_data"
    recipes_dir = data_dir / "recipes"
    audio_dir = data_dir / "audio"
    frames_dir = data_dir / "frames"
    for d in (recipes_dir, audio_dir, frames_dir):
        d.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(auth_mod, "DATA_DIR", data_dir)
    monkeypatch.setattr(auth_mod, "USERS_FILE", data_dir / "users.json")
    monkeypatch.setattr(auth_mod, "SESSIONS_FILE", data_dir / "sessions.json")
    return data_dir, recipes_dir, audio_dir, frames_dir


def test_auth_local_register_login_sessions(tmp_path, monkeypatch):
    _setup_isolated_auth_files(tmp_path, monkeypatch)

    alice, tok_a = auth_mod.register_user("Alice", "secret12", "Alice Kitchen")
    assert alice == {"username": "alice", "displayName": "Alice Kitchen"}
    assert auth_mod.get_session_user(tok_a) == alice

    with pytest.raises(ValueError, match="already taken"):
        auth_mod.register_user("alice", "other123")

    with pytest.raises(ValueError, match="Invalid username"):
        auth_mod.authenticate_user("alice", "wrongpass")

    bob, _ = auth_mod.register_user("bob", "secret34", "Bob Chef")
    assert auth_mod.list_public_users() == [alice, bob]

    _, tok_a2 = auth_mod.authenticate_user("alice", "secret12")
    assert auth_mod.get_session_user(tok_a2) == alice
    auth_mod.logout_session(tok_a2)
    assert auth_mod.get_session_user(tok_a2) is None


def test_register_login_visibility_ownership_and_search(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    import api.local_app as local_mod

    data_dir, recipes_dir, audio_dir, frames_dir = _setup_isolated_auth_files(tmp_path, monkeypatch)
    monkeypatch.setattr(local_mod, "DATA_DIR", data_dir)
    monkeypatch.setattr(local_mod, "RECIPES_DIR", recipes_dir)
    monkeypatch.setattr(local_mod, "AUDIO_DIR", audio_dir)
    monkeypatch.setattr(local_mod, "FRAMES_DIR", frames_dir)
    local_mod._EPHEMERAL_RESULTS.clear()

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
    local_mod._save_recipe(alice_draft)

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
    local_mod._save_recipe(alice_ready)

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
    local_mod._save_recipe(bob_ready)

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


# ---------------------------------------------------------------------------
# AWS Mode A (API Lambda + Agent Lambda) auth, ownership, rename & expiry tests
# ---------------------------------------------------------------------------

class _FakeTable:
    def __init__(self, key_name: str):
        self.key_name = key_name
        self.name = f"fake-{key_name}"
        self.rows: dict[str, dict[str, Any]] = {}

    def get_item(self, Key: dict[str, Any]) -> dict[str, Any]:
        val = self.rows.get(Key[self.key_name])
        return {"Item": dict(val)} if val is not None else {}

    def put_item(self, Item: dict[str, Any], ConditionExpression: str | None = None) -> dict[str, Any]:
        k = Item[self.key_name]
        if ConditionExpression == f"attribute_not_exists({self.key_name})" and k in self.rows:
            raise ClientError(
                {"Error": {"Code": "ConditionalCheckFailedException", "Message": "Exists"}},
                "PutItem",
            )
        self.rows[k] = dict(Item)
        return {}

    def update_item(
        self,
        Key: dict[str, Any],
        UpdateExpression: str,
        ExpressionAttributeNames: dict[str, str],
        ExpressionAttributeValues: dict[str, Any],
    ) -> dict[str, Any]:
        row = self.rows[Key[self.key_name]]
        if ":st" in ExpressionAttributeValues:
            row["status"] = ExpressionAttributeValues[":st"]
        if ":ti" in ExpressionAttributeValues:
            row["title"] = ExpressionAttributeValues[":ti"]
        if ":ts" in ExpressionAttributeValues:
            row["updatedAt"] = ExpressionAttributeValues[":ts"]
        if ":lg" in ExpressionAttributeValues:
            row["language"] = ExpressionAttributeValues[":lg"]
        if ":ll" in ExpressionAttributeValues:
            row["languageLabel"] = ExpressionAttributeValues[":ll"]
        return {}

    def delete_item(self, Key: dict[str, Any]) -> dict[str, Any]:
        self.rows.pop(Key[self.key_name], None)
        return {}

    def scan(self, **_kwargs: Any) -> dict[str, Any]:
        return {"Items": [dict(v) for v in self.rows.values()]}


class _FakeS3:
    def __init__(self):
        self.objects: dict[str, bytes] = {}

    def generate_presigned_post(self, Bucket: str, Key: str, **_kwargs: Any) -> dict[str, Any]:
        return {"url": f"https://{Bucket}.s3.ap-south-1.amazonaws.com", "fields": {"key": Key}}

    def generate_presigned_url(self, _op: str, Params: dict[str, Any], **_kwargs: Any) -> str:
        return f"https://{Params['Bucket']}.s3.ap-south-1.amazonaws.com/{Params['Key']}?sig=fake"

    def head_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        if Key not in self.objects:
            raise ClientError({"Error": {"Code": "404", "Message": "Not Found"}}, "HeadObject")
        return {"ContentLength": len(self.objects[Key])}

    def get_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        if Key not in self.objects:
            raise ClientError({"Error": {"Code": "NoSuchKey", "Message": "Missing"}}, "GetObject")
        data = self.objects[Key]
        return {"Body": types.SimpleNamespace(read=lambda: data)}

    def put_object(self, Bucket: str, Key: str, Body: bytes, **_kwargs: Any) -> dict[str, Any]:
        self.objects[Key] = Body if isinstance(Body, (bytes, bytearray)) else bytes(Body)
        return {}

    def delete_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        self.objects.pop(Key, None)
        return {}


def _aws_event(
    method: str,
    path: str,
    *,
    body: dict[str, Any] | None = None,
    token: str | None = None,
    query: dict[str, str] | None = None,
) -> dict[str, Any]:
    headers = {"origin": "https://andaaz-se-lb7pve.amplify.app"}
    if token:
        headers["authorization"] = f"Bearer {token}"
    evt: dict[str, Any] = {
        "requestContext": {"http": {"method": method, "path": path}, "stage": "$default"},
        "headers": headers,
        "isBase64Encoded": False,
    }
    if query:
        evt["queryStringParameters"] = query
    if body is not None:
        evt["body"] = json.dumps(body)
    return evt


def test_aws_mode_auth_ownership_rename_telugu_and_s3_expiry(monkeypatch):
    recipes_tbl = _FakeTable("recipeId")
    users_tbl = _FakeTable("username")
    sessions_tbl = _FakeTable("token")
    fake_s3 = _FakeS3()
    invoked: list[dict[str, Any]] = []

    fake_lambda = types.SimpleNamespace(
        invoke=lambda FunctionName, InvocationType, Payload: invoked.append(
            json.loads(Payload.decode("utf-8"))
        )
    )

    monkeypatch.setenv("BUCKET_NAME", "andaaz-test-bucket")
    monkeypatch.setenv("AGENT_FUNCTION_NAME", "andaaz-test-agent")
    monkeypatch.setenv("ALLOWED_ORIGIN", "https://andaaz-se-lb7pve.amplify.app")
    monkeypatch.setenv("SARVAM_API_KEY", "dummy-key")

    monkeypatch.setattr(app_mod, "_get_table", lambda: recipes_tbl)
    monkeypatch.setattr(app_mod, "_get_users_table", lambda: users_tbl)
    monkeypatch.setattr(app_mod, "_get_sessions_table", lambda: sessions_tbl)
    monkeypatch.setattr(app_mod, "_get_s3", lambda: fake_s3)
    monkeypatch.setattr(app_mod, "_get_lambda", lambda: fake_lambda)

    monkeypatch.setattr(agent_handler, "_get_table", lambda *a: recipes_tbl)
    monkeypatch.setattr(agent_handler, "_get_s3", lambda: fake_s3)

    # Register Alice & Bob in Mode A DynamoDB tables
    reg_a = json.loads(
        app_mod.lambda_handler(
            _aws_event("POST", "/auth/register", body={"username": "alice", "password": "secret", "displayName": "Alice Kitchen"}),
            None,
        )["body"]
    )
    tok_a = reg_a["token"]

    reg_b = json.loads(
        app_mod.lambda_handler(
            _aws_event("POST", "/auth/register", body={"username": "bob", "password": "secret", "displayName": "Bob Chef"}),
            None,
        )["body"]
    )
    tok_b = reg_b["token"]

    # Anonymous upload is rejected (401)
    assert app_mod.lambda_handler(
        _aws_event("POST", "/recipes", body={"filename": "chai.mp4", "sizeBytes": 1200, "language": "te"}),
        None,
    )["statusCode"] == 401

    # Alice uploads Telugu video & triggers processing
    res_create = app_mod.lambda_handler(
        _aws_event("POST", "/recipes", body={"filename": "chai.mp4", "sizeBytes": 1200, "language": "te"}, token=tok_a),
        None,
    )
    assert res_create["statusCode"] == 201
    created = json.loads(res_create["body"])
    rid = created["recipeId"]
    assert created["audioKey"] == f"uploads/{rid}.mp4"
    fake_s3.objects[created["audioKey"]] = b"fake-video-bytes"

    res_proc = app_mod.lambda_handler(
        _aws_event("POST", f"/recipes/{rid}/process", body={"language": "te"}, token=tok_a),
        None,
    )
    assert res_proc["statusCode"] == 202
    assert len(invoked) == 1

    # Run AgentFunction handler with mocked STT & extraction to verify ownerUsername is preserved
    monkeypatch.setattr(
        agent_handler,
        "_transcribe_audio_cloud",
        lambda **kwargs: (
            {
                "results": {
                    "transcripts": [{"transcript": "boil milk and add tea leaves in pot"}],
                    "audio_segments": [
                        {"id": 0, "start_time": "0.0", "end_time": "2.0", "transcript": "boil milk", "items": [0, 1]},
                    ],
                    "items": [
                        {"start_time": "0.0", "end_time": "0.9", "alternatives": [{"confidence": "0.95", "content": "boil"}], "type": "pronunciation"},
                        {"start_time": "1.0", "end_time": "2.0", "alternatives": [{"confidence": "0.95", "content": "milk"}], "type": "pronunciation"},
                    ],
                }
            },
            "te",
            2.0,
            "sarvam",
        ),
    )
    monkeypatch.setattr(
        agent_handler,
        "extract_and_verify",
        lambda *a, **kw: types.SimpleNamespace(
            recipe=Recipe(
                recipeId=rid,
                status="NEEDS_ANSWERS",
                title="Telugu Chai",
                audioKey=created["audioKey"],
                ingredients=[Ingredient(name="milk", quantity=None, heardAs="milk", segmentId=0, start="1.0", state="UNCLEAR")],
                questions=[FollowUpQuestion(id="q1", text="How much milk?", targetType="ingredient", targetIndex=0)],
            )
        ),
    )
    monkeypatch.setattr(agent_handler, "run_support_judge", lambda r, **kw: (r, 0))
    monkeypatch.setattr(agent_handler, "filter_relevant_questions", lambda r, **kw: (r, []))

    agent_out = agent_handler.lambda_handler(invoked[0], None)
    assert agent_out["status"] == "NEEDS_ANSWERS"

    # Bob cannot see Alice's NEEDS_ANSWERS recipe in GET /recipes or GET /recipes/{id}
    assert app_mod.lambda_handler(_aws_event("GET", f"/recipes/{rid}", token=tok_b), None)["statusCode"] == 403
    assert json.loads(app_mod.lambda_handler(_aws_event("GET", "/recipes", token=tok_b), None)["body"]) == []

    # Alice answers question (no Bedrock needed here by monkeypatching _build_curated_recipe deterministic)
    monkeypatch.setattr(
        app_mod,
        "_build_curated_recipe",
        lambda rec, use_llm=False: agent_handler.generate_curated_recipe(rec, use_llm=False),
    )
    ans_res = app_mod.lambda_handler(
        _aws_event("POST", f"/recipes/{rid}/answers", body={"questionId": "q1", "answer": "2 cups"}, token=tok_a),
        None,
    )
    assert ans_res["statusCode"] == 200
    ans_body = json.loads(ans_res["body"])
    assert ans_body["status"] == "READY"
    assert ans_body["ownerUsername"] == "alice"
    assert ans_body["hasAudio"] is True
    assert ans_body["mediaType"] == "video"

    # Now Bob sees Alice's READY recipe via cook search "alice"
    bob_search = json.loads(
        app_mod.lambda_handler(_aws_event("GET", "/recipes", query={"q": "alice"}, token=tok_b), None)["body"]
    )
    assert len(bob_search) == 1
    assert bob_search[0]["matchedBy"] == "user"

    # Rename works for Alice and syncs curatedRecipe.title
    ren = json.loads(
        app_mod.lambda_handler(_aws_event("PATCH", f"/recipes/{rid}", body={"title": "Irani Telugu Chai"}, token=tok_a), None)["body"]
    )
    assert ren["title"] == "Irani Telugu Chai"
    assert ren["curatedRecipe"]["title"] == "Irani Telugu Chai"

    # Simulate S3 7-day lifecycle auto-deletion of the video object -> recipe still loads with mediaExpired=True
    fake_s3.objects.pop(created["audioKey"], None)
    after_exp = json.loads(app_mod.lambda_handler(_aws_event("GET", f"/recipes/{rid}", token=tok_a), None)["body"])
    assert after_exp["hasAudio"] is False
    assert after_exp["mediaExpired"] is True
    assert after_exp["title"] == "Irani Telugu Chai"


def test_aws_mode_youtube_link_queues_downloads_to_s3_and_preserves_metadata(monkeypatch, tmp_path):
    recipes_tbl = _FakeTable("recipeId")
    users_tbl = _FakeTable("username")
    sessions_tbl = _FakeTable("token")
    fake_s3 = _FakeS3()
    invoked: list[dict[str, Any]] = []

    fake_lambda = types.SimpleNamespace(
        invoke=lambda FunctionName, InvocationType, Payload: invoked.append(
            json.loads(Payload.decode("utf-8"))
        )
    )

    monkeypatch.setenv("BUCKET_NAME", "andaaz-test-bucket")
    monkeypatch.setenv("AGENT_FUNCTION_NAME", "andaaz-test-agent")
    monkeypatch.setenv("ALLOWED_ORIGIN", "https://andaaz-se-lb7pve.amplify.app")
    monkeypatch.setenv("SARVAM_API_KEY", "dummy-key")

    monkeypatch.setattr(app_mod, "_get_table", lambda: recipes_tbl)
    monkeypatch.setattr(app_mod, "_get_users_table", lambda: users_tbl)
    monkeypatch.setattr(app_mod, "_get_sessions_table", lambda: sessions_tbl)
    monkeypatch.setattr(app_mod, "_get_s3", lambda: fake_s3)
    monkeypatch.setattr(app_mod, "_get_lambda", lambda: fake_lambda)

    monkeypatch.setattr(agent_handler, "_get_table", lambda *a: recipes_tbl)
    monkeypatch.setattr(agent_handler, "_get_s3", lambda: fake_s3)

    reg = json.loads(
        app_mod.lambda_handler(
            _aws_event("POST", "/auth/register", body={"username": "chef", "password": "secret", "displayName": "Chef"}),
            None,
        )["body"]
    )
    tok = reg["token"]

    # Invalid URL rejected cleanly
    bad_yt = app_mod.lambda_handler(
        _aws_event("POST", "/recipes", body={"youtubeUrl": "https://example.com/video", "language": "en"}, token=tok),
        None,
    )
    assert bad_yt["statusCode"] == 400

    # Valid YouTube link queues AgentFunction immediately
    res_yt = app_mod.lambda_handler(
        _aws_event("POST", "/recipes", body={"youtubeUrl": "https://www.youtube.com/watch?v=dQw4w9WgXcQ", "language": "en"}, token=tok),
        None,
    )
    assert res_yt["statusCode"] == 202
    yt_body = json.loads(res_yt["body"])
    rid = yt_body["recipeId"]
    assert yt_body["youtubeUrl"] == "https://youtu.be/dQw4w9WgXcQ"
    assert len(invoked) == 1
    assert invoked[0]["youtubeUrl"] == "https://youtu.be/dQw4w9WgXcQ"

    # Mock AgentFunction downloading YouTube video -> S3 upload -> STT -> extraction -> READY
    def _fake_download(url, out_dir, rec_id, **_kwargs):
        out_file = Path(out_dir) / f"{rec_id}.mp4"
        out_file.write_bytes(b"fake-yt-mp4")
        return out_file, "Grandma Crispy Dosa", "https://youtu.be/dQw4w9WgXcQ"

    monkeypatch.setattr(agent_handler, "download_youtube_media", _fake_download)
    monkeypatch.setattr(
        agent_handler,
        "_transcribe_audio_cloud",
        lambda **kwargs: (
            {
                "results": {
                    "transcripts": [{"transcript": "spread one ladle batter on hot pan"}],
                    "audio_segments": [
                        {"id": 0, "start_time": "0.0", "end_time": "3.0", "transcript": "spread one ladle batter on hot pan", "items": [0, 1]},
                    ],
                    "items": [
                        {"start_time": "0.0", "end_time": "1.0", "alternatives": [{"confidence": "0.95", "content": "one"}], "type": "pronunciation"},
                        {"start_time": "1.1", "end_time": "2.0", "alternatives": [{"confidence": "0.95", "content": "ladle"}], "type": "pronunciation"},
                    ],
                }
            },
            "en",
            3.0,
            "sarvam",
        ),
    )
    monkeypatch.setattr(
        agent_handler,
        "extract_and_verify",
        lambda *a, **kw: types.SimpleNamespace(
            recipe=Recipe(
                recipeId=rid,
                status="READY",
                title="Crispy Dosa",
                audioKey=f"uploads/{rid}.mp4",
                ingredients=[Ingredient(name="batter", quantity="1 ladle", heardAs="one ladle batter", segmentId=0, start="0.0", state="HEARD")],
            )
        ),
    )
    monkeypatch.setattr(agent_handler, "run_support_judge", lambda r, **kw: (r, 0))
    monkeypatch.setattr(agent_handler, "filter_relevant_questions", lambda r, **kw: (r, []))
    monkeypatch.setattr(
        agent_handler,
        "_build_curated_recipe",
        lambda rec, **kw: agent_handler.generate_curated_recipe(rec, use_llm=False),
    )

    out = agent_handler.lambda_handler(invoked[0], None)
    assert out["status"] == "READY"
    assert fake_s3.objects[f"uploads/{rid}.mp4"] == b"fake-yt-mp4"

    fetched = json.loads(
        app_mod.lambda_handler(_aws_event("GET", f"/recipes/{rid}", token=tok), None)["body"]
    )
    assert fetched["youtubeUrl"] == "https://youtu.be/dQw4w9WgXcQ"
    assert fetched["sourceTitle"] == "Grandma Crispy Dosa"
    assert fetched["hasAudio"] is True
    assert fetched["mediaType"] == "video"
    assert fetched["ownerUsername"] == "chef"


def test_template_s3_lifecycle_deletes_uploaded_media_after_7_days():
    tpl_path = Path(__file__).resolve().parents[1] / "template.yaml"
    tpl_text = tpl_path.read_text(encoding="utf-8")
    assert "Prefix: uploads/" in tpl_text
    assert "Prefix: transcripts/" in tpl_text
    assert "ExpirationInDays: 7" in tpl_text
    assert "s3:PutObject" in tpl_text
    req_text = (Path(__file__).resolve().parents[1] / "requirements.txt").read_text(encoding="utf-8")
    assert "yt-dlp" in req_text
