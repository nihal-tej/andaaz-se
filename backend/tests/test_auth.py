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


def test_template_s3_lifecycle_deletes_uploaded_media_after_7_days():
    tpl_path = Path(__file__).resolve().parents[1] / "template.yaml"
    tpl_text = tpl_path.read_text(encoding="utf-8")
    assert "Prefix: uploads/" in tpl_text
    assert "Prefix: transcripts/" in tpl_text
    assert "Prefix: frames/" in tpl_text
    assert "VisionModelId" in tpl_text
    assert "ExpirationInDays: 7" in tpl_text
    assert "s3:PutObject" in tpl_text
    assert "YtCookiesS3Key" not in tpl_text
    assert "YtProxy" not in tpl_text
    req_text = (Path(__file__).resolve().parents[1] / "requirements.txt").read_text(encoding="utf-8")
    assert "yt-dlp" not in req_text


def test_aws_mode_retry_and_clear_failed_recipes(monkeypatch):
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
    monkeypatch.setattr(app_mod, "_get_table", lambda: recipes_tbl)
    monkeypatch.setattr(app_mod, "_get_users_table", lambda: users_tbl)
    monkeypatch.setattr(app_mod, "_get_sessions_table", lambda: sessions_tbl)
    monkeypatch.setattr(app_mod, "_get_s3", lambda: fake_s3)
    monkeypatch.setattr(app_mod, "_get_lambda", lambda: fake_lambda)

    tok_a = json.loads(
        app_mod.lambda_handler(
            _aws_event("POST", "/auth/register", body={"username": "alice", "password": "secret", "displayName": "Alice"}),
            None,
        )["body"]
    )["token"]
    tok_b = json.loads(
        app_mod.lambda_handler(
            _aws_event("POST", "/auth/register", body={"username": "bob", "password": "secret", "displayName": "Bob"}),
            None,
        )["body"]
    )["token"]

    rid_retry_ok = "a" * 32
    rid_audio_fail = "b" * 32
    rid_ready = "c" * 32
    rid_bob_fail = "d" * 32

    recipes_tbl.rows[rid_retry_ok] = Recipe(
        recipeId=rid_retry_ok,
        status="FAILED",
        title="Processing failed",
        audioKey=f"uploads/{rid_retry_ok}.mp4",
        ownerUsername="alice",
        ownerName="Alice",
        errorMessage="Transient STT timeout",
    ).to_dynamodb_item()
    fake_s3.objects[f"uploads/{rid_retry_ok}.mp4"] = b"video-bytes"

    recipes_tbl.rows[rid_audio_fail] = Recipe(
        recipeId=rid_audio_fail,
        status="FAILED",
        title="Processing failed",
        audioKey=f"uploads/{rid_audio_fail}.m4a",
        ownerUsername="alice",
        ownerName="Alice",
        errorMessage="Temporary error",
    ).to_dynamodb_item()
    recipes_tbl.rows[rid_ready] = Recipe(
        recipeId=rid_ready,
        status="READY",
        title="Masala Chai",
        audioKey=f"uploads/{rid_ready}.m4a",
        ownerUsername="alice",
        ownerName="Alice",
    ).to_dynamodb_item()
    recipes_tbl.rows[rid_bob_fail] = Recipe(
        recipeId=rid_bob_fail,
        status="FAILED",
        title="Processing failed",
        audioKey=f"uploads/{rid_bob_fail}.mp4",
        ownerUsername="bob",
        ownerName="Bob",
    ).to_dynamodb_item()

    # Non-owner cannot retry
    assert app_mod.lambda_handler(
        _aws_event("POST", f"/recipes/{rid_retry_ok}/retry", token=tok_b), None
    )["statusCode"] == 403
    # READY recipe cannot be retried
    assert app_mod.lambda_handler(
        _aws_event("POST", f"/recipes/{rid_ready}/retry", token=tok_a), None
    )["statusCode"] == 400
    # Missing S3 object cannot be retried
    assert app_mod.lambda_handler(
        _aws_event("POST", f"/recipes/{rid_audio_fail}/retry", token=tok_a), None
    )["statusCode"] == 400

    # Owner retries failed recipe with existing S3 media -> 202 TRANSCRIBING
    res_retry = app_mod.lambda_handler(
        _aws_event("POST", f"/recipes/{rid_retry_ok}/retry", token=tok_a), None
    )
    assert res_retry["statusCode"] == 202
    assert json.loads(res_retry["body"])["status"] == "TRANSCRIBING"
    assert invoked[-1]["audioKey"] == f"uploads/{rid_retry_ok}.mp4"

    # Owner clears failed recipes -> only Alice's remaining FAILED item is deleted
    res_clear = app_mod.lambda_handler(
        _aws_event("DELETE", "/recipes/failed", token=tok_a), None
    )
    assert res_clear["statusCode"] == 200
    clear_body = json.loads(res_clear["body"])
    assert clear_body["deletedCount"] == 1
    assert clear_body["deletedIds"] == [rid_audio_fail]
    assert rid_ready in recipes_tbl.rows
    assert rid_bob_fail in recipes_tbl.rows
    assert rid_retry_ok in recipes_tbl.rows

    tpl_text = (Path(__file__).resolve().parents[1] / "template.yaml").read_text(encoding="utf-8")
    assert "Path: /recipes/failed" in tpl_text
    assert "Path: /recipes/{id}/retry" in tpl_text


def test_local_mode_retry_and_clear_failed_recipes(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    import api.local_app as local_mod

    data_dir, recipes_dir, audio_dir, frames_dir = _setup_isolated_auth_files(tmp_path, monkeypatch)
    monkeypatch.setattr(local_mod, "DATA_DIR", data_dir)
    monkeypatch.setattr(local_mod, "RECIPES_DIR", recipes_dir)
    monkeypatch.setattr(local_mod, "AUDIO_DIR", audio_dir)
    monkeypatch.setattr(local_mod, "FRAMES_DIR", frames_dir)
    local_mod._EPHEMERAL_RESULTS.clear()

    queued: list[tuple[Any, ...]] = []
    monkeypatch.setattr(local_mod, "_run_pipeline_sync", lambda *args: queued.append(args))

    client = TestClient(app_mod.app)
    client.cookies.clear()
    tok_a = client.post("/api/auth/register", json={"username": "alice", "password": "secret", "displayName": "Alice"}).json()["token"]
    tok_b = client.post("/api/auth/register", json={"username": "bob", "password": "secret", "displayName": "Bob"}).json()["token"]
    client.cookies.clear()

    (audio_dir / "loc-audio-fail.mp4").write_bytes(b"fake-mp4")
    local_mod._save_recipe(
        Recipe(
            recipeId="loc-audio-fail",
            status="FAILED",
            title="Processing failed",
            audioKey="uploads/loc-audio-fail.mp4",
            ownerUsername="alice",
            ownerName="Alice",
        )
    )
    local_mod._save_recipe(
        Recipe(
            recipeId="loc-other-fail",
            status="FAILED",
            title="Processing failed",
            audioKey="uploads/loc-other-fail.mp4",
            ownerUsername="alice",
            ownerName="Alice",
        )
    )
    local_mod._save_recipe(
        Recipe(
            recipeId="loc-bob-fail",
            status="FAILED",
            title="Processing failed",
            audioKey="uploads/loc-bob-fail.mp4",
            ownerUsername="bob",
            ownerName="Bob",
        )
    )

    assert client.post("/api/recipes/loc-audio-fail/retry", headers={"Authorization": f"Bearer {tok_b}"}).status_code == 403
    r_retry = client.post("/api/recipes/loc-audio-fail/retry", headers={"Authorization": f"Bearer {tok_a}"})
    assert r_retry.status_code == 200
    assert r_retry.json()["status"] == "TRANSCRIBING"
    assert len(queued) == 1 and queued[0][0] == "loc-audio-fail"

    r_clear = client.delete("/api/recipes/failed", headers={"Authorization": f"Bearer {tok_a}"})
    assert r_clear.status_code == 200
    assert r_clear.json()["deletedIds"] == ["loc-other-fail"]
    assert client.get("/api/recipes/loc-bob-fail", headers={"Authorization": f"Bearer {tok_b}"}).status_code == 200


def test_blocked_items_kept_in_storage_but_hidden_from_api(monkeypatch):
    from agent.schema import BlockedItem

    recipes_tbl = _FakeTable("recipeId")
    users_tbl = _FakeTable("username")
    sessions_tbl = _FakeTable("token")
    fake_s3 = _FakeS3()

    monkeypatch.setenv("BUCKET_NAME", "andaaz-test-bucket")
    monkeypatch.setattr(app_mod, "_get_table", lambda: recipes_tbl)
    monkeypatch.setattr(app_mod, "_get_users_table", lambda: users_tbl)
    monkeypatch.setattr(app_mod, "_get_sessions_table", lambda: sessions_tbl)
    monkeypatch.setattr(app_mod, "_get_s3", lambda: fake_s3)

    tok_a = json.loads(
        app_mod.lambda_handler(
            _aws_event("POST", "/auth/register", body={"username": "alice", "password": "secret", "displayName": "Alice"}),
            None,
        )["body"]
    )["token"]

    rid = "e" * 32
    recipes_tbl.rows[rid] = Recipe(
        recipeId=rid,
        status="READY",
        title="Dal Tadka",
        audioKey=f"uploads/{rid}.m4a",
        ownerUsername="alice",
        ownerName="Alice",
        blocked=[
            BlockedItem(
                itemType="ingredient",
                name="ghee",
                quote="घी",
                reason="quote 'घी' not found in segment 3",
            )
        ],
    ).to_dynamodb_item()

    res = app_mod.lambda_handler(_aws_event("GET", f"/recipes/{rid}", token=tok_a), None)
    assert res["statusCode"] == 200
    payload = json.loads(res["body"])
    assert "blocked" not in payload
    # Storage record retains blocked items intact
    assert len(recipes_tbl.rows[rid]["blocked"]) == 1
    assert recipes_tbl.rows[rid]["blocked"][0]["name"] == "ghee"

    root = Path(__file__).resolve().parents[2]
    for name in ("index.html", "app.js", "styles.css"):
        assert "blocked" not in (root / "frontend" / name).read_text(encoding="utf-8").lower()


def test_aws_mode_video_vision_thumbnails_presigned_urls_and_guard2_mismatch(monkeypatch):
    from agent.schema import Step, VisualEvidence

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

    tok_a = json.loads(
        app_mod.lambda_handler(
            _aws_event("POST", "/auth/register", body={"username": "alice", "password": "secret", "displayName": "Alice"}),
            None,
        )["body"]
    )["token"]

    # 1) Create video recipe -> receives presigned frame upload info
    res_create = app_mod.lambda_handler(
        _aws_event("POST", "/recipes", body={"filename": "halwa.mp4", "sizeBytes": 2048, "language": "en", "hasVideo": True}, token=tok_a),
        None,
    )
    assert res_create["statusCode"] == 201
    created = json.loads(res_create["body"])
    rid = created["recipeId"]
    assert created["frameUploadUrl"] == "https://andaaz-test-bucket.s3.ap-south-1.amazonaws.com"
    assert created["frameKeyPrefix"] == f"frames/{rid}/"

    frame_1 = f"frames/{rid}/frame_500.jpg"
    frame_2 = f"frames/{rid}/frame_4500.jpg"
    fake_s3.objects[created["audioKey"]] = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42vide"
    fake_s3.objects[frame_1] = b"jpeg-1"
    fake_s3.objects[frame_2] = b"jpeg-2"

    # 2) Trigger process with frameKeys -> passed to AgentFunction
    res_proc = app_mod.lambda_handler(
        _aws_event(
            "POST",
            f"/recipes/{rid}/process",
            body={"language": "en", "hasVideo": True, "frameKeys": [frame_1, frame_2, "frames/evil/hack.jpg"]},
            token=tok_a,
        ),
        None,
    )
    assert res_proc["statusCode"] == 202
    assert invoked[0]["hasVideo"] is True
    assert invoked[0]["frameKeys"] == [frame_1, frame_2]

    monkeypatch.setattr(
        agent_handler,
        "_transcribe_audio_cloud",
        lambda **kwargs: (
            {
                "results": {
                    "transcripts": [{"transcript": "heat two tablespoons ghee and roast carrots in pan"}],
                    "audio_segments": [
                        {"id": 0, "start_time": "0.0", "end_time": "4.0", "transcript": "heat two tablespoons ghee", "items": [0, 1]},
                        {"id": 1, "start_time": "4.0", "end_time": "8.0", "transcript": "roast carrots in pan", "items": [2, 3]},
                    ],
                    "items": [
                        {"start_time": "0.0", "end_time": "1.0", "alternatives": [{"confidence": "0.95", "content": "two"}], "type": "pronunciation"},
                        {"start_time": "1.1", "end_time": "2.0", "alternatives": [{"confidence": "0.95", "content": "ghee"}], "type": "pronunciation"},
                        {"start_time": "4.1", "end_time": "5.0", "alternatives": [{"confidence": "0.95", "content": "roast"}], "type": "pronunciation"},
                        {"start_time": "5.1", "end_time": "6.0", "alternatives": [{"confidence": "0.95", "content": "carrots"}], "type": "pronunciation"},
                    ],
                }
            },
            "en",
            8.0,
            "sarvam",
        ),
    )

    def _fake_vision(transcribe_data, **kwargs):
        transcribe_data["results"]["audio_segments"][0]["visual_note"] = "gesture: pouring ghee; seen: steel pan"
        return {
            0: VisualEvidence(frameTime="0.50", gesture="pouring ghee", observation="steel pan", frameUrl=frame_1),
            1: VisualEvidence(frameTime="4.50", gesture="stirring with spatula", observation="grated carrots", frameUrl=frame_2),
        }, True

    monkeypatch.setattr(agent_handler, "analyze_video_bedrock", _fake_vision)
    monkeypatch.setattr(
        agent_handler,
        "extract_and_verify",
        lambda t_data, **kw: types.SimpleNamespace(
            recipe=Recipe(
                recipeId=rid,
                status="READY",
                title="Gajar Halwa",
                audioKey=created["audioKey"],
                ingredients=[Ingredient(name="ghee", quantity="2 tbsp", heardAs="two tablespoons ghee", segmentId=0, start="0.0", state="HEARD")],
                steps=[Step(text="Roast carrots in pan.", quote="roast carrots in pan", segmentId=1, start="4.0", state="HEARD")],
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

    # List endpoint exposes presigned thumbnailUrl; detail exposes presigned frameUrl
    listed = json.loads(app_mod.lambda_handler(_aws_event("GET", "/recipes", token=tok_a), None)["body"])
    assert len(listed) == 1
    assert listed[0]["thumbnailUrl"].startswith(f"https://andaaz-test-bucket.s3.ap-south-1.amazonaws.com/{frame_1}")

    detail = json.loads(app_mod.lambda_handler(_aws_event("GET", f"/recipes/{rid}", token=tok_a), None)["body"])
    assert detail["ingredients"][0]["visualEvidence"]["gesture"] == "pouring ghee"
    assert detail["ingredients"][0]["visualEvidence"]["frameUrl"].startswith(f"https://andaaz-test-bucket.s3.ap-south-1.amazonaws.com/{frame_1}")
    assert detail["steps"][0]["visualEvidence"]["frameUrl"].startswith(f"https://andaaz-test-bucket.s3.ap-south-1.amazonaws.com/{frame_2}")

    # Delete removes media AND frame keys from S3
    assert app_mod.lambda_handler(_aws_event("DELETE", f"/recipes/{rid}", token=tok_a), None)["statusCode"] == 200
    assert frame_1 not in fake_s3.objects
    assert frame_2 not in fake_s3.objects

    # 3) Guard 2 audio/video mismatch rejects & cleans up frames
    rid2 = "f" * 32
    audio_key2 = f"uploads/{rid2}.mp4"
    frame_bad = f"frames/{rid2}/frame_500.jpg"
    fake_s3.objects[audio_key2] = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42vide"
    fake_s3.objects[frame_bad] = b"jpeg-bad"
    recipes_tbl.rows[rid2] = Recipe(
        recipeId=rid2,
        status="TRANSCRIBING",
        title="Transcribing audio...",
        audioKey=audio_key2,
        ownerUsername="alice",
        ownerName="Alice",
    ).to_dynamodb_item()
    recipes_tbl.rows[rid2]["hasVideo"] = True
    recipes_tbl.rows[rid2]["frameKeys"] = [frame_bad]

    monkeypatch.setattr(
        agent_handler,
        "analyze_video_bedrock",
        lambda *a, **kw: ({0: VisualEvidence(frameTime="0.50", observation="street traffic", frameUrl=frame_bad)}, False),
    )
    mismatch_out = agent_handler.lambda_handler(
        {"recipeId": rid2, "audioKey": audio_key2, "language": "en", "hasVideo": True, "frameKeys": [frame_bad]},
        None,
    )
    assert mismatch_out["status"] == "FAILED"
    assert mismatch_out["notRecipe"] is True
    assert "mismatch" in recipes_tbl.rows[rid2]["errorMessage"].lower()
    assert frame_bad not in fake_s3.objects
