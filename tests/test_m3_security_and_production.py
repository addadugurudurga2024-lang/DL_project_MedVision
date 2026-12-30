"""
MedVision AI — M3 Security, Auth, Ownership, Rate Limiting & Production Readiness Test Suite
Location: tests/test_m3_security_and_production.py
"""

from datetime import datetime, timedelta, timezone
import io
import json
from pathlib import Path
import unittest

import numpy as np
import pymongo
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError

from backend.app.core.config import PROJECT_ROOT, Settings
from backend.app.main import create_app
from backend.app.services.auth_service import (
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)
from backend.app.utils.errors import AuthenticationError

STRONG_SECRET = "M3_Verified_Test_Secret_Key_With_64_Chars_Entropy_0123456789abcdef"


def _create_synthetic_png() -> bytes:
    rng = np.random.default_rng(99)
    arr = rng.normal(128, 32, (128, 128)).clip(0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG")
    return buf.getvalue()


class TestM3SecurityUnitAndConfig(unittest.TestCase):
    def test_01_production_config_validation_fails_closed(self):
        # Missing AUTH_REQUIRED defaults to fail-closed True globally (R3)
        default_dev = Settings(_env_file=None)
        self.assertTrue(default_dev.auth_required)

        # Development can opt out explicitly for local solo testing
        explicit_dev = Settings(_env_file=None, environment="development", auth_required=False)
        self.assertFalse(explicit_dev.auth_required)

        # Reject auth_required=False in production and staging
        for env_name in ("production", "staging"):
            with self.assertRaises(ValidationError):
                Settings(
                    _env_file=None,
                    environment=env_name,
                    auth_required=False,
                    jwt_secret_key=STRONG_SECRET,
                )

        # Reject missing, short, placeholder, or dev-only JWT secrets in production
        for bad_secret in (
            "",
            "short",
            "dev-only-insecure-change-in-production-medvision-key",
            "REPLACE_WITH_32_PLUS_CHAR_RANDOM_SECRET_BEFORE_RUNNING",
        ):
            with self.assertRaises(ValidationError):
                Settings(
                    _env_file=None,
                    environment="production",
                    auth_required=True,
                    jwt_secret_key=bad_secret,
                )

        # Reject disabled rate limiter in production
        with self.assertRaises(ValidationError):
            Settings(
                _env_file=None,
                environment="production",
                auth_required=True,
                jwt_secret_key=STRONG_SECRET,
                rate_limit_enabled=False,
            )

        # Reject wildcard CORS
        with self.assertRaises(ValidationError):
            Settings(
                _env_file=None,
                environment="production",
                auth_required=True,
                jwt_secret_key=STRONG_SECRET,
                cors_origins="*",
            )

        # Valid hardened production config succeeds
        ok = Settings(
            _env_file=None,
            environment="production",
            auth_required=True,
            jwt_secret_key=STRONG_SECRET,
            cors_origins="https://medvision.example.org",
            enable_hsts=True,
        )
        self.assertTrue(ok.auth_required)
        self.assertTrue(ok.enable_hsts)

    def test_02_scrypt_hashing_and_jwt_tamper_resistance(self):
        pw = "StrongMedicalResearchPW!2026"
        h1 = hash_password(pw)
        h2 = hash_password(pw)
        self.assertTrue(h1.startswith("scrypt$16384$8$1$"))
        self.assertNotEqual(h1, h2)
        self.assertNotIn(pw, h1)
        self.assertTrue(verify_password(pw, h1))
        self.assertFalse(verify_password("wrong-password", h1))

        tok, ttl = create_access_token(
            user_id="usr_test123",
            username="researcher",
            role="researcher",
            secret_key=STRONG_SECRET,
            expire_minutes=15,
        )
        self.assertEqual(ttl, 900)
        claims = decode_access_token(tok, STRONG_SECRET)
        self.assertEqual(claims["sub"], "usr_test123")

        # Tamper signature
        parts = tok.split(".")
        tampered = f"{parts[0]}.{parts[1]}.tamperedsig"
        with self.assertRaises(AuthenticationError):
            decode_access_token(tampered, STRONG_SECRET)

        # Wrong secret
        with self.assertRaises(AuthenticationError):
            decode_access_token(tok, "different_secret_key_with_enough_characters_12345")

        # Malformed token
        with self.assertRaises(AuthenticationError):
            decode_access_token("not.a.valid.jwt.token", STRONG_SECRET)

    def test_03_trusted_proxy_ip_resolution_blocks_xff_spoofing(self):
        from starlette.requests import Request
        from backend.app.core.security_middleware import _resolve_client_ip

        def _make_req(headers):
            raw_headers = [(k.lower().encode("ascii"), v.encode("ascii")) for k, v in headers.items()]
            scope = {
                "type": "http",
                "method": "GET",
                "path": "/api/v1/analyze",
                "headers": raw_headers,
                "client": ("172.18.0.5", 44321),
            }
            return Request(scope)

        # Without trusted proxy mode, ignore caller proxy headers completely
        req_spoof = _make_req({"X-Real-IP": "1.2.3.4", "X-Forwarded-For": "9.9.9.9"})
        self.assertEqual(_resolve_client_ip(req_spoof, trust_proxy_headers=False), "172.18.0.5")

        # Behind Nginx proxy, X-Real-IP ($remote_addr) overrides spoofed leftmost XFF
        req_nginx = _make_req({"X-Real-IP": "198.51.100.42", "X-Forwarded-For": "8.8.8.8, 198.51.100.42"})
        self.assertEqual(_resolve_client_ip(req_nginx, trust_proxy_headers=True), "198.51.100.42")

        # Without X-Real-IP, take rightmost proxy-appended hop instead of leftmost client-supplied hop
        req_xff_only = _make_req({"X-Forwarded-For": "203.0.113.1, 198.51.100.77"})
        self.assertEqual(_resolve_client_ip(req_xff_only, trust_proxy_headers=True), "198.51.100.77")


class TestM3SecuredAPIAndOwnership(unittest.TestCase):
    TEST_DB = "medvision_ai_m3_sec_test"

    @classmethod
    def setUpClass(cls):
        sync = pymongo.MongoClient("mongodb://127.0.0.1:27017", serverSelectionTimeoutMS=2000)
        sync.server_info()
        sync.drop_database(cls.TEST_DB)
        sync.close()

        cls.settings = Settings(
            environment="production",
            auth_required=True,
            jwt_secret_key=STRONG_SECRET,
            enable_hsts=True,
            cors_origins="http://localhost:8080",
            mongodb_uri="mongodb://127.0.0.1:27017",
            mongodb_database=cls.TEST_DB,
            mongodb_collection_history="analysis_history_sec",
            mongodb_collection_users="users_sec",
            rate_limit_enabled=True,
            rate_limit_inference_per_minute=20,
            rate_limit_auth_per_minute=30,
            rate_limit_default_per_minute=120,
        )
        cls.app = create_app(cls.settings)
        cls._cm = TestClient(cls.app)
        cls.client = cls._cm.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls._cm.__exit__(None, None, None)
        sync = pymongo.MongoClient("mongodb://127.0.0.1:27017", serverSelectionTimeoutMS=2000)
        sync.drop_database(cls.TEST_DB)
        sync.close()

    def _register_and_headers(self, username: str, email: str, password: str) -> dict:
        r = self.client.post(
            "/api/v1/auth/register",
            json={"username": username, "email": email, "password": password},
        )
        self.assertEqual(r.status_code, 201, r.text)
        body = r.json()
        self.assertNotIn("password_hash", str(body))
        return {"Authorization": f"Bearer {body['access_token']}"}

    def test_01_fail_closed_auth_and_security_headers(self):
        # /health & /api/v1/auth/status remain reachable cleanly while carrying security headers
        r_health = self.client.get("/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertEqual(r_health.headers.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(r_health.headers.get("X-Frame-Options"), "DENY")
        self.assertEqual(r_health.headers.get("Referrer-Policy"), "no-referrer")
        self.assertIn("max-age=31536000", r_health.headers.get("Strict-Transport-Security", ""))
        self.assertTrue(r_health.headers.get("X-Request-ID", "").startswith("req_"))

        r_status = self.client.get("/api/v1/auth/status")
        self.assertEqual(r_status.status_code, 200)
        self.assertTrue(r_status.json()["auth_required"])
        self.assertFalse(r_status.json()["authenticated"])
        self.assertEqual(r_status.headers.get("Cache-Control"), "no-store")

        # Protected endpoints reject unauthenticated requests fail-closed
        png = _create_synthetic_png()
        self.assertEqual(self.client.get("/api/v1/history").status_code, 401)
        self.assertEqual(self.client.get("/api/v1/auth/me").status_code, 401)
        self.assertEqual(
            self.client.post("/api/v1/validate", files={"file": ("x.png", png, "image/png")}).status_code,
            401,
        )
        self.assertEqual(
            self.client.post("/api/v1/analyze", files={"file": ("x.png", png, "image/png")}).status_code,
            401,
        )
        self.assertEqual(
            self.client.post(
                "/api/v1/explain",
                data={"target_class": "Effusion", "alpha": "0.4"},
                files={"file": ("x.png", png, "image/png")},
            ).status_code,
            401,
        )

    def test_02_registration_duplicate_login_and_cross_user_isolation(self):
        headers_a = self._register_and_headers("alice_med", "alice@example.org", "AliceSecurePW#2026")
        headers_b = self._register_and_headers("bob_med", "bob@example.org", "BobSecurePW#2026")

        # Duplicate email rejected cleanly
        dup = self.client.post(
            "/api/v1/auth/register",
            json={"username": "alice_other", "email": "alice@example.org", "password": "AnotherPW#2026"},
        )
        self.assertEqual(dup.status_code, 409)

        # Wrong password rejected generically
        bad_login = self.client.post(
            "/api/v1/auth/login",
            json={"identifier": "alice_med", "password": "WrongPassword"},
        )
        self.assertEqual(bad_login.status_code, 401)

        # Valid login + /me profile
        ok_login = self.client.post(
            "/api/v1/auth/login",
            json={"identifier": "alice@example.org", "password": "AliceSecurePW#2026"},
        )
        self.assertEqual(ok_login.status_code, 200)
        me = self.client.get("/api/v1/auth/me", headers=headers_a)
        self.assertEqual(me.status_code, 200)
        self.assertEqual(me.json()["username"], "alice_med")

        # User A runs analysis
        png = _create_synthetic_png()
        an = self.client.post(
            "/api/v1/analyze",
            headers=headers_a,
            files={"file": ("alice_scan.png", png, "image/png")},
        )
        self.assertEqual(an.status_code, 200, an.text)
        an_json = an.json()
        result_id = an_json["result_id"]
        save_token = an_json["save_token"]

        # User B CANNOT hijack User A's save token
        hijack_save = self.client.post(
            "/api/v1/history/save",
            headers=headers_b,
            json={"result_id": result_id, "save_token": save_token},
        )
        self.assertEqual(hijack_save.status_code, 403)

        # User A explicitly saves to MongoDB
        save_a = self.client.post(
            "/api/v1/history/save",
            headers=headers_a,
            json={"result_id": result_id, "save_token": save_token},
        )
        self.assertEqual(save_a.status_code, 200, save_a.text)
        analysis_id = save_a.json()["analysis_id"]

        # User B lists history -> empty (strict isolation)
        list_b = self.client.get("/api/v1/history", headers=headers_b)
        self.assertEqual(list_b.status_code, 200)
        self.assertEqual(list_b.json()["total_count"], 0)
        self.assertEqual(list_b.json()["items"], [])

        # User B cannot read or delete User A's record
        self.assertEqual(self.client.get(f"/api/v1/history/{analysis_id}", headers=headers_b).status_code, 403)
        self.assertEqual(self.client.delete(f"/api/v1/history/{analysis_id}", headers=headers_b).status_code, 403)

        # User A reads and deletes cleanly
        list_a = self.client.get("/api/v1/history", headers=headers_a)
        self.assertEqual(list_a.status_code, 200)
        self.assertEqual(list_a.json()["total_count"], 1)
        self.assertEqual(self.client.get(f"/api/v1/history/{analysis_id}", headers=headers_a).status_code, 200)
        self.assertEqual(self.client.delete(f"/api/v1/history/{analysis_id}", headers=headers_a).status_code, 200)

        # Metrics endpoint MUST reject unauthenticated (401), invalid/expired JWT (401),
        # and ordinary researcher users (403) — only pre-provisioned operator role succeeds (200).
        self.assertEqual(self.client.get("/api/v1/metrics").status_code, 401)
        self.assertEqual(
            self.client.get("/api/v1/metrics", headers={"Authorization": "Bearer invalid.jwt.token"}).status_code,
            401,
        )
        # Expired HS256 token
        import base64 as _b64, hashlib as _hl, hmac as _hm
        def _b64e(b: bytes) -> str: return _b64.urlsafe_b64encode(b).rstrip(b"=").decode("ascii")
        exp_h = _b64e(b'{"alg":"HS256","typ":"JWT"}')
        exp_p = _b64e(json.dumps({"sub": "usr_op", "role": "operator", "exp": 1000000}).encode("utf-8"))
        exp_sig = _b64e(_hm.new(STRONG_SECRET.encode("utf-8"), f"{exp_h}.{exp_p}".encode("ascii"), _hl.sha256).digest())
        self.assertEqual(
            self.client.get("/api/v1/metrics", headers={"Authorization": f"Bearer {exp_h}.{exp_p}.{exp_sig}"}).status_code,
            401,
        )
        self.assertEqual(self.client.get("/api/v1/metrics", headers=headers_a).status_code, 403)

        # Provision an operator user directly in isolated test DB and issue token
        sync = pymongo.MongoClient("mongodb://127.0.0.1:27017", serverSelectionTimeoutMS=2000)
        sync[self.TEST_DB]["users_sec"].insert_one(
            {
                "user_id": "usr_operator_01",
                "username": "ops_monitor",
                "username_lower": "ops_monitor",
                "email": "ops@medvision.local",
                "password_hash": hash_password("OpsMonitorPW#2026"),
                "role": "operator",
                "created_at": datetime.now(timezone.utc),
            }
        )
        sync.close()
        op_tok, _ = create_access_token(
            user_id="usr_operator_01",
            username="ops_monitor",
            role="operator",
            secret_key=STRONG_SECRET,
            expire_minutes=15,
        )
        met = self.client.get("/api/v1/metrics", headers={"Authorization": f"Bearer {op_tok}"})
        self.assertEqual(met.status_code, 200, met.text)
        met_json = met.json()
        met_str = json.dumps(met_json)
        self.assertNotIn("alice@example.org", met_str)
        self.assertNotIn("alice_scan.png", met_str)
        self.assertNotIn("checkpoint_sha256", met_str)
        self.assertNotIn("environment", met_json)
        self.assertGreaterEqual(met_json["requests"]["auth_failures"], 1)

    def test_02b_legacy_unowned_records_strictly_isolated(self):
        """Legacy records with owner_id=None must remain inaccessible to authenticated users (R4)."""
        headers_u = self._register_and_headers("legacy_tester", "legacy@example.org", "LegacyTestPW#2026")
        legacy_id = "ana_legacy_0001_unowned"

        sync = pymongo.MongoClient("mongodb://127.0.0.1:27017", serverSelectionTimeoutMS=2000)
        sync[self.TEST_DB]["analysis_history_sec"].insert_one(
            {
                "analysis_id": legacy_id,
                "owner_id": None,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "model_name": "DenseNet-121",
                "model_version": "baseline_epoch1",
                "prediction_labels": ["Cardiomegaly", "Effusion", "Pneumonia", "Pneumothorax"],
                "predictions": [
                    {"label": "Cardiomegaly", "raw_logit": 0.0, "score": 0.5, "score_type": "sigmoid_model_output"}
                ],
                "validation_status": "VALID",
                "inference_eligible": True,
                "preprocessing_spec": "phase2_train_norm_rgb_224_v1",
                "execution_status": "completed",
                "processing_duration_ms": 100.0,
                "sanitized_metadata": {"warnings": []},
            }
        )
        sync.close()

        # Cannot appear in user history list
        lst = self.client.get("/api/v1/history", headers=headers_u)
        self.assertEqual(lst.status_code, 200)
        self.assertEqual(lst.json()["total_count"], 0)
        self.assertEqual(lst.json()["items"], [])

        # Cannot read or delete legacy record
        self.assertEqual(self.client.get(f"/api/v1/history/{legacy_id}", headers=headers_u).status_code, 403)
        self.assertEqual(self.client.delete(f"/api/v1/history/{legacy_id}", headers=headers_u).status_code, 403)

        # Cannot spoof ownership via /history/save payload
        claim = self.client.post(
            "/api/v1/history/save",
            headers=headers_u,
            json={"result_id": "tmp_12345678", "save_token": "tok_1234567890abcdef", "owner_id": "usr_spoof"},
        )
        self.assertEqual(claim.status_code, 422)

        # Verify record remains preserved untouched in isolated test DB
        sync = pymongo.MongoClient("mongodb://127.0.0.1:27017", serverSelectionTimeoutMS=2000)
        preserved = sync[self.TEST_DB]["analysis_history_sec"].find_one({"analysis_id": legacy_id})
        self.assertIsNotNone(preserved)
        self.assertIsNone(preserved.get("owner_id"))
        sync.close()

    def test_03_rate_limiter_enforces_429_and_exempts_health(self):
        rl_settings = Settings(
            environment="production",
            auth_required=True,
            jwt_secret_key=STRONG_SECRET,
            mongodb_uri="mongodb://127.0.0.1:27017",
            mongodb_database=self.TEST_DB,
            rate_limit_enabled=True,
            rate_limit_inference_per_minute=2,
            rate_limit_auth_per_minute=20,
            rate_limit_default_per_minute=100,
        )
        rl_app = create_app(rl_settings)
        with TestClient(rl_app) as rl_client:
            # 1st & 2nd pass rate limiter (reach auth check -> 401), 3rd hits 429 RATE_LIMIT_EXCEEDED
            png = _create_synthetic_png()
            r1 = rl_client.post("/api/v1/analyze", files={"file": ("a.png", png, "image/png")})
            r2 = rl_client.post("/api/v1/analyze", files={"file": ("a.png", png, "image/png")})
            r3 = rl_client.post("/api/v1/analyze", files={"file": ("a.png", png, "image/png")})
            self.assertEqual(r1.status_code, 401)
            self.assertEqual(r2.status_code, 401)
            self.assertEqual(r3.status_code, 429)
            self.assertEqual(r3.json()["error_code"], "RATE_LIMIT_EXCEEDED")
            self.assertIn("Retry-After", r3.headers)

            # /health stays exempt
            self.assertEqual(rl_client.get("/health").status_code, 200)

    def test_04_deployment_artifacts_valid_and_hardened(self):
        be_docker = (PROJECT_ROOT / "backend" / "Dockerfile").read_text(encoding="utf-8")
        reqs = (PROJECT_ROOT / "backend" / "requirements.txt").read_text(encoding="utf-8")
        fe_docker = (PROJECT_ROOT / "frontend" / "Dockerfile").read_text(encoding="utf-8")
        nginx_conf = (PROJECT_ROOT / "nginx" / "nginx.conf").read_text(encoding="utf-8")
        compose = (PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
        mongo_init = (PROJECT_ROOT / "deploy" / "mongo-init.js").read_text(encoding="utf-8")
        env_ex = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")

        self.assertIn("USER medvision", be_docker)
        self.assertIn("backend.app.main:app", be_docker)
        self.assertIn("download.pytorch.org/whl/cpu", be_docker)
        self.assertIn("best_model.pth", be_docker)
        for pkg in ("torch", "torchvision", "numpy", "pillow", "pydicom", "opencv-python-headless", "PyYAML"):
            self.assertIn(pkg, reqs)

        self.assertIn("nginx:1.27-alpine", fe_docker)
        self.assertIn("client_max_body_size 52m", nginx_conf)
        self.assertIn("X-Frame-Options", nginx_conf)
        self.assertIn("Content-Security-Policy", nginx_conf)
        self.assertIn("mongo:8.0", compose)
        self.assertIn("MONGO_INITDB_ROOT_USERNAME", compose)
        self.assertIn("MONGO_APP_USER", compose)
        self.assertIn("internal: true", compose)
        self.assertNotIn("127.0.0.1:8000:8000", compose)
        self.assertIn("readWrite", mongo_init)
        self.assertIn("AUTH_REQUIRED=true", env_ex)


if __name__ == "__main__":
    unittest.main()
