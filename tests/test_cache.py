from __future__ import annotations

from app.core.cache import CachedResult, InMemoryLRUCache, make_key
from tests.conftest import make_image_bytes


def test_make_key_is_stable_and_option_sensitive():
    data = make_image_bytes()
    k1 = make_key(data, background="transparent", output_format="png")
    k2 = make_key(data, background="transparent", output_format="png")
    k3 = make_key(data, background="white", output_format="png")
    assert k1 == k2
    assert k1 != k3  # option change -> different key


def test_lru_eviction():
    cache = InMemoryLRUCache(max_entries=2)
    r = CachedResult(b"x", "image/png", {})
    cache.put("a", r)
    cache.put("b", r)
    cache.get("a")            # touch 'a' so 'b' is now least-recently-used
    cache.put("c", r)         # evicts 'b'
    assert cache.get("a") is not None
    assert cache.get("b") is None
    assert cache.get("c") is not None


def test_cache_hit_served_by_service(client):
    """Second identical request should be served from cache (X-Cache: hit)."""
    data = make_image_bytes(color=(1, 2, 3))
    files = {"image": ("p.png", data, "image/png")}

    r1 = client.post("/v1/remove-background", files={"image": ("p.png", data, "image/png")})
    assert r1.status_code == 200
    assert r1.headers["X-Cache"] == "miss"

    r2 = client.post("/v1/remove-background", files={"image": ("p.png", data, "image/png")})
    assert r2.status_code == 200
    assert r2.headers["X-Cache"] == "hit"
    assert r2.content == r1.content  # identical bytes
