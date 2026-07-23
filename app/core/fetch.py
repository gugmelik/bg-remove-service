"""Fetch an image by URL, with SSRF protection.

Fetching user-supplied URLs server-side is dangerous: without guards a caller can
make the service hit internal addresses (cloud metadata at 169.254.169.254,
localhost admin ports, private subnets). We therefore:

  - allow only http/https,
  - resolve the host and reject private / loopback / link-local / reserved IPs,
  - re-validate on every redirect hop (a public URL can 302 to a private one),
  - cap the download size and apply a timeout.

`block_private` can be disabled for trusted internal deployments via settings.
"""

from __future__ import annotations

import ipaddress
import socket
import urllib.error
import urllib.request
from urllib.parse import urlparse

from app.core.errors import InvalidImageError, PayloadTooLargeError

_USER_AGENT = "bg-remove-service/url-fetch"


def _host_is_public(host: str) -> bool:
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as exc:
        raise InvalidImageError(f"Cannot resolve host {host!r}: {exc}") from exc
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_reserved
            or ip.is_multicast
            or ip.is_unspecified
        ):
            return False
    return True


def _validate_url(url: str, block_private: bool) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise InvalidImageError("image_url must be an http(s) URL")
    if not parsed.hostname:
        raise InvalidImageError("image_url has no host")
    if block_private and not _host_is_public(parsed.hostname):
        raise InvalidImageError("image_url resolves to a private/blocked address")


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Re-validate the target of every redirect to prevent SSRF via 3xx."""

    def __init__(self, block_private: bool) -> None:
        self._block_private = block_private

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _validate_url(newurl, self._block_private)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch_url_bytes(
    url: str,
    *,
    max_bytes: int,
    timeout: float,
    block_private: bool = True,
) -> bytes:
    """Download an image URL to bytes. Raises InvalidImageError / PayloadTooLargeError."""
    _validate_url(url, block_private)
    opener = urllib.request.build_opener(_SafeRedirectHandler(block_private))
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    try:
        with opener.open(req, timeout=timeout) as resp:
            # Read one byte past the cap so we can detect oversize without
            # trusting the Content-Length header.
            data = resp.read(max_bytes + 1)
    except urllib.error.HTTPError as exc:
        raise InvalidImageError(f"Could not fetch image_url: HTTP {exc.code}") from exc
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise InvalidImageError(f"Could not fetch image_url: {exc}") from exc

    if len(data) > max_bytes:
        raise PayloadTooLargeError(
            f"Fetched image exceeds {max_bytes} bytes"
        )
    return data
