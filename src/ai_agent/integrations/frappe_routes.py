"""Multi-tenant site resolver: maps site name to Frappe base URL."""

from __future__ import annotations

import ipaddress
import os
import re
import time
from collections.abc import Iterable
from urllib.parse import urlparse

import structlog
import yaml

from ai_agent.middleware.site import UnknownSite

logger = structlog.get_logger(__name__)

DEFAULT_TRUSTED_BENCH_HOSTS: tuple[str, ...] = (
    "*.svc",
    "*.svc.cluster.local",
    "*.vyogo.cloud",
    "*.vyogo.tech",
)

_SITE_NAME_RE = re.compile(r"^[a-zA-Z0-9]([a-zA-Z0-9.-]{0,251}[a-zA-Z0-9])?$")
_METADATA_HOSTNAMES = frozenset({"metadata.google.internal", "metadata", "instance-data"})
_CLOUD_METADATA_NET = ipaddress.ip_network("100.100.100.200/32")


def _normalize_trusted_hosts(
    raw: str | Iterable[str] | None,
) -> tuple[str, ...]:
    if raw is None:
        return DEFAULT_TRUSTED_BENCH_HOSTS
    items = raw.split(",") if isinstance(raw, str) else list(raw)
    normalized: list[str] = []
    for item in items:
        entry = item.strip().lower()
        if entry:
            normalized.append(entry)
    return tuple(normalized)


def validate_site_name(site: str) -> str:
    """Validate X-Frappe-Site-Name against a strict RFC-style hostname regex."""
    cleaned = site.strip()
    if not _SITE_NAME_RE.match(cleaned) or ".." in cleaned:
        raise ValueError(
            f"X-Frappe-Site-Name must be a valid hostname without path/port/userinfo, got: {site!r}"
        )
    return cleaned


def validate_url(url: str, context: str = "") -> str:
    """Validate that a URL is absolute http(s) without embedded credentials."""
    parsed = urlparse(url)
    prefix = f"{context}: " if context else ""
    if parsed.scheme not in ("http", "https") or not parsed.netloc or not parsed.hostname:
        raise ValueError(f"{prefix}URL must be an absolute http(s) URL, got: {url!r}")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError(f"{prefix}URL must not contain userinfo credentials, got: {url!r}")
    return url.rstrip("/")


def _host_matches_allowlist(host: str, trusted_hosts: tuple[str, ...]) -> bool:
    for pattern in trusted_hosts:
        if pattern.startswith("*."):
            suffix = pattern[1:]  # keeps leading dot, e.g. ".svc"
            if host.endswith(suffix) and len(host) > len(suffix):
                return True
        elif host == pattern:
            return True
    return False


def validate_bench_url(url: str, trusted_hosts: tuple[str, ...]) -> str:
    """Validate X-Frappe-Bench-URL against SSRF and enforce the trusted host allowlist."""
    cleaned = validate_url(url, "X-Frappe-Bench-URL")
    parsed = urlparse(cleaned)
    if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
        raise ValueError(
            f"X-Frappe-Bench-URL must not include a path, query, or fragment, got: {url!r}"
        )

    host = (parsed.hostname or "").lower()
    if host in _METADATA_HOSTNAMES:
        raise ValueError(f"X-Frappe-Bench-URL metadata host is forbidden: {host!r}")

    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None

    if ip is not None:
        if (
            ip.is_link_local
            or ip.is_multicast
            or ip.is_unspecified
            or (isinstance(ip, ipaddress.IPv4Address) and ip in _CLOUD_METADATA_NET)
        ):
            raise ValueError(
                f"X-Frappe-Bench-URL link-local or metadata IP is forbidden: {host!r}"
            )
        if ip.is_loopback and not _host_matches_allowlist(host, trusted_hosts):
            raise ValueError(f"X-Frappe-Bench-URL loopback IP is not trusted: {host!r}")
        if not _host_matches_allowlist(host, trusted_hosts):
            raise ValueError(
                f"X-Frappe-Bench-URL IP literal {host!r} is not in trusted_bench_hosts"
            )
        return cleaned

    if not trusted_hosts or not _host_matches_allowlist(host, trusted_hosts):
        raise ValueError(
            f"X-Frappe-Bench-URL host {host!r} is not in trusted_bench_hosts"
        )

    return cleaned


class SiteResolver:
    """Resolves tenant site names to Frappe bench base URLs."""

    def __init__(
        self,
        default_url: str,
        routes_file: str = "",
        url_template: str = "",
        reload_interval_s: float = 2.0,
        trusted_bench_hosts: str | Iterable[str] | None = None,
    ) -> None:
        self._default_url = validate_url(default_url, "default_url")
        self._routes_file = routes_file
        self._url_template = url_template
        self._reload_interval_s = reload_interval_s
        self._trusted_bench_hosts = _normalize_trusted_hosts(trusted_bench_hosts)
        self._routes: dict[str, str] = {}
        self._last_mtime: float = -1.0
        self._last_check: float = 0.0

        if self._url_template:
            if "{site}" not in self._url_template:
                raise ValueError("url_template must contain '{site}' placeholder")

        if self._routes_file:
            self._load_routes(force=True)

    def _load_routes(self, force: bool = False) -> None:
        if not self._routes_file:
            return
        now = time.monotonic()
        if not force and (now - self._last_check < self._reload_interval_s):
            return
        self._last_check = now

        try:
            mtime = os.path.getmtime(self._routes_file)
        except OSError as exc:
            if force:
                raise ValueError(f"routes_file cannot be accessed: {exc}") from exc
            return

        if not force and mtime == self._last_mtime:
            return

        try:
            with open(self._routes_file, encoding="utf-8") as f:
                data = yaml.safe_load(f)
            routes_data = (data or {}).get("routes") if isinstance(data, dict) else None
            if not isinstance(routes_data, dict):
                raise ValueError(f"routes_file must contain a 'routes' mapping, got {type(data)}")

            validated: dict[str, str] = {}
            for site, url in routes_data.items():
                if not isinstance(site, str) or not isinstance(url, str):
                    continue
                clean_site = validate_site_name(site)
                validated[clean_site] = validate_url(url.strip(), f"route for {clean_site}")

            self._routes = validated
            self._last_mtime = mtime
            logger.info("site_routes_loaded", count=len(self._routes), path=self._routes_file)
        except Exception as exc:
            if force:
                raise ValueError(f"failed to load routes from {self._routes_file}: {exc}") from exc
            logger.warning("site_routes_reload_failed", error=str(exc))

    def resolve(self, site: str | None, bench_url: str | None = None) -> str:
        """Resolve a site name and optional trusted bench URL override to its Frappe base URL."""
        cleaned_site: str | None = None
        if site is not None and site.strip():
            cleaned_site = validate_site_name(site)

        if bench_url and bench_url.strip():
            return validate_bench_url(bench_url.strip(), self._trusted_bench_hosts)

        if self._routes_file and cleaned_site is None:
            raise UnknownSite("site name required when routes file configured")

        if cleaned_site is None:
            return self._default_url

        if self._routes_file:
            self._load_routes()
            if cleaned_site in self._routes:
                return self._routes[cleaned_site]
            raise UnknownSite(f"unknown site: {cleaned_site}")

        if self._url_template:
            url = self._url_template.format(site=cleaned_site)
            return validate_url(url, f"template result for {cleaned_site}")

        return self._default_url
