import asyncio
import ipaddress
import re
import socket
import sys
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import httpx
from pydantic import TypeAdapter

from src.types.memory import Document, Source

MAX_BYTES = 12 * 1024**2
MAX_REDIRECTS = 3
ARXIV = re.compile(
    r"https?://arxiv\.org/(?:abs|html)/([a-z][a-z0-9.-]*/\d{7}|\d{4}\.\d{4,5})(v\d+)?/?(?:[?#].*)?",
    re.IGNORECASE,
)
PAGES = TypeAdapter(tuple[str, ...])


class DocumentError(Exception):
    pass


def arxiv_pdf(url: str) -> httpx.URL | None:
    if match := ARXIV.fullmatch(url):
        return httpx.URL(f"https://arxiv.org/pdf/{match[1]}{match[2] or ''}")
    return None


async def _pin(url: httpx.URL) -> httpx.URL:
    if (
        url.scheme not in {"http", "https"}
        or not url.host
        or url.userinfo
        or url.port is not None
        or "%" in url.host
        or "\\" in str(url)
        or len(str(url)) > 4096
    ):
        raise DocumentError("Only public HTTP(S) sources on standard ports are supported.")
    addresses = await asyncio.get_running_loop().getaddrinfo(
        url.raw_host.decode(),
        url.port or (443 if url.scheme == "https" else 80),
        type=socket.SOCK_STREAM,
    )
    ips = [ipaddress.ip_address(addr[4][0]) for addr in addresses]
    for ip in ips:
        if (
            not ip.is_global
            or ip.is_multicast
            or ip.is_reserved
            or isinstance(ip, ipaddress.IPv6Address)
            and (ip.ipv4_mapped or ip.sixtofour or ip.teredo or ip.is_site_local)
        ):
            raise DocumentError("Document address is not public.")
    if not ips:
        raise DocumentError("Could not resolve document address.")
    return url.copy_with(host=str(min(ips, key=lambda ip: ip.version)))


async def _download(url: httpx.URL) -> tuple[httpx.URL, bytes, str]:
    for _ in range(MAX_REDIRECTS + 1):
        pinned = await _pin(url)
        headers = {
            "Host": url.netloc.decode(),
            "Accept": "text/html, application/xhtml+xml, application/pdf",
            "Accept-Encoding": "identity",
            "User-Agent": "sciagent/0.1",
        }
        async with (
            httpx.AsyncClient(trust_env=False, timeout=10) as client,
            client.stream(
                "GET",
                pinned,
                headers=headers,
                extensions={"sni_hostname": url.raw_host.decode()},
            ) as response,
        ):
            if response.has_redirect_location:
                next_url = url.join(response.headers["location"])
                if url.scheme == "https" and next_url.scheme != "https":
                    raise DocumentError("Refused insecure redirect.")
                url = next_url
                continue
            if response.status_code != 200:
                raise DocumentError(f"Document request returned HTTP {response.status_code}.")
            if response.headers.get("content-encoding", "identity").lower() != "identity":
                raise DocumentError("Unsupported document encoding.")
            size = response.headers.get("content-length")
            if size and int(size) > MAX_BYTES:
                raise DocumentError("Document exceeds the download limit.")
            body = bytearray()
            async for block in response.aiter_raw():
                if len(body) + len(block) > MAX_BYTES:
                    raise DocumentError("Document exceeds the download limit.")
                body.extend(block)
            mime = response.headers.get("content-type", "").split(";")[0].strip().lower()
            return url, bytes(body), mime
    raise DocumentError("Too many document redirects.")


async def _extract(body: bytes, kind: str) -> tuple[str, ...]:
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        str(Path(__file__).with_name("_extract.py")),
        kind,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        env={},
    )
    try:
        stdout, _ = await process.communicate(body)
    finally:
        if process.returncode is None:
            with suppress(ProcessLookupError):
                process.kill()
            await process.communicate()
    if process.returncode:
        raise DocumentError(
            "Cannot extract text. Check for scans, encryption, invalid data or document limits."
        )
    return PAGES.validate_json(stdout)


class DocumentReader:
    async def fetch(self, source: Source, *, pdf: bool = False) -> Document:
        try:
            async with asyncio.timeout(30):
                target = httpx.URL(source.url).copy_with(fragment=None)
                if pdf:
                    target = arxiv_pdf(source.url) or target
                url, body, mime = await _download(target)
                kind: Literal["pdf", "html"]
                if body.lstrip().startswith(b"%PDF-"):
                    kind = "pdf"
                elif not pdf and mime in {"text/html", "application/xhtml+xml"}:
                    kind = "html"
                else:
                    raise DocumentError("Expected a PDF." if pdf else "Expected HTML or PDF.")
                pages = await _extract(body, kind)
        except (httpx.TimeoutException, TimeoutError):
            raise TimeoutError from None
        except (httpx.HTTPError, httpx.InvalidURL, OSError, ValueError):
            raise DocumentError("Document download or extraction failed.") from None
        return Document(
            source_id=source.id,
            url=str(url),
            format=kind,
            pages=pages,
            retrieved_at=datetime.now(UTC),
        )
