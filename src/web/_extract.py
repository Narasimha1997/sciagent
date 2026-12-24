import json
import resource
import sys
from io import BytesIO

MAX_CHARS = 1_000_000
MAX_PAGES = 250


def pdf_pages(body: bytes) -> list[str]:
    from pypdf import PdfReader

    reader = PdfReader(BytesIO(body))
    if reader.is_encrypted or len(reader.pages) > MAX_PAGES:
        raise ValueError
    pages = []
    total = 0
    for page in reader.pages:
        text = " ".join(page.extract_text().split())
        total += len(text)
        if total > MAX_CHARS:
            raise ValueError
        pages.append(text)
    return pages


def html_text(body: bytes) -> str:
    from lxml import etree

    parser = etree.HTMLParser(no_network=True, encoding="utf-8")
    tree = etree.fromstring(body, parser=parser)
    for node in tree.xpath(
        "//script|//style|//noscript|//nav|//footer|//svg|//template|//*[@hidden]"
    ):
        node.clear(keep_tail=True)
    for node in tree.xpath("//math[@alttext]"):
        text, tail = node.get("alttext"), node.tail
        node.clear()
        node.text, node.tail = text, tail
    main = tree.xpath("//main|//article|//*[@role='main']")
    root = main[0] if len(main) == 1 else tree
    text = " ".join(" ".join(root.itertext()).split())
    if len(text) > MAX_CHARS:
        raise ValueError
    return text


if __name__ == "__main__":
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024**2,) * 2)
    resource.setrlimit(resource.RLIMIT_CPU, (12, 12))
    data = sys.stdin.buffer.read()
    pages = pdf_pages(data) if sys.argv[1] == "pdf" else [html_text(data)]
    if not any(pages):
        sys.exit(1)
    sys.stdout.buffer.write(json.dumps(pages, ensure_ascii=False).encode())
