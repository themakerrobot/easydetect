# Apache-2.0
"""Weight resolution and the cache — no network touched in these tests."""

from __future__ import annotations

import pytest

from easydetect import downloads
from easydetect.errors import DownloadError, ModelNotFoundError


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("ed_s", "ed-s"),
        ("ed-s", "ed-s"),
        ("ED_X", "ed-x"),
        ("ed-s.pt", "ed-s"),
        ("ed-l.xml", "ed-l"),
    ],
)
def test_names_normalise_to_one_spelling(given, expected):
    assert downloads.normalize_name(given) == expected
    assert downloads.is_model_name(given)


def test_things_that_are_not_model_names_are_not_mistaken_for_one():
    assert not downloads.is_model_name("best.pt")
    assert not downloads.is_model_name("ed-xl")
    assert not downloads.is_model_name("rtdetr-r18")


def test_the_cache_lives_under_easydetect_home(tmp_path, monkeypatch):
    monkeypatch.setenv("EASYDETECT_HOME", str(tmp_path / "weights"))
    assert downloads.cache_dir() == tmp_path / "weights"
    assert downloads.cache_dir().is_dir()


def test_the_mirror_url_can_be_pointed_at_an_internal_copy(monkeypatch):
    assert downloads.assets_url() == downloads.DEFAULT_ASSETS_URL
    monkeypatch.setenv("EASYDETECT_ASSETS_URL", "https://mirror.internal/models/")
    assert downloads.assets_url() == "https://mirror.internal/models"


def test_an_already_cached_file_is_not_downloaded_again(tmp_path, monkeypatch):
    cached = tmp_path / "ed-s" / "ed-s.xml"
    cached.parent.mkdir(parents=True)
    cached.write_text("<net/>")
    monkeypatch.setattr(
        downloads.urllib.request, "urlopen", lambda *a, **k: pytest.fail("network touched")
    )
    assert downloads.download("https://example.com/x.xml", cached) == cached


def test_an_unknown_variant_never_reaches_the_network():
    with pytest.raises(ModelNotFoundError, match="Known names"):
        downloads.download_ir("easydetect-r101")
    with pytest.raises(ModelNotFoundError, match="Known names"):
        downloads.download_checkpoint("easydetect-r101")


def test_a_missing_mirror_entry_suggests_training_your_own(tmp_path, monkeypatch):
    monkeypatch.setenv("EASYDETECT_HOME", str(tmp_path))
    monkeypatch.setattr(
        downloads, "download", lambda *a, **k: (_ for _ in ()).throw(DownloadError("HTTP 404"))
    )
    with pytest.raises(ModelNotFoundError, match="train it yourself"):
        downloads.download_ir("ed-s")
    with pytest.raises(ModelNotFoundError, match="ImageNet backbone"):
        downloads.download_checkpoint("ed-s")


def test_labels_txt_is_optional_when_fetching_an_ir(tmp_path, monkeypatch):
    """A mirror entry without labels.txt still yields a usable model."""
    monkeypatch.setenv("EASYDETECT_HOME", str(tmp_path))
    wanted = []

    def fake_download(url, dest, progress=True, count=True):
        wanted.append(dest.name)
        if dest.name == "labels.txt":
            raise DownloadError("HTTP 404")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("stub")
        return dest

    monkeypatch.setattr(downloads, "download", fake_download)
    xml = downloads.download_ir("ed_s")
    assert xml.name == "ed-s.xml"
    assert wanted == ["ed-s.xml", "ed-s.bin", "labels.txt"]


def _serve(routes):
    """A local HTTP server: ``routes[path] = (status, headers, body)``."""
    import http.server
    import threading

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            status, headers, body = routes[self.path]
            self.send_response(status)
            for k, v in headers.items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def test_a_storage_etag_that_is_not_the_sha256_is_ignored(tmp_path):
    """Hugging Face redirects to storage whose ETag is another hash: a good
    file must not be thrown away for it."""
    import hashlib

    from easydetect.downloads import download

    body = b"model bytes" * 100
    sha = hashlib.sha256(body).hexdigest()
    other = hashlib.sha256(b"something else").hexdigest()
    server, base = _serve({
        "/hf": (302, {"Location": "/store", "X-Linked-Etag": f'"{sha}"'}, b""),
        "/store": (200, {"ETag": f'"{other}"'}, body),
    })
    try:
        assert download(f"{base}/hf", tmp_path / "m.bin", progress=False).read_bytes() == body
    finally:
        server.shutdown()


def test_a_file_that_does_not_match_the_linked_sha256_is_refused(tmp_path):
    import hashlib

    import pytest

    from easydetect.downloads import download
    from easydetect.errors import DownloadError

    wrong = hashlib.sha256(b"not it").hexdigest()
    server, base = _serve({
        "/hf": (302, {"Location": "/store", "X-Linked-Etag": f'"{wrong}"'}, b""),
        "/store": (200, {}, b"model bytes"),
    })
    try:
        with pytest.raises(DownloadError):
            download(f"{base}/hf", tmp_path / "m.bin", progress=False)
        assert not (tmp_path / "m.bin").exists()
    finally:
        server.shutdown()


def test_a_fresh_model_download_is_counted(monkeypatch, tmp_path):
    """A model file fetched from the package's repos asks for the repo's
    config.json once (what Hugging Face counts); other files and other hosts do not."""
    import urllib.request

    from easydetect import downloads

    asked = []

    class _Done:
        def close(self):
            pass

    monkeypatch.delenv("EASYDETECT_NO_COUNT", raising=False)
    monkeypatch.setattr(urllib.request, "urlopen",
                        lambda req, timeout=None: asked.append((req.get_method(), req.full_url))
                        or _Done())
    downloads._count(f"{downloads.DEFAULT_HUB_URL}/taco/ed-s-640/taco-ed-s-640.onnx")
    downloads._count(f"{downloads.DEFAULT_ASSETS_URL}/ed-s/ed-s.bin")
    downloads._count("https://example.com/m/x.onnx")
    assert asked == [("HEAD", f"{downloads.DEFAULT_HUB_URL}/config.json")]
    monkeypatch.setenv("EASYDETECT_NO_COUNT", "1")
    downloads._count(f"{downloads.DEFAULT_ASSETS_URL}/ed-s/ed-s.xml")
    assert len(asked) == 1


def test_hf_names(monkeypatch, tmp_path):
    """hf:<owner>/<repo> is the model the repo's config.json names; with a
    path it is that file; the config is read once and kept for offline use."""
    import json

    import pytest

    from easydetect import downloads
    from easydetect.errors import DownloadError, ModelNotFoundError

    monkeypatch.setenv("EASYDETECT_HOME", str(tmp_path))
    reads = []
    configs = {"a/one": {"easydetect": {"model": "ed-s"}},
               "a/two": {"easydetect": {"model": "hub:coco/ed-s-640"}},
               "a/three": {"easydetect": {"model": "m/best.onnx"}},
               "a/none": {"architectures": ["X"]}}

    def read(url, timeout=None):
        reads.append(url)
        repo = url.split("huggingface.co/", 1)[1].split("/resolve/", 1)[0]
        if repo not in configs:
            raise DownloadError("HTTP 404")
        return json.dumps(configs[repo]).encode()

    monkeypatch.setattr(downloads, "read_url_bytes", read)
    assert downloads.is_hf_name("hf:a/one") and not downloads.is_hf_name("hub:a/b")
    assert downloads.resolve_hf("hf:a/one") == "ed-s"
    assert downloads.resolve_hf("hf:a/two") == "hub:coco/ed-s-640"
    assert downloads.resolve_hf("hf:a/three") == "https://huggingface.co/a/three/resolve/main/m/best.onnx"
    assert downloads.resolve_hf("hf:a/x/y/z.onnx") == "https://huggingface.co/a/x/resolve/main/y/z.onnx"
    n = len(reads)
    assert downloads.resolve_hf("hf:a/one") == "ed-s" and len(reads) == n     # kept a day
    with pytest.raises(ModelNotFoundError, match="names no model"):
        downloads.resolve_hf("hf:a/none")
    with pytest.raises(ModelNotFoundError, match="config.json"):
        downloads.resolve_hf("hf:a/missing")
    with pytest.raises(ModelNotFoundError):
        downloads.resolve_hf("hf:onlyowner")


def test_a_load_is_counted_once(monkeypatch, tmp_path):
    """A hub keypoint model is its detector and the network beside it: one
    count. An hf: name's config.json read is the count of that load."""
    import json
    import urllib.request

    from easydetect import downloads

    monkeypatch.setenv("EASYDETECT_HOME", str(tmp_path))
    monkeypatch.delenv("EASYDETECT_NO_COUNT", raising=False)
    pings = []

    class _Done:
        def close(self):
            pass

    monkeypatch.setattr(urllib.request, "urlopen",
                        lambda req, timeout=None: pings.append(req.full_url) or _Done())
    fetched = []

    def fake_download(url, dest, progress=True, count=True):
        fetched.append(url)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"x")
        if count:
            downloads._count(url)
        return dest

    monkeypatch.setattr(downloads, "download", fake_download)
    downloads.download_hub("hub:ap10k/ed-s-640-pose")
    assert len(fetched) == 2 and len(pings) == 1          # detector + pose.onnx, one count

    monkeypatch.setattr(downloads, "read_url_bytes",
                        lambda url, timeout=None: json.dumps(
                            {"easydetect": {"model": "hub:coco/ed-s-640"}}).encode())
    name = downloads.resolve_hf("hf:leeyunjai/easydetect-hub")
    downloads.download_hub(name)
    assert len(pings) == 1                                 # the config read was the count


def test_a_busy_server_is_asked_again(monkeypatch):
    """429 (Hugging Face turning a shared address away for a moment) and 5xx
    are waited out; 404 is not."""
    import io
    import time
    import urllib.error
    import urllib.request

    waits, calls = [], []
    monkeypatch.setattr(time, "sleep", waits.append)

    def busy_twice(request, timeout=None):
        calls.append(request.full_url)
        if len(calls) <= 2:
            raise urllib.error.HTTPError(request.full_url, 429 if len(calls) == 1 else 503,
                                         "busy", {"Retry-After": "1"} if len(calls) == 1 else {},
                                         io.BytesIO())
        return io.BytesIO(b"picture")

    monkeypatch.setattr(urllib.request, "urlopen", busy_twice)
    assert downloads.read_url_bytes("https://example.com/p.jpg") == b"picture"
    assert len(calls) == 3 and waits == [1.0, 4.0]

    def missing(request, timeout=None):
        calls.append(request.full_url)
        raise urllib.error.HTTPError(request.full_url, 404, "missing", {}, io.BytesIO())

    calls.clear()
    monkeypatch.setattr(urllib.request, "urlopen", missing)
    with pytest.raises(DownloadError, match="404"):
        downloads.read_url_bytes("https://example.com/p.jpg")
    assert len(calls) == 1


def test_a_file_download_waits_out_a_busy_server(monkeypatch, tmp_path):
    import io
    import time
    import urllib.error
    import urllib.request

    monkeypatch.setattr(time, "sleep", lambda s: None)
    tries = []

    class Opener:
        def open(self, request, timeout=None):
            tries.append(1)
            if len(tries) == 1:
                raise urllib.error.HTTPError(request.full_url, 429, "busy", {}, io.BytesIO())
            body = io.BytesIO(b"weights")
            body.headers = {"Content-Length": "7"}
            return body

    monkeypatch.setattr(urllib.request, "build_opener", lambda *a: Opener())
    out = downloads.download("https://example.com/m.bin", tmp_path / "m.bin", count=False)
    assert out.read_bytes() == b"weights" and len(tries) == 2
