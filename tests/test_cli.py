"""Command line flags and their environment-variable fallbacks."""

from llama_mate import defaults
from llama_mate.cli import parse_args


def test_defaults(monkeypatch):
    monkeypatch.delenv("LLAMA_MATE_MODEL", raising=False)
    args = parse_args([])
    assert args.model == defaults.DEFAULT_MODEL
    assert args.host == "127.0.0.1"
    assert args.port == 7860
    assert args.share is False
    assert args.no_browser is False


def test_model_from_environment(monkeypatch):
    monkeypatch.setenv("LLAMA_MATE_MODEL", "qwen3:8b")
    assert parse_args([]).model == "qwen3:8b"


def test_flags_beat_environment(monkeypatch):
    monkeypatch.setenv("LLAMA_MATE_MODEL", "from-env")
    args = parse_args(["--model", "from-flag", "--share", "--no-browser", "--port", "8000"])
    assert args.model == "from-flag"
    assert args.share and args.no_browser and args.port == 8000


def test_no_http_flags():
    for flag in ["--url", "--api-key"]:
        try:
            parse_args([flag, "x"])
        except SystemExit:
            continue
        raise AssertionError(f"{flag} should be gone")


def test_favicon_is_shipped():
    from llama_mate.cli import FAVICON

    assert FAVICON.is_file()
    assert "🦙" in FAVICON.read_text(encoding="utf-8")


def test_favicon_link_embeds_the_svg():
    from llama_mate.cli import favicon_link

    link = favicon_link()
    assert link.startswith('<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,')
    assert "<svg" not in link  # the SVG is URL-encoded inside the href
