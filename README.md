# 🦙 llama-mate

Demystify the LLM communication.

**llama-mate** is a small web app for learning the **OpenAI Chat Completions API**, the
request format used by OpenAI, Ollama, vLLM, LM Studio, llama.cpp and many other LLM servers.

You change a control and watch the **request JSON** change: the exact message an app sends
to an LLM server. Every control explains what its field does. llama-mate only **builds** the
request; it never sends it anywhere, so you don't need an LLM server or an API key.

The tabs are at the top. Each control has a short explanation, and optional fields have a
**Send** checkbox:

![The Core tab: model, system and user messages, each with an explanation](docs/images/core-tab-a.png)

At the bottom is the live request JSON. Copy it with the button at its top right:

![The live request JSON at the bottom of the page](docs/images/core-tab-b.png)

Ticking a **Send** box adds that field to the JSON. Here is the Penalties tab:

![The Penalties tab: presence_penalty, frequency_penalty and logit_bias, each with a Send checkbox](docs/images/penalties-tab.png)

## What you will learn

| Tab | Fields |
|-----|--------|
| 1 · Core | `model`, `messages` (system/developer role, text, image, an example tool-call turn) |
| 2 · Sampling | `temperature`, `top_p`, `max_completion_tokens`, `stop`, `seed`, `n` |
| 3 · Penalties | `presence_penalty`, `frequency_penalty`, `logit_bias` |
| 4 · Streaming | `stream`, `stream_options.include_usage`, `logprobs`, `top_logprobs` |
| 5 · Structured output | `response_format` (`text`, `json_object`, `json_schema` with `name`, `strict`, `schema`) |
| 6 · Tools | `tools`, `tool_choice` (incl. forcing one tool), `parallel_tool_calls` |
| 7 · Reasoning | `reasoning_effort`, `user` |

Optional fields have a **Send …** checkbox. When it is unchecked, the field is left out of
the JSON, so the server uses its own default. That shows you which fields are required
(only `model` and `messages`) and which are optional.

---

## 1. Install

You need **Python 3.10 or newer**. Check with:

```bash
python3 --version
```

We recommend a virtual environment (venv): a private folder of Python packages, so
llama-mate does not mix with your other projects. You can install all our "-mate" tools
into this same venv.

**macOS / Linux / GitBash(Windows)**

```bash
mkdir git-projects
cd git-projects
python3 -m venv venv
source venv/bin/activate   # GitBash: venv/Scripts/activate
pip install git+https://github.com/ihawke/llama-mate
```

**Windows (PowerShell)**

```powershell
mkdir git-projects
cd git-projects
python -m venv venv
venv\Scripts\activate
pip install git+https://github.com/ihawke/llama-mate
```

When the venv is active, your prompt starts with `(venv)`.

**Next time**, you only need to activate the venv again before running `llama-mate`:

```bash
cd git-projects
source venv/bin/activate          # Windows: venv\Scripts\activate
```

### Leave the virtual environment

When you are done, turn the venv off (on every system):

```bash
deactivate
```

The `(venv)` disappears from your prompt. Nothing is deleted: activate it again any time.

To upgrade later to the newest version:

```bash
pip install --upgrade git+https://github.com/ihawke/llama-mate
```

## 2. Run llama-mate

```bash
cd git-projects
source venv/bin/activate          # Windows: venv\Scripts\activate
llama-mate
```

Your browser opens at <http://127.0.0.1:7860>. If it does not, open that address yourself.
Stop the app with **Ctrl + C** in the terminal.

You can also start it with `python -m llama_mate`.

## 3. Try it

Watch the request JSON at the bottom after each step.

**Tabs 1–4**

1. **Tab 1:** untick nothing, change nothing. Which fields are in the JSON? Only `model` and
   `messages` are required; `temperature` and `stream` are there because their boxes are on.
2. **Tab 1:** clear the *system content*. What happens to `messages`?
3. **Tab 1:** paste an image link into *image_url*. How does the user message's `content` change
   from a string into a list of blocks?
4. **Tab 1:** turn on the example tool-call turn. Find the `assistant` message with `tool_calls`
   and the `tool` message. Which field links them?
5. **Tab 2:** tick **Send stop** and type `4.` and `END` on two lines. What does `stop` look like?
6. **Tab 2:** untick **Send temperature**. The field disappears: the server would use its default.
7. **Tab 4:** turn on `stream`. Which extra field appears? Now turn on `logprobs`, then
   **Send top_logprobs**.

**Tabs 5–7**

8. **Tab 5:** choose `json_object`, then `json_schema`. Compare the two `response_format` objects.
9. **Tab 5:** add a `"condition"` field to the schema (and to `required`). Then break the schema
   on purpose (delete a `}`) and read the warning.
10. **Tab 6:** tick **Send tools**. Then set `tool_choice` to `specific tool`. How is one tool forced?
11. **Tab 7:** tick **Send reasoning_effort** and **Send user**. Where do they go in the JSON?

**Edit by hand:** change the request JSON directly, for example add `"max_tokens": 50`.
**Reset** (under the JSON) puts it back: it rebuilds the JSON from the controls.

**Use it for real:** copy the JSON and send it yourself, for example with `requests.post()` in a
notebook, or with `curl` to Ollama at `http://localhost:11434/v1/chat/completions`.

---

## Command line options

| Flag | Environment variable | Default | What it does |
|------|----------------------|---------|--------------|
| `--model` | `LLAMA_MATE_MODEL` | `llama3.2:3b` | Model name the app starts with |
| `--host` | | `127.0.0.1` | Address the app listens on (only your computer) |
| `--port` | | `7860` | Port the app listens on |
| `--share` | | off | Make a temporary public Gradio link |
| `--no-browser` | | off | Do not open a browser window |

A flag wins over its environment variable. See all options with `llama-mate --help`.

Examples:

```bash
llama-mate --model qwen3:8b
llama-mate --port 8000 --no-browser
```

## Troubleshooting

| Message | What to do |
|---------|------------|
| *... is not valid JSON* (under the request) | A JSON box in a tab (schema, tools, logit_bias) is broken. Fix it; the request updates as soon as it is valid again. |
| `llama-mate: command not found` | Activate your virtual environment, or run `python -m llama_mate`. |
| Port already in use | Use another port: `llama-mate --port 7861`. |

Not every server supports every field. Ollama, for example, may ignore `n` or `logit_bias`.

---

## For developers

```bash
git clone https://github.com/ihawke/llama-mate
cd llama-mate
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"
pytest
```

The tests check the request built for every tab; they need no LLM server.

```
src/llama_mate/
    cli.py               # command line flags, then starts the app
    app.py               # the Gradio UI: 7 tabs, the request JSON at the bottom
    request_builder.py   # controls -> request dict (no Gradio, easy to test)
    defaults.py          # default model, JSON schema and tool definition
tests/                   # pytest tests
```

To release a version students can pin: update `__version__` in
`src/llama_mate/__init__.py`, commit, then `git tag v0.1.0 && git push --tags`.
