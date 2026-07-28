import os
import re
import sys
import time
import json
import shutil
import tempfile
import threading
import subprocess
import requests
from io import BytesIO
from dotenv import load_dotenv
from openai import OpenAI
from google import genai
from google.genai import types
from PIL import Image

# Load env vars
load_dotenv()

# Init clients
openrouter_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)
gemini_client = genai.Client()

# Project output folder
PROJECT_ROOT = "generated_code"

# Fallback model chains
CODING_MODELS = [
    "cohere/north-mini-code:free",             # dedicated coding model, live
    "poolside/laguna-m.1:free",                # flagship coding agent, live
    "nvidia/nemotron-3-super-120b-a12b:free",  # strong on SWE-Bench, live
    "tencent/hy3:free",                        # broad backup, live
    "gemini-direct:gemini-3.5-flash",          # see GEMINI DIRECT note below
]

# Gemini direct uses a separate free quota.
GEMINI_DIRECT_MODEL_PREFIX = "gemini-direct:"

# Image generation models
IMAGE_MODELS = [
    "google/gemini-2.5-flash-image",
    "google/gemini-3.1-flash-image",
]

# Token usage logging
_usage_log = []  # in-memory list for this session
USAGE_LOG_PATH = "usage_log.jsonl"


def log_usage(model_name: str, role: str, usage_obj=None, error: str = None):
    entry = {
        "ts": time.time(),
        "model": model_name,
        "role": role,
        "input_tokens": getattr(usage_obj, "prompt_tokens", None) if usage_obj else None,
        "output_tokens": getattr(usage_obj, "completion_tokens", None) if usage_obj else None,
        "error": error,
    }
    _usage_log.append(entry)
    try:
        with open(USAGE_LOG_PATH, "a") as f:
            f.write(json.dumps(entry) + "\n")
    except Exception:
        pass  # logging failure shouldn't crash the actual pipeline


def print_session_usage():
    """Show token totals for this session."""
    if not _usage_log:
        print("\nNo API calls made yet this session.")
        return

    totals = {}
    for entry in _usage_log:
        t = totals.setdefault(entry["model"], {"calls": 0, "input": 0, "output": 0, "errors": 0})
        t["calls"] += 1
        if entry["error"]:
            t["errors"] += 1
        else:
            t["input"] += entry["input_tokens"] or 0
            t["output"] += entry["output_tokens"] or 0

    print("\n--- Session Token Usage ---")
    grand_total = 0
    for model, t in totals.items():
        subtotal = t["input"] + t["output"]
        grand_total += subtotal
        err_note = f", {t['errors']} errors" if t["errors"] else ""
        print(f"  {model}: {t['calls']} calls{err_note} | {t['input']} in + {t['output']} out = {subtotal} tok")
    print(f"  TOTAL this session: {grand_total} tokens")


def check_openrouter_key_status():
    """Show OpenRouter key status."""
    try:
        res = requests.get(
            "https://openrouter.ai/api/v1/key",
            headers={"Authorization": f"Bearer {os.getenv('OPENROUTER_API_KEY')}"},
            timeout=10,
        )
        res.raise_for_status()
        data = res.json().get("data", {})
        print("\n--- OpenRouter Key Status ---")
        for k in ("label", "usage", "limit", "limit_remaining", "is_free_tier", "rate_limit"):
            if k in data:
                print(f"  {k}: {data[k]}")
    except Exception as e:
        print(f"\nCould not fetch key status from OpenRouter: {e}")


# --- CORE UTILITIES & ANIMATIONS ---

def animate_loading(stop_event, message="Processing"):
    """Show a simple loading spinner."""
    chars = ["|", "/", "-", "\\"]
    idx = 0
    while not stop_event.is_set():
        sys.stdout.write(f"\r{message} {chars[idx % len(chars)]}")
        sys.stdout.flush()
        idx += 1
        time.sleep(0.1)
    sys.stdout.write(f"\r{message} Done!\n")
    sys.stdout.flush()

class _GeminiUsage:
    """Normalize Gemini usage fields for logging."""
    def __init__(self, prompt_tokens, completion_tokens):
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens


def _call_gemini_direct(model_name: str, messages: list, temperature: float):
    """Call Gemini directly and return text plus usage info."""
    system_parts = [m["content"] for m in messages if m.get("role") == "system"]
    system_instruction = "\n".join(system_parts) if system_parts else None

    role_map = {"user": "user", "assistant": "model"}
    contents = [
        types.Content(role=role_map.get(m["role"], "user"), parts=[types.Part.from_text(text=m["content"])])
        for m in messages
        if m.get("role") != "system"
    ]

    response = gemini_client.models.generate_content(
        model=model_name,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
        ),
    )

    text = (getattr(response, "text", None) or "").strip()
    usage = getattr(response, "usage_metadata", None)
    usage_obj = _GeminiUsage(
        getattr(usage, "prompt_token_count", None),
        getattr(usage, "candidates_token_count", None),
    ) if usage else None
    return text, usage_obj


def safe_api_call(model_chain: list, messages: list, temperature: float = 0.3, role: str = "unspecified") -> str:
    """Try models in order and fall back on failure."""
    for model_name in model_chain:
        try:
            if model_name.startswith(GEMINI_DIRECT_MODEL_PREFIX):
                real_model = model_name[len(GEMINI_DIRECT_MODEL_PREFIX):]
                content, usage_obj = _call_gemini_direct(real_model, messages, temperature)
                if content:
                    log_usage(model_name, role, usage_obj)
                    return content
                log_usage(model_name, role, usage_obj, error="empty response")
                continue

            response = openrouter_client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=temperature
            )
            if response and hasattr(response, 'choices') and response.choices:
                log_usage(model_name, role, getattr(response, "usage", None))
                return response.choices[0].message.content.strip()
        except Exception as e:
            log_usage(model_name, role, None, error=str(e)[:150])
            pass 
    return "ERROR: All models in the fallback chain failed."

def clean_json_markdown(raw_string: str) -> str:
    """Extract JSON from model output."""
    text = raw_string.strip()

    # Peel off an outer fenced code block, if present. Uses the FIRST and
    # LAST ``` in the text (not a naive split) so a fence marker that shows
    # up inside a generated file's own content (e.g. a README.md value
    # containing an example code block) isn't mistaken for the wrapper
    # boundary.
    if "```" in text:
        first, last = text.find("```"), text.rfind("```")
        if last > first:
            fenced = text[first + 3:last].strip()
            first_line, sep, rest = fenced.partition("\n")
            if sep and first_line.strip().isalpha():  # a bare "json" language tag
                fenced = rest.strip()
            if fenced:
                text = fenced

    # If there's still stray text around the JSON object itself (a lead-in
    # sentence, a trailing "Let me know if..." aside), slice from the first
    # "{" to the last "}" as a best-effort extraction — cheap, and avoids
    # discarding an otherwise-good generation over one stray sentence.
    if not text.startswith("{"):
        first_brace, last_brace = text.find("{"), text.rfind("}")
        if first_brace != -1 and last_brace > first_brace:
            text = text[first_brace:last_brace + 1]

    return text


def parse_model_json(cleaned_text: str):
    """Parse JSON, with a small recovery fallback."""
    try:
        return json.loads(cleaned_text)
    except json.JSONDecodeError:
        pass

    try:
        obj, _end_index = json.JSONDecoder().raw_decode(cleaned_text.strip())
        return obj
    except json.JSONDecodeError:
        return None

# --- IMAGE GENERATION ENGINE (OpenRouter, replaces the broken Imagen call) ---


def encode_image_to_data_url(path: str) -> str:
    """Convert an image file to a data URL."""
    import base64
    import mimetypes
    mime_type = mimetypes.guess_type(path)[0] or "image/png"
    with open(path, "rb") as f:
        b64_data = base64.b64encode(f.read()).decode("utf-8")
    return f"data:{mime_type};base64,{b64_data}"


def forge_image_generator(prompt: str, reference_paths: list = None) -> dict:
    """Generate an image with the best available model."""
    import base64

    content = [{"type": "text", "text": prompt}]
    for path in (reference_paths or []):
        try:
            content.append({"type": "image_url", "image_url": {"url": encode_image_to_data_url(path)}})
        except Exception as e:
            print(f"  [!] Could not load reference image {path}: {e}")

    last_error = None
    for model_name in IMAGE_MODELS:
        try:
            response = openrouter_client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": content}],
                extra_body={"modalities": ["image", "text"]},
            )
            message = response.choices[0].message
            usage = getattr(response, "usage", None)

            # OpenRouter's image-output shape: check the documented spot first
            # (message.images), then fall back to content-part parsing, since
            # this response format is still fairly new and worth defending.
            images = getattr(message, "images", None)
            if images:
                url = images[0].get("image_url", {}).get("url", "")
                if "," in url:
                    log_usage(model_name, "image_generation", usage)
                    return {"success": True, "image_bytes": base64.b64decode(url.split(",", 1)[1]),
                            "model": model_name, "error": None}

            if isinstance(message.content, list):
                for part in message.content:
                    part_dict = part if isinstance(part, dict) else getattr(part, "__dict__", {})
                    if part_dict.get("type") == "image_url":
                        url = part_dict.get("image_url", {}).get("url", "")
                        if "," in url:
                            log_usage(model_name, "image_generation", usage)
                            return {"success": True, "image_bytes": base64.b64decode(url.split(",", 1)[1]),
                                    "model": model_name, "error": None}

            last_error = f"{model_name} responded but returned no parsable image data"
            log_usage(model_name, "image_generation", usage, error=last_error)
            print(f"  [!] {last_error}, trying next model...")

        except Exception as e:
            last_error = f"{model_name} failed: {str(e)[:150]}"
            log_usage(model_name, "image_generation", None, error=last_error)
            print(f"  [!] {last_error}")
            continue

    return {"success": False, "image_bytes": None, "model": None, "error": last_error or "all image models failed"}

# --- SANDBOX EXECUTION ENGINE ---
# This used to call the public Piston API (emkc.org) to run each file in an
# isolated remote container. Piston stopped being freely available to the
# public as of Feb 15, 2026 — keys are now granted by request only, and
# the project's own docs explicitly exclude this category of project
# ("vibe-coded ai slop projects" are named, verbatim, as one of the
# categories that won't be granted a key). So this now runs files locally
# instead, in a disposable temp directory, with a few guardrails:
#   1. A file that starts a server / blocks on a socket at import time
#      (app.run(), .listen(), serve_forever()) would just hang until the
#      timeout — that reads as a failure for code that's actually correct,
#      so these are detected and marked "skipped" rather than tested.
#   2. Sibling files in the same project (e.g. "from utils import helper")
#      are written alongside the target file in the temp dir so the import
#      has a chance to resolve, instead of every multi-file project
#      false-failing on principle.
#   3. Since this now runs in your real Python/Node environment rather
#      than a bare container, a missing third-party package (Flask,
#      requests, etc.) is only known once it's actually tried — a
#      ModuleNotFoundError / "Cannot find module" after the fact gets
#      downgraded to "skipped" with a hint of what to install, rather than
#      reported as a real bug in the generated code.
# Trade-off worth knowing: this is real execution on your own machine, not
# a remote sandbox — isolated by a throwaway temp folder, a short timeout,
# and stdin closed, but not by a container. That's the same trust boundary
# as running the generated file yourself right after this tool writes it;
# this just does it automatically, a step earlier.

_NODE_BUILTIN_MODULES = {
    "fs", "path", "http", "https", "os", "crypto", "url", "util", "events",
    "stream", "child_process", "querystring", "buffer", "assert", "net",
    "readline", "zlib", "process", "timers", "dns", "tls", "cluster", "vm",
}

_BLOCKING_SERVER_PATTERNS = (
    "app.run(", ".listen(", "serve_forever(", "uvicorn.run(",
    "app.run_server(", "socketio.run(",
)

_PY_MISSING_MODULE_RE = re.compile(r"ModuleNotFoundError: No module named '([\w\.]+)'")
_JS_MISSING_MODULE_RE = re.compile(r"Cannot find module '([^']+)'")

SANDBOX_TIMEOUT_SECONDS = 10


def _looks_like_blocking_server(source_code: str) -> bool:
    """Flags files that start a server / block on a socket at import time.
    Deliberately narrow patterns (tied to common framework conventions like
    app.run() and .listen()) rather than a bare ".run(" — over-matching
    just means a bit less test coverage, but under-matching risks sending
    working server-startup code through the fixer, which is worse."""
    return any(pattern in source_code for pattern in _BLOCKING_SERVER_PATTERNS)


def _python_top_level_imports(source_code: str) -> set:
    """Best-effort static scan for top-level import targets in Python
    source — regex-based, not a real parser, so it can miss dynamic
    imports. Used to find LOCAL sibling files to include (e.g. "utils" ->
    utils.py); third-party packages are no longer pre-filtered here since
    local execution can actually find them if they're installed — see the
    missing-module regexes above for the post-hoc handling instead.
    Relative imports ("from . import x") are skipped since they're always
    local."""
    modules = set()
    for m in re.finditer(r'^\s*import\s+([a-zA-Z_][\w]*)', source_code, re.MULTILINE):
        modules.add(m.group(1))
    for m in re.finditer(r'^\s*from\s+(\.*)([a-zA-Z_][\w]*)?\s+import', source_code, re.MULTILINE):
        dots, name = m.group(1), m.group(2)
        if not dots and name:
            modules.add(name)
    return modules


def _js_top_level_imports(source_code: str) -> set:
    """Best-effort static scan for require()/import targets in JS source,
    same regex-based caveats as _python_top_level_imports, same purpose
    (finding local sibling files to include alongside the target)."""
    modules = set()
    for m in re.finditer(r'require\(\s*[\'"]([^\'"]+)[\'"]\s*\)', source_code):
        modules.add(m.group(1))
    for m in re.finditer(r'\bfrom\s+[\'"]([^\'"]+)[\'"]', source_code):
        modules.add(m.group(1))
    return modules


def _local_py_module_file(module_name: str, current_filepath: str, files_dict: dict):
    """Looks for a same-directory project file matching a bare Python
    module name ("utils" -> "utils.py" next to current_filepath). Same
    directory only, matching how Python itself resolves a plain `import
    utils` (script's own directory first). Returns the matching relative
    path, or None if there isn't one (a genuinely third-party package)."""
    base_dir = os.path.dirname(current_filepath)
    candidate = (f"{base_dir}/{module_name}.py" if base_dir else f"{module_name}.py")
    for path in files_dict:
        if path.replace(os.sep, "/") == candidate:
            return path
    return None


def _resolve_relative_js_import(base_dir: str, import_path: str, files_dict: dict):
    """Resolves a relative JS import ("./utils" or "../lib/helpers") against
    the project's file map, trying common suffixes since import statements
    usually omit the extension."""
    raw = os.path.normpath(os.path.join(base_dir, import_path)).replace(os.sep, "/")
    for suffix in ("", ".js", "/index.js"):
        candidate = raw + suffix
        for path in files_dict:
            if path.replace(os.sep, "/") == candidate:
                return path
    return None


def _run_local_subprocess(filepath: str, files_to_write: dict, language: str,
                           timeout: int = SANDBOX_TIMEOUT_SECONDS) -> dict:
    """Runs one project file locally in a disposable temp directory — not
    your real project folder — with a short timeout and stdin closed, so a
    hang or an accidental file write can't reach anything real. Returns
    {"success", "skipped", "reason", "error_trace"}, same shape as before."""
    tmp_dir = tempfile.mkdtemp(prefix="sandbox_check_")
    try:
        for rel_path, content in files_to_write.items():
            full_path = os.path.join(tmp_dir, rel_path)
            os.makedirs(os.path.dirname(full_path) or tmp_dir, exist_ok=True)
            with open(full_path, "w", encoding="utf-8") as f:
                f.write(content)

        target_path = os.path.join(tmp_dir, filepath)
        cmd = [sys.executable, target_path] if language == "python" else ["node", target_path]

        try:
            proc = subprocess.run(
                cmd, cwd=tmp_dir, stdin=subprocess.DEVNULL,
                capture_output=True, text=True, timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return {"success": False, "skipped": False, "reason": None,
                    "error_trace": f"Timed out after {timeout}s without exiting "
                                    "(possibly waiting on input or a network call the blocking-pattern check didn't catch)"}
        except FileNotFoundError:
            return {"success": True, "skipped": True,
                    "reason": f"'{cmd[0]}' isn't available on this machine to run this check", "error_trace": None}

        if proc.returncode == 0:
            return {"success": True, "skipped": False, "reason": None, "error_trace": None}

        stderr = proc.stderr.strip() if proc.stderr else (proc.stdout.strip() or "Execution failed with no output.")
        missing_match = _PY_MISSING_MODULE_RE.search(stderr) or _JS_MISSING_MODULE_RE.search(stderr)
        if missing_match:
            missing = missing_match.group(1)
            return {"success": True, "skipped": True,
                    "reason": f"needs the '{missing}' package, which isn't installed here — "
                               f"install it (or the project's requirements) to include this file in future checks",
                    "error_trace": None}

        return {"success": False, "skipped": False, "reason": None, "error_trace": stderr}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def run_code_in_sandbox(filepath: str, source_code: str, files_dict: dict = None) -> dict:
    """Executes one project file locally (see the section note above for
    why this isn't Piston anymore) to catch runtime errors.

    Returns {"success": bool, "skipped": bool, "reason": str|None, "error_trace": str|None}.
    skipped=True (with success=True) means "not tested, and that's the
    correct call" — an unsupported file type, a blocking server pattern,
    a missing interpreter (e.g. no Node installed), or a missing package
    discovered after actually trying to run it. files_dict, if given,
    supplies sibling files from the same project so local imports have a
    chance to resolve.
    """
    ext = filepath.split(".")[-1].lower()
    language = {"py": "python", "js": "javascript"}.get(ext)

    if not language:
        return {"success": True, "skipped": True, "reason": "not a sandbox-supported file type", "error_trace": None}

    if _looks_like_blocking_server(source_code):
        return {"success": True, "skipped": True,
                "reason": "starts a server / blocks on a socket at import time — would hang, not fail",
                "error_trace": None}

    if language == "javascript" and shutil.which("node") is None:
        return {"success": True, "skipped": True,
                "reason": "Node.js isn't installed on this machine, so .js files can't be checked", "error_trace": None}

    files_dict = files_dict or {}
    files_to_write = {filepath: source_code}

    if language == "python":
        for m in _python_top_level_imports(source_code):
            sib = _local_py_module_file(m, filepath, files_dict)
            if sib:
                files_to_write[sib] = files_dict[sib]
    elif language == "javascript":
        base_dir = os.path.dirname(filepath)
        for m in _js_top_level_imports(source_code):
            if m.startswith("."):
                sib = _resolve_relative_js_import(base_dir, m, files_dict)
                if sib:
                    files_to_write[sib] = files_dict[sib]

    return _run_local_subprocess(filepath, files_to_write, language)


def analyze_project_sandbox(files_dict: dict) -> dict:
    """Runs run_code_in_sandbox across every file in a project and buckets
    the results. Returns {"passed": [path...], "failed": [(path, trace)...],
    "skipped": [(path, reason)...]}."""
    results = {"passed": [], "failed": [], "skipped": []}
    for filepath, content in files_dict.items():
        outcome = run_code_in_sandbox(filepath, content, files_dict)
        if outcome["skipped"]:
            results["skipped"].append((filepath, outcome["reason"]))
        elif outcome["success"]:
            results["passed"].append(filepath)
        else:
            results["failed"].append((filepath, outcome["error_trace"]))
    return results


def format_sandbox_errors(failed: list) -> str:
    """Formats analyze_project_sandbox()'s failed list into the single
    string forge_fixer expects, batching every broken file into ONE fixer
    call instead of one call per file (this is the token-expensive part of
    the pipeline, so batching it matters)."""
    return "\n\n".join(f"--- {path} ---\n{trace}" for path, trace in failed)

# --- CODING ENGINE PIPELINE ---

def flatten_file_paths(files_dict: dict) -> dict:
    """Collapses any nested paths a model returns (e.g. "frontend/index.html",
    "backend/app.py") down to flat filenames in a single folder — no
    frontend/backend/src split. Applied as a defensive backstop even though
    the prompts below also ask for a flat layout, since free/smaller models
    don't always follow instructions exactly.
    Collisions (two different subfolders both containing a "style.css") are
    disambiguated by folding the parent folder name into the filename
    instead of one silently overwriting the other."""
    flat = {}
    for path, content in files_dict.items():
        parts = path.replace("\\", "/").split("/")
        name = parts[-1]
        parent = "-".join(p for p in parts[:-1] if p)

        candidate = name
        if candidate in flat and parent:
            candidate = f"{parent}-{name}"

        n = 2
        base_candidate = candidate
        while candidate in flat:
            stem, dot, ext = base_candidate.rpartition(".")
            candidate = f"{stem}-{n}.{ext}" if dot else f"{base_candidate}-{n}"
            n += 1

        flat[candidate] = content
    return flat


def refine_coding_prompt(raw_prompt: str) -> str:
    """
    Expands a short/vague coding request into a concrete, detailed build
    spec before it reaches forge_writer. This is the actual fix for "my
    app came out way more generic than what I described" — that's usually
    not forge_writer's fault, a vague prompt genuinely doesn't give it
    anything specific to build (e.g. "gym tracker" vs. spelling out a
    calendar, muscle-group categories, and volume analytics). Asks the
    model to make reasonable assumptions rather than asking clarifying
    questions of its own, since there's no back-and-forth here.
    Returns raw_prompt unchanged if the refinement call fails, so a
    failure here never blocks generation entirely.
    """
    system_prompt = """
    You are a product spec writer. Given a short app/site request, rewrite
    it as a detailed, concrete build spec: list the explicit
    sections/pages, the specific data fields and interactions, and any
    domain-specific content the request implies (e.g. if it's
    fitness-related, list the actual muscle groups/exercise categories
    rather than saying "a list of items"). Make reasonable assumptions
    instead of leaving things vague — there's no chance to ask a follow-up
    question. Output ONLY the expanded spec as plain text, no preamble, no
    markdown headers.
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": raw_prompt},
    ]
    result = safe_api_call(JUDGE_A_MODELS, messages, temperature=0.5, role="prompt_refiner")
    if result.startswith("ERROR: All models"):
        return raw_prompt
    return result


def forge_writer(prompt: str) -> dict:
    """Generates project folder structures and code files in a single JSON map."""
    system_prompt = """
    You are a principal full-stack engineer with strong product taste.
    Analyze the user request and generate all necessary code files (HTML, CSS, JS, Python backend, etc.) to build a complete, polished application — not a bare-minimum skeleton.

    Quality bar:
    - Real, distinctive UI: thoughtful layout, spacing, and typography — not default browser styling or a single unstyled div.
    - Handle the obvious edge cases (empty states, invalid input, failed requests), not just the happy path.
    - Include the small details that make an app feel finished (loading states, basic validation, sensible defaults).
    - Prefer widely-supported, currently-maintained libraries; do not invent APIs or packages that don't exist.
    - If a hero/concept image (e.g. hero.png) is referenced or provided, give it tasteful CSS animation (a subtle Ken Burns zoom, fade-in on load, or parallax on scroll) rather than dropping it in static.

    File layout: put every file directly in ONE flat project folder — no "frontend/", "backend/", or "src/" subfolders. Use plain top-level filenames like "index.html", "style.css", "app.py".

    You must return your response strictly as a single, valid JSON object where:
    - The keys are flat relative file paths (e.g., "index.html", "app.py") — no subfolders.
    - The values are the complete, production-ready code strings for those files.
    
    Rules:
    1. Output raw JSON only. Do not wrap it in markdown code blocks.
    2. Do not include any explanations, introduction, or markdown commentary outside the JSON structure.
    """
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt}
    ]
    
    raw_output = safe_api_call(CODING_MODELS, messages, temperature=0.3, role="writer")

    if raw_output.startswith("ERROR: All models"):
        # every model in CODING_MODELS failed — surface it clearly instead of
        # silently writing "ERROR: ..." to disk as a fake app.py
        return None

    cleaned_output = clean_json_markdown(raw_output)
    parsed = parse_model_json(cleaned_output)

    if parsed is None:
        # not valid JSON at all, even with recovery — treat the raw text as
        # a single file rather than silently discarding it
        return {"app.py": cleaned_output}

    if isinstance(parsed, dict) and parsed:
        return flatten_file_paths(parsed)

    # valid JSON, but not the {path: code} shape we asked for (e.g. the model
    # returned a list or a bare string) — don't pretend this is a real result
    return None

def run_judge_debate(files_dict: dict) -> str:
    """
    3-turn debate between two judges, kept deliberately token-light:
      Turn 1 (Judge A, gets FULL code): produces a terse, line-referenced
              issue list. Each issue quotes the relevant snippet inline so
              later turns don't need the code re-sent.
      Turn 2 (Judge B, gets ONLY the issue list): reacts item-by-item —
              agree / disagree / add — no independent code re-read.
      Turn 3 (Judge A, gets issue list + B's reactions): resolves any
              disagreements and outputs the FINAL consolidated list directly.
              This replaces the old separate "compiler" call — the
              resolution turn already knows enough to finalize it.

    Full code is sent exactly once (turn 1), matching the same rule used
    in forge_fixer: full code only where a turn is actually reading fresh
    or writing a patch — everything in between debates the review, not
    the file.
    """
    code_context = json.dumps(files_dict, indent=2)

    judge_a_system = (
        "You are Judge A, a critical code inspector. Find real syntax errors, "
        "logic bugs, or design flaws — do not invent issues. "
        "Output ONLY a terse, line-referenced list, one issue per line, format: "
        "`path/file.py:L14 | short description | quoted snippet`. "
        "No prose, no repeating the full file, max ~150 words total."
    )
    judge_b_system = (
        "You are Judge B, reviewing Judge A's issue list (not the original file). "
        "For EACH issue: reply AGREE, DISAGREE (with a one-line reason), or ADD "
        "(a new issue A missed, same line-referenced format). "
        "Do not restate issues you agree with in full — just 'AGREE: L14'. "
        "No prose outside this, max ~150 words total."
    )
    judge_a_resolve_system = (
        "You are Judge A, resolving your debate with Judge B. For every DISAGREE, "
        "decide and briefly say why. Then output the FINAL list: only issues both "
        "judges are confident are real, same line-referenced format as before. "
        "If a disagreement genuinely can't be settled from the discussion so far, "
        "add one line 'UNRESOLVED: L<line> | <why>' for that item only — don't use "
        "this by default, most disagreements you can just decide. "
        "If nothing survives, reply exactly CLEAN. No other prose."
    )
    judge_b_tiebreak_system = (
        "You are Judge B giving the final ruling on unresolved items only. "
        "One line per item: 'RULING: L<line> | KEEP | <why>' or "
        "'RULING: L<line> | DROP | <why>'. Nothing else, no discussion."
    )

    turn1_issues = safe_api_call(
        JUDGE_A_MODELS,
        [{"role": "system", "content": judge_a_system},
         {"role": "user", "content": f"Review this code:\n{code_context}"}],
        0.2, role="judge_a_review"
    )

    turn2_reactions = safe_api_call(
        JUDGE_B_MODELS,
        [{"role": "system", "content": judge_b_system},
         {"role": "user", "content": f"Judge A's issue list:\n{turn1_issues}"}],
        0.2, role="judge_b_react"
    )

    final_issues = safe_api_call(
        JUDGE_A_MODELS,
        [{"role": "system", "content": judge_a_resolve_system},
         {"role": "user", "content": f"Your original list:\n{turn1_issues}\n\nJudge B's reactions:\n{turn2_reactions}"}],
        0.1, role="judge_a_resolve"
    )

    # Turn 4 — conditional tie-break, only fires when turn 3 genuinely couldn't
    # settle something. Most runs skip this entirely, which is the point.
    if "UNRESOLVED" in final_issues.upper():
        tiebreak = safe_api_call(
            JUDGE_B_MODELS,
            [{"role": "system", "content": judge_b_tiebreak_system},
             {"role": "user", "content": f"Unresolved items:\n{final_issues}"}],
            0.1, role="judge_b_tiebreak"
        )
        final_issues = f"{final_issues}\n\nTie-break ruling:\n{tiebreak}"

    return final_issues

def forge_fixer(original_files: dict, static_issues: str = None, sandbox_errors: str = None) -> dict:
    """Applies code corrections based on static judge reviews AND/OR execution
    tracebacks — pass both at once when you have them (e.g. sandbox errors
    across every broken file in the project) so this is one batched call
    instead of one per issue. Returns the corrected {path: code} map, or
    None if the model's response couldn't be parsed as JSON — callers
    should keep original_files and tell the user the fix attempt failed,
    rather than silently pretending nothing happened."""
    system_prompt = """
    You are the Fixer. Correct the provided project JSON file map based on the static flaws or execution tracebacks provided.
    Keep the existing flat, single-folder file layout — do not introduce "frontend/", "backend/", or "src/" subfolders.
    
    Return your response strictly as a single, valid JSON object mapping the relative file paths to the corrected code strings. Do not include markdown wraps.
    """
    
    user_content = f"Original Files:\n{json.dumps(original_files, indent=2)}\n\n"
    if static_issues and static_issues != "CLEAN":
        user_content += f"Static Judge Issues:\n{static_issues}\n\n"
    if sandbox_errors:
        user_content += f"Sandbox Execution Errors (Tracebacks):\n{sandbox_errors}\n\n"
        
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content}
    ]
    
    raw_output = safe_api_call(CODING_MODELS, messages, temperature=0.2, role="fixer")

    if raw_output.startswith("ERROR: All models"):
        return None

    cleaned_output = clean_json_markdown(raw_output)
    parsed = parse_model_json(cleaned_output)

    if parsed is None:
        return None

    if isinstance(parsed, dict) and parsed:
        return flatten_file_paths(parsed)
    return None

def forge_modifier(current_files: dict, prompt: str) -> dict:
    """Applies a user's chat-requested changes to the existing codebase.
    Returns the updated {path: code} map, or None if the model's response
    couldn't be parsed as JSON — callers should keep the previous state and
    tell the user to try rephrasing, rather than silently continuing as if
    nothing happened."""
    system_prompt = """
    You are a principal full-stack engineer with strong product taste.
    You will receive a JSON map representing the current files of a project, followed by a user's request for changes.
    Apply the changes and return the ENTIRE updated project as a single, valid JSON object mapping file paths to their complete, updated code.
    Keep the same quality bar as the rest of the app: real styling, sensible edge-case handling, no half-finished stubs.
    Keep the existing flat, single-folder file layout — do not introduce "frontend/", "backend/", or "src/" subfolders.
    If the request references adding or wiring in an image file (e.g. "use hero.png as the header background"), reference it by that relative filename directly and give it tasteful CSS animation (Ken Burns zoom, fade-in, or parallax) rather than a static drop-in.
    Do not output anything except the raw JSON object. Do not wrap in markdown blocks.
    """
    
    user_content = f"Current Project Files:\n{json.dumps(current_files, indent=2)}\n\nRequested Changes:\n{prompt}"
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content}
    ]
    
    raw_output = safe_api_call(CODING_MODELS, messages, temperature=0.3, role="modifier")

    if raw_output.startswith("ERROR: All models"):
        return None

    cleaned_output = clean_json_markdown(raw_output)
    parsed = parse_model_json(cleaned_output)

    if parsed is None:
        return None

    if isinstance(parsed, dict) and parsed:
        return flatten_file_paths(parsed)
    return None

def write_files_to_disk(folder_name: str, project_files: dict):
    """Utility to handle writing the dictionary of files to the actual hard drive."""
    for filepath, code_content in project_files.items():
        full_path = os.path.join(folder_name, filepath)
        directory = os.path.dirname(full_path)
        
        if directory and not os.path.exists(directory):
            os.makedirs(directory, exist_ok=True)
            
        with open(full_path, "w", encoding="utf-8") as f:
            f.write(code_content)
        print(f"Updated: {full_path}")


def _slugify(text: str) -> str:
    """Turns free text into a filesystem-safe folder-name segment."""
    text = re.sub(r'[^a-z0-9]+', '-', text.strip().lower())
    return text.strip('-')[:50]


def resolve_project_slug(raw_name: str, fallback_text: str = "") -> str:
    """Turns a user-supplied project name into a unique, filesystem-safe
    folder name under PROJECT_ROOT. Falls back to a slug of the coding
    prompt, then a timestamp, if the name was left blank — and
    disambiguates with -2, -3, etc. if that folder already exists, so a
    second project never silently lands on top of (and mixes files with)
    an earlier one, the way a single fixed "generated_code" folder used to."""
    slug = _slugify(raw_name) if raw_name else ""
    if not slug:
        slug = _slugify(fallback_text)
    if not slug:
        slug = f"project-{int(time.time())}"

    candidate = slug
    n = 2
    while os.path.exists(os.path.join(PROJECT_ROOT, candidate)):
        candidate = f"{slug}-{n}"
        n += 1
    return candidate


def _session_total_tokens() -> int:
    """Lightweight running grand-total for per-round feedback in the chat
    loop, without printing the full per-model breakdown every round (see
    print_session_usage for that, shown once when you leave the loop)."""
    return sum((e["input_tokens"] or 0) + (e["output_tokens"] or 0) for e in _usage_log if not e["error"])


def last_successful_model(role: str) -> str:
    """Looks up which model actually produced the most recent successful
    response for a given role ("writer", "fixer", "modifier", etc.) by
    scanning _usage_log backwards for the last entry with no error.
    CODING_MODELS tries several free models with very different capability
    in a fallback chain — the same prompt can come out dramatically
    different depending on which one actually answered, so surfacing this
    is the difference between "why did quality vary so much" being
    knowable versus a total mystery. Returns "unknown" if nothing found."""
    for entry in reversed(_usage_log):
        if entry["role"] == role and not entry["error"]:
            return entry["model"]
    return "unknown"


def print_sandbox_summary(results: dict):
    """Compact pass/fail/skip report from analyze_project_sandbox()."""
    passed, failed, skipped = results["passed"], results["failed"], results["skipped"]
    print(f"\n--- Sandbox check: {len(passed)} passed, {len(failed)} still failing, {len(skipped)} skipped ---")
    for path in passed:
        print(f"  [OK]      {path}")
    for path, reason in skipped:
        print(f"  [SKIPPED] {path} — {reason}")
    for path, trace in failed:
        lines = trace.strip().splitlines() if trace else []
        last_line = lines[-1] if lines else "unknown error"
        print(f"  [FAILED]  {path} — {last_line}")


def run_sandbox_and_autofix(files_dict: dict, max_fix_attempts: int = 2) -> tuple:
    """Runs the sandbox check, and if anything genuinely fails (not
    skipped), batches ALL failures into ONE forge_fixer call and re-checks.
    Repeats up to max_fix_attempts times, then stops even if something is
    still failing — the fixer isn't guaranteed to succeed, and looping
    forever would just burn tokens on a file it can't fix.
    Returns (files_dict, last_analysis_results, attempted_fix: bool)."""
    attempted_fix = False
    results = analyze_project_sandbox(files_dict)

    for _ in range(max_fix_attempts):
        if not results["failed"]:
            break
        attempted_fix = True
        error_summary = format_sandbox_errors(results["failed"])

        stop_event = threading.Event()
        loader = threading.Thread(target=animate_loading, args=(stop_event, "Fixing sandbox errors..."))
        loader.start()
        try:
            fixed = forge_fixer(files_dict, sandbox_errors=error_summary)
        finally:
            stop_event.set()
            loader.join()

        if not fixed:
            break  # fixer failed outright — re-testing the same files won't help
        files_dict = fixed
        results = analyze_project_sandbox(files_dict)

    return files_dict, results, attempted_fix


def generate_project_concept_image(project_description: str) -> dict:
    """
    Two-stage creative pipeline for a project hero/concept image:
      1. A text model reads the project description and writes ONE
         concrete image-generation prompt for it — a bare "make an image
         for this app" tends to produce generic results.
      2. That prompt goes to forge_image_generator (the existing OpenRouter
         image models) to actually render it.
    Returns forge_image_generator's result dict plus "concept": the
    generated prompt text, so the caller can show it and reuse it on retry.
    """
    concept_system_prompt = """
    You are a creative director. Given a short description of an app or
    website, write ONE vivid, concrete image-generation prompt for a
    hero/concept image that fits it — describe subject, composition,
    lighting, and mood in 2-3 sentences. Output ONLY the prompt text,
    nothing else (no preamble, no quotes around it).
    """
    messages = [
        {"role": "system", "content": concept_system_prompt},
        {"role": "user", "content": project_description},
    ]
    image_prompt = safe_api_call(JUDGE_A_MODELS, messages, temperature=0.8, role="concept")

    if image_prompt.startswith("ERROR: All models"):
        return {"success": False, "image_bytes": None, "model": None,
                "error": "concept-writing step failed (all text models in the chain failed)", "concept": None}

    result = forge_image_generator(image_prompt)
    result["concept"] = image_prompt
    return result


def handle_concept_image_flow(project_description: str, output_folder: str):
    """Interactive concept -> image -> keep/retry/discard loop. On keep,
    saves the image into the project folder as hero.png so it's ready to
    reference from the chat loop right after (e.g. "use hero.png as the
    header background")."""
    while True:
        stop_event = threading.Event()
        loader = threading.Thread(target=animate_loading, args=(stop_event, "Dreaming up a concept..."))
        loader.start()
        try:
            result = generate_project_concept_image(project_description)
        finally:
            stop_event.set()
            loader.join()

        if not result["success"]:
            print(f"  [!] Concept image generation failed: {result['error']}")
            if input("  Try again? (y/N): ").strip().lower() != 'y':
                return None
            continue

        print(f"\n  Concept: {result['concept']}")
        os.makedirs(output_folder, exist_ok=True)
        preview_path = os.path.join(output_folder, "concept_preview.png")
        with open(preview_path, "wb") as f:
            f.write(result["image_bytes"])
        print(f"  Saved preview to: {preview_path}  (model: {result['model']})")
        print("  Open it and take a look.")

        choice = input("  Keep it? (y = save as hero.png / r = retry / n = discard): ").strip().lower()
        if choice == 'y':
            final_path = os.path.join(output_folder, "hero.png")
            with open(final_path, "wb") as f:
                f.write(result["image_bytes"])
            print(f"  Saved as: {final_path}")
            print("  Ask for it in the chat below (e.g. \"use hero.png as the header background\") to wire it into the site.")
            print("  Want it animated instead of static? There's no free API for real image-to-video "
                  "generation, so this stays a manual step: take hero.png to vids.google.com (Google's own "
                  "free Veo tool, works with any Gmail account) to turn it into a short video clip, then drop "
                  "the result back into this folder and ask for it in the chat below the same way.")
            print("  (Skip the random \"free unlimited Veo\" sites that show up when searching this — "
                  "real Veo access isn't unlimited or free elsewhere, so those are worth being wary of.)")
            return final_path
        elif choice == 'r':
            continue
        else:
            return None


def run_chat_modification_loop(current_files: dict, folder_name: str) -> dict:
    """Shared chat-based edit loop: keeps asking what to change and applies
    it via forge_modifier, sandbox-checks + auto-fixes the result, writes
    to disk, and loops forever — stop with Ctrl+C when you're done, same
    as any other REPL. Used both right after a fresh generation and when
    resuming a previous project, so the two flows can't drift apart.
    Returns the final files dict."""
    print(f"\nProject is live in: {folder_name}")
    print("Chat about it now — describe a change and I'll apply it to the code.")
    print("Press Ctrl+C when you're done to return to the main menu.")

    try:
        while True:
            try:
                change_request = input("\nChange request > ").strip()
            except EOFError:
                break  # stdin closed (e.g. piped input) — nothing more to read

            if not change_request:
                continue

            stop_event = threading.Event()
            loader = threading.Thread(target=animate_loading, args=(stop_event, "Applying your changes..."))
            loader.start()
            try:
                updated_files = forge_modifier(current_files, change_request)
            finally:
                stop_event.set()
                loader.join()

            if not updated_files:
                print("  [!] That change didn't come back as valid code — nothing was applied. "
                      "Try rephrasing or being more specific.")
                continue

            current_files = updated_files
            print(f"  (applied by: {last_successful_model('modifier')})")
            current_files, sandbox_results, _ = run_sandbox_and_autofix(current_files, max_fix_attempts=1)
            print_sandbox_summary(sandbox_results)

            write_files_to_disk(folder_name, current_files)
            print(f"  Updated files written to: {folder_name}")
            print(f"  (session total: {_session_total_tokens()} tokens so far)")
    except KeyboardInterrupt:
        print("\n\nExiting chat mode — back to the main menu.")

    print_session_usage()
    return current_files


def handle_code_generation():
    """Asks for a project name first, generates the project, runs it
    through sandbox verification (+ auto-fix) and an optional deeper
    quality review, offers a concept/hero image, writes everything into
    its own flat project folder, then hands off to the chat loop so
    follow-up changes can be requested without starting over."""
    project_name_raw = input(
        "\nProject name (used as the folder name — Enter to auto-name from the prompt): "
    ).strip()

    prompt = input(
        "\nEnter a coding task or feature request for the AI code generator:\n> "
    ).strip()

    if not prompt:
        print("No prompt provided. Returning to the main menu.")
        return

    # Only offer this for short prompts. Expansion exists to fix vague
    # requests turning into generic output — a prompt that's already
    # detailed doesn't need it, and running it through a free model's
    # rewrite risks the opposite: your specifics getting reworded into
    # something blander. ~30 words is a rough "already spelled it out"
    # threshold, not a precise one.
    if len(prompt.split()) < 30:
        expand = input(
            "\nExpand this into a more detailed build spec first? Helps avoid generic "
            "output on short prompts. (y/N): "
        ).strip().lower()
        if expand == 'y':
            stop_event = threading.Event()
            loader = threading.Thread(target=animate_loading, args=(stop_event, "Expanding your prompt..."))
            loader.start()
            try:
                expanded_prompt = refine_coding_prompt(prompt)
            finally:
                stop_event.set()
                loader.join()

            if expanded_prompt != prompt:
                print(f"\n--- Expanded spec ---\n{expanded_prompt}\n---")
                use_it = input("Use this expanded spec? (Y/n): ").strip().lower()
                if use_it != 'n':
                    prompt = expanded_prompt
            else:
                print("  [!] Expansion didn't come back cleanly — using your original prompt as-is.")

    project_slug = resolve_project_slug(project_name_raw, fallback_text=prompt)

    stop_event = threading.Event()
    loader = threading.Thread(
        target=animate_loading,
        args=(stop_event, "Generating code with AI agents..."),
    )
    loader.start()

    try:
        project_files = forge_writer(prompt)
    finally:
        stop_event.set()
        loader.join()

    if not isinstance(project_files, dict) or not project_files:
        print("\nFailed to generate code. Here's what actually happened:")
        recent_writer_errors = [e for e in _usage_log if e["role"] == "writer" and e["error"]]
        if recent_writer_errors:
            for e in recent_writer_errors[-len(CODING_MODELS):]:
                print(f"  - {e['model']}: {e['error']}")
        else:
            print("  - All models in CODING_MODELS responded, but none returned a "
                  "usable {filepath: code} JSON object — try rephrasing the prompt "
                  "to be more explicit about wanting a JSON file map.")
        print(f"  Models tried: {', '.join(CODING_MODELS)}")
        return

    print(f"\nGenerated {len(project_files)} file(s) (using: {last_successful_model('writer')}):")
    for path in project_files:
        print(f"  - {path}")

    project_files, sandbox_results, _ = run_sandbox_and_autofix(project_files)
    print_sandbox_summary(sandbox_results)

    run_review = input(
        "\nRun a deeper quality review? Catches logic/design issues beyond "
        "syntax, at the cost of a few extra small model calls (3-4). (y/N): "
    ).strip().lower()

    if run_review == 'y':
        stop_event = threading.Event()
        loader = threading.Thread(target=animate_loading, args=(stop_event, "Running judge review..."))
        loader.start()
        try:
            issues = run_judge_debate(project_files)
        finally:
            stop_event.set()
            loader.join()

        if issues.strip() != "CLEAN" and not issues.startswith("ERROR: All models"):
            print(f"\nJudge review found issues:\n{issues}")
            stop_event = threading.Event()
            loader = threading.Thread(target=animate_loading, args=(stop_event, "Applying review fixes..."))
            loader.start()
            try:
                fixed = forge_fixer(project_files, static_issues=issues)
            finally:
                stop_event.set()
                loader.join()

            if fixed:
                project_files = fixed
                print(f"  (fixed by: {last_successful_model('fixer')})")
                project_files, sandbox_results, _ = run_sandbox_and_autofix(project_files, max_fix_attempts=1)
                print_sandbox_summary(sandbox_results)
            else:
                print("  [!] Review fixes didn't come back as valid code — keeping the pre-review version.")
        else:
            print("\nJudge review: no issues found.")

    output_folder = os.path.join(PROJECT_ROOT, project_slug)
    write_files_to_disk(output_folder, project_files)
    print(f"\nCode generation complete. Files written to: {output_folder}")

    want_image = input(
        "\nGenerate a concept/hero image for this? Uses paid OpenRouter image "
        "models — no free tier exists for image generation right now. (y/N): "
    ).strip().lower()
    if want_image == 'y':
        handle_concept_image_flow(prompt, output_folder)
        print_session_usage()

    run_chat_modification_loop(project_files, output_folder)


def handle_resume_project():
    """Lists previously generated project folders and lets you pick one to
    keep chatting with — reads its files back into memory and re-enters
    the same chat modification loop used right after a fresh generation."""
    if not os.path.isdir(PROJECT_ROOT):
        print("\nNo previous projects found yet — generate one first (option 1).")
        return

    projects = sorted(
        d for d in os.listdir(PROJECT_ROOT)
        if os.path.isdir(os.path.join(PROJECT_ROOT, d))
    )
    if not projects:
        print("\nNo previous projects found yet — generate one first (option 1).")
        return

    print("\nPrevious projects:")
    for i, name in enumerate(projects, start=1):
        print(f"  {i}. {name}")

    choice = input("Pick a project number (Enter to cancel): ").strip()
    if not choice:
        return

    try:
        selected = projects[int(choice) - 1]
    except (ValueError, IndexError):
        print("  [!] Not a valid selection.")
        return

    folder_path = os.path.join(PROJECT_ROOT, selected)
    current_files = {}
    for root, _dirs, files in os.walk(folder_path):
        for fname in files:
            full_path = os.path.join(root, fname)
            rel_path = os.path.relpath(full_path, folder_path).replace(os.sep, "/")
            try:
                with open(full_path, "r", encoding="utf-8") as f:
                    current_files[rel_path] = f.read()
            except (UnicodeDecodeError, OSError):
                pass  # skip non-text files (e.g. hero.png) — nothing to chat-edit there

    if not current_files:
        print("  [!] That project folder has no editable text files.")
        return

    print(f"\nLoaded {len(current_files)} file(s) from {folder_path}.")
    run_chat_modification_loop(current_files, folder_path)

def handle_image_generation():
    """Manages prompt inputs, reference file ingestion, and local output persistence."""
    print("\n[Cost note: no free-tier image-generation model currently exists on "
          "OpenRouter — this spends real OpenRouter credit every time.]")
    prompt = input("\n[Prompt Rules: Include angle, aspect ratio, and framing directly in your text]\nEnter image prompt:\n> ")
    
    use_ref = input("Do you want to supply reference images? (y/n): ").strip().lower()
    valid_refs = []
    
    if use_ref == 'y':
        print("Enter the full file paths to your reference images. (Drag and drop works well).")
        print("Press Enter on a blank line when you are done adding files.")
        
        while True:
            raw_path = input("Path > ").strip()
            
            # If the user presses Enter without typing anything, break the loop
            if not raw_path:
                break
                
            # FIX: Strip out quotation marks that terminals add when dragging and dropping files
            clean_path = raw_path.strip(' "\'')
            
            if os.path.exists(clean_path):
                valid_refs.append(clean_path)
                print(f"  -> Successfully added: {clean_path}")
            else:
                print(f"  [!] Invalid path. Could not find: {clean_path}")

    stop_event = threading.Event()
    loader = threading.Thread(target=animate_loading, args=(stop_event, "Generating image via OpenRouter..."))
    loader.start()

    result = forge_image_generator(prompt, reference_paths=valid_refs)

    stop_event.set()
    loader.join()

    if not result["success"]:
        print(f"\nImage generation failed: {result['error']}")
        print_session_usage()
        return

    try:
        image = Image.open(BytesIO(result["image_bytes"]))
        filename = f"image_output_{int(time.time())}.png"
        image.save(filename)
        print(f"\nSuccess! Image written to file: {filename}  (model: {result['model']})")

        if valid_refs:
            print(f"Generated with {len(valid_refs)} reference image(s) as input context:")
            for ref in valid_refs:
                print(f" - {ref}")
    except Exception as e:
        print(f"\nImage was generated but could not be saved: {e}")

    print_session_usage()


def test_with_ref(ref_path: str = None):
    """Simulate image generation by transforming the provided reference image.

    This helps validate path handling and that the reference image can be
    read and saved. It does not call any external APIs.
    """
    try:
        # If a path was not provided, try to find a recent test image
        if not ref_path:
            candidates = [f for f in os.listdir('.') if f.startswith('image_output_test') and f.endswith('.png')]
            if candidates:
                ref_path = candidates[0]
        if not ref_path:
            print("No reference path provided and no test image found. Run --test-img first or provide a path.")
            return

        # Clean path of surrounding quotes
        ref_path = ref_path.strip(' "\'')
        if not os.path.exists(ref_path):
            print(f"Reference image not found: {ref_path}")
            return

        img = Image.open(ref_path)
        # Simple transformation to simulate a generated image
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
        filename = f"image_output_from_ref_{int(time.time())}.png"
        img.save(filename)
        print(f"Simulated generated image written to file: {filename}")
    except Exception as e:
        print(f"Test-with-ref failed: {e}")

# --- MAIN EXECUTION INTERACTIVE INTERFACE ---
def test_image_generation():
    """Creates a local placeholder image using PIL for offline testing."""
    try:
        from PIL import Image, ImageDraw, ImageFont
        img = Image.new('RGB', (512, 512), color=(73, 109, 137))
        draw = ImageDraw.Draw(img)
        try:
            font = ImageFont.load_default()
        except Exception:
            font = None
        draw.text((20, 230), "TEST IMAGE", fill=(255, 255, 255), font=font)
        filename = f"image_output_test_{int(time.time())}.png"
        img.save(filename)
        print(f"Test image written to file: {filename}")
    except Exception as e:
        print(f"Test image generation failed: {e}")


def main():
    # Support non-network test modes
    if '--test-img' in sys.argv:
        test_image_generation()
        return

    if '--test-with-ref' in sys.argv:
        # Allow optional path after the flag: --test-with-ref <path>
        try:
            idx = sys.argv.index('--test-with-ref')
            ref_arg = None
            if len(sys.argv) > idx + 1 and not sys.argv[idx + 1].startswith('--'):
                ref_arg = sys.argv[idx + 1]
        except Exception:
            ref_arg = None
        test_with_ref(ref_arg)
        return

    while True:
        print("\n=== ENGINE INTERACTIVE WORKSPACE ===")
        print("1. Code Writing (generate -> sandbox-verify -> auto-fix -> chat to refine)")
        print("2. Resume a Previous Project (keep chatting with it)")
        print("3. Image Generation (OpenRouter Multimodal, paid)")
        print("4. Check Token Usage & OpenRouter Key Status")
        print("5. Exit Terminal Workspace")
        
        choice = input("Select operation mode (1-5): ").strip()
        
        if choice == '1':
            handle_code_generation()
        elif choice == '2':
            handle_resume_project()
        elif choice == '3':
            handle_image_generation()
        elif choice == '4':
            print_session_usage()
            check_openrouter_key_status()
        elif choice == '5':
            print("Closing interactive workspace session.")
            break
        else:
            print("Invalid index choice selected. Provide 1, 2, 3, 4, or 5.")

if __name__ == "__main__":
    main()