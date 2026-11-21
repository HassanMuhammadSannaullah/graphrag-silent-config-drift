"""Offline demonstration of GraphRAG 3.0.9's fail-open prompt loading (no LLM call, no API key needed).

Uses a copy of one of the article's real workspace configurations (settings.yaml and prompts/) and the
installed graphrag==3.0.9 package. For each scenario it records which system prompt a LocalSearch engine
ends up with, and every log record GraphRAG emits at DEBUG level or above while loading it.

Scenarios:
  A  load_config(), then load the prompt with the process still in the workspace (as at commit 7794bd4)
  B  load_config(), then restore the caller's working directory before loading the prompt (as at 1f6bcb1)
  C  absolute prompt path with a typo in the file name (configuration error, any working directory)
  D  prompt file deleted from the workspace (deployment error)
  E  the same check for the other search modes: global (map, reduce, knowledge), drift, basic

Usage: python demonstrate_prompt_fallback.py <workspace_dir> <out_dir>
"""
import hashlib
import importlib.metadata as md
import json
import logging
import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("GRAPHRAG_API_KEY", "not-used-offline")

from graphrag.config.load_config import load_config  # noqa: E402
from graphrag.prompts.query.local_search_system_prompt import LOCAL_SEARCH_SYSTEM_PROMPT  # noqa: E402
from graphrag.query.structured_search.local_search.search import LocalSearch  # noqa: E402
from graphrag.utils.api import load_search_prompt  # noqa: E402


class Capture(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.records = []

    def emit(self, record):
        if record.name.startswith("graphrag"):
            self.records.append(f"{record.levelname} {record.name}: {record.getMessage()[:200]}")


def md5(s):
    return hashlib.md5(s.encode("utf-8")).hexdigest() if s is not None else None


def effective(prompt):
    """System prompt a LocalSearch engine ends up with (model and context builder are not used here)."""
    class _Stub:  # stands in for the LLM; only its tokenizer attribute is read by the constructor
        tokenizer = object()
    return LocalSearch(model=_Stub(), context_builder=None, system_prompt=prompt).system_prompt


def classify(text, custom):
    if text == custom:
        return "custom (article's prompt)"
    if text == LOCAL_SEARCH_SYSTEM_PROMPT:
        return "GraphRAG default prompt"
    return "other"


def main():
    src, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cap = Capture()
    logging.getLogger().addHandler(cap)
    logging.getLogger().setLevel(logging.DEBUG)

    tmp = Path(tempfile.mkdtemp(prefix="grfallback_"))
    ws = tmp / "workspace"
    ws.mkdir()
    shutil.copy2(src / "settings.yaml", ws / "settings.yaml")
    shutil.copytree(src / "prompts", ws / "prompts")
    # read exactly as GraphRAG does (bytes, no newline translation)
    custom = (ws / "prompts" / "local_search_system_prompt.txt").read_bytes().decode("utf-8")
    caller_dir = tmp / "caller"
    caller_dir.mkdir()

    results = {"graphrag_version": md.version("graphrag"), "python": sys.version.split()[0],
               "workspace_copied_from": str(src), "custom_prompt_md5": md5(custom),
               "default_prompt_md5": md5(LOCAL_SEARCH_SYSTEM_PROMPT), "scenarios": {}}

    def run(name, description, fn):
        os.chdir(caller_dir)
        cap.records.clear()
        cfg, prompt = fn()
        eff = effective(prompt)
        results["scenarios"][name] = {
            "description": description, "configured_prompt": cfg, "cwd_when_loading": os.getcwd(),
            "load_search_prompt_returned": "None" if prompt is None else f"text (md5 {md5(prompt)})",
            "effective_prompt": classify(eff, custom), "effective_prompt_md5": md5(eff),
            "graphrag_log_records": list(cap.records),
            "warnings_or_errors": [r for r in cap.records if r.startswith(("WARNING", "ERROR", "CRITICAL"))]}

    def a():
        c = load_config(ws)  # GraphRAG changes the working directory into the workspace
        return c.local_search.prompt, load_search_prompt(c.local_search.prompt)

    def b():
        c = load_config(ws)
        os.chdir(caller_dir)  # caller restores its own working directory, as the later pipeline code did
        return c.local_search.prompt, load_search_prompt(c.local_search.prompt)

    def c_():
        c = load_config(ws, cli_overrides={"local_search": {"prompt": str(ws / "prompts" / "local_search_sytem_prompt.txt")}})
        return c.local_search.prompt, load_search_prompt(c.local_search.prompt)

    def d():
        p = ws / "prompts" / "local_search_system_prompt.txt"
        backup = p.read_bytes()
        p.unlink()
        try:
            c = load_config(ws)
            return c.local_search.prompt, load_search_prompt(c.local_search.prompt)
        finally:
            p.write_bytes(backup)

    run("A_cwd_in_workspace", "prompt loaded while the process is in the workspace (commit 7794bd4)", a)
    run("B_cwd_restored", "prompt loaded after the caller restored its working directory (commit 1f6bcb1)", b)
    run("C_path_typo", "absolute prompt path with a one-letter typo in the file name", c_)
    run("D_file_missing", "prompt file removed from the workspace", d)

    # E: the other search modes use the same loader
    other = {}
    modes = {"global_search": ["map_prompt", "reduce_prompt", "knowledge_prompt"],
             "drift_search": ["prompt", "reduce_prompt"], "basic_search": ["prompt"]}
    for mode, keys in modes.items():
        for k in keys:
            os.chdir(caller_dir)
            cfg = load_config(ws)  # now inside the workspace
            v = getattr(getattr(cfg, mode), k, None)
            inside = None if v is None else ("None" if load_search_prompt(v) is None else "text")
            os.chdir(caller_dir)
            after = None if v is None else ("None" if load_search_prompt(v) is None else "text")
            other[f"{mode}.{k}"] = {"configured": v, "file_in_workspace": (ws / v).exists() if v else None,
                                    "returned_with_cwd_in_workspace": inside,
                                    "returned_after_cwd_restore": after}
    results["other_search_modes"] = other

    (out / "fallback_demo_results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    shutil.copy2(Path(__file__), out / Path(__file__).name)
    os.chdir(out)
    shutil.rmtree(tmp, ignore_errors=True)
    for k, v in results["scenarios"].items():
        print(f"{k}: returned {v['load_search_prompt_returned']}; engine uses {v['effective_prompt']}; "
              f"warnings/errors logged: {len(v['warnings_or_errors'])}")
    print(json.dumps(other, indent=1))


if __name__ == "__main__":
    main()
