# -*- coding: utf-8 -*-
# Copyright (C) 2026 YoluDeer contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""本地科研计划问卷：浏览器填写，自动保存为 research_plan.md。"""
from __future__ import annotations

import argparse
import html
import json
import re
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PLACEHOLDER_RE = re.compile(r"_{4,}")
CHECKBOX_RE = re.compile(
    r"^(?P<indent>\s*)- \[(?P<checked>[ xX])\] ?(?P<rest>.*)$"
)
BULLET_RE = re.compile(r"^(?P<indent>\s*)- (?P<rest>.*)$")
HEADING_RE = re.compile(r"^(?P<prefix>#{1,6}\s+)(?P<rest>.*)$")
QUOTE_RE = re.compile(r"^(?P<prefix>>\s?)(?P<rest>.*)$")


def parse_template(text: str) -> list[dict]:
    lines: list[dict] = []
    for index, raw in enumerate(text.splitlines()):
        indent = len(raw) - len(raw.lstrip(" "))
        checkbox = CHECKBOX_RE.match(raw)
        bullet = BULLET_RE.match(raw)
        heading = HEADING_RE.match(raw)
        quote = QUOTE_RE.match(raw)
        if checkbox:
            kind = "checkbox"
            content = checkbox.group("rest")
            prefix = None
            checked = checkbox.group("checked").lower() == "x"
            indent = len(checkbox.group("indent"))
        elif bullet:
            kind = "bullet"
            content = bullet.group("rest")
            prefix = raw[: bullet.start("rest")]
            checked = False
            indent = len(bullet.group("indent"))
        elif heading:
            kind = "heading"
            content = heading.group("rest")
            prefix = heading.group("prefix")
            checked = False
            indent = 0
        elif quote:
            kind = "quote"
            content = quote.group("rest")
            prefix = quote.group("prefix")
            checked = False
            indent = 0
        elif not raw.strip():
            kind = "blank"
            content = ""
            prefix = ""
            checked = False
            indent = 0
        else:
            kind = "plain"
            content = raw
            prefix = ""
            checked = False
            indent = 0
        lines.append({
            "index": index,
            "kind": kind,
            "content": content,
            "prefix": prefix,
            "indent": indent,
            "checked": checked,
            "field_lengths": [len(match.group(0)) for match in PLACEHOLDER_RE.finditer(content)],
            "single": None,
        })

    for index, line in enumerate(lines):
        if line["kind"] != "checkbox":
            continue
        for previous_index in range(index - 1, -1, -1):
            previous = lines[previous_index]
            if previous["kind"] == "heading":
                break
            if previous["kind"] == "blank" or previous["indent"] >= line["indent"]:
                continue
            plain_text = previous["content"].replace("**", "").replace("`", "")
            if "单选" in plain_text:
                line["single"] = f"single-{previous_index}"
            break
    return lines


def _saved_content(line: dict, saved_raw: str) -> str | None:
    if line["kind"] == "checkbox":
        match = CHECKBOX_RE.match(saved_raw)
        return match.group("rest") if match else None
    if line["kind"] == "bullet":
        match = BULLET_RE.match(saved_raw)
        return match.group("rest") if match else None
    prefix = line["prefix"] or ""
    return saved_raw[len(prefix):] if saved_raw.startswith(prefix) else None


def restore_saved_state(lines: list[dict], saved_text: str | None):
    values: dict[tuple[int, int], str] = {}
    checked: dict[int, bool] = {}
    if saved_text is None:
        return values, checked
    saved_lines = saved_text.splitlines()
    if len(saved_lines) != len(lines):
        return values, checked

    for line, saved_raw in zip(lines, saved_lines):
        index = line["index"]
        if line["kind"] == "checkbox":
            match = CHECKBOX_RE.match(saved_raw)
            if match:
                checked[index] = match.group("checked").lower() == "x"
        if not line["field_lengths"]:
            continue
        saved_content = _saved_content(line, saved_raw)
        if saved_content is None:
            continue
        parts: list[str] = []
        last = 0
        for match in PLACEHOLDER_RE.finditer(line["content"]):
            parts.append(re.escape(line["content"][last:match.start()]))
            parts.append("(.*?)")
            last = match.end()
        parts.append(re.escape(line["content"][last:]))
        pattern = re.compile("^" + "".join(parts) + "$")
        matched = pattern.fullmatch(saved_content)
        if not matched:
            continue
        for field_index, (captured, original_length) in enumerate(
            zip(matched.groups(), line["field_lengths"])
        ):
            empty_placeholder = "_" * original_length
            values[(index, field_index)] = "" if captured == empty_placeholder else captured
    return values, checked


def inline_markdown(text: str) -> str:
    escaped = html.escape(text)
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    return escaped


def content_html(line: dict, values: dict[tuple[int, int], str]) -> str:
    content = line["content"]
    index = line["index"]
    matches = list(PLACEHOLDER_RE.finditer(content))
    if not matches:
        return inline_markdown(content)
    output: list[str] = []
    last = 0
    for field_index, match in enumerate(matches):
        output.append(inline_markdown(content[last:match.start()]))
        value = values.get((index, field_index), "")
        size = max(6, min(50, len(match.group(0)) * 2))
        label = re.sub(r"[*`_]+", "", content)[:100]
        output.append(
            f'<input type="text" data-line="{index}" data-field="{field_index}" '
            f'size="{size}" value="{html.escape(value, quote=True)}" '
            f'aria-label="{html.escape(label, quote=True)}" />'
        )
        last = match.end()
    output.append(inline_markdown(content[last:]))
    return "".join(output)


def render_page(
    lines: list[dict],
    values: dict[tuple[int, int], str],
    checked: dict[int, bool],
    plan_path: Path,
) -> str:
    rows: list[str] = []
    for line in lines:
        index = line["index"]
        kind = line["kind"]
        indent = line["indent"]
        body = content_html(line, values)
        if kind == "blank":
            rows.append('<div class="blank"></div>')
        elif kind == "heading":
            level = len(line["prefix"].strip())
            rows.append(f'<h{level} class="section-heading">{body}</h{level}>')
        elif kind == "quote":
            rows.append(f'<div class="note" style="--indent:{indent}">{body}</div>')
        else:
            classes = f"row {kind}"
            style = f"--indent:{indent}"
            control = ""
            if kind == "checkbox":
                is_checked = checked.get(index, line["checked"])
                checked_attr = " checked" if is_checked else ""
                single = line["single"] or ""
                single_attr = f' data-single-group="{single}"' if single else ""
                control = (
                    f'<input class="checkbox" type="checkbox" data-line="{index}"'
                    f'{checked_attr}{single_attr} aria-label="勾选选项" />'
                )
            elif kind == "bullet":
                control = '<span class="bullet" aria-hidden="true">•</span>'
            rows.append(
                f'<div class="{classes}" data-line="{index}" style="{style}">'
                f"{control}<div class=\"content\">{body}</div></div>"
            )

    line_data = [
        {
            "index": line["index"],
            "kind": line["kind"],
            "prefix": line["prefix"],
            "content": line["content"],
            "indent": line["indent"],
        }
        for line in lines
    ]
    json_lines = json.dumps(line_data, ensure_ascii=False).replace("<", "\\u003c")
    page = PAGE_HTML.replace("__ROWS__", "\n".join(rows))
    page = page.replace("__PLAN_LINES__", json_lines)
    page = page.replace("__PLAN_PATH__", html.escape(str(plan_path)))
    return page


PAGE_HTML = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>科研计划表</title>
<style>
:root {
  --bg: #f3f6fb;
  --card: #ffffff;
  --text: #172033;
  --muted: #64748b;
  --border: #dbe4f0;
  --accent: #2563eb;
  --accent-soft: #eff6ff;
  --ok: #15803d;
  --error: #b91c1c;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  color: var(--text);
  background: var(--bg);
  font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", sans-serif;
  font-size: 15px;
}
header {
  position: sticky;
  top: 0;
  z-index: 10;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  padding: 12px 24px;
  background: rgba(255, 255, 255, 0.96);
  border-bottom: 1px solid var(--border);
  backdrop-filter: blur(8px);
}
.header-title { font-weight: 700; white-space: nowrap; }
.save-state { color: var(--muted); font-size: 13px; text-align: right; }
.save-state.saved { color: var(--ok); }
.save-state.error { color: var(--error); }
.close-button {
  border: 1px solid var(--accent);
  border-radius: 8px;
  padding: 8px 14px;
  color: white;
  background: var(--accent);
  font: inherit;
  cursor: pointer;
  white-space: nowrap;
}
.close-button:disabled { opacity: .55; cursor: wait; }
main {
  max-width: 1040px;
  margin: 24px auto 64px;
  padding: 30px 42px 42px;
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 16px;
  box-shadow: 0 12px 36px rgba(15, 23, 42, .06);
}
.section-heading {
  margin: 30px 0 12px;
  padding-bottom: 8px;
  border-bottom: 2px solid var(--accent-soft);
  color: #1e40af;
}
h1.section-heading { margin-top: 0; border-bottom: 0; color: var(--text); }
h2.section-heading { font-size: 22px; }
h3.section-heading { font-size: 18px; }
.row {
  position: relative;
  width: calc(100% - var(--indent) * 11px);
  max-width: 100%;
  margin-left: calc(var(--indent) * 11px);
  padding: 5px 0 5px 28px;
}
.row.checkbox { padding: 4px 0 4px 28px; }
.row > .checkbox {
  position: absolute;
  left: 2px;
  top: 9px;
  width: 17px;
  height: 17px;
  margin: 0;
  accent-color: var(--accent);
  cursor: pointer;
}
.row > .bullet {
  position: absolute;
  left: 2px;
  top: 5px;
  width: 14px;
  color: var(--accent);
  font-weight: 700;
  text-align: center;
  line-height: 1.7;
}
.content {
  display: block;
  min-width: 0;
  line-height: 1.8;
  overflow-wrap: anywhere;
}
code {
  padding: 1px 5px;
  border-radius: 4px;
  background: #f1f5f9;
  color: #334155;
  font-family: Consolas, "Courier New", monospace;
  font-size: .92em;
  overflow-wrap: anywhere;
}
input[type="text"] {
  min-width: 72px;
  max-width: 100%;
  margin: 1px 4px;
  padding: 3px 7px;
  border: 1px solid #cbd5e1;
  border-bottom-color: #94a3b8;
  border-radius: 5px;
  background: #f8fafc;
  color: var(--text);
  font: inherit;
  line-height: 1.45;
}
input[type="text"]:focus {
  outline: 2px solid #bfdbfe;
  border-color: var(--accent);
  background: white;
}
.note {
  margin: 12px 0;
  padding: 12px 16px;
  border-left: 4px solid #93c5fd;
  border-radius: 6px;
  background: var(--accent-soft);
  color: #334155;
  line-height: 1.8;
}
.blank { height: 6px; }
.footer-path {
  margin-top: 28px;
  color: var(--muted);
  font-size: 12px;
  overflow-wrap: anywhere;
}
@media (max-width: 760px) {
  header { padding: 10px 14px; }
  .header-title { display: none; }
  main { margin: 12px; padding: 20px 16px; border-radius: 12px; }
  .row {
    width: calc(100% - var(--indent) * 6px);
    margin-left: calc(var(--indent) * 6px);
  }
  input[type="text"] {
    display: block;
    width: 100%;
    margin: 4px 0;
  }
}
</style>
</head>
<body>
<header>
  <div class="header-title">科研计划表</div>
  <div id="saveState" class="save-state">填写后自动保存</div>
  <button id="closeButton" class="close-button" type="button">保存并关闭</button>
</header>
<main>
__ROWS__
<div class="footer-path">自动保存文件：__PLAN_PATH__（空白模板不会被覆盖）</div>
</main>
<script>
const PLAN_LINES = __PLAN_LINES__;
const saveState = document.getElementById("saveState");
const closeButton = document.getElementById("closeButton");
let saveTimer = null;
let saveQueue = Promise.resolve();
let closing = false;

function setSaveState(text, kind) {
  saveState.textContent = text;
  saveState.className = "save-state" + (kind ? " " + kind : "");
}

function buildMarkdown() {
  return PLAN_LINES.map((line) => {
    let fieldIndex = 0;
    const content = line.content.replace(/_{4,}/g, () => {
      const input = document.querySelector(
        `input[type="text"][data-line="${line.index}"][data-field="${fieldIndex}"]`
      );
      const original = Array.from(line.content.matchAll(/_{4,}/g))[fieldIndex][0];
      const value = input ? input.value.replace(/[\r\n]+/g, " ").trim() : "";
      fieldIndex += 1;
      return value === "" ? original : value;
    });
    if (line.kind === "checkbox") {
      const checkbox = document.querySelector(
        `input[type="checkbox"][data-line="${line.index}"]`
      );
      const checked = checkbox && checkbox.checked ? "x" : " ";
      return `${" ".repeat(line.indent)}- [${checked}] ${content}`;
    }
    return (line.prefix || "") + content;
  }).join("\n") + "\n";
}

async function postMarkdown(markdown) {
  const response = await fetch("/api/save", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ markdown })
  });
  if (!response.ok) {
    const payload = await response.json().catch(() => ({}));
    throw new Error(payload.error || `HTTP ${response.status}`);
  }
  return response.json();
}

function queueSave() {
  if (closing) return;
  clearTimeout(saveTimer);
  setSaveState("等待自动保存…", "");
  const markdown = buildMarkdown();
  saveTimer = setTimeout(() => {
    setSaveState("正在保存…", "");
    saveQueue = saveQueue
      .then(() => postMarkdown(markdown))
      .then(() => setSaveState("已自动保存", "saved"))
      .catch((error) => setSaveState(`保存失败：${error.message}`, "error"));
  }, 350);
}

document.addEventListener("input", (event) => {
  if (event.target.matches('input[type="text"]')) queueSave();
});

document.addEventListener("change", (event) => {
  const target = event.target;
  if (!target.matches('input[type="checkbox"]')) return;
  const group = target.dataset.singleGroup;
  if (group && target.checked) {
    document.querySelectorAll(
      `input[type="checkbox"][data-single-group="${group}"]`
    ).forEach((other) => {
      if (other !== target) other.checked = false;
    });
  }
  queueSave();
});

async function saveAndClose() {
  if (closing) return;
  closing = true;
  closeButton.disabled = true;
  clearTimeout(saveTimer);
  setSaveState("正在保存…", "");
  try {
    await saveQueue;
    await postMarkdown(buildMarkdown());
    setSaveState("已保存，可以关闭页面", "saved");
    await fetch("/api/shutdown", { method: "POST" });
    document.body.innerHTML = '<main><h1>已保存并关闭本地服务</h1><p>现在可以关闭此页面，并让 Codex 读取 research_plan.md。</p></main>';
  } catch (error) {
    closing = false;
    closeButton.disabled = false;
    setSaveState(`保存失败：${error.message}`, "error");
  }
}

closeButton.addEventListener("click", saveAndClose);
window.addEventListener("beforeunload", (event) => {
  if (saveTimer) {
    event.preventDefault();
    event.returnValue = "";
  }
});
</script>
</body>
</html>
'''


class PlanFormServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, handler, plan_path: Path, page: str):
        super().__init__(address, handler)
        self.plan_path = plan_path
        self.page = page
        self.save_lock = threading.Lock()


class PlanFormHandler(BaseHTTPRequestHandler):
    server: PlanFormServer

    def do_GET(self):  # noqa: N802
        if self.path in ("/", "/index.html"):
            body = self.server.page.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
        else:
            self.send_error(404)

    def do_POST(self):  # noqa: N802
        if self.path == "/api/save":
            self._save()
        elif self.path == "/api/shutdown":
            self._json_response(200, {"ok": True})
            threading.Timer(0.25, self.server.shutdown).start()
        else:
            self.send_error(404)

    def _save(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 2_000_000:
                raise ValueError("内容为空或超过 2 MB")
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            markdown = payload.get("markdown")
            if not isinstance(markdown, str) or not markdown.startswith("# 科研计划表"):
                raise ValueError("保存内容不是有效的科研计划表")
            target = self.server.plan_path
            temporary = target.with_name(target.name + ".tmp")
            with self.server.save_lock:
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary.write_text(markdown, encoding="utf-8")
                temporary.replace(target)
            self._json_response(200, {"ok": True})
        except Exception as exc:  # noqa: BLE001 本地表单返回可读错误
            self._json_response(400, {"ok": False, "error": str(exc)})

    def _json_response(self, status: int, payload: dict):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):  # noqa: A002
        return


def main() -> int:
    parser = argparse.ArgumentParser(description="本地科研计划问卷")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    root = args.root.resolve()
    template_path = root / "research_plan_template.md"
    plan_path = root / "research_plan.md"
    if not template_path.is_file():
        parser.error(f"找不到科研计划模板: {template_path}")

    template_text = template_path.read_text(encoding="utf-8-sig")
    saved_text = plan_path.read_text(encoding="utf-8-sig") if plan_path.is_file() else None
    lines = parse_template(template_text)
    values, checked = restore_saved_state(lines, saved_text)
    page = render_page(lines, values, checked, plan_path)

    server = None
    for port in range(args.port, args.port + 12):
        try:
            server = PlanFormServer(("127.0.0.1", port), PlanFormHandler, plan_path, page)
            break
        except OSError:
            continue
    if server is None:
        parser.error("8765–8776 端口均被占用，请关闭其他问卷页面后重试")

    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"科研计划问卷已启动: {url}", flush=True)
    print(f"自动保存到: {plan_path}", flush=True)
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
