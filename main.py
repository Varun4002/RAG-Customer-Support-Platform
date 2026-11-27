"""NovaCart support bot — FastAPI app serving a web chat UI."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from bot.rag import NovaCartBot

BOT: NovaCartBot | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global BOT
    BOT = NovaCartBot.load_or_build()
    yield
    BOT = None


app = FastAPI(title="NovaCart Support Bot", lifespan=lifespan)


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    reply: str
    sources: list[str]
    score: float
    fallback: bool


@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    assert BOT is not None
    return ChatResponse(**BOT.answer(request.message))


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return HTML_PAGE


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>NovaCart Support</title>
<style>
  :root {
    --bg: #f3f5f7; --panel: #ffffff; --accent: #6d28d9;
    --user: #6d28d9; --bot: #ffffff; --border: #e2e8f0; --text: #1e293b; --muted: #64748b;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
    background: var(--bg); color: var(--text); height: 100vh; display: flex; flex-direction: column;
  }
  header {
    padding: 14px 20px; background: var(--panel); border-bottom: 1px solid var(--border);
    display: flex; align-items: baseline; gap: 10px;
  }
  header h1 { font-size: 17px; margin: 0; }
  header span { color: var(--muted); font-size: 13px; }
  #chat {
    flex: 1; overflow-y: auto; padding: 20px; display: flex; flex-direction: column; gap: 14px;
  }
  .msg { max-width: 72%; padding: 10px 14px; border-radius: 14px; line-height: 1.45; white-space: pre-wrap; }
  .user { align-self: flex-end; background: var(--user); color: #fff; border-bottom-right-radius: 4px; }
  .bot { align-self: flex-start; background: var(--bot); border: 1px solid var(--border); border-bottom-left-radius: 4px; }
  .sources { margin-top: 8px; font-size: 12px; color: var(--muted); }
  .source { display: inline-block; background: #ede9fe; color: #5b21b6; padding: 2px 8px; border-radius: 999px; margin-right: 6px; }
  .fallback { margin-top: 8px; font-size: 12px; color: #b45309; }
  form {
    display: flex; gap: 10px; padding: 14px 20px; background: var(--panel); border-top: 1px solid var(--border);
  }
  input {
    flex: 1; padding: 12px 14px; border: 1px solid var(--border); border-radius: 10px; font-size: 15px;
  }
  input:focus { outline: none; border-color: var(--accent); }
  button {
    padding: 12px 22px; border: none; border-radius: 10px; background: var(--accent); color: #fff;
    font-size: 15px; cursor: pointer;
  }
  button:disabled { opacity: 0.6; cursor: wait; }
</style>
</head>
<body>
<header>
  <h1>NovaCart Support</h1>
  <span>Assistant · ask about shipping, returns, refunds, payment failures, order tracking, and more</span>
</header>
<div id="chat"></div>
<form id="form">
  <input id="input" type="text" placeholder="How can I help?" autocomplete="off" autofocus />
  <button id="send" type="submit">Send</button>
</form>
<script>
  const chat = document.getElementById("chat");
  const form = document.getElementById("form");
  const input = document.getElementById("input");
  const send = document.getElementById("send");

  function addMessage(kind, text, extra) {
    const div = document.createElement("div");
    div.className = "msg " + kind;
    div.textContent = text;
    if (extra) div.appendChild(extra);
    chat.appendChild(div);
    chat.scrollTop = chat.scrollHeight;
    return div;
  }

  function sourcesBlock(sources) {
    const div = document.createElement("div");
    div.className = "sources";
    if (sources.length) {
      div.textContent = "Sources: ";
      sources.forEach(s => {
        const chip = document.createElement("span");
        chip.className = "source";
        chip.textContent = s;
        div.appendChild(chip);
      });
    } else {
      const chip = document.createElement("span");
      chip.className = "fallback";
      chip.textContent = "No matching policy found in the knowledge base";
      div.appendChild(chip);
    }
    return div;
  }

  async function ask(message) {
    const resp = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message }),
    });
    const data = await resp.json();
    addMessage("bot", data.reply, sourcesBlock(data.sources));
  }

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const text = input.value.trim();
    if (!text) return;
    addMessage("user", text);
    input.value = "";
    input.disabled = true;
    send.disabled = true;
    try {
      await ask(text);
    } finally {
      input.disabled = false;
      send.disabled = false;
      input.focus();
    }
  });
</script>
</body>
</html>"""