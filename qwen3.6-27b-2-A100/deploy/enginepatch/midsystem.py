"""Patch 17: system messages after the first one.

The Qwen3.8 chat template raises "System message must be at the beginning."
for any system message that is not the first message, and the request fails
with 400. Claude Code (Anthropic API, converted to chat completions by the
gateway) sends one in the middle of `messages` on every turn: environment and
hook context. So it cannot make a single request through us.

Fix, applied to the message list right before the template renders it:
  - leading system messages (before any other role) are joined into the first;
  - a later system message is appended, wrapped in <system-reminder> tags, to
    the message right before it when that one is a user message, and becomes
    a user message of its own in place otherwise.
Never moved into a LATER message: each message's rendering then depends only
on what came before it, so earlier turns render the same as the conversation
grows and the prefix cache keeps matching. Requests without such messages are
untouched (they rendered fine and still render byte for byte the same).

SGLANG_PATCH_MID_SYSTEM=0 turns it off.
"""

import os

ENABLED = os.environ.get("SGLANG_PATCH_MID_SYSTEM", "1") != "0"
OPEN, CLOSE = "<system-reminder>\n", "\n</system-reminder>"
folded = 0  # system messages folded since start


def _text(content):
    """A system message's content as one string (string, or a list of parts)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(p["text"] for p in content
                         if isinstance(p, dict) and isinstance(p.get("text"), str))
    return str(content)


def _append(msg, text):
    """A copy of user message `msg` with `text` added after its content."""
    out = dict(msg)
    c = out.get("content")
    if isinstance(c, list):
        out["content"] = list(c) + [{"type": "text", "text": "\n\n" + text}]
    elif c:
        out["content"] = f"{c}\n\n{text}"
    else:
        out["content"] = text
    return out


def normalize(messages):
    """(messages, number folded). The input list and its dicts are not changed."""
    if not any(m.get("role") == "system" for m in messages[1:]):
        return messages, 0
    out, n, leading = [], 0, True
    for m in messages:
        if m.get("role") != "system":
            leading = False
            out.append(m)
            continue
        if leading:
            if out:  # a second leading system message joins the first
                first = dict(out[0])
                first["content"] = f"{_text(first.get('content'))}\n\n{_text(m.get('content'))}"
                out[0] = first
                n += 1
            else:
                out.append(m)
            continue
        text = OPEN + _text(m.get("content")) + CLOSE
        if out and out[-1].get("role") == "user":
            out[-1] = _append(out[-1], text)
        else:
            out.append({"role": "user", "content": text})
        n += 1
    return out, n


def wrap_render(original):
    def _render_and_encode_chat_template(self, messages, *args, **kwargs):
        global folded
        if ENABLED:
            try:
                messages, n = normalize(messages)
            except Exception:  # never fail a request here; the template decides
                n = 0
            if n:
                folded += n
                if folded == n:
                    print(f"[midsystem] first request with system messages after the first: "
                          f"{n} folded", flush=True)
        return original(self, messages, *args, **kwargs)

    return _render_and_encode_chat_template
