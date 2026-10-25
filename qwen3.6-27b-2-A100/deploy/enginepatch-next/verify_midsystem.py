"""Offline check of patch 17 (midsystem.py) in the pinned image, no GPU.

    docker run --rm --cpuset-cpus 48-55 --network none -e HF_HUB_OFFLINE=1 \
      -e PYTHONPATH=/opt/enginepatch \
      -v $PWD/deploy/enginepatch-next:/opt/enginepatch:ro \
      -v ~/.cache/huggingface:/root/.cache/huggingface:ro \
      --entrypoint python3 <pinned image> /opt/enginepatch/verify_midsystem.py

1. The hook installs on the real OpenAIServingChat.
2. normalize(): every placement rule, inputs untouched, list content.
3. The real Qwen3.8 chat template: the folded messages render (no
   "System message must be at the beginning."), requests without such
   messages render byte for byte as before, and an earlier turn renders the
   same once the conversation grows (the prefix cache keeps matching).
"""

import copy
import sys

import sglang.srt.entrypoints.openai.serving_chat as sc  # noqa: E402
import midsystem as ms  # noqa: E402

fails = 0


def check(label, ok, detail=""):
    global fails
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {label}{'  ' + str(detail)[:300] if detail else ''}")


# --- 1. hook ------------------------------------------------------------------
check("hook installed", getattr(sc.OpenAIServingChat, "_mid_system", False))
seen = {}
fake = object.__new__(sc.OpenAIServingChat)
orig = ms.wrap_render(lambda self, messages, **kw: seen.setdefault("m", messages) and ([1], None))
orig(fake, [{"role": "user", "content": "a"}, {"role": "system", "content": "b"}], tools=None,
     template_kwargs={}, encode_kwargs={}, use_cache=False)
check("wrapper hands the template the folded list",
      seen["m"] == [{"role": "user", "content": "a\n\n<system-reminder>\nb\n</system-reminder>"}], seen["m"])

# --- 2. rules -----------------------------------------------------------------
R = lambda t: f"<system-reminder>\n{t}\n</system-reminder>"  # noqa: E731
cases = [
    ("no system: same object",
     [{"role": "user", "content": "u"}], None),
    ("leading system only: same object",
     [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}], None),
    ("two leading systems join",
     [{"role": "system", "content": "s1"}, {"role": "system", "content": "s2"}, {"role": "user", "content": "u"}],
     [{"role": "system", "content": "s1\n\ns2"}, {"role": "user", "content": "u"}]),
    ("after a user: appended to it",
     [{"role": "user", "content": "u"}, {"role": "system", "content": "s"}],
     [{"role": "user", "content": "u\n\n" + R("s")}]),
    ("after an assistant: a user message in place",
     [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}, {"role": "system", "content": "s"},
      {"role": "user", "content": "u2"}],
     [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}, {"role": "user", "content": R("s")},
      {"role": "user", "content": "u2"}]),
    ("after a tool result: a user message in place",
     [{"role": "user", "content": "u"}, {"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]},
      {"role": "tool", "content": "r", "tool_call_id": "1"}, {"role": "system", "content": "s"}],
     [{"role": "user", "content": "u"}, {"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]},
      {"role": "tool", "content": "r", "tool_call_id": "1"}, {"role": "user", "content": R("s")}]),
    ("two in a row after a user: both appended in order",
     [{"role": "user", "content": "u"}, {"role": "system", "content": "s1"}, {"role": "system", "content": "s2"}],
     [{"role": "user", "content": "u\n\n" + R("s1") + "\n\n" + R("s2")}]),
    ("list content on both sides",
     [{"role": "user", "content": [{"type": "text", "text": "u"}, {"type": "image"}]},
      {"role": "system", "content": [{"type": "text", "text": "s1"}, {"type": "text", "text": "s2"}]}],
     [{"role": "user", "content": [{"type": "text", "text": "u"}, {"type": "image"},
                                   {"type": "text", "text": "\n\n" + R("s1\ns2")}]}]),
    ("system first, then mid ones",
     [{"role": "system", "content": "top"}, {"role": "user", "content": "u"}, {"role": "system", "content": "env"}],
     [{"role": "system", "content": "top"}, {"role": "user", "content": "u\n\n" + R("env")}]),
]
for label, inp, want in cases:
    before = copy.deepcopy(inp)
    got, n = ms.normalize(inp)
    if want is None:
        check(label, got is inp and n == 0, got)
    else:
        check(label, got == want and n > 0, got)
    check(f"  input untouched ({label})", inp == before)

# --- 3. the real template -----------------------------------------------------
from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.8-27B-FP8", revision="017b9c7af6b5689d5dd426a76e0bc077eb5ca20a")
KW = {"reasoning_effort": "medium", "preserve_thinking": True}


def render(msgs):
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **KW)


bad = [{"role": "user", "content": "Скажи ок"}, {"role": "system", "content": "Рабочая папка: /tmp"}]
try:
    render(bad)
    check("unpatched: the template still refuses (the bug is real)", False)
except Exception as e:
    check("unpatched: the template refuses", "beginning" in str(e), e)
try:
    out = render(ms.normalize(bad)[0])
    check("patched: the tester's request renders", "Рабочая папка: /tmp" in out and "<system-reminder>" in out,
          out[-160:])
except Exception as e:
    check("patched: the tester's request renders", False, e)

plain = [{"role": "system", "content": "top"}, {"role": "user", "content": "u"},
         {"role": "assistant", "content": "a"}, {"role": "user", "content": "u2"}]
check("no mid system: rendering byte for byte unchanged", render(ms.normalize(plain)[0]) == render(plain))

turn1 = [{"role": "system", "content": "top"}, {"role": "user", "content": "do x"},
         {"role": "system", "content": "env: /tmp"}]
turn2 = turn1 + [{"role": "assistant", "content": "done"}, {"role": "user", "content": "now y"},
                 {"role": "system", "content": "env: /tmp, hook ok"}]
r1 = render(ms.normalize(turn1)[0])
r2 = render(ms.normalize(turn2)[0])
upto = r1[:r1.rindex("<|im_start|>assistant")]
check("turn 1's history renders the same inside turn 2 (prefix cache)", r2.startswith(upto), (upto[-80:], r2[:200]))

after_tool = [{"role": "user", "content": "u"},
              {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {
                  "name": "ls", "arguments": {"path": "/tmp"}}}]},
              {"role": "tool", "content": "a.txt", "tool_call_id": "c1"},
              {"role": "system", "content": "hook: ok"}]
try:
    out = render(ms.normalize(after_tool)[0])
    check("after a tool result: renders", "<tool_response>" in out and "hook: ok" in out, out[-200:])
except Exception as e:
    check("after a tool result: renders", False, e)

print(f"\n{'ALL PASS' if not fails else f'{fails} FAILED'}")
sys.exit(1 if fails else 0)
