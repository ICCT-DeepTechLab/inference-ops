"""Offline check of patch 9 (resume.py) in the pinned image, no GPU.

    IMG=$(docker inspect qwen36-27b-r1 --format '{{.Image}}')
    docker run --rm --cpuset-cpus 48-55 --network none -e HF_HUB_OFFLINE=1 \\
      -e PYTHONPATH=/opt/enginepatch \\
      -v $PWD/deploy/enginepatch-next:/opt/enginepatch:ro \\
      -v ~/.cache/huggingface:/root/.cache/huggingface:ro \\
      --entrypoint python3 $IMG /opt/enginepatch/verify_resume.py

A model output with reasoning, Russian, Chinese, an emoji split over several
tokens and a qwen3_coder tool call, tokenized with the real tokenizer, goes
through the real pipeline pieces in speculative-decoding-sized steps (1-3
tokens): Req's incremental detokenization state, the output streamer's
offsets, DetokenizerManager._decode_batch_token_id_output, and the real
OpenAIServingChat._generate_chat_stream with the qwen3 reasoning parser and
the qwen3_coder tool-call parser. The stream is cut after every step and
resumed with dvina_resume; leg one plus leg two must show the client exactly
what the uncut stream shows, carry exactly the uncut token ids, and report
cumulative usage.

1. The hooks install on the real classes; the field parses; refusals.
2. Scheduler: the real Scheduler.init_req_max_new_tokens, patched, on a real
   Req: output_ids, offsets, reasoning tokens, 409 on a prompt mismatch,
   max_new_tokens counting the resumed ids, stop strings seeing them.
3. Detokenizer text across every cut.
4. Client stream across every cut: reasoning, content, tool call, token ids,
   no role chunk on the resumed leg, usage.
"""

import asyncio
import json
import os
import sys
from types import SimpleNamespace

import sglang.srt.entrypoints.openai.serving_chat as sc  # noqa: E402
import sglang.srt.managers.scheduler as sched  # noqa: E402
from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest  # noqa: E402
from sglang.srt.managers.detokenizer_manager import DetokenizerManager  # noqa: E402
from sglang.srt.managers.schedule_batch import Req  # noqa: E402
from sglang.srt.sampling.sampling_params import SamplingParams  # noqa: E402
import resume as rs  # noqa: E402

fails = 0


def check(label, ok, detail=""):
    global fails
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {label}{'  ' + detail if detail else ''}", flush=True)


# --- 1. hooks, field, refusals ---------------------------------------------
check("protocol hook installed", getattr(ChatCompletionRequest, "_dvina_resume", False))
check("chat hook installed", getattr(sc.OpenAIServingChat, "_dvina_resume", False))
check("scheduler hook installed", getattr(sched.Scheduler, "_dvina_resume", False))

MSG = [{"role": "user", "content": "Какая погода в Москве?"}]
TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "Weather for a city",
    "parameters": {"type": "object", "properties": {
        "city": {"type": "string"}, "unit": {"type": "string"}}, "required": ["city"]}}}]


def request(**body):
    base = {"model": "qwen36-27b", "messages": MSG, "stream": True}
    base.update(body)
    return ChatCompletionRequest(**base)


r = request(dvina_resume={"output_ids": [1, 2, 3], "prompt_tokens": 40})
check("dvina_resume parses", r.dvina_resume is not None and r.dvina_resume.output_ids == [1, 2, 3])
check("absent dvina_resume is None", request().dvina_resume is None)
try:
    request(dvina_resume={"output_ids": [1], "prompt_tokens": 4, "extra": 1})
    check("unknown key inside dvina_resume refused", False)
except Exception:
    check("unknown key inside dvina_resume refused", True)

for label, body, refused in [
    ("plain resume", {}, False),
    ("non-streaming", {"stream": False}, True),
    ("n > 1", {"n": 2}, True),
    ("logprobs", {"logprobs": True}, True),
    ("json_schema", {"response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object"}}}}, True),
    ("regex", {"regex": "a+"}, True),
    ("tool_choice required", {"tools": TOOLS, "tool_choice": "required"}, True),
    ("tool_choice auto", {"tools": TOOLS, "tool_choice": "auto"}, False),
    ("max_tokens reached", {"max_tokens": 3}, True),
]:
    try:
        rs.validate(request(dvina_resume={"output_ids": [1, 2, 3], "prompt_tokens": 40}, **body))
        got = False
    except rs.Refused:
        got = True
    check(f"refusal: {label}", got == refused, "refused" if got else "accepted")

# --- the output under test ---------------------------------------------------
from sglang.srt.utils.hf_transformers.tokenizer import get_tokenizer  # noqa: E402

# The server's own loader (it adds additional_stop_token_ids and friends).
tok = get_tokenizer("Qwen/Qwen3.8-27B-FP8", trust_remote_code=True,
                    tokenizer_revision="017b9c7af6b5689d5dd426a76e0bc077eb5ca20a")
OUTPUT = (
    "Пользователь спрашивает про погоду в Москве 🌧️⛈️. 需要调用工具 get_weather。"
    " Let me check it, then answer briefly.\n</think>\n\n"
    "Сейчас проверю погоду 🙂.\n"
    "<tool_call>\n<function=get_weather>\n<parameter=city>\nМосква\n</parameter>\n"
    "<parameter=unit>\ncelsius\n</parameter>\n</function>\n</tool_call>"
)
IDS = tok.encode(OUTPUT, add_special_tokens=False)
EOS = tok.convert_tokens_to_ids("<|im_end|>")
IDS = IDS + [EOS]
THINK_END = tok.encode("</think>", add_special_tokens=False)
PROMPT = tok.encode("<|im_start|>user\nКакая погода в Москве?<|im_end|>\n<|im_start|>assistant\n<think>\n",
                    add_special_tokens=False)
# Spec-decoding-sized steps: 1-3 tokens, a fixed pattern.
STEPS = []
i, pattern = 0, [2, 1, 3, 2, 3, 1, 1, 2]
while i < len(IDS):
    n = pattern[len(STEPS) % len(pattern)]
    STEPS.append(IDS[i:i + n])
    i += n
CUTS = [sum(len(s) for s in STEPS[:k]) for k in range(1, len(STEPS))]
backoffs = [c for c in CUTS if rs.commit_point(tok, IDS[:c]) < c]
print(f"      output: {len(IDS)} tokens in {len(STEPS)} steps; {len(CUTS)} cuts, "
      f"{len(backoffs)} inside a character", flush=True)
check("the sample cuts inside characters", len(backoffs) > 0, str(backoffs[:8]))

# --- 2. scheduler ------------------------------------------------------------
from array import array  # noqa: E402
from http import HTTPStatus  # noqa: E402

from sglang.srt.managers.scheduler_components.batch_result_processor import (  # noqa: E402
    SchedulerBatchResultProcessor,
)

from sglang.srt.runtime_context import get_parallel  # noqa: E402

get_parallel().override_permanently(tp_rank=0)  # set_finish_with_abort logs on rank 0
processor = SimpleNamespace(model_config=SimpleNamespace(think_end_ids=THINK_END))
processor._maybe_update_reasoning_tokens = (
    lambda req, ids: SchedulerBatchResultProcessor._maybe_update_reasoning_tokens(processor, req, ids))
scheduler = object.__new__(sched.Scheduler)
scheduler.__dict__.update(
    max_new_tokens_limit=None, max_req_len=262144, max_total_num_tokens=1 << 22, page_size=64,
    sliding_window_size=None, chunked_prefill_size=4096, batch_result_processor=processor,
    token_to_kv_pool_allocator=SimpleNamespace(
        max_new_tokens_for_memory=lambda input_len, max_new, **kw: max_new))


def new_req(rid, sampling, prompt=PROMPT):
    sp = SamplingParams(**sampling)
    sp.normalize(tok)
    req = Req(rid, "", array("q", prompt), sp, stream=True, require_reasoning=True)
    req.tokenizer = tok
    sched.Scheduler.init_req_max_new_tokens(scheduler, req)
    return req


def resume_params(ids, prompt_tokens=len(PROMPT), **extra):
    """custom_params the serving side sends for a resume of ids."""
    body = request(dvina_resume={"output_ids": list(ids), "prompt_tokens": prompt_tokens})
    sp = {"max_new_tokens": 4096, "skip_special_tokens": True, **extra}
    rs.prepare(tok, body, sp)
    return sp


def reasoning_count(ids):
    req = Req("count", "", array("q", PROMPT), SamplingParams(), require_reasoning=True)
    for t in ids:
        processor._maybe_update_reasoning_tokens(req, [t])
    return req.reasoning_tokens


n = CUTS[len(CUTS) // 2]
req = new_req("s1", resume_params(IDS[:n]))
check("resumed Req holds output_ids", list(req.output_ids) == IDS[:n])
check("send offsets past the resumed ids", req.send_token_offset == n and req.send_decode_id_offset == 0)
check("resume keys popped from custom_params", not any(k in (req.sampling_params.custom_params or {}) for k in rs.KEYS))
check("reasoning tokens counted over the resumed ids", req.reasoning_tokens == reasoning_count(IDS[:n]),
      f"{req.reasoning_tokens} vs {reasoning_count(IDS[:n])}")
check("not finished", req.to_finish is None and not req.finished())

req = new_req("s2", resume_params(IDS[:n], prompt_tokens=len(PROMPT) + 1))
fin = req.to_finish.to_json() if req.to_finish is not None else {}
check("prompt mismatch aborts with 409", fin.get("status_code") == HTTPStatus.CONFLICT, str(fin.get("message", ""))[:80])

req = new_req("s3", dict(resume_params(IDS[:n]), max_new_tokens=n + 2))
req.output_ids.extend(IDS[n:n + 2])
req.update_finish_state(2)
check("max_new_tokens counts the resumed ids", req.finished_reason is not None
      and req.finished_reason.to_json().get("type") == "length", str(req.finished_reason))

stop = "погоду 🙂"
start = OUTPUT.index(stop)
stop_ids_end = next(c for c in range(1, len(IDS)) if len(tok.decode(IDS[:c])) >= start + len(stop))
cut = stop_ids_end - 2
req = new_req("s4", resume_params(IDS[:cut], stop=[stop]))
check("stop string spans the cut", stop not in tok.decode(IDS[:cut]) and stop in tok.decode(IDS[:stop_ids_end]))
req.output_ids.extend(IDS[cut:stop_ids_end])
req.update_finish_state(stop_ids_end - cut)
check("stop string across the cut finishes", req.finished_reason is not None
      and req.finished_reason.to_json().get("type") == "stop", str(req.finished_reason))

# --- 3. detokenizer across every cut ------------------------------------------
detok = object.__new__(DetokenizerManager)
detok.__dict__.update(tokenizer=tok, decode_status={}, disable_tokenizer_batch_decode=False,
                      vocab_size=len(tok))


def emit(req, finished=None):
    """One output-streamer send plus the detokenizer: (new ids, new text)."""
    out = req.output_ids_through_stop
    ids = list(out[req.send_token_offset:])
    req.send_token_offset = len(out)
    decode_ids, read_offset = req.init_incremental_detokenize()
    sent = decode_ids[req.send_decode_id_offset:]
    req.send_decode_id_offset = len(decode_ids)
    recv = SimpleNamespace(rids=[req.rid], decoded_texts=[req.decoded_text], decode_ids=[list(sent)],
                           read_offsets=[read_offset], finished_reasons=[finished], no_stop_trim=[False],
                           skip_special_tokens=[True], spaces_between_special_tokens=[True])
    return ids, detok._decode_batch_token_id_output(recv)[0]


def run_leg(req, steps, stream, incremental=False):
    """One leg through the scheduler, detokenizer and the serving side's
    alignment: (ids reported on chunks, text handed to the parsers)."""
    ids, text, leg_ids, leg_text = [], "", [], ""
    for step in steps:
        req.output_ids.extend(step)
        last = req.output_ids[-1] == EOS
        finished = {"type": "stop", "matched": EOS} if last else None
        got_ids, got_text = emit(req, finished)
        leg_ids += got_ids
        leg_text += got_text
        content = {"text": got_text if incremental else leg_text,
                   "output_ids": got_ids if incremental else leg_ids,
                   "meta_info": {"completion_tokens": stream.base + len(leg_ids), "finish_reason": finished}}
        ids += stream.align(0, content, incremental)
        text += content["text"] if incremental else content["text"][len(text):]
    return ids, text


def journaled(resume_ids=None):
    resume = None if resume_ids is None else SimpleNamespace(output_ids=list(resume_ids))
    return rs.Stream(True, resume, "", tok)


plain_ids, plain_text = [], ""
r = new_req("p", dict(max_new_tokens=4096))
for step in STEPS:
    r.output_ids.extend(step)
    got = emit(r, {"type": "stop", "matched": EOS} if r.output_ids[-1] == EOS else None)
    plain_ids += got[0]
    plain_text += got[1]
whole = tok.decode(IDS, skip_special_tokens=True)
check("detokenizer alone: every id, the whole text", plain_ids == IDS and plain_text == whole)

for incremental in (False, True):
    mode = "incremental" if incremental else "cumulative"
    uncut = run_leg(new_req(f"u{mode}", dict(max_new_tokens=4096)), STEPS, journaled(), incremental)
    check(f"{mode}: aligned uncut stream is the whole output", uncut == (IDS, whole))
    bad, lag = [], 0
    for k, c in enumerate(CUTS, start=1):
        ids1, text1 = run_leg(new_req(f"a{mode}{c}", dict(max_new_tokens=4096)), STEPS[:k], journaled(), incremental)
        lag = max(lag, c - len(ids1))
        if text1 != tok.decode(ids1, skip_special_tokens=True):
            bad.append((c, "leg one text is not its ids' text"))
            continue
        # The engine produced ids up to c; the journal has ids1. A resumed
        # engine generates the held-back ids again: same model, same ids here.
        rest = [IDS[len(ids1):c]] + STEPS[k:] if len(ids1) < c else STEPS[k:]
        ids2, text2 = run_leg(new_req(f"b{mode}{c}", resume_params(ids1)), rest, journaled(ids1), incremental)
        if ids1 + ids2 != IDS or text1 + text2 != whole:
            bad.append((c, repr(text1[-6:]), repr(text2[:6])))
    check(f"{mode}: text and ids across every cut", not bad, f"{len(CUTS) - len(bad)}/{len(CUTS)} exact {bad[:3]}")
    check(f"{mode}: ids held back for a character at most 3 tokens", lag <= 3, f"max {lag}")

try:
    rs.prepare(tok, request(dvina_resume={"output_ids": IDS[:backoffs[0]], "prompt_tokens": len(PROMPT)}), {})
    check("output_ids ending inside a character refused", False)
except rs.Refused as e:
    check("output_ids ending inside a character refused", True, str(e)[:60])

# --- 4. the client stream, through the real OpenAIServingChat -----------------


class Bag:
    """Stands in for get_serving(): the deployment's flags, everything else off."""

    def __init__(self, **values):
        self.__dict__.update(values)

    def __getattr__(self, name):
        return None


serving_flags = Bag(stream_response_default_include_usage=True, incremental_streaming_output=False,
                    enable_cache_report=True, return_output_ids=False, return_input_ids=False,
                    default_chat_template_kwargs={"reasoning_effort": "xhigh", "preserve_thinking": True},
                    allow_auto_truncate=False, trust_request_chat_template=False)
sc.get_serving = lambda: serving_flags
sc.get_model = lambda: Bag(context_length=262144, revision="017b9c7af6b5689d5dd426a76e0bc077eb5ca20a")


class Engine:
    """tokenizer_manager.generate_request: the patched scheduler hook on a real
    Req, the model's next tokens from IDS, the real detokenizer."""

    def __init__(self):
        self.prompts = []

    async def generate_request(self, adapted, raw_request=None):
        prompt = adapted.input_ids if adapted.input_ids is not None else tok.encode(adapted.text, add_special_tokens=False)
        self.prompts.append(len(prompt))
        sp = SamplingParams(**adapted.sampling_params)
        sp.normalize(tok)
        req = Req(adapted.rid or "r", "", array("q", prompt), sp, stream=True, require_reasoning=True)
        req.tokenizer = tok
        sched.Scheduler.init_req_max_new_tokens(scheduler, req)
        meta = {"id": adapted.rid or "r", "prompt_tokens": len(prompt)}
        if req.to_finish is not None:
            fin = req.to_finish.to_json()
            yield {"text": "", "output_ids": [], "meta_info": dict(meta, completion_tokens=0, finish_reason=fin)}
            return
        resumed = len(req.output_ids)
        assert list(req.output_ids) == IDS[:resumed], "resumed from ids the model did not produce"
        rest, at = IDS[resumed:], 0
        leg_ids, leg_text = [], ""
        while at < len(rest):
            step = rest[at:at + pattern[at % len(pattern)]]
            at += len(step)
            req.output_ids.extend(step)
            processor._maybe_update_reasoning_tokens(req, step)
            finished = {"type": "stop", "matched": EOS} if at >= len(rest) else None
            ids, text = emit(req, finished)
            leg_ids += ids
            leg_text += text
            yield {"text": leg_text, "output_ids": leg_ids, "meta_info": dict(
                meta, completion_tokens=len(req.output_ids), reasoning_tokens=req.reasoning_tokens,
                cached_tokens=len(prompt) + resumed if resumed else 0, finish_reason=finished)}
            await asyncio.sleep(0)

    def create_abort_task(self, adapted):
        return None


from transformers import AutoConfig  # noqa: E402

hf_config = AutoConfig.from_pretrained("Qwen/Qwen3.8-27B-FP8", trust_remote_code=True,
                                       revision="017b9c7af6b5689d5dd426a76e0bc077eb5ca20a")
engine = Engine()
PARSERS = {"tool_call_parser": "qwen3_coder", "reasoning_parser": "qwen3"}  # the launch flags
tm = SimpleNamespace(tokenizer=tok, generate_request=engine.generate_request,
                     create_abort_task=engine.create_abort_task, config_value=PARSERS.get,
                     model_path="Qwen/Qwen3.8-27B-FP8",
                     model_config=SimpleNamespace(is_multimodal=False, get_default_sampling_params=dict,
                                                  hf_config=hf_config),
                     request_logger=SimpleNamespace(log_requests=False, log_requests_level=0),
                     server_args=None)
from sglang.srt.parser.template_manager import TemplateManager  # noqa: E402

templates = TemplateManager()  # as the server builds it: the model's own template, detected
templates.initialize_templates(tm, "Qwen/Qwen3.8-27B-FP8")
chat = sc.OpenAIServingChat(tm, templates)  # the real constructor
# Loopback, so patch 14 (labelled only) serves it as engine-internal.
RAW = SimpleNamespace(headers={}, state=SimpleNamespace(), client=SimpleNamespace(host="127.0.0.1"))


async def call(body):
    """(status, list of decoded chunk objects) through handle_request."""
    req = ChatCompletionRequest(**body)
    response = await chat.handle_request(req, RAW)
    status = getattr(response, "status_code", 200)
    if not hasattr(response, "body_iterator"):
        return status, json.loads(response.body)
    chunks = []
    async for part in response.body_iterator:
        part = part.decode() if isinstance(part, bytes) else part
        for event in part.split("\n\n"):
            if event.startswith("data: ") and event != "data: [DONE]":
                chunks.append(json.loads(event[len("data: "):]))
    return status, chunks


def client_view(chunks):
    """What a client assembles: reasoning, content, tool call name and arguments, ids, usage."""
    view = {"reasoning": "", "content": "", "tool": "", "args": "", "ids": [], "roles": 0, "usage": None,
            "finish": None}
    for c in chunks:
        if c.get("usage"):
            view["usage"] = c["usage"]
        for ch in c.get("choices") or []:
            d = ch.get("delta") or {}
            view["roles"] += d.get("role") is not None
            view["reasoning"] += d.get("reasoning_content") or ""
            view["content"] += d.get("content") or ""
            for call_ in d.get("tool_calls") or []:
                f = call_.get("function") or {}
                view["tool"] += f.get("name") or ""
                view["args"] += f.get("arguments") or ""
            view["ids"] += ch.get("token_ids") or []
            view["finish"] = ch.get("finish_reason") or view["finish"]
    return view


BODY = {"model": "qwen36-27b", "messages": MSG, "tools": TOOLS, "stream": True, "return_token_ids": True,
        "stream_options": {"include_usage": True}, "rid": "turn-1"}


async def stage4():
    status, uncut = await call(BODY)
    check("journaled stream answers 200", status == 200, f"{status} {uncut if status != 200 else ''}")
    if status != 200:
        return
    whole_view = client_view(uncut)
    check("uncut: every token id on the chunks, in order", whole_view["ids"] == IDS,
          f"{len(whole_view['ids'])} of {len(IDS)}")
    check("uncut: reasoning, content and the tool call", "Пользователь" in whole_view["reasoning"]
          and "проверю" in whole_view["content"] and whole_view["tool"] == "get_weather"
          and "Москва" in whole_view["args"], json.dumps({k: whole_view[k] for k in ("tool", "args")}, ensure_ascii=False))
    prompt_tokens = whole_view["usage"]["prompt_tokens"]
    plain = client_view((await call({k: v for k, v in BODY.items() if k != "return_token_ids"}))[1])
    check("without return_token_ids: no ids, same client view",
          plain["ids"] == [] and all(plain[k] == whole_view[k] for k in ("reasoning", "content", "tool", "args")))

    # Cut after every group (a chunk with ids closes one); resume from the ids received.
    bad = []
    cut_points = [i for i, c in enumerate(uncut, start=1)
                  if any(ch.get("token_ids") for ch in c.get("choices") or [])][:-1]
    for i in cut_points:
        leg1 = client_view(uncut[:i])
        status, leg2_chunks = await call(dict(BODY, dvina_resume={"output_ids": leg1["ids"], "prompt_tokens": prompt_tokens},
                                              rid=f"turn-1-m{i}"))
        leg2 = client_view(leg2_chunks)
        joined = {k: leg1[k] + leg2[k] for k in ("reasoning", "content", "tool", "args", "ids")}
        problems = [k for k in joined if joined[k] != whole_view[k]]
        if status != 200:
            problems.append(f"status {status}")
        if leg2["roles"]:
            problems.append("role chunk")
        u = leg2["usage"] or {}
        if u.get("completion_tokens") != whole_view["usage"]["completion_tokens"]:
            problems.append(f"completion_tokens {u.get('completion_tokens')}")
        if (u.get("completion_tokens_details") or {}).get("reasoning_tokens") != \
                (whole_view["usage"].get("completion_tokens_details") or {}).get("reasoning_tokens"):
            problems.append("reasoning_tokens")
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
        if cached is not None and cached > u.get("prompt_tokens", 0):
            problems.append(f"cached_tokens {cached} > prompt_tokens")
        if leg2["finish"] != whole_view["finish"]:
            problems.append(f"finish {leg2['finish']}")
        if problems:
            bad.append((i, problems))
    check("every cut: the client sees exactly the uncut stream", not bad,
          f"{len(cut_points) - len(bad)}/{len(cut_points)} exact {bad[:3]}")
    check("finish_reason across a cut is tool_calls", whole_view["finish"] == "tool_calls", str(whole_view["finish"]))

    status, body = await call(dict(BODY, dvina_resume={"output_ids": IDS[:20], "prompt_tokens": prompt_tokens + 1}))
    check("prompt mismatch: HTTP 409 before the stream", status == 409, f"{status} {str(body)[:80]}")
    status, body = await call(dict(BODY, stream=False, dvina_resume={"output_ids": IDS[:20], "prompt_tokens": prompt_tokens}))
    check("non-streaming resume: HTTP 400", status == 400, str(status))

asyncio.run(stage4())

print(f"\n{'ALL PASS' if not fails else f'{fails} FAILED'}")
sys.exit(1 if fails else 0)
