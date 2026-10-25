"""Patch 9: dvina's resume contract on streaming Chat Completions.

The contract is dvina's (the dvina repository, docs/PROTOCOL.md
sections 1 and 2): a leg can be cut anywhere, and the next leg is the original
request plus

    "dvina_resume": {"output_ids": [...], "prompt_tokens": N}

The engine continues the same turn: output_ids are tokens it already produced.

How, in v0.5.21 terms. A resumed request is a request that arrives already
retracted: the scheduler holds it with output_ids filled in, prefills prompt +
output (the radix cache and HiCache match that whole prefix, as they do for a
retracted request), and decodes on. Everything that reads req.output_ids then
sees the earlier tokens: max_new_tokens, stop strings and stop tokens,
completion_tokens in usage. What the patch adds around that:

1. Protocol: the dvina_resume field; `return_token_ids` with stream=true,
   which v0.5.21 refuses, now puts each chunk's new token ids on its choice
   (`choices[i].token_ids`), so a journal can hold ids, not only text.
2. Serving: refuses what cannot resume (n > 1, guided decoding, logprobs,
   non-streaming) with 400; finds the commit point (below) and the text the
   client has seen; carries both to the scheduler in custom_params, the
   channel v0.5.21 already uses for request-selected reasoning terminators
   (flat keys: custom_params values must be scalars or lists of scalars to
   survive msgpack IPC). It replays the seen text through the reasoning and
   tool-call parsers without emitting it, drops the role chunk (the client
   already has one), and caps usage's cached_tokens at prompt_tokens (the
   prefix match covers the output too).
3. Scheduler: checks the prompt length against prompt_tokens (a different
   rendering: abort with 409, which the serving layer turns into an HTTP 409
   before the stream starts); fills output_ids, the send offsets and the
   reasoning token count; starts incremental detokenization at the commit
   point, so the detokenizer emits only new text.

Character boundaries. The detokenizer holds back text that ends in an
incomplete UTF-8 sequence until the next token completes it, and meanwhile
sends what find_printable_text allows (the words before it). Which part of
that a client saw depends on the step boundaries of the leg, which a later leg
cannot know. So on streams that carry token ids, a chunk carries only ids
whose text is complete, and exactly that text: the rest waits for the token
that completes the character (a few tokens at most). A journal built from the
chunks therefore always ends on a character boundary, and a resume starts
there: output_ids ending inside a character are refused (400). The resumed
leg's detokenizer context starts on a boundary too; a window starting inside
a character decodes to replacement characters and shifts the text slice.

SGLANG_PATCH_RESUME=0 turns the whole patch off (requests with dvina_resume
then get 400). Stdlib only at import.
"""

import json
import os

ENABLED = os.environ.get("SGLANG_PATCH_RESUME", "1") != "0"

FIELD = "dvina_resume"
IDS_KEY = "__dvina_resume_ids"
SURR_KEY = "__dvina_resume_surr"
PROMPT_KEY = "__dvina_resume_prompt_tokens"
KEYS = (IDS_KEY, SURR_KEY, PROMPT_KEY)

# Tokens decoded to test a prefix for an incomplete UTF-8 tail; a character
# spans at most 4 bytes, so at most 4 byte-level tokens.
WINDOW = 8
REPLACEMENT = "\ufffd"


class Refused(ValueError):
    """A resume request the engine cannot serve: 400."""


def decode(tokenizer, ids, skip_special_tokens, spaces_between_special_tokens):
    if not ids:
        return ""
    return tokenizer.decode(
        list(ids),
        skip_special_tokens=skip_special_tokens,
        spaces_between_special_tokens=spaces_between_special_tokens,
    )


def commit_point(tokenizer, ids, skip_special_tokens=True, spaces_between_special_tokens=True):
    """The longest prefix of ids whose text does not end in an incomplete UTF-8 sequence."""
    k = len(ids)
    while k > 0:
        tail = decode(tokenizer, ids[max(0, k - WINDOW):k], skip_special_tokens, spaces_between_special_tokens)
        if not tail.endswith(REPLACEMENT):
            return k
        k -= 1
    return 0


def validate(request):
    """The request's dvina_resume, checked against what a resume can do. Raises Refused."""
    resume = getattr(request, FIELD, None)
    if resume is None:
        return None
    if not ENABLED:
        raise Refused("dvina_resume is disabled on this engine (SGLANG_PATCH_RESUME=0)")
    if not request.stream:
        raise Refused("dvina_resume needs stream=true")
    if (request.n or 1) > 1:
        raise Refused("dvina_resume does not support n > 1")
    if request.logprobs:
        raise Refused("dvina_resume does not support logprobs")
    rf = request.response_format
    if rf is not None and getattr(rf, "type", "text") != "text":
        raise Refused("dvina_resume does not support response_format (guided decoding)")
    if request.regex or request.ebnf or getattr(request, "json_schema", None):
        raise Refused("dvina_resume does not support guided decoding")
    tool_choice = request.tool_choice
    if request.tools and tool_choice not in (None, "auto", "none"):
        raise Refused("dvina_resume does not support tool_choice other than auto or none")
    ids = resume.output_ids
    if not ids:
        raise Refused("dvina_resume.output_ids is empty: send the original request instead")
    if any(type(i) is not int or i < 0 for i in ids):
        raise Refused("dvina_resume.output_ids must be non-negative integers")
    if resume.prompt_tokens <= 0:
        raise Refused("dvina_resume.prompt_tokens must be positive")
    if request.max_tokens is not None and len(ids) >= request.max_tokens:
        raise Refused("dvina_resume.output_ids already reach max_tokens")
    return resume


class Stream:
    """What the serving layer keeps for one streaming request."""

    __slots__ = ("ids_out", "resumed", "base", "seen_text", "tokenizer", "skip_special", "spaces",
                 "ids", "commit", "text", "committed_len", "delivered", "primed")

    def __init__(self, ids_out, resume=None, seen_text="", tokenizer=None,
                 skip_special_tokens=True, spaces_between_special_tokens=True):
        self.ids_out = ids_out          # journaled: aligned ids and text on chunks
        self.resumed = resume is not None
        self.base = len(resume.output_ids) if resume is not None else 0
        self.seen_text = seen_text      # text the client has, replayed through the parsers
        self.tokenizer = tokenizer
        self.skip_special = skip_special_tokens
        self.spaces = spaces_between_special_tokens
        self.ids = {}                   # index -> this leg's output ids so far
        self.commit = {}                # index -> ids reported (their text is complete)
        self.text = {}                  # index -> this leg's text so far (incremental mode)
        self.committed_len = {}         # index -> length of the reported ids' text
        self.delivered = {}             # index -> text handed to the parsers (incremental mode)
        self.primed = set()             # indexes whose parsers have been replayed

    def align(self, index, content, incremental):
        """New ids to report for this content, and content["text"] cut to their text."""
        ids = self.ids.setdefault(index, [])
        new = content.get("output_ids") or []
        meta = content.get("meta_info") or {}
        total = meta.get("completion_tokens")
        if incremental:
            ids.extend(new)
        else:
            ids.extend(new[len(ids):])  # the live cumulative list
        if total is not None and len(ids) > total - self.base:
            del ids[max(total - self.base, 0):]  # an abort chunk resends the last tokens
        text = content.get("text")
        if text is None:  # non-incremental intermediate output without text: nothing to align yet
            return []
        if incremental:
            whole = self.text.get(index, "") + text
            self.text[index] = whole
        else:
            whole = text
        start = self.commit.get(index, 0)
        committed = self.committed_len.get(index, 0)
        finished = meta.get("finish_reason") is not None
        # The longest prefix whose text is complete and already emitted: the
        # detokenizer can hold back more than an incomplete tail (it commits
        # at step ends only). start is a character boundary, so slices from it
        # decode exactly.
        end = len(ids) if finished else start + commit_point(self.tokenizer, ids[start:], self.skip_special, self.spaces)
        while end > start:
            added = len(decode(self.tokenizer, ids[start:end], self.skip_special, self.spaces))
            if finished or committed + added <= len(whole):
                committed += added
                self.committed_len[index] = committed
                self.commit[index] = end
                break
            end = start + commit_point(self.tokenizer, ids[start:end - 1], self.skip_special, self.spaces)
        if finished:
            committed = len(whole)
        if incremental:
            done = self.delivered.get(index, 0)
            limit = max(done, min(committed, len(whole)))
            content["text"] = whole[done:limit]
            self.delivered[index] = limit
        else:
            content["text"] = whole[:committed]
        return ids[start:self.commit.get(index, start)]


def prepare(tokenizer, request, sampling_params):
    """Serving side, after the request is rendered: custom_params for the
    scheduler. Returns the text the client has seen, or None without a resume.
    Raises Refused when output_ids end inside a character."""
    custom = dict(sampling_params.get("custom_params") or {})
    for key in KEYS:  # never from a client
        custom.pop(key, None)
    resume = getattr(request, FIELD, None)
    if resume is None:
        if custom != (sampling_params.get("custom_params") or {}):
            sampling_params["custom_params"] = custom or None
        return None
    ids = list(resume.output_ids)
    skip = sampling_params.get("skip_special_tokens", True)
    spaces = sampling_params.get("spaces_between_special_tokens", True)
    if commit_point(tokenizer, ids, skip, spaces) < len(ids):
        raise Refused("dvina_resume.output_ids end inside a character: resume from the ids of whole chunks")
    custom[IDS_KEY] = ids
    custom[SURR_KEY] = commit_point(tokenizer, ids[:-1], skip, spaces)
    custom[PROMPT_KEY] = int(resume.prompt_tokens)
    sampling_params["custom_params"] = custom
    return decode(tokenizer, ids, skip, spaces)


def take(req):
    """Scheduler side: pop the resume from a new Req's custom_params."""
    custom = getattr(req.sampling_params, "custom_params", None)
    if not isinstance(custom, dict) or IDS_KEY not in custom:
        return None
    return custom.pop(IDS_KEY), custom.pop(SURR_KEY, None), custom.pop(PROMPT_KEY, None)


def apply(req, ids, surr=None, update_reasoning=None):
    """Scheduler side: make a new Req look like one retracted after producing ids."""
    from array import array

    prompt = req.origin_input_ids_unpadded
    req.output_ids = array("q", ids)
    # Already streamed by the earlier leg: the output streamer sends from here.
    req.send_token_offset = len(ids)
    req.send_output_token_logprobs_offset = len(ids)
    # Incremental detokenization starts after the resumed ids, its context
    # window at an earlier character boundary (init_incremental_detokenize's
    # first_iter state, moved forward).
    full = list(prompt) + list(ids)
    req.read_offset = len(full)
    surr = 0 if surr is None else max(0, min(int(surr), len(ids) - 1))
    req.surr_offset = len(prompt) + surr
    req.surr_and_decode_ids = full[req.surr_offset:]
    req.cur_decode_ids_len = len(ids)
    req.send_decode_id_offset = 0
    if update_reasoning is not None:
        update_reasoning(req, list(ids))


def is_role_chunk(chunk):
    try:
        data = json.loads(chunk[len("data: "):])
    except (ValueError, TypeError):
        return False
    choices = data.get("choices") or []
    return len(choices) == 1 and (choices[0].get("delta") or {}).get("role") is not None \
        and not (choices[0]["delta"].get("content") or choices[0]["delta"].get("reasoning_content"))


def error_of(chunk):
    """(code, message) if the chunk is an error event."""
    if '"error"' not in chunk and '"object":"error"' not in chunk.replace(" ", ""):
        return None
    try:
        data = json.loads(chunk[len("data: "):])
    except (ValueError, TypeError):
        return None
    error = data.get("error", data) if isinstance(data, dict) else None
    if not isinstance(error, dict):
        return None
    code = error.get("code")
    return (code, error.get("message", "")) if isinstance(code, int) else None


def with_ids(chunk, ids):
    """The chunk with token_ids on its (single) choice."""
    data = json.loads(chunk[len("data: "):])
    choices = data.get("choices") or []
    if not choices:
        return None
    choices[0]["token_ids"] = ids
    return "data: " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n\n"


def ids_chunk(chunk_id, created, model, index, ids):
    """A chunk carrying only ids: the text of these tokens comes later or never reaches the client."""
    data = {"id": chunk_id, "object": "chat.completion.chunk", "created": created, "model": model,
            "choices": [{"index": index, "delta": {}, "finish_reason": None, "token_ids": ids}]}
    return "data: " + json.dumps(data, separators=(",", ":")) + "\n\n"


def cap_cached(chunk):
    """Usage chunks: cached_tokens never above prompt_tokens (the match covers the output)."""
    if '"usage"' not in chunk or '"cached_tokens"' not in chunk:
        return chunk
    try:
        data = json.loads(chunk[len("data: "):])
    except (ValueError, TypeError):
        return chunk
    usage = data.get("usage")
    if not isinstance(usage, dict):
        return chunk
    details = usage.get("prompt_tokens_details")
    prompt = usage.get("prompt_tokens")
    if isinstance(details, dict) and isinstance(prompt, int) \
            and isinstance(details.get("cached_tokens"), int) and details["cached_tokens"] > prompt:
        details["cached_tokens"] = prompt
        return "data: " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n\n"
    return chunk
