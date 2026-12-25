"""PII masking for LLM prompts and redaction for logs (ARCHITECTURE §6.3, §4.4.3).

Legal requirement: no customer phone numbers or addresses in third-party AI
logs. ``mask`` swaps PII for numbered placeholders before any LLM call and
returns the mapping so the LLM's answer can be restored locally with
``unmask``. ``redact`` is the irreversible variant used on log records.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from typing import Any

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# Indian mobile: optional +91 / 91 / 0 prefix, 10 digits starting 6-9, optional single spaces/hyphens.
_PHONE = re.compile(r"(?<![\d+])(?:\+?91[\s-]?|0)?[6-9](?:[\s-]?\d){9}(?!\d)")
_PIN = re.compile(r"(?<!\d)\d{5,6}(?!\d)")
_DIGITS = re.compile(r"\d+(?:[/-]\d+)*")
# Times and day counts are not PII and the LLM needs them to pick a slot or date.
_KEEP = re.compile(
    r"\b\d{1,2}(?::\d{2})?\s*(?:am|pm|a\.m\.|p\.m\.|baje|o'?clock)(?![a-z])|\b\d{1,2}(?=\s*(?:days?|din)\b)"
    r"|\d{1,2}(?=\s*(?:बजे|மணி|दिन))",
    re.IGNORECASE,
)
_PLACEHOLDER = re.compile(r"<(?:PHONE|PIN|NUM|EMAIL|NAME|ADDR)_\d+>")

# API keys, bearer tokens, and the ops/webhook shared secrets when they travel in a query string
# (EventSource cannot send headers, so the console's SSE URL carries ?token=).
_API_KEY = re.compile(r"\b(?:tms_[0-9a-fA-F]{6,}|sk-ant-[\w-]+)|(?<=Bearer )[\w.~+/=-]{8,}"
                      r"|(?<=[?&]token=)[^&\s\"']+|(?<=[?&]secret=)[^&\s\"']+")
_HOUSE_NO = re.compile(r"(?:\b(?:flat|house|h\.?\s?no\.?|plot|door|no\.)|#)\s*[A-Za-z]?-?\d+[A-Za-z]?"
                       r"|\b[A-Za-z]-\d{1,4}\b", re.IGNORECASE)
# Digits touching letters or hyphens (AWBs, ids, ISO dates) are not redacted.
_LONG_DIGITS = re.compile(r"(?<![A-Za-z0-9-])\d{4,}(?![A-Za-z0-9-])")


class _Masker:
    """Assigns stable numbered placeholders per kind within one ``mask`` call."""

    def __init__(self) -> None:
        self.mapping: dict[str, str] = {}
        self._by_value: dict[tuple[str, str], str] = {}
        self._counts: dict[str, int] = {}

    def token(self, kind: str, value: str) -> str:
        key = (kind, value.lower() if kind == "NAME" else value)
        if key not in self._by_value:
            self._counts[kind] = self._counts.get(kind, 0) + 1
            placeholder = f"<{kind}_{self._counts[kind]}>"
            self._by_value[key] = placeholder
            self.mapping[placeholder] = value
        return self._by_value[key]


def _sub_outside(pattern: re.Pattern[str], text: str, repl, keep: re.Pattern[str] | None = None) -> str:
    """Substitute matches that do not overlap an existing placeholder or a ``keep`` span."""
    protected = [m.span() for m in _PLACEHOLDER.finditer(text)]
    if keep is not None:
        protected += [m.span() for m in keep.finditer(text)]

    def _repl(m: re.Match[str]) -> str:
        if any(m.start() < end and start < m.end() for start, end in protected):
            return m.group(0)
        return repl(m)

    return pattern.sub(_repl, text)


def _name_variants(names: Iterable[str]) -> list[str]:
    variants: set[str] = set()
    for name in names:
        name = (name or "").strip()
        if not name:
            continue
        variants.add(name)
        variants.update(part for part in re.split(r"\s+", name) if len(part) >= 3)
    return sorted(variants, key=len, reverse=True)


# --- Names introduced by a cue ("my brother Rahul Mehta", "mera naam Priya", "मेरा नाम आशा") ---------------
_NAME_STOP = r"(?:hai|hain|hoon|hun|hu|h|he|ji|is|am|and|aur|here|speaking|bol|from|at|will|ko|ka|ki|ke|se)"
# After an explicit "my name is" cue, any next one or two words are the name.
_NAME_AFTER_CUE = re.compile(
    rf"(?:\b(?:my\s+name\s+is|name\s+is|naam|name)\s*[:\-]?\s+|(?:मेरा\s+)?नाम\s+|பெயர்\s*[:\-]?\s*)"
    rf"((?:(?!{_NAME_STOP}\b)[^\s,.!?।<>0-9]+)(?:\s+(?!{_NAME_STOP}\b|है\b|हूँ\b|हूं\b)[^\s,.!?।<>0-9]+)?)",
    re.IGNORECASE)
# After a relation or title, only capitalised words count (so "my brother will take it" stays intact).
_NAME_AFTER_RELATION = re.compile(
    r"\b(?:brother|sister|wife|husband|father|mother|son|daughter|friend|neighbou?r|cousin|uncle|aunty|aunt"
    r"|bhai|bhaiya|didi|beta|beti|papa|mummy|mr\.?|mrs\.?|ms\.?|dr\.?|shri|smt\.?|i\s+am|i'?m|this\s+is)"
    r"\s+((?:[A-Z][a-z]+|[A-Z]{2,})(?:\s+(?:[A-Z][a-z]+|[A-Z]{2,}))?)")

# --- The NDR name written in another script ("Asha Verma" typed as "आशा वर्मा" / "ஆஷா") ----------------------
_DEVANAGARI = {
    **dict.fromkeys("कखक़", "k"), **dict.fromkeys("गघग़", "k"), **dict.fromkeys("चछ", "s"),
    **dict.fromkeys("जझज़", "s"), **dict.fromkeys("टठतथ", "t"), **dict.fromkeys("डढदध", "t"),
    **dict.fromkeys("ड़ढ़र", "r"), **dict.fromkeys("णनङञंँ", "n"), **dict.fromkeys("पफफ़", "p"),
    **dict.fromkeys("बभ", "p"), "म": "m", "य": "y", "ल": "l", "व": "v", **dict.fromkeys("शषस", "s"),
}
_TAMIL = {
    "க": "k", "ங": "n", "ச": "s", "ஞ": "n", "ட": "t", "ண": "n", "த": "t", "ந": "n", "ப": "p", "ம": "m",
    "ய": "y", "ர": "r", "ல": "l", "வ": "v", "ழ": "l", "ள": "l", "ற": "r", "ன": "n", "ஜ": "s", "ஷ": "s",
    "ஸ": "s", "ஶ": "s",
}
_LATIN_FOLD = (("sh", "s"), ("ch", "s"), ("ph", "p"), ("th", "t"), ("dh", "t"), ("bh", "p"), ("kh", "k"),
               ("gh", "k"), ("jh", "s"), ("w", "v"), ("z", "s"), ("q", "k"), ("x", "ks"), ("c", "s"), ("j", "s"),
               ("g", "k"), ("d", "t"), ("b", "p"), ("f", "p"))
_NON_LATIN_WORD = re.compile(r"[ऀ-ॿ஀-௿]+")


def _latin_skeleton(word: str) -> str:
    w = word.lower()
    for a, b in _LATIN_FOLD:
        w = w.replace(a, b)
    return re.sub(r"(.)\1+", r"\1", re.sub(r"[^a-z]|[aeiouh]", "", w))


def _script_skeleton(word: str) -> str:
    out = "".join(_DEVANAGARI.get(ch) or _TAMIL.get(ch) or "" for ch in word)
    return re.sub(r"(.)\1+", r"\1", out)


def _starts_with_vowel(word: str) -> bool:
    return bool(re.match(r"[aeiouAEIOUऄ-औஅ-ஔ]", word))


def _transliterated_name_spans(text: str, names: Iterable[str]) -> list[str]:
    """Devanagari/Tamil words that sound like a part of the NDR name (consonant skeletons match)."""
    parts = {p for n in names for p in re.split(r"\s+", (n or "").strip()) if len(p) >= 3 and p.isascii()}
    targets = {(_latin_skeleton(p), _starts_with_vowel(p)) for p in parts}
    found = []
    for word in _NON_LATIN_WORD.findall(text):
        skel = _script_skeleton(word)
        for target, vowel_start in targets:
            if not skel or skel != target:
                continue
            if len(skel) >= 2 or (vowel_start == _starts_with_vowel(word) and len(word) <= 4):
                found.append(word)
    return found


# --- Spelled-out numbers ("nine eight seven six ...", "house number twelve") ----------------------------------
_NUMBER_WORD = (r"(?:zero|oh|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen"
                r"|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty"
                r"|ninety|hundred|thousand|double|triple)")
_NUMBER_WORDS = re.compile(rf"\b{_NUMBER_WORD}(?:[\s-]+{_NUMBER_WORD})+\b", re.IGNORECASE)
_NUMBER_WORD_AFTER_CUE = re.compile(rf"(\b(?:number|flat|house|door|plot|room|no)\s+)({_NUMBER_WORD})\b",
                                    re.IGNORECASE)

# --- Address text ----------------------------------------------------------------------------------------------
# A comma/line segment that carries one of these is treated as address text: everything in it except
# the structural words below (near, opposite, landmark, pin...) and existing placeholders is masked.
_ADDRESS_CUE = re.compile(
    r"\b(?:flat|house|h\.?\s?no|plot|door|apt|apartments?|tower|towers|building|bldg|block|sector|phase|floor"
    r"|society|soc|residency|heights|enclave|nagar|colony|layout|vihar|garden|gardens|park|hills|road|rd"
    r"|street|st|lane|marg|gali|chowk|bazaar|bazar|market|extension|extn|cross|stage|villa|complex|mohalla"
    r"|ward|near|nearby|opp|opposite|behind|beside|landmark|hospital|school|temple|mandir|masjid|church"
    r"|station|atm|mall|petrol\s+pump|pincode|pin\s*code|address|pata)\b"
    r"|के\s*(?:ठीक\s*)?(?:पास|सामने|पीछे|बगल)|नगर|मार्ग|रोड|गली|सेक्टर|फ़्लैट|फ्लैट|मकान|कॉलोनी|अपार्टमेंट"
    r"|नज़दीक|नजदीक|मंदिर|अस्पताल|स्कूल|पता|पिन"
    r"|பக்கம்|பக்கத்|அருகில்|அருகே|எதிரில்|நகர்|தெரு|சாலை|கிட்ட|வீடு|ப்ளாட்|ஃப்ளாட்|கோயில்|முகவரி"
    r"|pakkathula|pakkam|kitta",
    re.IGNORECASE)
# A segment whose only address hint is a pincode ("Pune 411021"): mask its capitalised words (the city).
_PIN_PLACEHOLDER = re.compile(r"<PIN_\d+>")
_NUM_PLACEHOLDER = re.compile(r"<NUM_\d+>")
# Capitalised words that are sentence words, not place names, and stay readable for the parser.
_COMMON_WORDS = re.compile(
    r"(?:i|im|ok|okay|yes|no|please|pls|call|come|deliver|delivery|send|my|me|the|at|on|in|by|after|before"
    r"|today|tomorrow|tonight|morning|afternoon|evening|night|am|pm|kal|aaj|parso|subah|shaam|haan|nahi"
    r"|monday|tuesday|wednesday|thursday|friday|saturday|sunday|mon|tue|wed|thu|fri|sat|sun"
    r"|jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec|december|january|cod|upi|otp|aadhaar)",
    re.IGNORECASE)
_CAPITALISED_RUN = re.compile(r"\b[A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)*\b")
_ADDRESS_KEEP = re.compile(
    r"<(?:PHONE|PIN|NUM|EMAIL|NAME|ADDR)_\d+>"
    r"|\b(?:near(?:by)?|opp(?:osite)?|behind|beside|next\s+to|landmark|pin(?:\s*code)?|pincode|address|pata"
    r"|is|hai|my|mera|meri|new|naya|change|update|wrong|correct|galat|sahi|badalna|badal|karo|karna"
    r"|ke\s+paas|ke\s+saamne|ke\s+samne|ke\s+peeche)\b"
    r"|के\s*(?:ठीक\s*)?(?:पास|सामने|पीछे|बगल)|नज़दीक|नजदीक|पता|पिन|है"
    r"|பக்கம்|பக்கத்தில்|பக்கத்துல|அருகில்|அருகே|எதிரில்|கிட்ட|முகவரி",
    re.IGNORECASE)
_SEGMENT_SPLIT = re.compile(r"([,;\n]+)")


def _mask_address_segment(segment: str, m: "_Masker") -> str:
    pieces = re.split(f"({_ADDRESS_KEEP.pattern})", segment, flags=re.IGNORECASE)
    out = []
    for i, piece in enumerate(pieces):
        if piece is None:
            continue
        if i % 2 == 1 or not re.search(r"[^\W\d_]", piece):
            out.append(piece)  # a kept word/placeholder, or only spaces/punctuation
            continue
        lead = piece[:len(piece) - len(piece.lstrip(" :-."))]
        trail = piece[len(lead):][len(piece[len(lead):].rstrip(" :-.")):]
        core = piece[len(lead):len(piece) - len(trail)]
        out.append(f"{lead}{m.token('ADDR', core)}{trail}" if core else piece)
    return "".join(out)


def _mask_addresses(text: str, m: "_Masker") -> str:
    parts = _SEGMENT_SPLIT.split(text)
    out = []
    for i, part in enumerate(parts):
        if i % 2 == 1:
            out.append(part)
        elif _ADDRESS_CUE.search(part):
            out.append(_mask_address_segment(part, m))
        elif _PIN_PLACEHOLDER.search(part) or _NUM_PLACEHOLDER.search(part):
            # "Pune 411021", "B-404 Lodha Palava": capitalised words next to a number are place names.
            out.append(_sub_outside(_CAPITALISED_RUN, part,
                                    lambda x: x.group(0) if _COMMON_WORDS.fullmatch(x.group(0))
                                    else m.token("ADDR", x.group(0))))
        else:
            out.append(part)
    return "".join(out)


def mask(text: str, extra_names: Iterable[str] = ()) -> tuple[str, dict[str, str]]:
    """Replace PII with placeholders; return ``(masked_text, {placeholder: original})``.

    Phones → ``<PHONE_n>``, 5–6 digit runs → ``<PIN_n>``, other digit groups
    (house numbers, flat numbers) and spelled-out numbers → ``<NUM_n>``,
    emails → ``<EMAIL_n>``; the given names (full name and each part of 3+
    letters, also when written in Devanagari or Tamil) and names introduced by
    a cue ("my brother Rahul Mehta", "mera naam Priya") → ``<NAME_n>``; and
    address text (any comma/line segment with an address word such as road,
    nagar, apartments, near, landmark, के पास, பக்கம்) → ``<ADDR_n>``, keeping
    only the structural words (near, landmark, pincode...) so the parse still works.
    Clock times ("6 pm", "10 baje") and day counts ("2 days") are kept.
    The same value always maps to the same placeholder.
    """
    m = _Masker()
    names = list(extra_names)
    out = text or ""
    out = _sub_outside(_EMAIL, out, lambda x: m.token("EMAIL", x.group(0)))
    out = _sub_outside(_PHONE, out, lambda x: m.token("PHONE", x.group(0)))
    for name in _name_variants(names):
        rx = re.compile(rf"(?<!\w){re.escape(name)}(?!\w)", re.IGNORECASE)
        out = _sub_outside(rx, out, lambda x: m.token("NAME", x.group(0)))
    for word in _transliterated_name_spans(out, names):
        out = _sub_outside(re.compile(rf"(?<!\w){re.escape(word)}(?!\w)"), out, lambda x: m.token("NAME", x.group(0)))
    for rx in (_NAME_AFTER_CUE, _NAME_AFTER_RELATION):
        for match in list(rx.finditer(out)):
            value = match.group(1)
            if value and not _PLACEHOLDER.fullmatch(value):
                out = out.replace(value, m.token("NAME", value), 1)
    out = _sub_outside(_NUMBER_WORDS, out, lambda x: m.token("NUM", x.group(0)))
    out = _sub_outside(_NUMBER_WORD_AFTER_CUE, out, lambda x: x.group(1) + m.token("NUM", x.group(2)))
    out = _sub_outside(_PIN, out, lambda x: m.token("PIN", x.group(0)), keep=_KEEP)
    out = _sub_outside(_DIGITS, out, lambda x: m.token("NUM", x.group(0)), keep=_KEEP)
    return _mask_addresses(out, m), m.mapping


def unmask(value: Any, mapping: dict[str, str]) -> Any:
    """Restore placeholders in a str / dict (values) / list / tuple, recursively.

    Unknown placeholders are left as they are; other types are returned unchanged.
    """
    if isinstance(value, str):
        return _PLACEHOLDER.sub(lambda m: mapping.get(m.group(0), m.group(0)), value)
    if isinstance(value, dict):
        return {k: unmask(v, mapping) for k, v in value.items()}
    if isinstance(value, list):
        return [unmask(v, mapping) for v in value]
    if isinstance(value, tuple):
        return tuple(unmask(v, mapping) for v in value)
    return value


def has_placeholder(text: str) -> bool:
    """True if ``text`` still contains a mask placeholder."""
    return bool(_PLACEHOLDER.search(text))


def redact(text: str) -> str:
    """Irreversibly strip API keys, emails, phones, house numbers, pincodes and long digit runs.

    Digits glued to letters (AWBs such as ``DLV076A100000``, ids) and short
    numbers (HTTP status codes, counts) are kept so logs stay useful.
    """
    if not text:
        return text
    text = _API_KEY.sub("[REDACTED_KEY]", text)
    text = _EMAIL.sub("[EMAIL]", text)
    text = _PHONE.sub("[PHONE]", text)
    text = _HOUSE_NO.sub("[ADDR]", text)
    text = _PIN.sub(lambda m: "[PIN]" if _is_standalone(text, m) else m.group(0), text)
    return _LONG_DIGITS.sub("[NUM]", text)


def _is_standalone(text: str, m: re.Match[str]) -> bool:
    before = text[m.start() - 1] if m.start() else " "
    after = text[m.end()] if m.end() < len(text) else " "
    return not (before.isalnum() or after.isalnum())


def _redact_arg(value: object) -> object:
    """Redact one log-call argument; numbers and None pass through unchanged."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return redact(value if isinstance(value, str) else str(value))


class PIIRedactingFilter(logging.Filter):
    """Logging filter that redacts the message, its arguments and any exception text.

    Attach it to handlers (``install_log_redaction`` does this for the root
    logger) so records propagated from child loggers are covered too. The
    shape of ``record.args`` is kept (numbers stay numbers), because some
    formatters, such as uvicorn's access formatter, unpack the arguments.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            if isinstance(record.msg, str):
                record.msg = redact(record.msg)
            else:
                record.msg, record.args = redact(record.getMessage()), None
            if isinstance(record.args, tuple):
                record.args = tuple(_redact_arg(a) for a in record.args)
            elif isinstance(record.args, dict):
                record.args = {k: _redact_arg(v) for k, v in record.args.items()}
            if record.exc_info and not record.exc_text:
                record.exc_text = logging.Formatter().formatException(record.exc_info)
            if record.exc_text:
                record.exc_text = redact(record.exc_text)
            if record.stack_info:
                record.stack_info = redact(record.stack_info)
        except Exception:  # a broken log call must never take the request down
            record.msg, record.args = "[unloggable record redacted]", None
        return True


def install_log_redaction(logger: logging.Logger | None = None) -> PIIRedactingFilter:
    """Install one ``PIIRedactingFilter`` on ``logger`` (default: root) and all its handlers."""
    logger = logger or logging.getLogger()
    existing = next((f for f in logger.filters if isinstance(f, PIIRedactingFilter)), None)
    flt = existing or PIIRedactingFilter()
    if existing is None:
        logger.addFilter(flt)
    for handler in logger.handlers:
        if not any(isinstance(f, PIIRedactingFilter) for f in handler.filters):
            handler.addFilter(flt)
    return flt
