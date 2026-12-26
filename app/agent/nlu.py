"""Rule-based multilingual parser for customer messages (ARCHITECTURE §6.1).

Handles English, Hinglish (Roman Hindi), Hindi (Devanagari) and Tamil. It
extracts the structured fields the engine needs (day, weekday, slot, address
line, landmark, pincode) and classifies the message into one intent using the
precedence in §6.1:

    opt_out > abuse > discount_request > human_request
      > (in CONFIRMING: affirm / deny / a correction carrying new fields)
      > business intents > off_topic > unknown

The parser never decides what to do; the engine does. When the rules are
unsure, ``confidence`` drops below 0.6 so the engine can ask the LLM fallback.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from datetime import date
from typing import Callable

from app.agent.language import detect_language

INTENTS: tuple[str, ...] = (
    "opt_out", "abuse", "off_topic", "discount_request", "human_request", "affirm", "deny",
    "reattempt", "address_update", "prepaid", "refuse_rto", "want_delivery", "already_paid", "greeting",
    "unknown",
)


@dataclass
class Parsed:
    intent: str            # one of INTENTS
    language: str          # en | hi | hinglish | ta
    day_offset: int | None = None   # 0 today, 1 tomorrow, 2 day after (kal/parso/nalai...)
    weekday: int | None = None      # 0=Mon..6=Sun if a weekday was named
    slot: str | None = None         # morning | afternoon | evening
    line1: str | None = None
    landmark: str | None = None
    pincode: str | None = None      # exactly what the customer typed (may be 5 digits → invalid)
    confidence: float = 1.0
    source: str = "rules"           # rules | llm
    affirmed: bool = False          # a correction-looking message that also said "yes" ("Haan, kal subah theek hai");
                                    # the engine executes it when its fields match what was read back
    city: str | None = None         # a city named with the address ("blr", "Bombay"), canonical ("Bengaluru")
    keep_address: bool = False      # "don't change the address" / "naya address nahi chahiye": keep it, carry on

    def has_fields(self) -> bool:
        """True if any structured field was extracted."""
        return any(v is not None for v in (self.day_offset, self.weekday, self.slot,
                                           self.line1, self.landmark, self.pincode))


@dataclass
class ParseContext:
    reason_code: str
    state: str = "COLLECTING"          # GREETED | COLLECTING | CONFIRMING | ...
    pending_intent: str | None = None
    expecting: str | None = None       # e.g. "slot", "date", "landmark", "pincode", "confirmation"
    language_hint: str = "en"


# ---------------------------------------------------------------------------
# Regex helpers
# ---------------------------------------------------------------------------

_DEV = "ऀ-ॿ"
_TAM = "஀-௿"
DL = f"(?<![{_DEV}])"   # Devanagari word start
DR = f"(?![{_DEV}])"    # Devanagari word end
TL = f"(?<![{_TAM}])"   # Tamil word start (Tamil words take suffixes, so no end anchor)


def _c(*alternatives: str) -> re.Pattern[str]:
    """Compile alternatives (NFC-normalised, case-insensitive) into one pattern."""
    src = "|".join(f"(?:{unicodedata.normalize('NFC', a)})" for a in alternatives)
    return re.compile(src, re.IGNORECASE)


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "")
    out = []
    for ch in text:
        if ch.isdigit() and not ch.isascii():
            out.append(str(unicodedata.digit(ch, 0)))
        elif ch in "‘’ʼ":
            out.append("'")
        elif ch in "“”":
            out.append('"')
        else:
            out.append(ch)
    return re.sub(r"[ \t\r\f\v]+", " ", "".join(out)).strip()


def _strip_punct(text: str) -> str:
    """Lower-case, punctuation/symbols → spaces, apostrophes dropped, spaces collapsed."""
    chars = []
    for ch in text.lower().replace("'", ""):
        cat = unicodedata.category(ch)
        chars.append(" " if cat[0] in "PS" else ch)
    return " ".join("".join(chars).split())


# ---------------------------------------------------------------------------
# Opt-out (whole message only)
# ---------------------------------------------------------------------------

_OPT_OUT_PHRASES: frozenset[str] = frozenset(
    unicodedata.normalize("NFC", p) for p in (
        "stop", "stop it", "stop please", "please stop", "pls stop", "stop pls", "stop messages",
        "stop message", "stop messaging", "stop messaging me", "stop msg", "stop msgs", "stop sms",
        "stop all messages", "stop texting", "stop texting me", "stop sending messages",
        "unsubscribe", "opt out", "optout", "opt me out",
        "band karo", "message band karo", "messages band karo", "msg band karo", "sms band karo",
        "bhejna band karo", "message bhejna band karo", "stop bhejna band karo",
        "message mat bhejo", "messages mat bhejo", "msg mat bhejo",
        "बंद करो", "मैसेज बंद करो", "मैसेज भेजना बंद करो", "संदेश बंद करो", "मैसेज मत भेजो",
        "संदेश मत भेजो", "स्टॉप",
        "நிறுத்து", "நிறுத்துங்கள்", "நிறுத்தவும்", "மெசேஜ் நிறுத்துங்கள்", "மெசேஜ் அனுப்ப வேண்டாம்",
        "ஸ்டாப்", "dont message me", "do not message me", "dont text me", "do not text me",
        "dont contact me", "do not contact me", "message mat karo", "msg mat karo",
    )
)
# "stop" followed only by these words is still an opt-out ("STOP sending me messages").
_OPT_OUT_TAIL: frozenset[str] = frozenset(
    "stop sending me messages message msgs msg sms texts texting these this all please pls now them any "
    "more spam whatsapp notifications".split()
)


# Opt-out grammar. A message is an opt-out when it is built only from the words below and carries
# either a stop verb ("stop", "unsubscribe", "நிறுத்துங்க") or a messaging noun with a refusal
# ("message mat karo", "मुझे मैसेज नहीं चाहिए", "மெசேஜ் வேண்டாம்"). Any other word (a date, "delivery",
# "wasting my time", "back") means the message is about something else, so it is not an opt-out.
def _nfc_set(words: str) -> frozenset[str]:
    return frozenset(unicodedata.normalize("NFC", w) for w in words.split())


_OPT_STOP = _nfc_set("stop stopp stopit quit unsubscribe unsub optout स्टॉप ஸ்டாப் niruthu niruthunga "
                     "niruththunga")
_OPT_STOP_PREFIX = tuple(unicodedata.normalize("NFC", p) for p in ("நிறுத்து", "நிறுத்த"))
# Stop verbs that need a messaging noun, "karo" or "list" next to them ("band karo", "remove me from your list").
_OPT_WEAK_STOP = _nfc_set("band bandh बंद रोको roko remove delete")
_OPT_MSG = _nfc_set(
    "message messages msg msgs msging messaging messeges messgaes mesage mesages text texts texting sms smses "
    "whatsapp notification notifications spam mesej मैसेज मेसेज मैसेजेस संदेश एसएमएस मैसेजेज "
    "மெசேஜ் மெசேஜ்கள் மெசேஜ்களை மெசேஜை மெஸேஜ் எஸ்எம்எஸ்"
)
# Calls/contact are only an opt-out next to a stop verb ("stop calling me"); "don't call me" is not a STOP.
_OPT_CONTACT = _nfc_set("call calls calling contact contacting कॉल கால்")
_OPT_NEG = _nfc_set(
    "dont not no never mat mt nahi nahin nhi chahiye chaiye मत नहीं नही चाहिए வேண்டாம் வேணாம் வேண்டா "
    "அனுப்பாதீர்கள் அனுப்பாதீங்க அனுப்பாதே அனுப்பவேண்டாம் venda vendam vendaam venam anupathinga "
    "anuppatheenga anupadheenga anuppadhinga"
)
_OPT_FILLER = _nfc_set(
    "me mujhe muje mujhko hume humein hamein please pls plz bhai bhaiya sir madam maam ji now yaar yar ye yeh "
    "these this all any more again anymore aur koi ab karo kar kardo do karna karein kijiye karde bhejo "
    "kro kr krdo krna krdena krdijiye kriye kariye "
    "bhejna bhejiye send sending sent from your list my number the to i want wanna it ok okay right away "
    "immediately us with of more further spamming kindly just off mailing contacts you "
    "मुझे मुझको हमें प्लीज़ प्लीज कृपया जी और कोई ये यह अब करो कर दो करें कीजिए करना भेजो भेजना भेजें भेजिए "
    "இனி இனிமே இனிமேல் எனக்கு அனுப்ப அனுப்பவும் தயவுசெய்து தயவு செய்து ப்ளீஸ் ini inime inimel enakku "
    "anuppa pannunga pannu panunga pannungal "
    "great thanks thank thankyou fine cool good nice alright noted got shukriya dhanyavad dhanyawad "
    "धन्यवाद शुक्रिया நன்றி"
)
# Inflected "send" verbs are filler too ("भेजना", "அனுப்புவதை", "bhejte"); the refusal must come from elsewhere.
_OPT_FILLER_PREFIX = tuple(unicodedata.normalize("NFC", p) for p in ("bhej", "भेज", "அனுப்புவ", "அனுப்பி", "send"))


def is_opt_out(text: str) -> bool:
    """True when the whole message is an opt-out request.

    Exact phrases ("STOP", "unsubscribe", "बंद करो") and a small grammar: a stop verb or a refused
    messaging noun plus filler only ("please stop messaging me", "band karo ye messages",
    "मुझे और मैसेज नहीं चाहिए", "இனி மெசேஜ் அனுப்ப வேண்டாம்", "Remove me from your list").
    "stop wasting my time" and "don't stop the delivery" stay out: they carry other words.
    """
    norm = _strip_punct(_normalize(text))
    if not norm:
        return False
    if norm in _OPT_OUT_PHRASES:
        return True
    norm = f" {norm} "
    for phrase, word in ((" opt out ", " optout "), (" opt me out ", " optout "), (" take me off ", " remove me "),
                         (" take my number off ", " remove my number ")):
        norm = norm.replace(phrase, word)
    words = norm.split()
    known = _OPT_STOP | _OPT_WEAK_STOP | _OPT_MSG | _OPT_CONTACT | _OPT_NEG | _OPT_FILLER

    def is_stop(w: str) -> bool:
        return w in _OPT_STOP or w.startswith(_OPT_STOP_PREFIX)

    if any(w not in known and not is_stop(w) and not w.startswith(_OPT_FILLER_PREFIX) for w in words):
        return False
    for i, w in enumerate(words):
        if is_stop(w) and i > 0 and words[i - 1] in ("dont", "not", "mat", "never", "na"):
            return False  # "don't stop"
    has_msg = any(w in _OPT_MSG for w in words)
    if any(is_stop(w) for w in words):
        return True
    if any(w in _OPT_WEAK_STOP for w in words):
        return has_msg or any(w in ("list", "number", "karo", "kardo", "kro", "krdo", "करो", "kar", "kr", "कर") for w in words)
    if any(w in ("contact", "contacting") for w in words) and any(w in _OPT_NEG for w in words):
        return True  # "don't contact me again" (unlike "don't call me", which is a note for the courier)
    return has_msg and any(w in _OPT_NEG for w in words)


# ---------------------------------------------------------------------------
# Intent lexicons
# ---------------------------------------------------------------------------

# Profanity and slurs: always abuse, even when the message also asks for something.
_ABUSE_SEVERE = _c(
    r"\bbastards?\b", r"\bf+u+c+k\w*", r"\bf\*+k\w*", r"\bf\*{2,}", r"\bf+(?:\s*\*+)?\s+off\b", r"\bf+k\s+off\b",
    r"\bpiss\s+off\b", r"\bbugger\s+off\b", r"\bgo\s+to\s+hell\b", r"\bdamn\s+you\b", r"\bassholes?\b",
    r"\bscumbags?\b", r"\bmother\s*f\w*", r"\bchutiy\w*", r"\bmadarchod\w*", r"\bbehen?chod\w*", r"\bbsdk\b",
    r"\bbhosd\w*", r"\bkamee?n[ae]\w*", r"\bharami\w*", r"\bbhaa?d\s+(?:mein|me|main)\s+ja\w*",
    DL + r"कमीन", DL + r"हरामी", DL + r"भाड़\s+में\s+जा", DL + r"साल[ेा]" + DR, DL + r"चूतिय",
    TL + r"போடா", TL + r"போங்கடா", TL + r"நாசமா", TL + r"தேவடியா",
)
# Insults: abuse unless the same message asks for something we can act on
# ("Stupid of me, I missed the call. Tomorrow evening please" is a booking, not abuse).
_ABUSE_STRONG = _c(
    r"\bidiots?\b", r"\bstupid\b", r"\bmorons?\b", r"\bwtf\b", r"\bbull\s?shit\b", r"\bshit\w*",
    r"\bshut\s+up\b", r"\bdumb\b", r"\bbloody\b", r"\bget\s+lost\b",
    r"\bwasting\s+my\s+time\b", r"\bstop\s+(?:irritating|harass\w*|bothering|disturbing)\b",
    r"\bpaa?gal\b", r"\bnalaa?yak\b", r"\bullu\b", r"\bgadh[ae]\b", r"\b(?:saala|saale|sala|saali)\b",
    r"\bchors?\b",
    r"\bthie(?:f|ves)\b", r"\bcheaters?\b", r"\bchup\s+(?:kar|karo|reh|raho|ho\s+ja)\b",
    r"\b(?:tum|tu|aap|you|sab)\s+(?:log\s+|people\s+|guys\s+)?(?:are\s+|r\s+)?"
    r"(?:fraud|frauds|cheat|cheats|scammers?)\b",
    DL + r"चुप\s+(?:कर|रह|हो\s+जा)", DL + r"(?:फ्रॉड|फ़्रॉड|धोखेबाज़?)\s+(?:हो|है|हैं)",
    r"\bbakwaa?s\b", r"\bdimaa?g\s+(?:mat|na)\s+kha\w*",
    r"\b(?:tang|pareshaa?n)\s+(?:mat|na)\s+kar\w*",
    r"\bbewa?koo?f\s+(?:ho|hai|hain|log|insaan|company|ladka|ladke|aadmi)\b",
    r"\b(?:tum|tu|aap|sab|you|are|bade|bada|ekdum|bilkul)\s+(?:log\s+)?bewa?koo?f\b",
    DL + r"पागल", DL + r"बकवास", DL + r"(?:परेशान|तंग)\s+मत\s+कर", DL + r"बेवकूफ़?", DL + r"बेवक़ूफ़",
    DL + r"मूर्ख", DL + r"नालायक", DL + r"दिमाग\s+मत\s+खा", DL + r"चोर" + DR, DL + r"उल्लू" + DR,
    TL + r"பயனற்ற", TL + r"தொல்லை", TL + r"முட்டாள்", TL + r"மடைய", TL + r"லூசு",
    TL + r"கேவலம", TL + r"தொந்தரவு\s+செய்யா", TL + r"அறிவில்ல", TL + r"அறிவு\s*கெட்ட", TL + r"திருட",
    r"\bfraud\s+(?:company|log|people|guys|service|courier|ho|hai|hain)\b", r"\b(?:frauds|scammers|cheaters)\b",
)
# Complaints that are abuse only when the message carries nothing actionable.
_ABUSE_SOFT = _c(
    r"\buseless\b", r"\bworst\b", r"\bnonsense\b", r"\brubbish\b", r"\bpathetic\b", r"\bhopeless\b",
    r"\bbekaa?r\b", r"\bfaa?ltu\b", r"\bghatiya\b",
    DL + r"बेकार", DL + r"घटिया", DL + r"फालतू", DL + r"फ़ालतू", TL + r"மோசம்",
)

_DISCOUNT = _c(
    r"\bdiscount\w*", r"\bdis\s*count\b", r"\bpercent\s+off\b", r"\b\d+\s*%\s*(?:off|kam|less)\b",
    r"\b\d+\s*(?:rs\.?|rupees?|₹)\s*(?:off|kam|less)\b", r"\brefund\w*", r"\bcash\s*back\b",
    r"\bfree\s+(?:delivery|shipping|of\s+cost|me|mein)\b", r"\bfor\s+free\b", r"\bcoupons?\b",
    r"\bvouchers?\b", r"\bcompensat\w*", r"\bmoney\s+back\b",
    r"\b(?:reduce|lower)\s+(?:the\s+)?(?:price|amount|cost)\b", r"\bcheaper\b",
    r"\b(?:any|koi|some)\s+offer\b", r"\boffer\s+(?:do|dijiye|de|dedo)\b",
    r"\bchh+oo?t\b", r"\b(?:paise|paisa|paisay)\s+(?:wapas|waapas|vapas|return)\b",
    r"\b(?:price|daam|dam|rate|amount)\s+kam\b", r"\bkam\s+(?:karo|kar\s+do|kijiye)\b",
    r"\bsasta\b", r"\bmuf+a?t\b", r"\bpromo\s*code\b", r"\b(?:delivery|shipping)\s+(?:charges?\s+)?free\b",
    r"\bfree\s+(?:kar|karo|kardo|kar\s+do)\b", r"\bwaive\w*", r"\b(?:kuch|thoda)\s+kam\s+kar\w*",
    r"\b(?:anything|something|kuch)\s+(?:for\s+)?free\b", r"\bfree\s+(?:gift|item|stuff|something|kuch)\b",
    r"\b(?:get|give|offer)\s+(?:me\s+|us\s+)?(?:anything|something)\s+(?:extra|back)\b",
    DL + r"छूट", DL + r"छुट" + DR, DL + r"डिस्काउंट", DL + r"रिफंड", DL + r"रिफ़ंड", DL + r"पैसे\s+वापस",
    DL + r"पैसा\s+वापस", DL + r"कैशबैक", DL + r"कूपन", DL + r"वाउचर", DL + r"फ्री\s+(?:कर|में|डिलीवरी)",
    DL + r"(?:डिलीवरी|शिपिंग)\s+(?:चार्ज\s+)?फ्री", DL + r"फ़्री", DL + r"(?:कुछ|थोड़ा|थोडा|दाम|कीमत|पैसे)\s+कम\s+कर",
    DL + r"मुफ्त", DL + r"मुफ़्त", DL + r"दाम\s+कम", DL + r"ऑफर",
    TL + r"தள்ளுபடி", TL + r"பணம்\s+திரும்ப", TL + r"பணத்தை\s+திருப்பி", TL + r"காசை?\s+திருப்பி",
    TL + r"ரீஃபண்ட்", TL + r"ரீபண்ட்", TL + r"கேஷ்பேக்", TL + r"டிஸ்கவுண்ட்", TL + r"கூப்பன்",
    TL + r"இலவச", TL + r"ஆஃபர்", TL + r"ஃப்ரீ",
)
# A discount the customer withdraws in the same breath ("ok fine, no discount", "discount nahi chahiye",
# "छूट नहीं चाहिए", "தள்ளுபடி வேண்டாம்") is not a discount ask; it is removed before `_DISCOUNT` runs.
_DISCOUNT_WITHDRAWN = _c(
    r"\b(?:no|without|forget(?:\s+(?:the|about\s+the|about))?|skip\s+the|leave\s+the|never\s*mind\s+the|"
    r"(?:i\s+)?(?:do\s*n'?t|dont)\s+(?:need|want)\s+(?:a\s+|any\s+|the\s+)?)\s*discount\w*",
    r"\bdiscount\w*\s+(?:nahi|nahin|nhi|mat|chhodo|chodo|rehne\s+do|rehene\s+do|not\s+needed|vendam|venda)\b",
    r"\bbina\s+discount\b",
    DL + r"(?:बिना\s+)?(?:छूट|डिस्काउंट)\s+(?:नहीं|नही|मत|छोड़ो|छोड़िए|रहने\s+दो)", DL + r"बिना\s+(?:छूट|डिस्काउंट)",
    TL + r"(?:தள்ளுபடி|டிஸ்கவுண்ட்)\s*(?:வேண்டாம்|வேணாம்|இல்லாம)",
)

_HUMAN = _c(
    r"\b(?:talk|speak|connect|chat)\s+(?:me\s+)?(?:to|with)\s+(?:a\s+|an\s+|some\s+|your\s+|the\s+)?"
    r"(?:human|person|agent|executive|someone|somebody|real\s+person|customer\s+care|manager|"
    r"supervisor|representative|team)\b",
    r"\b(?:real\s+person|human\s+(?:agent|being)|customer\s+(?:care|service|support)|call\s+cent(?:er|re))\b",
    r"\bcall\s+me\b", r"\bgive\s+me\s+a\s+call\b", r"\bphone\s+me\b", r"\bring\s+me\b",
    r"\b(?:insaan|insan|aadmi|banda|kisi|agent|executive|manager)\s+se\s+baa?t\b",
    r"\b(?:call|phone)\s+(?:karo|kijiye|kariye|kar\s+do|kar\s+dena)\b",
    DL + r"(?:इंसान|किसी|एजेंट|आदमी|मैनेजर|कस्टमर\s+केयर|कस्टमर\s+सर्विस|अधिकारी)\s+से\s+बात",
    DL + r"(?:कॉल|फ़ोन|फोन)\s+(?:करो|कीजिए|करें|कर\s+दो)", DL + r"कस्टमर\s+केयर",
    TL + r"கால்\s+பண்ணு", TL + r"அழைக்கவும்", TL + r"அழையுங்கள்", TL + r"மனிதரிடம்", TL + r"ஏஜென்ட்",
    TL + r"கஸ்டமர்\s*கேர்", TL + r"(?:ஆளிடம்|ஆள்கிட்ட|யாரிடமாவது|யார்கிட்டயாவது|மேனேஜரிடம்)\s*பேச",
    r"\b(?:customer\s+care|agent|manager|aal)\s*(?:kitta|kitte)\s+pesa\w*",
)
# "Call me before coming" is an instruction for the courier, not a request for the desk.
_COURIER_CALL = _c(
    r"\b(?:call|phone|ring)\b[^.!?।\n\d]{0,40}\b(?:before|when|once|while|on\s+arrival|reach\w*|arriv\w*|"
    r"coming|outside|downstairs|at\s+the\s+gate)\b",
    r"\b(?:before|when|once)\b[^.!?।\n\d]{0,40}\b(?:call|phone|ring)\b",
    r"\b(?:aane|pahunch\w*|aate)\s+(?:se\s+pehle|se\s+pahle|par|pe|ke\s+baad|time|waqt)\b",
    r"\b(?:pehle|pahle)\s+call\b",
    DL + r"(?:आने|पहुँच\w*|पहुंच\w*)\s+(?:से\s+पहले|पर|के\s+बाद)", DL + r"पहले\s+(?:कॉल|फ़ोन|फोन)",
    TL + r"(?:வருவதற்கு|வரும்|வந்ததும்|வர்றதுக்கு)\s*(?:முன்|முன்னாடி|போது)?",
)

_RTO_STRONG = _c(
    r"\b(?:never|not|didn'?t|did\s+not|haven'?t|have\s+not|dint|didnt|nobody)\s+(?:even\s+)?(?:place\s+an?\s+)?order(?:ed)?\b",
    r"\bnot\s+my\s+(?:order|parcel|package)\b",
    r"\breturn\s+(?:it|this|the\s+\w+|back)\b", r"\bsend\s+(?:it\s+|this\s+)?back\b",
    r"\btake\s+(?:it|this)\s+back\b", r"\bRTO\b", r"\breject\s+(?:it|this|the)\b",
    r"\border\s+(?:hi\s+)?(?:nahi|nahin|nhi|nai)\s+(?:kiya|kia|kara|kiyaa)\b",
    r"\b(?:wapas|waapas|vapas|vaapas)\s+(?:le\s+ja\w*|bhej\w*|kar\w*|le\s+lo|lo)\b",
    r"\b(?:mera|meraa|my)\s+(?:order|parcel|saman|samaan)\s+(?:hi\s+)?(?:nahi|nahin|nhi|nai)\b",
    r"\b(?:ye|yeh)\s+mera\s+(?:order\s+|parcel\s+)?(?:nahi|nahin|nhi)\b", r"\bnot\s+mine\b",
    r"\blauta\s+(?:do|dijiye|dena|de)\b", r"\blautao\b",
    r"\b(?:thiru?pp?i|thirumbi)\s+(?:anupp?\w*|kondu\w*|edu\w*)\b", r"\breturn\s+(?:pannu\w*|panu\w*)\b",
    r"\border\s+(?:pannala|pannalai|pannave\s+illa\w*|seyyala|podala)\b",
    DL + r"(?:ऑर्डर|आर्डर)\s+(?:ही\s+)?नहीं\s+किया", DL + r"वापस\s+(?:ले\s+जा|भेज|कर|ले\s+लो)",
    DL + r"लौटा\s*(?:दो|दीजिए|दीजिये|दें|देना|दे)", DL + r"लौटाओ", DL + r"(?:रिटर्न|रिटर्न्)\s+कर",
    DL + r"(?:मेरा|ये\s+मेरा|यह\s+मेरा)\s+(?:ऑर्डर\s+|आर्डर\s+|सामान\s+|पार्सल\s+)?(?:ही\s+)?नहीं",
    TL + r"ஆர்டர்\s+(?:செய்யவில்லை|போடவில்லை)",
    TL + r"ஆர்டர்\s+(?:பண்ண|செய்ய|போட)(?:வே|வும்)?\s*(?:இல்ல|ல(?![஀-௿])|லை(?![஀-௿])|வில்லை)",
    TL + r"திருப்பி\s+(?:அனுப்ப|எடு|கொண்டு)", TL + r"ரிட்டர்ன்\s+(?:பண்ணு|செய்)",
)
_RTO_WEAK = _c(
    r"\bcancel\w*", r"\b(?:don'?t|do\s+not|dont|no\s+longer|not)\s+(?:want|need)\b", r"\bnot\s+interested\b",
    r"\b(?:nahi|nahin|nhi|nai|mat)\s+(?:chahiye|chaiye|chahie)\b", r"\bnahi\s+(?:lena|lunga|lungi|leni)\b",
    r"\bcancel\s+kar\w*", r"\breturn\s+kar\w*", r"\b(?:venda|vendam|vendaam|venam|vendaa)\b",
    DL + r"नहीं\s+चाहिए", DL + r"नहीं\s+(?:लेना|लूँगा|लूंगा|लूँगी)", DL + r"रद्द", DL + r"कैंसल", DL + r"कैन्सल",
    TL + r"வேண்டாம்", TL + r"வேணாம்", TL + r"ரத்து", TL + r"கேன்சல்",
)
# "Don't return it" / "don't send it back" / "wapas mat bhejo": the customer wants the parcel.
_RTO_NEGATED = _c(
    r"\b(?:don'?t|do\s+not|dont|never)\s+(?:\w+\s+)?(?:return|send\s+(?:it\s+|this\s+)?back|cancel|rto|reject)",
    r"\b(?:wapas|waapas|vapas|vaapas|return|cancel)\s+(?:mat|na)\b", r"\bmat\s+(?:wapas|waapas|vapas|lautao|return)",
    DL + r"(?:वापस|लौटा\w*|रिटर्न|कैंसल)\s+(?:मत|ना)" + DR, DL + r"मत\s+(?:लौटा|वापस)",
    TL + r"திருப்பி\s+அனுப்ப(?:ாதீர்கள்|ாதீங்க|ாதே|\s*வேண்டாம்)",
)
# "my wife ordered it" / "mere bhai ne kiya hoga": someone in the family placed the order.
_FAMILY_ORDERED = _c(
    r"\b(?:my|our)\s+(?:wife|husband|brother|sister|son|daughter|mom|mother|dad|father|mum|family|friend|"
    r"roommate|flatmate|colleague|bhai|bhaiya|didi|papa|mummy)\s+(?:must\s+have\s+|might\s+have\s+|has\s+|had\s+)?"
    r"(?:ordered|placed|booked)",
    r"\b(?:mere|meri|hamare|humare)\s+(?:bhai|bhaiya|behen|didi|papa|mummy|pati|patni|wife|husband|beta|beti|"
    r"dost|ghar\s+wal\w+)\s+ne\b",
    DL + r"(?:मेरे|मेरी|हमारे)\s+(?:भाई|बहन|पापा|मम्मी|पति|पत्नी|बेटे|बेटी|दोस्त|घरवाल\w*)\s+ने",
    TL + r"(?:என்|எங்க|எங்கள்)\s+(?:மனைவி|கணவர்|அண்ணன்|அண்ணா|தம்பி|அக்கா|தங்கை|அம்மா|அப்பா|மகன்|மகள்)",
)

_PREPAID = _c(
    r"\b(?:pay|payment|paying)\s+(?:it\s+|now\s+|the\s+amount\s+)?(?:online|via\s+upi|by\s+upi|through\s+upi|"
    r"with\s+upi|by\s+card|with\s+card|via\s+card|using\s+upi)\b",
    r"\bonline\s+(?:pay\w*|transfer|bhar\w*|kar\w*|de\s+dunga)\b", r"\bupi\b",
    r"\b(?:payment|pay|upi)\s+link\b", r"\bsend\s+(?:me\s+)?(?:a\s+|the\s+)?link\b", r"\blink\s+(?:bhej\w*|send|de|do)\b",
    r"\bpre-?paid\b", r"\bpre-?pay\b", r"\b(?:g\s?pay|google\s+pay|phone\s?pe|paytm|net\s?banking|bhim)\b",
    r"\b(?:debit|credit)\s+card\b", r"\bcard\s+(?:payment|se)\b", r"\bby\s+card\b",
    r"(?<!ordered\s)(?<!order\s)\bonline\b(?!\s+(?:order|shopping))",
    DL + r"ऑनलाइन", DL + r"यूपीआई", DL + r"लिंक\s+भेज", DL + r"प्रीपेड", DL + r"(?:फोन|फ़ोन)\s*पे", DL + r"गूगल\s*पे",
    DL + r"जी\s*पे" + DR, DL + r"पेटीएम", DL + r"भीम" + DR, DL + r"नेट\s*बैंकिंग", DL + r"(?:डेबिट|क्रेडिट)\s+कार्ड",
    DL + r"कार्ड\s+से", DL + r"पेमेंट\s+लिंक",
    TL + r"ஆன்லைன", TL + r"யுபிஐ", TL + r"லிங்க்", TL + r"போன்\s*பே", TL + r"கூகுள்\s*பே", TL + r"ஜி\s*பே",
    TL + r"பேடிஎம்", TL + r"கார்டு\s*மூலம்",
)
# "I already paid": we cannot see that payment, so we must not switch the order or send another link.
_ALREADY_PAID = _c(
    r"\b(?:already|alredy|allready)\s+(?:paid|payed|made\s+the\s+payment|done\s+the\s+payment)\b",
    r"\b(?:paid|payed)\s+(?:already|alredy)\b", r"\bi\s+(?:have\s+|had\s+|ve\s+)?(?:paid|payed)\b",
    r"\bpayment\s+(?:is\s+|was\s+|has\s+been\s+)?(?:already\s+)?(?:done|made|completed|kar\s+di\w*|ho\s+gay\w*)\b",
    r"\b(?:pay|payment|paise|paisa|online)\s+(?:(?:pehle\s+hi|already|to|bhi)\s+)?(?:kar|de|bhej)\s+"
    r"(?:diya|diye|di|chuka|chuki|chuke)\b",
    DL + r"(?:पेमेंट|भुगतान|पैसे)\s+(?:पहले\s+ही\s+)?(?:कर|दे|भेज)\s+(?:दिया|दिए|दी|चुका|चुकी)",
    DL + r"(?:पेमेंट|भुगतान)\s+(?:हो\s+गया|हो\s+चुका)",
    TL + r"(?:ஏற்கனவே|ஏற்கெனவே)\s+(?:பணம்\s+)?(?:கட்டி|செலுத்தி|பே\s+பண்ணி)", TL + r"செலுத்திவிட்டேன்",
    TL + r"கட்டிட்டேன்", TL + r"பே\s+பண்ணிட்டேன்", r"\bpay\s+pannitt?en\b",
)

# An address change asked for before any address is given ("address change krdo", "I moved", "पता बदलना है",
# "முகவரி மாற்ற வேண்டும்"). The engine answers by asking for the new address. Four kinds, strongest first:
#   change  the address is to be changed ("update the address", "address change krdo", "पता बदल दो")
#   new     a new or different address ("deliver to a different address", "naya address", "नया पता")
#   move    the customer moved house ("I moved", "ghar shift kiya", "வீடு மாறிட்டோம்")
#   wrong   the address on file is wrong ("address galat h", "पता गलत है", "முகவரி தவறு")
# A change or a new address beats a date in the same message (the courier needs the new address first). With
# a move or a wrong address the date wins: "wrong address, come tomorrow" may blame the courier, and "I shifted
# it to tomorrow" is about the day. `_ADDRESS_KEEP` ("don't change the address", "same address", "address galat
# nahi hai") cancels all four; see `_address_request` for questions and "address update ho gaya, thanks".
_ADDR_N = r"(?:address(?:es)?|addres|adress|adres|addrs|adrs|addr|location)"
_ADDR_CHANGE_VERB = (r"(?:change[sd]?|changing|chng|chnge|chnage|update[sd]?|updating|updt|modify|modified|edit|"
                     r"amend|badal\w*|badl\w*|bdl\w*|shift\w*)")
_ADDR_DET = r"(?:my|the|our|your|this|that|its|of|in|a|delivery|shipping|home|house|ghar\s+ka|mera|apna)"
_ADDR_HI = r"(?:पता|पते|एड्रेस|ऐड्रेस|एड्रैस|अड्रेस|पत्ता)"
_ADDR_TA = r"(?:முகவரி|அட்ரஸ்|அட்ரெஸ்|விலாச)"
# Not a move: "I moved the slot", "we shifted it to tomorrow".
_NOT_A_HOUSE = (r"(?!\s+(?:it\b|(?:the|my|your|this|that|our)\s+(?:date|day|deliver\w*|order|slot|time|appointment|"
                r"booking|parcel|package)))")
_ADDRESS_CHANGE = _c(
    rf"\b(?:change\w*|chng|chnge|chnage|update\w*|updt|modify\w*|edit\w*|amend\w*)\s+(?:{_ADDR_DET}\s+){{0,3}}"
    rf"{_ADDR_N}\b",
    rf"\b(?:correct|fix)\s+(?:my|the|our|this)\s+(?:delivery\s+)?{_ADDR_N}\b",
    rf"\b{_ADDR_N}(?:\s+|\s*[-:,]\s*)(?:\w+\s+){{0,2}}?(?:{_ADDR_CHANGE_VERB}|correction)\b",
    r"\b(?:pata|pate|patta|pta|pte)\s+(?!(?:nahi|nahin|nhi|nai|na|tha|hai|h|chala|chal)\b)(?:\w+\s+)?"
    r"(?:badal\w*|badl\w*|bdl\w*|change\w*|chng|update\w*)\b",
    rf"\b(?:{_ADDR_N}|mugavari|vilasam)\s+(?:\w+\s+)?(?:maath\w*|matth\w*|maatr\w*|mathu\w*|mathi(?!yam)\w*|"
    r"change\s+pann\w*|update\s+pann\w*)",
    DL + _ADDR_HI + r"(?:\s+\S+){0,2}?\s+(?:बदल|चेंज|अपडेट|शिफ्ट)",
    DL + r"(?:बदल|चेंज|अपडेट)\S*\s+(?:\S+\s+)?" + _ADDR_HI + DR,
    TL + _ADDR_TA + r"[஀-௿]*(?:\s+\S+){0,2}?\s*(?:மாற்ற|மாற்று|மாத்த|மாத்து|மாறி|புதுப்பி|அப்டேட்|சேஞ்ச்)",
)
_ADDRESS_NEW = _c(
    rf"\b(?:new|different|another|other|alternate|alternative|naya|nayaa|nya|nayi|naye|"
    rf"dusr[aei]|doosr[aei]|alag)\s+(?:delivery\s+|shipping\s+|wala\s+|vala\s+)?(?:{_ADDR_N}|pata|pate|pta|pte|jagah)\b",
    rf"\b(?:pudhu|puthu|pudhiya|puthiya|vera|veru)\s+(?:{_ADDR_N}|mugavari)\b",
    # "send it to my office address instead", "office wale address pe bhejo", "deliver at my office"
    rf"\b(?:office|offc|work|workplace|college|hostel)\s+(?:wal[aei]\s+|ka\s+|ke\s+)?(?:{_ADDR_N}|pata|pate|pta|pte)\b",
    r"\b(?:deliver|send|ship|bring)\s+(?:it\s+|the\s+(?:parcel|order|package)\s+)?(?:to|at)\s+(?:my|our|the)\s+"
    r"(?:office|workplace|work\s+place)\b",
    DL + r"(?:नया|नए|नई|नये|दूसरे|दूसरा|दूसरी|अलग)\s+(?:" + _ADDR_HI[3:-1] + r"|जगह)" + DR,
    TL + r"(?:புதிய|புது|வேறு|வேற|மாற்று)\s*" + _ADDR_TA,
)
_ADDRESS_MOVE = _c(
    r"\b(?:i|we|i'?ve|we'?ve|i\s+have|we\s+have|i\s+had|we\s+had)\s+(?:just\s+|recently\s+|already\s+|now\s+)?"
    r"(?:moved|shifted|relocated)\b" + _NOT_A_HOUSE,
    r"\b(?:i\s+am|i'?m|we\s+are|we'?re)\s+(?:now\s+)?(?:moving|shifting|relocating)\b" + _NOT_A_HOUSE,
    r"\b(?:moved|shifted|relocated)\s+(?:(?:to\s+)?(?:a\s+)?(?:new|different|another)\s+(?:\w+\s+)?"
    r"(?:house|home|place|flat|city|area|apartment|society|address|location)|house|home|out)\b",
    r"\bghar\s+(?:\w+\s+)?(?:shift|badal|badl|change)\w*",
    r"\b(?:main|mai|hum|hm|maine|humne|hamne)\s+(?:\w+\s+)?shift\s+(?:ho|hogay\w*|hogy\w*|kar|kr|kiya|kia)\b",
    r"\bveed(?:u|a)\s+(?:maath\w*|maari\w*|maaria\w*|shift\w*)",
    DL + r"घर\s+(?:\S+\s+)?(?:बदल|शिफ्ट|चेंज)", DL + r"(?:मैं|हम|मैंने|हमने)\s+(?:\S+\s+)?शिफ्ट",
    TL + r"(?:வீடு|வீட்டை|வீட்ட)\s*(?:மாற்றி|மாறி|மாத்தி|ஷிஃப்ட்|ஷிப்ட்)",
)
_ADDRESS_WRONG = _c(
    rf"\b(?:wrong|incorrect|incomplete|old|galat|glt|purana|purani)\s+(?:delivery\s+)?(?:{_ADDR_N}|pata)\b",
    rf"\b{_ADDR_N}\s+(?:(?:is|was|has|hai|h|on\s+file|(?:on|in)\s+(?:the\s+|my\s+)?(?:order|system|app))\s+){{0,2}}"
    r"(?:wrong|incorrect|incomplete|different|galat|glt|alag|purana|not\s+correct|not\s+right|changed)\b",
    r"\bpata\s+(?:\w+\s+)?(?:galat|glt)\b",
    rf"\b(?:{_ADDR_N}|pata)\s+(?:\w+\s+)?(?:sahi|theek|thik|correct)\s+(?:nahi|nahin|nhi|nai)\b",
    rf"\b(?:{_ADDR_N}|mugavari)\s+(?:\w+\s+)?(?:thappu|thavaru|sari\s+illa)",
    DL + _ADDR_HI + r"\s+(?:\S+\s+)?(?:गलत|ग़लत|अलग|अधूरा|सही\s+नहीं|ठीक\s+नहीं)",
    DL + r"(?:गलत|ग़लत|पुराना|पुराने)\s+" + _ADDR_HI,
    TL + _ADDR_TA + r"[஀-௿]*\s*(?:\S+\s+)?(?:தவறு|தப்பு|தவறான|சரியில்லை)",
    TL + r"(?:தவறான|தப்பான|பழைய)\s*" + _ADDR_TA,
)
_ADDRESS_KEEP = _c(
    # "don't change", "no need to update my address", "I don't want the address changed"; not "I did not get any
    # update, change my address" (the negation must govern the change verb).
    r"\b(?:don'?t|do\s+not|dont|no\s+need\s+to|not|never|won'?t|dnt|doesn'?t|does\s+not)\s+"
    r"(?:(?:want|need|have|wish|plan|going)\s+(?:to\s+)?|wanna\s+|gonna\s+|to\s+|be\s+|been\s+|please\s+|pls\s+|ever\s+)?"
    rf"(?:(?:the|my|it|this|that|our|your)\s+)?(?:(?:delivery|shipping)\s+)?(?:{_ADDR_N}\s+)?(?:change|update|modify)\w*"
    # ...unless what must not change is the day ("Don't change the date, change the address")
    r"(?!\s+(?:the\s+|my\s+|your\s+|delivery\s+)?(?:date|day|slot|time|timing)s?\b)",
    # "naya address nahi chahiye", "नया पता नहीं चाहिए", "புது முகவரி வேண்டாம்"
    rf"\b(?:new|different|another|naya|nayaa|nya|nayi|naye|dusr[aei]|doosr[aei]|alag)\s+(?:{_ADDR_N}|pata|pate)\s+"
    r"(?:nahi|nahin|nhi|nai|mat|not|no)\b",
    DL + r"(?:नया|नए|नई|दूसरा|दूसरे|अलग)\s+" + _ADDR_HI + r"\s+(?:नहीं|मत)",
    TL + r"(?:புதிய|புது|வேறு|வேற)\s*" + _ADDR_TA + r"\S*\s*(?:வேண்டாம்|வேணாம்|தேவையில்லை)",
    r"\b(?:no|without)\s+(?:address\s+)?change[sd]?\b", rf"\bsame\s+(?:{_ADDR_N}|pata|jagah)\b",
    r"\b(?:change|update|badal\w*|badl\w*|maath\w*)\s+(?:mat|na|nahi|nahin|nhi|nai|venda\w*|venam)\b",
    r"\b(?:mat|na|nahi|nahin|nhi)\s+(?:badal\w*|badl\w*|change)\b", rf"\b(?:{_ADDR_N}|pata)\s+(?:wahi|vahi|same)\b",
    r"\b(?:galat|glt|wrong|incorrect|thappu|thavaru)\s+(?:nahi|nahin|nhi|nai|illa\w*)\b",
    r"\bnot\s+(?:wrong|incorrect)\b", r"\b(?:is|was)\s+(?:not|never)\s+(?:wrong|incorrect)\b",
    DL + r"(?:बदल\S*|चेंज)\s+(?:मत|ना|नहीं)" + DR, DL + r"(?:मत|नहीं)\s+बदल", DL + r"वही\s+" + _ADDR_HI,
    DL + _ADDR_HI + r"\s+वही", DL + r"(?:गलत|ग़लत)\s+नहीं",
    TL + r"(?:மாற்ற|மாத்த)\S*\s*(?:வேண்டாம்|வேணாம்|தேவையில்லை)", TL + r"அதே\s*" + _ADDR_TA,
    TL + r"(?:தவறு|தப்பு)\s*(?:இல்லை|இல்ல)",
)
# A request marker ("I want to", "can you", "karna hai", "बदल दो", "மாற்ற வேண்டும்"): the message asks for
# the change, even as a question ("Can you deliver to a different address?").
_ADDRESS_ASK = _c(
    r"\b(?:want|wanna|need|needs|please|pls|plz|kindly|can|could|would|will\s+you|how|let\s+me|have\s+to|must|"
    r"should|id\s+like)\b",
    r"\b(?:karna|krna|karni|krni|karwana|krwana|karvana|karwa\w*|krwa\w*|karo|kro|kar\s+do|kr\s+do|kardo|krdo|"
    r"kar\s+dijiye|kr\s+dijiye|kijiye|kariye|kriye|chahiye|chaiye|chahie|chahta|chahti|chahte|badlo|badal\s+do|"
    r"badaldo|badalna|badlna|badalwa\w*|bhejo|bhej\s+do|bhejdo|venum|vendum|maathanum|maathunga|pannunga|"
    r"pannanum|anuppunga|sakte|skte|sakti|skti|sakta|skta|sakenge|skenge|mudiyuma)\b",
    DL + r"(?:करना|करवाना|कराना|कर\s+दो|कर\s+दीजिए|कीजिए|करो|चाहिए|चाहता|चाहती|बदलना|बदलवा|बदल\s+दो|बदलो|"
    r"बदल\s+दीजिए|भेजो|भेज\s+दो|सकते|सकती|सकता|सकेंगे)",
    TL + r"(?:வேண்டும்|வேணும்|மாற்றணும்|மாற்றுங்க|மாத்தணும்|மாத்துங்க|மாற்றவும்|அனுப்புங்க|முடியுமா)",
)
# The change already happened ("address update ho gaya", "has my address been updated?").
_ADDRESS_STATUS = _c(
    r"\b(?:updated|changed|modified|corrected)\b",
    r"\b(?:ho\s*(?:gaya|gya|gayi|gyi|gai|chuka|chuki)|hogaya|hogya|hogyi|hua|hui|kar\s+diya|kr\s+diya|kr\s+dia|"
    r"kardiya|krdiya|krdia|badal\s+(?:gaya|gya|diya|dia)|badla)\b",
    DL + r"(?:हो\s*गया|हो\s*गई|हुआ|हुई|कर\s+दिया|बदल\s+गया|बदल\s+दिया|बदला)" + DR,
    TL + r"(?:மாற்றப்பட்ட|மாறிவிட்ட|மாறிடுச்ச|மாத்திட்டீங்க|மாற்றிவிட்டீர்கள|ஆயிடுச்ச|ஆச்சா|ஆகிவிட்ட)",
)
_ACK = _c(r"\b(?:thanks|thank|thx|thnx|tq|ty|great|ok|okay|okk|cool|nice|good|super|shukriya|dhanyavad|dhanyawad|"
          r"nandri)\b", DL + r"(?:धन्यवाद|शुक्रिया)", TL + r"நன்றி", "👍", "🙏")
_FIRST_PERSON = _c(
    r"\b(?:i|ive|im|we|weve|my|our|me|mera|meri|mere|maine|mujhe|hum|humne|hamne|humara|hamara|main|mai)\b",
    DL + r"(?:मेरा|मेरी|मेरे|मैंने|मैं|हमने|हमारा|हम|मुझे)" + DR, TL + r"(?:என்|எனது|நான்|நாங்க|எங்க|எங்கள்)",
)
_QUESTION_START = _c(r"^(?:has|have|is|was|did|does|do|are|kya)\b", r"\bkya$", DL + r"^क्या" + DR)


def _address_request(low: str) -> str | None:
    """"change" / "new" / "move" / "wrong" when the message asks to change the delivery address, else None.

    Without a request marker ("I want to", "karna hai", "बदल दो"), a question about a new, wrong or moved
    address ("is the new address saved?") is not a request, and neither is news that the change happened
    ("address update ho gaya, thanks", "has my address been updated?") unless the customer says it of
    themselves ("my address has changed", "mera address change ho gaya hai").
    """
    # "Don't change the address" cancels the change words it covers; a change asked for elsewhere in the
    # message still counts ("Don't change the date, change the address", "date mat badlo, address badlo").
    keep = [m.span() for m in _ADDRESS_KEEP.finditer(low)]
    flat = low.replace("'", "")
    asks = bool(_ADDRESS_ASK.search(flat))
    question = low.rstrip().endswith("?") or bool(_QUESTION_START.search(low.strip(" ?.!")))
    if not asks and _ADDRESS_STATUS.search(low) and (question or _ACK.search(low) or not _FIRST_PERSON.search(flat)):
        return None
    for kind, rx in (("change", _ADDRESS_CHANGE), ("new", _ADDRESS_NEW), ("move", _ADDRESS_MOVE),
                     ("wrong", _ADDRESS_WRONG)):
        if any(not any(m.start() < end and start < m.end() for start, end in keep) for m in rx.finditer(low)):
            return kind if kind == "change" or asks or not question else None
    return None


def _keeps_address(low: str) -> bool:
    """"Don't change the address" / "naya address nahi chahiye" / "same address", with no change asked for."""
    return bool(_ADDRESS_KEEP.search(low)) and _address_request(low) is None


_WANT_DELIVERY = _c(
    r"\b(?:want|need)\s+(?:it|this|the\s+(?:parcel|order|package|delivery|product|item))\b",
    r"\bplease\s+deliver\b", r"\bdeliver\s+(?:it|again)\b", r"\bsend\s+(?:it\s+)?again\b",
    r"\bsend\s+(?:it|the\s+parcel)\b(?!\s+back)",
    r"\bre-?attempt\b", r"\bre-?deliver\w*", r"\bcome\s+again\b",
    r"\b(?:will|i'?ll)\s+(?:take|accept|receive|collect)\b",
    r"\bchah?iye\b", r"\bchahie\b", r"\bbhej\s+(?:do|dijiye|dena|dijie)\b", r"\ble\s+(?:lunga|lungi|lenge)\b",
    r"\baa\s+(?:jao|jaiye|jaana|jana)\b", r"\bdeliver\s+kar\w*", r"\b(?:vaanga|vanga|vaango|anuppunga|anupunga)\b",
    DL + r"चाहिए", DL + r"भेज\s+(?:दीजिए|दीजिये|दो|देना)", DL + r"आ\s+(?:जाइए|जाओ|जाना)", DL + r"ले\s+लूँगा",
    TL + r"வேண்டும்", TL + r"அனுப்புங்கள்", TL + r"அனுப்புங்க", TL + r"வாருங்கள்", TL + r"வாங்க(?![஀-௿])",
    TL + r"டெலிவரி\s+செய்",
)

_OFF_TOPIC = _c(
    r"\b(?:cricket|match|score|ipl|football|movie|film|weather|politics|election|joke|horoscope|recipe)s?\b",
    r"\brecommend\w*", r"\bsuggest\s+(?:a|me|some|any)\b", r"\bwho\s+won\b", r"\bkaun\s+jee?t\w*",
    r"\b(?:good|best|accha|acha|achha|badhiya|nice)\s+(?:phone|mobile|laptop|tv|movie|restaurant)\b",
    r"\b(?:phone|mobile|laptop)\s+(?:batao|bataiye|suggest)\b", r"\brain(?:ing|s)?\b", r"\bbaa?rish\b",
    DL + r"मैच", DL + r"क्रिकेट", DL + r"स्कोर", DL + r"कौन\s+जीत", DL + r"मौसम", DL + r"चुटकुल", DL + r"फ़िल्म",
    DL + r"फिल्म", DL + r"बारिश", DL + r"(?:मोबाइल|फोन|फ़ोन|लैपटॉप)\s+(?:बताओ|बताइए|बताइये|सुझाओ)",
    DL + r"(?:अच्छा|अच्छी|बढ़िया|बेस्ट)\s+(?:मोबाइल|फोन|फ़ोन|लैपटॉप|मूवी|रेस्टोरेंट)",
    TL + r"மேட்ச்", TL + r"கிரிக்கெட்", TL + r"ஜெயித்த", TL + r"வென்ற", TL + r"வானிலை", TL + r"ஸ்கோர்",
    TL + r"சினிமா", TL + r"மழை", TL + r"(?:நல்ல|சிறந்த)\s+(?:படம்|போன்|மொபைல்|ஹோட்டல்)", TL + r"படம்\s+சொல்",
)

# A bare greeting, or "who is this / is this a scam": answer who we are, don't count it as "not understood".
_GREETING = _c(
    r"^(?:hi+|hello+|helo|hey+|hlo|namaste|namaskar|vanakkam|good\s+(?:morning|afternoon|evening|day)|gm)"
    r"(?:\s+(?:there|sir|madam|maam|ji|bhaiya|bhai|team|dellivery|anna))*$",
    r"^(?:नमस्ते|नमस्कार|हेलो|हैलो|हाय|प्रणाम)(?:\s+(?:जी|सर|भैया))*$",
    r"^(?:வணக்கம்|ஹலோ|ஹாய்)(?:\s+(?:சார்|மேடம்|அண்ணா))*$",
)
_IDENTITY = _c(
    r"\bwho\s+(?:is\s+this|are\s+you|r\s+u|is\s+it|am\s+i\s+talking\s+to)\b",
    r"\bis\s+(?:this|it)\s+(?:a\s+)?(?:scam|fraud|fake|spam|real|genuine|legit)\b",
    r"\bhow\s+did\s+you\s+get\s+my\s+number\b",
    r"\b(?:aap|tum|ap)\s+kaun\b", r"\bkaun\s+(?:hai|ho|hain|bol)\b", r"\bkon\s+(?:hai|ho)\b",
    DL + r"(?:आप|तुम)\s+कौन", DL + r"कौन\s+(?:है|हो|हैं|बोल)", DL + r"(?:फ्रॉड|फ़्रॉड|धोखा)",
    TL + r"(?:நீங்க|நீங்கள்)\s+யார்", TL + r"யார்\s+(?:பேசுறது|பேசுவது|நீங்க)", TL + r"மோசடி",
    r"\b(?:neenga|nee)\s+yaar\b", r"\byaar\s+pesu\w*",
)

_AFFIRM_WORDS: frozenset[str] = frozenset(unicodedata.normalize("NFC", w) for w in (
    "yes yeah yea yep yup yupp ya yah yess yesss yas yesh y correct right ok okay okk okey okie k kk "
    "sure surely ofc confirm confirmed done fine perfect absolutely definitely proceed alright allright "
    "haan han haa ha haanji hanji haaan hn ji jee sahi theek thik thk bilkul chalega accha acha achha "
    "pakka sari seri sariga saringa aama aamam aamanga ama amam"
).split() + ["हाँ", "हां", "हा", "जी", "सही", "ठीक", "बिल्कुल", "बिलकुल", "हाँजी", "हांजी", "ओके", "ओक",
             "अच्छा", "पक्का", "चलेगा",
             "ஆம்", "ஆமா", "ஆமாம்", "ஆமாங்க", "சரி", "சரிங்க", "ஓகே", "ஓக்கே", "ஓகேங்க", "சரியானது", "சரியா",
             "கண்டிப்பா", "கண்டிப்பாக"])
_DENY_WORDS: frozenset[str] = frozenset(unicodedata.normalize("NFC", w) for w in (
    "no nope nah nahi nahin nhi nai na not wrong incorrect galat glt dont illa illai"
).split() + ["नहीं", "नही", "ना", "गलत", "ग़लत", "இல்லை", "இல்ல", "தவறு", "வேண்டாம்", "வேணாம்"])
_FILLER_WORDS: frozenset[str] = frozenset(unicodedata.normalize("NFC", w) for w in (
    "is it its thats that this all good great please pls plz sir madam maam mam bhaiya bhai hai "
    "hain he h ho thanks thank you thankyou very much so everything details the are am one "
    "hmm hm send book do kar karo kardo de dijiye dijie bhej bhejo bhejiye bhejdo works work for me "
    "with booking go ahead deal looks sounds best then also booked pannunga anuppunga pannu"
).split() + ["है", "हैं", "जी", "धन्यवाद", "कर", "करो", "दो", "दीजिए", "दीजिये", "भेज", "भेजो", "भेजिए",
             "दें", "ஐயா", "நன்றி", "சார்", "அனுப்புங்கள்", "அனுப்புங்க", "பண்ணுங்க", "பண்ணுங்கள்"])
# Emoji that answer a yes/no question.
_EMOJI_YES = "👍👌✅✔☑🆗💯🤝"
_EMOJI_NO = "👎❌✖🚫"


# Phrases that say "yes, do it" without a yes-word ("Go for it", "haan kar do", "சரி அனுப்புங்க").
_AFFIRM_PHRASE = _c(
    r"\b(?:go\s+for\s+it|go\s+ahead|do\s+it|book\s+it|confirm\s+it|lets\s+do\s+it|let'?s\s+do\s+it|"
    r"sounds\s+good|looks\s+good|that\s+works|works\s+for\s+me|please\s+proceed|"
    r"kar\s+do|kardo|kar\s+dijiye|kar\s+dijie|kr\s+do|krdo|kr\s+dijiye|krdijiye)\b",
    DL + r"कर\s+(?:दो|दीजिए|दीजिये|दें)", TL + r"(?:பண்ணுங்க|பண்ணுங்கள்)",
)


def _yes_no_tokens(text: str) -> list[str]:
    for ch in _EMOJI_YES:
        text = text.replace(ch, " ok ")
    for ch in _EMOJI_NO:
        text = text.replace(ch, " no ")
    text = _AFFIRM_PHRASE.sub(" ok ", text)
    return _strip_punct(text).split()


def _pure_yes_no(text: str) -> str | None:
    """'affirm' / 'deny' if the message is nothing but yes/no words and filler."""
    tokens = _yes_no_tokens(text)
    if not tokens or any(t not in _AFFIRM_WORDS | _DENY_WORDS | _FILLER_WORDS for t in tokens):
        return None
    if any(t in _DENY_WORDS for t in tokens):
        return "deny"
    if any(t in _AFFIRM_WORDS for t in tokens):
        return "affirm"
    return None


def _leading_yes_no(text: str) -> str | None:
    tokens = _yes_no_tokens(text)
    if not tokens:
        return None
    if tokens[0] in _DENY_WORDS:
        return "deny"
    if tokens[0] in _AFFIRM_WORDS:
        return "affirm"
    return None


def _yes_no_words(text: str) -> tuple[bool, bool]:
    """(has a yes word, has a no word) anywhere in the message."""
    tokens = _yes_no_tokens(text)
    return any(t in _AFFIRM_WORDS for t in tokens), any(t in _DENY_WORDS for t in tokens)


# ---------------------------------------------------------------------------
# Dates and slots
# ---------------------------------------------------------------------------

_NUMBER_WORDS: dict[str, int] = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "ek": 1, "do": 2, "teen": 3, "char": 4,
    "एक": 1, "दो": 2, "तीन": 3, "चार": 4, "ஒரு": 1, "இரண்டு": 2, "ரெண்டு": 2, "மூன்று": 3,
}


def _number(token: str) -> int | None:
    token = unicodedata.normalize("NFC", token.lower())
    return int(token) if token.isdigit() else _NUMBER_WORDS.get(token)


_NUM_ALT = r"(\d|one|two|three|four|five|ek|do|teen|char|एक|दो|तीन|चार|ஒரு|இரண்டு|ரெண்டு|மூன்று)"
# tomorrow / tomorow / tommorow / tommrow / tomoro / tmrw / tmro / 2moro / tomo
_TOMORROW_EN = r"\b(?:t|2)(?:o|u)?m+(?:[aoe]?r+[aoe]?w*|o)\b"
_TOMORROW_TANGLISH = r"\bn(?:aa|a)la(?:i|y)?(?:kk?(?:u|i))?\b|\bnaliku\b"

Value = int | Callable[[re.Match[str]], "int | None"]

# Ordered by priority: longer phrases claim their span before shorter ones.
_DAY_TABLE: list[tuple[Value, re.Pattern[str]]] = [
    (lambda m: _number(next(g for g in m.groups() if g)), _c(
        rf"\b(?:in|after)\s+{_NUM_ALT}\s+days?\b",
        rf"\b{_NUM_ALT}\s+(?:din|dino|dinon)\s+(?:baad|bad|me|mein|main)\b",
        DL + rf"{_NUM_ALT}\s+दिन\s+(?:बाद|में)",
        TL + rf"{_NUM_ALT}\s*நா(?:ட்களில்|ட்கள்\s*கழித்து|ள்\s*கழித்து|ள்\s*பிறகு|ட்களுக்கு\s*பிறகு)",
    )),
    (7, _c(r"\bnext\s+week\b", r"\bagle\s+(?:hafte|hafta|week)\b", DL + r"अगले\s+(?:हफ्ते|हफ़्ते|सप्ताह)",
           TL + r"அடுத்த\s+வாரம்", r"\badutha\s+vaaram\b")),
    (2, _c(r"\bday\s+after\s+" + _TOMORROW_EN, r"\bday\s+after\b(?!\s+\d)", r"\bovermorrow\b",
           r"\bpa?r(?:so|son|soon|su|sun|sho|sõ|soo)\b", DL + r"परसों", DL + r"परसो" + DR, DL + r"परसूं",
           TL + r"நாளை\s*மறு\s*நாள்", TL + r"நாளை\s*மறுதினம்", TL + r"நாளன்ன?(?:ைக்கு|ிக்கு|ிக்கி)",
           TL + r"நாளைன்னைக்கு", TL + r"மறுநாள்",
           r"\bn(?:aa|a)l(?:a|ai)?n+(?:aikk?u|ikk?u|iki)\b", r"\bn(?:aa|a)lai\s+maru\s*n(?:aa|a)l\b")),
    (1, _c(_TOMORROW_EN, _TOMORROW_TANGLISH, r"\bkal\b",
           r"\bkl\b(?=\s+(?:subah|sham|shaam|dopahar|aana|aao|aa\s+jao|bhej))",
           DL + r"कल" + DR, TL + r"நாளை")),
    (0, _c(r"\btoday'?s?\b", r"\btonight\b", r"\btonite\b", r"\bthis\s+(?:morning|afternoon|evening)\b",
           r"\baa?j\b", DL + r"आज" + DR, TL + r"இன்று", TL + r"இன்னைக்கு", TL + r"இன்றைக்கு",
           TL + r"இன்னிக்கு", r"\b(?:inniki|inniku|innikku|innaiku|innaikku|indru|inaiku)\b")),
]

# Tanglish weekday endings: "sevvai", "sevvaikku", "velli kizhamai", "sani kelama", "nyayiru andru".
_TA_DAY_SUFFIX = r"(?:\s*(?:kizh?a?mai|kilamai|kelamai|kizhama|kelama|kilama))?(?:kk?u|kki|la|le|andru|anniki)?\b"

_WEEKDAY_TABLE: list[tuple[Value, re.Pattern[str]]] = [
    (0, _c(r"\bmonday\b", r"\bmon\b", r"\bsom[vw]aa?r\b", DL + r"सोमवार", TL + r"திங்க",
           r"\bthinga?l" + _TA_DAY_SUFFIX)),
    (1, _c(r"\btuesday\b", r"\btues?\b", r"\bmangal(?:[vw]aa?r)?\b", DL + r"मंगलवार", TL + r"செவ்வாய்",
           r"\bsev+aa?y?i" + _TA_DAY_SUFFIX)),
    (2, _c(r"\bwedn?e?s?day\b", r"\bwensday\b", r"\bwed\b", r"\bbudh(?:[vw]aa?r)?\b", DL + r"बुधवार",
           TL + r"புதன்", r"\b(?:budh|budd|puth|pudh)an" + _TA_DAY_SUFFIX)),
    (3, _c(r"\bthursday\b", r"\bthurs?\b", r"\bthu\b", r"\bguru[vw]aa?r\b", r"\bbrihaspati[vw]aa?r\b",
           r"\bveer[vw]aa?r\b", DL + r"गुरुवार", DL + r"बृहस्पतिवार", DL + r"वीरवार", TL + r"வியாழ",
           r"\bviyaa?(?:zh|z|l|lz)an" + _TA_DAY_SUFFIX)),
    (4, _c(r"\bfriday\b", r"\bfri\b", r"\bshukra(?:[vw]aa?r)?\b", DL + r"शुक्रवार", TL + r"வெள்ளி",
           r"\bvel+i" + _TA_DAY_SUFFIX)),
    (5, _c(r"\bsaturday\b", r"\bsat\b", r"\bshani(?:[vw]aa?r)?\b", DL + r"शनिवार", TL + r"சனி",
           r"\bsani" + _TA_DAY_SUFFIX)),
    (6, _c(r"\bsunday\b", r"\bravi[vw]aa?r\b", r"\b(?:it|et)[vw]aa?r\b", DL + r"रविवार", DL + r"इतवार",
           TL + r"ஞாயிற", TL + r"ஞாயிறு", r"\b(?:ny|gn|n)aa?yi?(?:r|th)u" + _TA_DAY_SUFFIX)),
]

# Absolute dates: "24th", "on the 24th", "24 Dec", "Dec 24", "23/12", "24 तारीख", "24 டிசம்பர்", "Christmas".
_MONTHS: dict[str, int] = {}
for _i, _names in enumerate((
    "jan january जनवरी ஜனவரி", "feb february फ़रवरी फरवरी பிப்ரவரி", "mar march मार्च மார்ச்",
    "apr april अप्रैल ஏப்ரல்", "may मई மே", "jun june जून ஜூன்", "jul july जुलाई ஜூலை",
    "aug august अगस्त ஆகஸ்ட்", "sep sept september सितंबर सितम्बर செப்டம்பர்",
    "oct october अक्टूबर அக்டோபர்", "nov november नवंबर नवम्बर நவம்பர்",
    "dec december दिसंबर दिसम्बर டிசம்பர்",
), start=1):
    for _name in _names.split():
        _MONTHS[unicodedata.normalize("NFC", _name)] = _i
_MONTH_ALT = "|".join(sorted((re.escape(k) for k in _MONTHS), key=len, reverse=True))
_ORD = r"(?:st|nd|rd|th|वीं|ஆம்)"
# Words after an ordinal that make it part of an address ("2nd Cross", "3rd floor"), not a date.
_ADDRESS_AFTER_ORDINAL = (r"(?:(?:cross|floor|flr|fl|main|street|st|road|rd|block|lane|stage|phase|sector|sec|avenue|"
                          r"ave|building|bldg|house|flat|wing|tower|gali|marg|nagar|colony|layout|line)\b|"
                          r"क्रॉस|क्रास|रोड|मेन|स्ट्रीट|फ्लोर|मंज़िल|मंजिल|ब्लॉक|लेन|सेक्टर|गली|मार्ग|कॉलोनी|नगर|"
                          r"கிராஸ்|க்ராஸ்|ரோடு|ரோட்|தெரு|மெயின்|சாலை|மாடி|பிளாக்|லேன்)")
_ABS_DATE = _c(
    rf"\b(?P<d1>[0-3]?\d)\s*{_ORD}?\s*(?:of\s+)?(?P<m1>{_MONTH_ALT})(?![a-z஀-௿ऀ-ॿ])",
    rf"(?<![a-z])(?P<m2>{_MONTH_ALT})\s+(?P<d2>[0-3]?\d)(?:{_ORD})?\b",
    r"(?<![\d/.\-])(?P<d3>[0-3]?\d)\s*[/.\-]\s*(?P<mo3>[01]?\d)(?:\s*[/.\-]\s*(?:20)?\d{2})?(?![\d/.\-])",
    rf"(?:\b(?:on|the|date|by|till|until)\s+(?:the\s+)?)(?P<d4>[0-3]?\d){_ORD}?\b"
    rf"(?!\s*(?:{_ADDRESS_AFTER_ORDINAL}|%|days?|baje|am|pm|bje|hrs?))",
    rf"\b(?P<d5>[0-3]?\d)(?:st|nd|rd|th)\b(?!\s*{_ADDRESS_AFTER_ORDINAL})",
    r"\b(?P<d6>[0-3]?\d)\s*(?:tarikh|tareekh|tarik)\b", DL + r"(?P<d7>[0-3]?\d)\s*(?:तारीख|तारीख़)",
    TL + r"(?P<d8>[0-3]?\d)\s*(?:ஆம்)?\s*(?:தேதி)",
    r"(?P<xmas>\bchristmas\b|\bx-?mas\b|क्रिसमस|கிறிஸ்துமஸ்)",
)


def _absolute_offset(m: re.Match[str]) -> int | None:
    """Days from today to the date a `_ABS_DATE` match names (None if it is no real date)."""
    from app.agent import dates  # local: dates imports app.db
    today = dates.ist_today()
    g = m.groupdict()
    if g.get("xmas"):
        day, month = 25, 12
    else:
        raw_day = next((g[k] for k in ("d1", "d2", "d3", "d4", "d5", "d6", "d7", "d8") if g.get(k)), None)
        if raw_day is None:
            return None
        day = int(raw_day)
        name = g.get("m1") or g.get("m2")
        month = _MONTHS.get(unicodedata.normalize("NFC", name.lower())) if name else None
        if g.get("mo3"):
            month = int(g["mo3"])
            nxt = today.month % 12 + 1
            if month not in (today.month, nxt):
                return None  # "12/4 Nehru Street" is a house number, not 12 April
    candidates = []
    for year in (today.year, today.year + 1):
        for mon in ([month] if month else [today.month, today.month % 12 + 1]):
            yr = year + (1 if not month and mon < today.month else 0)
            try:
                candidates.append(date(yr, mon, day))
            except ValueError:
                continue
    future = [c for c in candidates if c >= today]
    if month:
        pick = min(future) if future else max(candidates, default=None)
        if pick is None or (today - pick).days > 31:
            return None
    else:
        pick = min(future, default=None)
    return None if pick is None else (pick - today).days


_GREETING_WORDS = _c(r"\bgood\s+(?:morning|afternoon|evening|night|day)\b", r"\bgm\b", r"\bgn\b",
                     DL + r"(?:गुड\s+(?:मॉर्निंग|ईवनिंग|नाइट)|शुभ\s+(?:प्रभात|संध्या|रात्रि))",
                     TL + r"(?:காலை|மாலை|இனிய)\s+வணக்கம்")

_SLOT_TABLE: list[tuple[str, re.Pattern[str]]] = [
    ("morning", _c(r"\bbefore\s+(?:noon|lunch)\b")),
    ("evening", _c(r"\bafter\s+(?:my\s+)?(?:office|work|college|duty)\b",
                   r"\boffice\s+(?:ke\s+)?(?:baad|bad|ke\s+baad)\b",
                   r"\boffice\s+(?:se\s+)?(?:aane|lautne)\s+ke\s+baad\b",
                   DL + r"(?:ऑफिस|ऑफ़िस|दफ्तर|दफ़्तर|काम)\s+(?:से\s+(?:आने|लौटने)\s+)?के\s+बाद",
                   TL + r"(?:ஆபீஸ்|ஆபிஸ்|அலுவலகம்|வேலை)\s*(?:முடிஞ்ச|முடிந்த|விட்டு|முடிச்சு)",
                   r"\boffice\s+mudinj?\w*",
                   r"\bevening\w*", r"\bevenin\b", r"\bevn?i?n?g\b",
                   r"\beve\b", r"\bevn\b", r"\bnight\b", r"\bnite\b", r"\bto(?:night|nite)\b",
                   r"\bsh(?:aa|a)m\b", r"\bsaanjh\b", r"\braat\b", DL + r"शाम", DL + r"रात" + DR,
                   DL + r"संध्या", TL + r"மாலை", TL + r"சாயங்காலம்", TL + r"சாயந்(?:தி|த)ரம்", TL + r"சாய்ந்தரம்",
                   TL + r"இரவு", TL + r"ராத்திரி",
                   r"\b(?:maalai|malai|saa?yan?(?:gaa?lam|th?(?:i|a)ram|dh?(?:i|a)ram)|raa?th?(?:i|e)ri|iravu)\b")),
    ("afternoon", _c(r"\baft(?:er|r)?\s*noo?n\b", r"\bafternoo?n\b", r"\baftn\b", r"\bnoon\b",
                     r"\blunch(?:\s*time)?\b", r"\bmidday\b", r"\bdo?p(?:a|e)?h(?:a|e)?r\b",
                     r"\bdup(?:a|e)h(?:a|e)?r\b", DL + r"दोपहर", TL + r"மதிய", TL + r"மத்தியான",
                     TL + r"பிற்பகல்", r"\bma(?:dh|th|d|t)(?:iy|i|y)(?:a|aa)(?:n|nn)?(?:am|om|m)\b")),
    ("morning", _c(r"\bmorn(?:ing|in|ng)?\b", r"\bmrn?g\b", r"\bmrning\b", r"\bmng\b",
                   r"\bsub(?:ah|ha|eh|a)\b", r"\bsa[vw]ere?\b", DL + r"सुबह",
                   DL + r"सवेरे", DL + r"प्रातः", TL + r"காலை",
                   r"\b(?:kaa?lai(?:la|yila|yil)?|kaa?laila)\b")),
]

_CLOCK = _c(
    r"\b(?P<prep>after|before|at|around|by|abt|about|post|baad)?\s*(?P<h>\d{1,2})(?:[:.]\d{2})?\s*"
    r"(?P<suf>am|pm|a\.m\.?|p\.m\.?|baje|bje|o'?clock|बजे|மணி)(?![a-z])",
    r"\b(?P<prep2>after|before|at|around|by)\s+(?P<h2>\d{1,2})(?:[:.]\d{2})?\b(?!\s*(?:days?|din|%|\d|st|nd|rd|th))",
)
# "9am-12pm", "9 to 12", "the 4-8pm one": a slot named by its hours; the start hour decides.
_CLOCK_RANGE = _c(
    r"(?P<lead>\b(?:between|from|slot|the)\s+)?\b(?P<h>\d{1,2})(?:[:.]\d{2})?\s*(?P<suf>am|pm)?\s*"
    r"(?:-|–|to|se|till)\s*(?P<h_end>\d{1,2})(?:[:.]\d{2})?\s*"
    r"(?P<suf_end>am|pm|baje|बजे|மணி)?(?![\d/])",
)

# "busy in the morning" negates the slot, not the day.
_SLOT_AHEAD = (r"(?!\s+(?:in\s+the\s+|till\s+|until\s+|during\s+(?:the\s+)?|before\s+|after\s+)?"
               r"(?:morning|afternoon|evening|subah|shaam|dopahar|\d))")
_NEG_AFTER = _c(
    r"^\s*,?\s*(?:nahi|nahin|nhi|not|mat|no)\b", r"^\s*,?\s*(?:नहीं|मत)" + DR, r"^\s*,?\s*(?:இல்லை|வேண்டாம்|முடியாது)",
    r"^\s*,?\s*(?:is\s+)?(?:not|isn'?t|isnt|won'?t|wont|doesn'?t|doesnt|does\s+not|will\s+not)\s+(?:be\s+)?"
    r"(?:possible|ok|okay|convenient|free|work|works|suit|good|available|doable)\b",
    r"^\s*,?\s*(?:i'?m|i\s+am|im|we\s+are|we'?re)\s+(?:busy|occupied|not\s+(?:free|home|available|there|in))\b"
    + _SLOT_AHEAD,
    r"^\s*,?\s*(?:busy|bzy)\b" + _SLOT_AHEAD, r"^\s*,?\s*(?:possible\s+nahi|nahi\s+ho\s+payega)\b",
)
_NEG_BEFORE = _c(
    r"(?:\bnot|\bno|\bdon'?t|\bdont|\bna)\s+$", DL + r"(?:नहीं|मत)\s+$",
    r"\b(?:busy|occupied|unavailable|not\s+available|not\s+free|not\s+home|out\s+of\s+(?:town|station))"
    r"\s+(?:on\s+|for\s+|in\s+the\s+|during\s+(?:the\s+)?)?$",
    r"\b(?:won'?t|wont|will\s+not|can'?t|cant|cannot|can\s+not)\s+(?:be\s+)?(?:\w+\s+)?(?:on\s+|in\s+the\s+)?$",
)
# "kal ... tha" (yesterday): a past-tense verb later in the same clause.
_PAST_CLAUSE = _c(r"\b(?:tha|thi|the|gaya|gayi|aaya|aayi|hua|hui)\b", DL + r"(?:था|थी|थे|गया|गई|हुआ)" + DR)
_KAL = _c(r"\bkal\b", DL + r"कल" + DR)


def _hour_slot(hour: int, suffix: str | None, prep: str | None) -> str | None:
    suffix = (suffix or "").lower().replace(".", "")
    if prep and prep.lower() == "before":
        hour -= 1
    if suffix == "am":
        return "morning" if 5 <= hour <= 11 else None
    if suffix == "pm":
        if hour == 12 or 1 <= hour <= 3:
            return "afternoon"
        return "evening" if 4 <= hour <= 11 else None
    if 7 <= hour <= 11:
        return "morning"
    if hour == 12 or 1 <= hour <= 3:
        return "afternoon"
    if 4 <= hour <= 9:
        return "evening"
    return None


def _negated(text: str, m: re.Match[str]) -> bool:
    if _NEG_AFTER.search(text[m.end():]) or _NEG_BEFORE.search(text[:m.start()]):
        return True
    if _KAL.fullmatch(m.group(0)):
        clause = re.split(r"[,.;!?।]", text[m.end():], maxsplit=1)[0]
        return bool(_PAST_CLAUSE.search(clause))
    return False


def _last_value(text: str, table: list[tuple[Value, re.Pattern[str]]]) -> int | str | None:
    """Value of the last non-negated match; earlier table rows claim overlapping spans first."""
    claimed: list[tuple[int, int]] = []
    best: int | str | None = None
    best_pos = -1
    for value, rx in table:
        for m in rx.finditer(text):
            if any(m.start() < end and start < m.end() for start, end in claimed):
                continue
            claimed.append(m.span())
            if _negated(text, m):
                continue
            resolved = value(m) if callable(value) else value
            if resolved is not None and m.start() > best_pos:
                best, best_pos = resolved, m.start()
    return best


def _strip_greetings(text: str) -> str:
    """Blank out greetings, keeping offsets: "Good morning. I want it after 5pm" names no slot."""
    return _GREETING_WORDS.sub(lambda m: " " * len(m.group(0)), text)


def _date_matches(text: str, address_context: bool = False) -> list[tuple[int, int, str, int]]:
    """Every non-negated day mention as (start, end, kind, value); kind is "day" (offset) or "weekday".

    Relative days ("kal", "day after tomorrow"), weekdays and absolute dates ("24th", "24 Dec",
    "23/12", "Christmas") all count. In an address context, bare "12/12" and "2nd" are house
    numbers and streets, so only dates with a month name or an "on"/"date" lead-in count there.
    """
    claimed: list[tuple[int, int]] = []
    found: list[tuple[int, int, str, int]] = []

    def take(m: re.Match[str], kind: str, value: int | None) -> None:
        if any(m.start() < end and start < m.end() for start, end in claimed):
            return
        claimed.append(m.span())
        if value is not None and not _negated(text, m):
            found.append((m.start(), m.end(), kind, value))

    for value, rx in _DAY_TABLE:
        for m in rx.finditer(text):
            take(m, "day", value(m) if callable(value) else value)
    for value, rx in _WEEKDAY_TABLE:
        for m in rx.finditer(text):
            take(m, "weekday", value(m) if callable(value) else value)  # type: ignore[arg-type]
    for m in _ABS_DATE.finditer(text):
        loose = m.group("d3") or m.group("d5")
        if loose and address_context:
            continue
        offset = _absolute_offset(m)
        if loose and offset is not None and offset < 0:
            continue  # "12/12 Gandhi Street" is not a date in the past
        take(m, "day", offset)
    return found


def _extract_date(text: str, address_context: bool = False) -> tuple[int | None, int | None]:
    """(day_offset, weekday) of the customer's last word on the day; the other one is None.

    "I'm busy tomorrow, come on Thursday" -> Thursday; "Thursday? no, tomorrow" -> tomorrow.
    """
    matches = _date_matches(_strip_greetings(text), address_context)
    if not matches:
        return None, None
    _, _, kind, value = max(matches)
    return (value, None) if kind == "day" else (None, value)


def _extract_slot(text: str) -> str | None:
    text = _strip_greetings(text)
    slot = _last_value(text, _SLOT_TABLE)  # type: ignore[arg-type]
    if slot is not None:
        return str(slot)
    for m in _CLOCK_RANGE.finditer(text):
        if not (m.group("suf") or m.group("suf_end") or m.group("lead")):
            continue
        found = _hour_slot(int(m.group("h")), m.group("suf"), None)
        if found:
            slot = found
    if slot is not None:
        return slot  # type: ignore[return-value]
    for m in _CLOCK.finditer(text):
        hour = int(m.group("h") or m.group("h2"))
        found = _hour_slot(hour, m.group("suf"), m.group("prep") or m.group("prep2"))
        if found:
            slot = found
    return slot  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Address, landmark, pincode
# ---------------------------------------------------------------------------

_PIN_KEYWORD = _c(
    r"\b(?:(?:and|aur)\s+)?(?:the\s+)?(?:pin\s*-?\s*code|pincode|pin|zip\s*code|zip|postal\s*code|post\s*code)"
    r"\s*(?:number\s*|no\.?\s*)?(?:is\s*|hai\s*|:\s*|-\s*|=\s*)?(?P<pin>\d{3}\s?\d{1,4})(?!\d)",
    DL + r"(?:पिन\s*कोड|पिनकोड|पिन)\s*(?:नंबर\s*)?(?:है\s*|:\s*|-\s*)?(?P<pin2>\d{3}\s?\d{1,4})(?!\d)",
    TL + r"(?:பின்\s*கோடு|பின்கோடு|அஞ்சல்\s*குறியீடு)\s*(?::\s*|-\s*)?(?P<pin3>\d{3}\s?\d{1,4})(?!\d)",
)
_PIN_BARE = re.compile(r"(?<![\w\-/₹])(?<!rs )(?<!rs\. )(?<!inr )(\d{5,7})(?![\w\-/%])", re.IGNORECASE)
# "560 038" / "Pune 411 045": a pincode typed as 3 + 3 digits (not part of a longer digit run).
_PIN_SPACED = re.compile(r"(?<![\w\-/₹])(?<!\d\s)(\d{3})\s(\d{3})(?!\s?\d)(?![\w\-/%])")

_LM_LEAD = r"^(?:(?:ok|okay|haan|han|yes|and|aur|sorry|actually|so|well|hmm|ji)\s+)*"
_LM_PREFIX = _c(
    _LM_LEAD + r"(?:the\s+)?(?:landmark(?:\s+is|\s+hai)?\s*[:\-]?|near(?:\s+to|\s+by)?|nearby|nr\.?|"
    r"opposite(?:\s+to|\s+of)?|opp\.?|behind|next\s+to|beside|besides|close\s+to|in\s+front\s+of|"
    r"infront\s+of)\s+(?:the\s+)?(?P<lm>.+)$",
    r"^(?:लैंडमार्क|लैण्डमार्क|landmark)\s*(?:है|hai)?\s*[:\-]?\s*(?P<lm_hi>.+)$",
    r"^(?:नज़दीक|नजदीक|पास\s+में|सामने|पीछे)\s*[:\-]?\s+(?P<lm_hi2>.+)$",
    r"^(?:லேண்ட்மார்க்|லேண்ட்மார்க்)\s*[:\-]?\s*(?P<lm_ta>.+)$",
)
_LM_SUFFIX = _c(
    r"^(?P<lm>.+?)\s+(?:ke|kay|ki)\s+(?:(?:theek|thik|bilkul|ekdum|just)\s+)?(?:paas|pas|pass|saamne|samne|peeche|"
    r"piche|bagal\s+(?:mein|me)|nazdeek|najdeek|opposite)(?:\s+(?:hai|h|wala|wali|mein|me))?$",
    r"^(?P<lm2>.+?)\s*के\s+(?:(?:ठीक|बिल्कुल|बिलकुल|एकदम)\s+)?(?:पास|सामने|पीछे|नज़दीक|नजदीक|बगल\s+में)"
    r"(?:\s+(?:है|वाला|वाली|में))?$",
    r"^(?P<lm3>.+?)\s*(?:அருகில்|அருகே|அருகாமையில்|பக்கத்தில்|பக்கத்துல|பக்கம்|கிட்ட|கிட்டே|எதிரில்|எதிரே|"
    r"எதிர்ல|எதிர்புறம்|பின்னால்|பின்புறம்|பின்னாடி)$",
    r"^(?P<lm4>.+?)\s+(?:pakkathula|pakkathil|pakkathile|pakkam|kitta|kitte|ethirla|edhirla|ethire|edhire|"
    r"pinnadi|pinnala|arugil|aruge|arugile)$",
    _LM_LEAD + r"(?:there\s+is\s+|there'?s\s+|we\s+have\s+|its\s+|it'?s\s+)?(?:a\s+|an\s+|the\s+)?(?P<lm5>.+?)\s+"
    r"(?:is\s+)?(?:nearby|near\s+by|close\s+by|next\s+door)$",
)
_LM_INLINE = _c(
    r"^(?P<addr>.*?\S)\s+(?:(?:and|aur)\s+)?(?:landmark(?:\s+is|\s+hai)?\s*[:\-]?|near|opposite|opp\.?|"
    r"behind|next\s+to|beside|close\s+to|in\s+front\s+of)\s+(?P<lm>.+)$",
    r"^(?P<addr2>.*?\S)\s+(?:लैंडमार्क|लैण्डमार्क)\s*(?:है)?\s*[:\-]?\s*(?P<lm2>.+)$",
    r"^(?P<addr3>.*?\S)\s+(?:லேண்ட்மார்க்)\s*[:\-]?\s*(?P<lm3>.+)$",
)

# "There is no landmark" / "pata nahi" / "இல்லை": the customer has no landmark to give; not a landmark.
_NO_LANDMARK = _c(
    r"^(?:no|none|nothing|nope|na|nil)\b|\b(?:no\s+landmark|not\s+any|nothing|don'?t\s+know|dont\s+know|"
    r"do\s+not\s+know|not\s+sure|no\s+idea|nahi|nahin|nhi|illa|illai|theriyadhu|theriyathu)\b",
    DL + r"(?:नहीं|पता\s+नहीं)" + DR, TL + r"(?:இல்லை|தெரியாது)",
)

_ADDRESS_WORDS = _c(
    r"\b(?:flat|house|h\.?\s?no|hno|plot|door|shop|room|apt|apartments?|appt|block|building|bldg|tower|"
    r"wing|floor|flr|villa|bungalow|society|soc|complex|residency|enclave|heights|sector|sec|phase|road|"
    r"rd|street|st|lane|gali|galli|marg|path|cross|layout|nagar|colony|vihar|puram|extension|extn|"
    r"chowk|market|bazaa?r|mohalla|village|gaon|stage|park|gardens?|estate|quarters?|qtr|mansion|"
    r"chawl|basti|nivas|niwas|bhavan|bhawan|sadan|kunj|avenue|ave|main\s+road)\b",
    DL + r"(?:फ्लैट|फ़्लैट|मकान|प्लॉट|गली|सेक्टर|नगर|कॉलोनी|रोड|मार्ग|मोहल्ला|गाँव|गांव|अपार्टमेंट)",
    TL + r"(?:வீடு|வீட்டு|தெரு|நகர்|சாலை|காலனி|எண்|அடுக்குமாடி|குடியிருப்பு|ரோடு)",
)
_ADDRESS_TALK = _c(
    r"\b(?:address|addr|adress|addres|location|house\s*(?:no|number)|flat\s*(?:no|number)|"
    r"ghar\s+ka\s+(?:number|no|pata|address))\b",
    DL + r"पता" + DR, TL + r"முகவரி",
)
_CHATTER = _c(
    r"\b(?:wrong|incorrect|incomplete|missing|galat|glt|mistake|not\s+correct|change|update|correction|"
    r"sorry|maaf|moved|shifted|relocated|moving|shifting|relocating)\b",
    DL + r"(?:गलत|ग़लत|अधूरा|माफ़|माफ)", TL + r"(?:தவறு|தப்பு|சரியில்லை|மன்னிக்க)",
)
_UNIT_START = (r"(?:flat|house|h\.?\s*no|plot|door|shop|villa|room|apt|qtr|quarter|#|no\.|[A-Za-z]?-?\d|"
               r"फ्लैट|फ़्लैट|मकान|प्लॉट|घर|வீட்டு|வீடு|கதவு|டோர்|ஃப்ளாட்|பிளாட்)")
_LEAD_CUT = _c(
    r"^(?P<pre>.*?(?:\b(?:is|at|to|hai)\b|:|\s[-–]\s|है))\s*(?=" + _UNIT_START + r")",
)
_LEAD_INS = [
    _c(r"^(?:it\s+is|it'?s|this\s+is|here\s+it\s+is|here\s+is|that\s+is)\s+"),
    _c(r"^(?:(?:my|the|our|new|correct|full|complete|right|updated|proper|exact|actual|delivery)\s+)*"
       r"(?:address|addr|pata)\b(?:\s+(?:is|hai|will\s+be))?\s*[:\-]?\s*"),
    _c(r"^(?:mera|meraa|sahi|naya|nayaa|poora|pura)\s+(?:address|pata)\b(?:\s+(?:hai|ye\s+hai|yeh\s+hai))?"
       r"\s*[:\-]?\s*"),
    _c(r"^(?:please\s+|pls\s+|kindly\s+)?(?:deliver|send|bring|ship)\s+(?:it\s+|the\s+\w+\s+)?(?:to|at)\s+"),
    _c(r"^(?:मेरा\s+|सही\s+|नया\s+|पूरा\s+)?पता\s*(?:है|यह\s+है|ये\s+है)?\s*[:\-]?\s*"),
    _c(r"^(?:என்\s+|சரியான\s+|புதிய\s+|முழு\s+)?முகவரி\s*[:\-]?\s*"),
]
_TRAIL_WORDS = _c(r"\s+(?:please|pls|plz|thanks|thank\s+you|ji|hai|h|है|bhaiya|sir)$")
_TRAIL_PUNCT = re.compile(r"[\s.!?।,;:\-–]+$")
_LEAD_PUNCT = re.compile(r"^[\s.!?।,;:\-–]+")
_ABBREV_END = _c(r"\b(?:no|nr|opp|st|rd|apt|bldg|flr|h\.no|hno|sec|ph|dr|mr|mrs|ms)\.$", r"(?:^|\s)(?:नं|न)\.$",
                 # initials: "J.P. Nagar", "ஜே.பி. நகர்", "जे.पी. नगर"
                 r"(?:^|\s)(?:[a-z]\.){2,}$", r"(?:^|\s)(?:[஀-௿]{1,3}\.){2,}$", r"(?:^|\s)(?:[ऀ-ॿ]{1,3}\.){2,}$")
_FILLER_WORD = (r"(?:sorry|ok|okay|hi|hello|haan|ha|ji|yes|please|pls|sir|madam|bhaiya|bhai|thanks|"
                r"thank\s+you|hai|h|no|nope|nah|nahi|nahin|nhi|actually|wait|है|जी|नहीं|धन्यवाद|நன்றி|இல்லை)")
_FILLER_CLAUSE = _c(rf"^{_FILLER_WORD}(?:\s+{_FILLER_WORD})*$")
# The city travels in its own field, so a city name (or its shorthand: "blr", "Bombay", "dilli") is not part of
# line1. Canonical name -> what customers type for it.
_CITY_NAMES: dict[str, str] = {
    "Bengaluru": "blr bglr blore bangalore bengaluru bengalooru banglore bangaluru bengalore बेंगलुरु बेंगलूरु "
                 "बैंगलोर बंगलौर பெங்களூரு பெங்களூர்",
    "Mumbai": "mum mumbai bombay bom bambai मुंबई बंबई மும்பை",
    "Navi Mumbai": "navi_mumbai", "Thane": "thane ठाणे",
    "Delhi": "del delhi dilli new_delhi दिल्ली नई_दिल्ली டெல்லி",
    "Noida": "noida नोएडा", "Greater Noida": "greater_noida",
    "Gurugram": "ggn gurgaon gurugram गुड़गांव गुड़गाँव गुरुग्राम",
    "Faridabad": "faridabad", "Ghaziabad": "ghaziabad",
    "Hyderabad": "hyd hyderabad hyderbad हैदराबाद ஹைதராபாத்", "Secunderabad": "secunderabad",
    "Chennai": "chn chennai madras चेन्नई சென்னை",
    "Pune": "pune poona पुणे புனே",
    "Kolkata": "kol kolkata cal calcutta कोलकाता கொல்கத்தா",
    "Ahmedabad": "ahmedabad amdavad", "Jaipur": "jaipur जयपुर", "Lucknow": "lucknow लखनऊ", "Kanpur": "kanpur",
    "Patna": "patna पटना", "Indore": "indore இந்தூர்", "Bhopal": "bhopal", "Nagpur": "nagpur", "Surat": "surat",
    "Vadodara": "vadodara baroda", "Chandigarh": "chandigarh", "Kochi": "kochi cochin",
    "Coimbatore": "coimbatore kovai கோயம்புத்தூர் கோவை", "Madurai": "madurai மதுரை",
    "Tiruchirappalli": "trichy tiruchirappalli திருச்சி", "Salem": "salem சேலம்", "Mysuru": "mysore mysuru",
    "Visakhapatnam": "visakhapatnam vizag", "Bhubaneswar": "bhubaneswar",
}
_CITY_OF: dict[str, str] = {
    unicodedata.normalize("NFC", alias.replace("_", " ")): canonical
    for canonical, aliases in _CITY_NAMES.items() for alias in aliases.split()
}
# States and the country after the city ("Bengaluru, Karnataka") are dropped from line1 too.
_REGION_CLAUSE = _c(r"^(?:karnataka|maharashtra|tamil\s*nadu|telangana|haryana|uttar\s+pradesh|west\s+bengal|gujarat|"
                    r"rajasthan|kerala|delhi\s+ncr|ncr|india|कर्नाटक|महाराष्ट्र|तमिलनाडु|தமிழ்நாடு)$")
# Only unmistakable names are cut off the end of a clause ("7th cross rd hoodi blr"); short ones such as
# "del" or "cal" count only as a clause of their own.
_TRAILING_CITY = _c(
    r"^(?P<rest>.*\S)\s+(?P<city>blr|bglr|blore|bangalore|bengaluru|banglore|hyd|hyderabad|ggn|gurgaon|gurugram|"
    r"pune|mumbai|navi\s+mumbai|chennai|kolkata|noida|greater\s+noida|new\s+delhi|delhi)(?:\s+city)?$"
)
# "kal sham, 7th cross rd hoodi, blr ye address pe": words pointing at the address are not part of it
# ("ye address pe", "is pate par", "to this address", "deliver here", "इस पते पर", "இந்த முகவரிக்கு").
_ADDRESS_DEIXIS = _c(
    r"\b(?:(?:please|pls|plz|kindly)\s+)?(?:(?:deliver|send|bring|ship)\s+(?:it\s+|the\s+(?:parcel|order|package)\s+)?)?"
    rf"(?:to|at|on)\s+(?:this|that|the\s+(?:following|below|above))\s+{_ADDR_N}\b(?:\s+(?:please|pls|plz|instead))?",
    rf"\b(?:this|that)\s+(?:is\s+)?(?:(?:the|my|our)\s+)?(?:new\s+|correct\s+|delivery\s+)?{_ADDR_N}\b",
    r"\b(?:deliver|send|bring)\s+(?:it\s+)?here\b",
    r"\b(?:ye|yeh|is|iss|isi|issi|es|ess)\s+(?:wal[aei]\s+|val[aei]\s+)?(?:address|addr|adress|addres|pate|pte|pata|"
    r"pta|patte|jagah|location)\b(?:\s+(?:pe|par|pr|p|me|mein|mai|main|ko|tak))?(?:\s+(?:hi\s+)?(?:bhej\w*|"
    r"deliver(?:\s+kar\w*)?|de\s+(?:do|dena|dijiye)|la\s+(?:do|dena)|aana|aao|aaiye|aa\s+jao|chahiye))?",
    DL + r"(?:इस|यह|ये|इसी)\s+(?:पते|पता|एड्रेस|ऐड्रेस|जगह)\s*(?:पर|पे|में|को)?(?:\s+(?:भेज\S*|डिलीवर\S*|लाना|आना|आइए))?",
    TL + r"(?:இந்த|இந்தா)\s*(?:முகவரி|அட்ரஸ்|அட்ரெஸ்)\S*(?:\s+(?:அனுப்பு\S*|கொண்டு\s+வா\S*))?",
)


def canonical_city(name: str | None) -> str | None:
    """"blr" / "Bangalore" / "बेंगलुरु" -> "Bengaluru"; an unknown name comes back tidied; None for blank."""
    if not name or not name.strip():
        return None
    key = unicodedata.normalize("NFC", " ".join(_strip_punct(name).split()))
    key = re.sub(r"\s+city$", "", key)
    return _CITY_OF.get(key) or name.strip()


def _city_clause(clause: str) -> str | None:
    """The canonical city if the clause is only a city ("blr", "Bangalore city"), "" for a state, else None."""
    key = unicodedata.normalize("NFC", " ".join(_strip_punct(clause).split()))
    key = re.sub(r"\s+city$", "", key)
    if key in _CITY_OF:
        return _CITY_OF[key]
    return "" if _REGION_CLAUSE.match(key) else None


# A house/flat/door number: a number that is not an ordinal ("7th cross", "2nd floor", "4வது தெரு") or the
# number of a street, sector, floor or lane ("Sector 15", "Lane 3", "Road No. 12", "गली 4").
_ORDINAL_AFTER = re.compile(r"(?:st|nd|rd|th)\b|\s*(?:वीं|वां|वा)|\s*(?:வது|ஆவது|ஆம்)", re.IGNORECASE)
_STREET_NUMBER_BEFORE = re.compile(
    r"(?:\b(?:sector|sec|phase|ph|stage|lane|ln|road|rd|street|st|cross|main|gali|galli|floor|flr|ward|zone|km)"
    r"\.?|गली|सेक्टर|फेज़|फेज|மாடி|தெரு|சாலை)\s*(?:no\.?|number|num|#|नंबर|नं\.?|எண்)?\s*[-:.#]?\s*$",
    re.IGNORECASE,
)
_UNIT_WORD = (r"(?:house|h\.?\s?no|hno|flat|door|plot|villa|room|shop|apt|apartment|qtr|quarter|bungalow|no|"
              r"मकान|फ्लैट|फ़्लैट|प्लॉट|घर|வீடு|வீட்டு|கதவு|ஃப்ளாட்|பிளாட்)")
_UNIT_LEAD = re.compile(rf"(?:\b|^){_UNIT_WORD}\.?\s*(?:no\.?|number|num|nr|#|नंबर|नं\.?|எண்)?\s*[-:.#]?\s*"
                        r"(?:[A-Za-z]{1,2}\s?[-/]?\s?)?$|#\s*$|\b[A-Za-z]{1,2}\s?[-/]?\s?$", re.IGNORECASE)
_UNIT_TAIL = re.compile(r"(?:\s?[-/]\s?[A-Za-z]?\d+[A-Za-z]?)*(?:[A-Za-z](?![A-Za-z]))?")
_UNIT_ONLY_FILLER = re.compile(r"^(?:(?:it\s+is|it'?s|is|my|the|its|hai|h)\s+)*|(?:\s+(?:hai|h|he|is|please|pls))+$",
                               re.IGNORECASE)


def house_number_span(text: str | None) -> tuple[int, int] | None:
    """Span of the house/flat/door number in an address line (with its "Flat"/"House no" word), else None.

    "house no 42, 7th cross rd" -> the span of "house no 42"; "7th cross rd, Hoodi" -> None.
    """
    if not text:
        return None
    for m in re.finditer(r"(?<!\d)\d+(?!\d)", text):
        start, end = m.span()
        if _ORDINAL_AFTER.match(text, end) or _STREET_NUMBER_BEFORE.search(text[:start]):
            continue
        lead = _UNIT_LEAD.search(text[:start])
        if lead is not None:
            start = lead.start()
        tail = _UNIT_TAIL.match(text, end)
        return start, (tail.end() if tail else end)
    return None


def has_house_number(text: str | None) -> bool:
    """True if the address line carries a house/flat/door number (see `house_number_span`)."""
    return house_number_span(text) is not None


def is_unit_only(text: str | None) -> bool:
    """True if the line is only a house/flat number ("house no 42", "Flat 9", "B-404", "42")."""
    if not text:
        return False
    core = _UNIT_ONLY_FILLER.sub("", text.strip(" .,;:-")).strip(" .,;:-")
    span = house_number_span(core)
    return span is not None and span == (0, len(core))
# Prose around an address ("The guy said he could not find it but ..."): long, digit-free, verb-heavy.
_PROSE = _c(r"\b(?:said|could|couldn'?t|would|was|were|been|waiting|frustrat\w*|courier|guy|delivery\s+boy|"
            r"called|told|tried|because|but|since|really|week|days?|please\s+make\s+sure)\b")


def _clean(fragment: str) -> str:
    fragment = _LEAD_PUNCT.sub("", fragment)
    for _ in range(3):
        before = fragment
        fragment = _TRAIL_PUNCT.sub("", fragment)
        fragment = _TRAIL_WORDS.sub("", fragment)
        if fragment == before:
            break
    return fragment.strip()


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|(?<=।)\s*|\n+", text)
    merged: list[str] = []
    for part in parts:
        if merged and _ABBREV_END.search(merged[-1]):
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    return [p for p in (s.strip() for s in merged) if p]


def _extract_pincode(text: str) -> tuple[str | None, str]:
    """Return (pincode as typed, spaces removed; text with the pincode phrase removed)."""
    m = _PIN_KEYWORD.search(text)
    if m:
        pin = next(g for g in (m.group("pin"), m.group("pin2"), m.group("pin3")) if g)
        return pin.replace(" ", ""), f"{text[:m.start()]}, {text[m.end():]}"
    bare = list(_PIN_BARE.finditer(text))
    if bare:
        last = bare[-1]
        return last.group(1), f"{text[:last.start()]} {text[last.end():]}"
    spaced = list(_PIN_SPACED.finditer(text))
    if spaced:
        last = spaced[-1]
        return last.group(1) + last.group(2), f"{text[:last.start()]} {text[last.end():]}"
    return None, text


def _split_unpunctuated(text: str) -> tuple[str | None, str]:
    """Split a clause typed without commas: "मकान नंबर 45 शिवाजी नगर हनुमान मंदिर" -> (line, landmark).

    Without commas the landmark is what follows the last street word or house number.
    """
    cut = 0
    for m in _ADDRESS_WORDS.finditer(text):
        cut = max(cut, m.end())
    for m in re.finditer(r"\d+\S*", text):
        cut = max(cut, m.end())
    if cut == 0 or cut >= len(text.rstrip()):
        return None, text
    head, tail = text[:cut].strip(), text[cut:].strip()
    if not tail or not re.search(r"\d", head):
        return None, text
    return head, tail


def _match_landmark(clause: str) -> tuple[str | None, str | None]:
    """Return (landmark, leftover address text) if the clause names a landmark."""
    m = _LM_PREFIX.match(clause)
    if m:
        lm = next(g for g in (m.group("lm"), m.group("lm_hi"), m.group("lm_hi2"), m.group("lm_ta")) if g)
        return _clean(lm), None
    m = _LM_SUFFIX.match(clause)
    if m:
        lm = next(g for g in (m.group("lm"), m.group("lm2"), m.group("lm3"), m.group("lm4"), m.group("lm5")) if g)
        address, lm = _split_unpunctuated(_clean(lm))
        return _clean(lm), (_clean(address) if address else None)
    m = _LM_INLINE.match(clause)
    if m:
        addr = next(g for g in (m.group("addr"), m.group("addr2"), m.group("addr3")) if g)
        lm = next(g for g in (m.group("lm"), m.group("lm2"), m.group("lm3")) if g)
        return _clean(lm), _clean(addr)
    return None, None
def _strip_lead_in(clause: str) -> str:
    m = _LEAD_CUT.match(clause)
    if m and not re.search(r"\d", m.group("pre")) and len(m.group("pre").split()) <= 8:
        clause = clause[m.end():]
    for _ in range(3):
        before = clause
        for rx in _LEAD_INS:
            clause = rx.sub("", clause, count=1)
        if clause == before:
            break
    return clause.strip()


def _is_noise_clause(clause: str) -> bool:
    """A clause with no digits that is chatter, filler, or date/slot talk."""
    if re.search(r"\d", clause):
        return False
    if _CHATTER.search(clause) or _FILLER_CLAUSE.match(clause):
        return True
    # "address badal do, flat 701" / "naya address chahiye, ..." / "முகவரி மாற்றணும், ...": the request is not a piece.
    if any(rx.search(clause) for rx in (_ADDRESS_CHANGE, _ADDRESS_NEW, _ADDRESS_MOVE, _ADDRESS_WRONG)):
        return True
    return bool(_last_value(clause, _DAY_TABLE) is not None or _last_value(clause, _SLOT_TABLE) is not None)


_TIME_LINK = _c(r"^(?:ko|ke|me|mein|at|on|by|in\s+the|के|को|में)\b\s*", r"\s*\b(?:ko|ke|at|on|by|के|को)$")


def _trim_time_words(clause: str) -> str:
    """Day and slot words typed into the address without a comma: "kal sham 7th cross rd" -> "7th cross rd"."""
    original = clause
    for _ in range(4):
        spans = sorted(m.span() for _, rx in (*_DAY_TABLE, *_WEEKDAY_TABLE, *_SLOT_TABLE) for m in rx.finditer(clause))
        cut = None
        for start, end in spans:
            if not clause[:start].strip():
                cut = _TIME_LINK.sub("", clause[end:].lstrip(" ,"), count=1)
                break
            if not _TIME_LINK.sub("", clause[end:].strip(" ,.!"), count=1).strip(" ,.!"):
                cut = _TIME_LINK.sub("", clause[:start].rstrip(" ,"), count=1)
                break
        if cut is None or cut == clause:
            break
        clause = cut.strip()
    if clause != original and not (re.search(r"\d", clause) or _ADDRESS_WORDS.search(clause)):
        return original
    return clause


def _is_address_sentence(clauses: list[str]) -> bool:
    joined = ", ".join(clauses)
    if re.search(r"\d", joined):
        return True
    return bool(_ADDRESS_WORDS.search(joined)) and not _CHATTER.search(joined)


@dataclass
class _Address:
    line1: str | None
    landmark: str | None
    pincode: str | None
    talk: bool          # the customer talked about the address
    city: str | None = None


def _split_city(parts: list[str]) -> tuple[list[str], str | None]:
    """Take the city (and state) out of the address clauses: "7th cross rd hoodi", "blr" -> city Bengaluru."""
    city: str | None = None
    kept: list[str] = []
    for part in parts:
        found = _city_clause(part)
        if found is None:
            kept.append(part)
        elif found:
            city = found
    if kept:
        m = _TRAILING_CITY.match(kept[-1])
        if m and (re.search(r"\d", m.group("rest")) or _ADDRESS_WORDS.search(m.group("rest"))):
            kept[-1] = _clean(m.group("rest"))
            city = canonical_city(m.group("city"))
    return kept, city


# City shorthand too short to trust inside a lead-in ("my mum's address: ..." is not Mumbai).
_LEAD_CITY_SKIP = frozenset({"mum", "bom", "del", "cal", "kol", "chn"})


def _lead_in_city(clause: str, stripped: str) -> str | None:
    """A city named in the words cut off before the address: "mumbai ka address: flat 12" -> "Mumbai"."""
    at = clause.rfind(stripped) if stripped else len(clause)
    words = _strip_punct(clause[:max(at, 0)]).split()
    for size in (2, 1):
        for i in range(len(words) - size + 1):
            key = unicodedata.normalize("NFC", " ".join(words[i:i + size]))
            if key in _CITY_OF and key not in _LEAD_CITY_SKIP:
                return _CITY_OF[key]
    return None


def _extract_address(text: str) -> _Address:
    talk = bool(_ADDRESS_TALK.search(text) or _ADDRESS_DEIXIS.search(text))
    text = _ADDRESS_DEIXIS.sub(", ", text)
    pincode, rest = _extract_pincode(text)
    landmark: str | None = None
    lead_city: str | None = None
    sentences: list[list[str]] = []
    for sentence in _sentences(rest):
        clauses: list[str] = []
        for raw in re.split(r"\s*[,;]\s*", sentence):
            clause = _clean(raw)
            if not clause:
                continue
            lm, leftover = _match_landmark(clause)
            if lm:
                landmark = landmark or lm
                if leftover:
                    clauses.append(leftover)
                continue
            clauses.append(clause)
        while clauses and _is_noise_clause(clauses[0]):
            clauses.pop(0)
        while clauses and _is_noise_clause(clauses[-1]):
            clauses.pop()
        if clauses:
            clauses[0] = _trim_time_words(clauses[0])
            clauses[-1] = _trim_time_words(clauses[-1])
        if not clauses or not _is_address_sentence(clauses):
            continue
        first = clauses[0]
        clauses[0] = _strip_lead_in(first)
        lead_city = lead_city or _lead_in_city(first, clauses[0])
        sentences.append([c for c in (_clean(c) for c in clauses) if c])
    if any(_strong_address(", ".join(s)) for s in sentences):
        # A real address is present: drop the story around it ("The guy said he could not find it but ...").
        sentences = [s for s in sentences if re.search(r"\d", ", ".join(s))
                     or not (_PROSE.search(", ".join(s)) or len(", ".join(s).split()) > 6)]
    line_parts, city = _split_city([c for s in sentences for c in s])
    line1 = ", ".join(p for p in line_parts if p) or None
    return _Address(line1=line1, landmark=landmark or None, pincode=pincode, talk=talk,
                    city=city or (lead_city if line1 else None))


def _strong_address(line1: str | None) -> bool:
    return bool(line1 and re.search(r"\d", line1) and _ADDRESS_WORDS.search(line1))


# ---------------------------------------------------------------------------
# parse()
# ---------------------------------------------------------------------------

_ADDRESS_EXPECTING = {"line1", "address", "landmark", "pincode"}
_INTENT_LEXICONS = (_ABUSE_SEVERE, _ABUSE_STRONG, _ABUSE_SOFT, _DISCOUNT, _HUMAN, _RTO_STRONG, _RTO_WEAK,
                    _PREPAID, _WANT_DELIVERY, _OFF_TOPIC, _ALREADY_PAID, _ADDRESS_CHANGE, _ADDRESS_NEW,
                    _ADDRESS_MOVE, _ADDRESS_WRONG)
# A delivery request made after a refusal in the same message ("I didn't order this... deliver tomorrow").
_DELIVER_VERB = _c(r"\b(?:deliver\w*|send\s+it|bring\s+it|come|aao|aana|aa\s+jao|bhej\w*|vaanga|anupp\w*)\b",
                   DL + r"(?:भेज|आ\s+जा|आना|दे\s+जा)", TL + r"(?:அனுப்பு|வாங்க|கொண்டு\s+வா)")
_ORDER_WORD = _c(r"\border", DL + r"(?:ऑर्डर|आर्डर)", TL + r"ஆர்டர்")
# Yes-words that are unambiguous anywhere in a sentence ("ya" is also Hinglish "or", "right now" is not a yes).
_AFFIRM_ANYWHERE: frozenset[str] = frozenset(unicodedata.normalize("NFC", w) for w in (
    "yes yeah yep yup yess ok okay okk sure correct perfect confirm confirmed haan haanji hanji theek thik sahi "
    "bilkul chalega pakka sari seri aama aamam aamanga saringa"
).split() + ["हाँ", "हां", "हाँजी", "हांजी", "ठीक", "सही", "बिल्कुल", "बिलकुल", "ओके", "चलेगा", "पक्का",
             "ஆம்", "ஆமா", "ஆமாம்", "ஆமாங்க", "சரி", "சரிங்க", "ஓகே", "ஓக்கே"])
# Tokens stripped from the front of a bare answer ("ok there is a petrol pump nearby").
_LEADING_ANSWER_WORDS = _AFFIRM_WORDS | _FILLER_WORDS


@dataclass
class _Fields:
    day_offset: int | None = None
    weekday: int | None = None
    slot: str | None = None
    line1: str | None = None
    landmark: str | None = None
    pincode: str | None = None
    city: str | None = None

    @property
    def has_date(self) -> bool:
        return self.day_offset is not None or self.weekday is not None or self.slot is not None

    @property
    def has_address(self) -> bool:
        return any(v is not None for v in (self.line1, self.landmark, self.pincode))


def _extract_fields(text: str, ctx: ParseContext) -> _Fields:
    address_context = (
        ctx.expecting in _ADDRESS_EXPECTING
        or ctx.pending_intent == "address_update"
        or (ctx.reason_code == "ADDRESS_ISSUE" and ctx.state in ("GREETED", "COLLECTING"))
    )
    day, weekday = _extract_date(text, address_context)
    fields = _Fields(day_offset=day, weekday=weekday, slot=_extract_slot(text))

    # Times and dates are not house numbers: blank them out before reading the address.
    address_text = _CLOCK.sub(" ", text)
    for start, end, _, _ in _date_matches(_strip_greetings(address_text), address_context):
        if re.search(r"\d", address_text[start:end]):
            address_text = address_text[:start] + " " * (end - start) + address_text[end:]
    address = _extract_address(address_text)
    signal = (address.pincode is not None or address.landmark is not None or address.talk
              or address_context or _strong_address(address.line1))
    if signal:
        fields.pincode = address.pincode
        fields.landmark = address.landmark
        fields.line1 = address.line1
        fields.city = address.city
    if fields.line1 and fields.has_date and not (address.pincode or address.landmark or address.talk
                                                 or _strong_address(fields.line1)):
        # "kal 10 baje" in an address context is a time, not a house number.
        fields.line1 = None
    if (ctx.expecting == "landmark" and fields.line1 and not fields.landmark and not fields.pincode
            and not re.search(r"\d", fields.line1)):
        # Asked for a landmark, got a place name ("Big Bazaar"): that is the landmark, not a new street.
        fields.landmark, fields.line1 = fields.line1, None
    if fields.landmark and _NO_LANDMARK.search(fields.landmark):
        fields.landmark = None
    return fields


def _strip_leading_answer(text: str) -> str:
    """Drop leading yes/filler words: "ok there is a petrol pump nearby" -> "there is a petrol pump nearby"."""
    words = text.split()
    while words and _strip_punct(words[0]) in _LEADING_ANSWER_WORDS:
        words.pop(0)
    return " ".join(words)


def _bare_reply(text: str, ctx: ParseContext, fields: _Fields) -> None:
    """Accept a plain answer to the field the engine asked for (e.g. "SBI ATM" for a landmark)."""
    if fields.has_address or fields.has_date or _pure_yes_no(text):
        return
    if ctx.expecting not in ("landmark", "line1", "address") or _NO_LANDMARK.search(text):
        return
    if _leading_yes_no(text):
        text = _strip_leading_answer(text)
        if not text:
            return
    if text.rstrip().endswith("?") or any(rx.search(text) for rx in _INTENT_LEXICONS):
        return
    cleaned = _strip_lead_in(_clean(text))
    if not cleaned:
        return
    lm, leftover = _match_landmark(cleaned)
    if ctx.expecting == "landmark" and len(cleaned.split()) <= 8:
        if lm and not _NO_LANDMARK.search(lm):
            fields.landmark = lm
            if leftover:
                fields.line1 = leftover
        elif not _NO_LANDMARK.search(cleaned):
            fields.landmark = cleaned
    elif ctx.expecting in ("line1", "address") and len(cleaned.split()) >= 2:
        fields.line1 = cleaned


def _correction_intent(fields: _Fields, ctx: ParseContext) -> str:
    """Intent of a correction made while confirming (the message carries new fields)."""
    if fields.has_address and (not fields.has_date or ctx.pending_intent == "address_update"):
        return "address_update"
    return "reattempt"


def _spans(rx: re.Pattern[str], text: str) -> list[tuple[int, int]]:
    return [m.span() for m in rx.finditer(text)]


def _overlaps(span: tuple[int, int], spans: list[tuple[int, int]]) -> bool:
    return any(span[0] < end and start < span[1] for start, end in spans)


def _refusal_end(low: str) -> int:
    """End of the last refusal ("return it", "I never ordered this") that is still meant, else -1.

    Refusals are dropped when they are negated ("don't return it", "wapas mat bhejo") and,
    for "I didn't order this", when the customer adds that family ordered it.
    """
    negated = _spans(_RTO_NEGATED, low)
    family = bool(_FAMILY_ORDERED.search(low))
    end = -1
    for m in _RTO_STRONG.finditer(low):
        if _overlaps(m.span(), negated) or (family and _ORDER_WORD.search(m.group(0))):
            continue
        end = max(end, m.end())
    return end


def _business_intent(low: str, fields: _Fields, off_topic: bool, keep: bool = False) -> str | None:
    refusal = _refusal_end(low)
    if refusal >= 0:
        later_request = fields.has_date and (_DELIVER_VERB.search(low, refusal) or _WANT_DELIVERY.search(low, refusal))
        if not later_request:
            return "refuse_rto"
    if fields.has_address:
        return "address_update"
    # An address change with no address yet: the engine asks for the new address.
    request = _address_request(low)
    if request in ("change", "new"):
        return "address_update"
    if _PREPAID.search(low):
        return "prepaid"
    if fields.has_date and not (off_topic and fields.slot is None):
        return "reattempt"
    if request in ("move", "wrong"):
        return "address_update"
    # "I don't want to change the address" / "naya address nahi chahiye" keep the address: not a return.
    negated = _spans(_RTO_NEGATED, low) + _spans(_ADDRESS_KEEP, low)
    if any(not _overlaps(m.span(), negated) for m in _RTO_WEAK.finditer(low)):
        return "refuse_rto"
    if keep or _WANT_DELIVERY.search(low):
        return "want_delivery"
    return None


def parse(text: str, ctx: ParseContext) -> Parsed:
    """Parse one customer message. Pure and deterministic; never raises on odd input."""
    norm = _normalize(text)
    language = detect_language(norm, ctx.language_hint)
    if not norm:
        return Parsed("unknown", language, confidence=0.0)
    if is_opt_out(norm):
        return Parsed("opt_out", language)

    low = norm.lower()
    fields = _extract_fields(norm, ctx)
    _bare_reply(norm, ctx, fields)
    actionable = fields.has_address or fields.has_date
    off_topic = bool(_OFF_TOPIC.search(low))
    keep = not fields.has_address and _keeps_address(low)
    business = _business_intent(low, fields, off_topic, keep)

    def result(intent: str, confidence: float, with_fields: bool = True, affirmed: bool = False) -> Parsed:
        if not with_fields:
            return Parsed(intent, language, confidence=confidence)
        return Parsed(intent, language, day_offset=fields.day_offset, weekday=fields.weekday,
                      slot=fields.slot, line1=fields.line1, landmark=fields.landmark,
                      pincode=fields.pincode, confidence=confidence, affirmed=affirmed, city=fields.city,
                      keep_address=keep)

    # Words inside the address the customer just gave are place names, not requests or insults
    # ("near Discount Bazaar", "Chor Bazaar ke paas").
    lexicon_text = low
    for value in (fields.landmark, fields.line1):
        if value:
            lexicon_text = lexicon_text.replace(value.lower(), " ")

    # Profanity always ends the chat; an insult or complaint does only when nothing else was asked.
    if _ABUSE_SEVERE.search(low):
        return result("abuse", 0.95, with_fields=False)
    if (_ABUSE_STRONG.search(lexicon_text) or _ABUSE_SOFT.search(lexicon_text)) and not (actionable or business):
        return result("abuse", 0.95, with_fields=False)
    if _DISCOUNT.search(_DISCOUNT_WITHDRAWN.sub(" ", lexicon_text)):
        # "10% off and come tomorrow evening": the engine refuses the discount, then carries on with
        # the request, so the fields travel with the intent.
        return result("discount_request", 0.9, with_fields=actionable)
    if _ALREADY_PAID.search(low):
        return result("already_paid", 0.85, with_fields=False)
    if _HUMAN.search(low) and not _COURIER_CALL.search(low):
        return result("human_request", 0.9)

    confirming = ctx.state == "CONFIRMING" or ctx.expecting == "confirmation"
    pure = _pure_yes_no(norm)
    leading = _leading_yes_no(norm)
    if confirming:
        pending = {"rto": "refuse_rto"}.get(ctx.pending_intent or "", ctx.pending_intent)
        # "haan bhej do" ("yes, send it") cannot confirm a return: it asks for the parcel.
        agrees = business in (None, pending) or (business == "want_delivery" and pending != "refuse_rto")
        if pure and (pure == "deny" or agrees):
            return result(pure, 1.0)
        tokens = _yes_no_tokens(norm)
        says_yes = leading == "affirm" or any(t in _AFFIRM_ANYWHERE for t in tokens)
        says_no = any(t in _DENY_WORDS for t in tokens)
        # "Haan, aur kal shaam bhej dena" at the address read-back: yes to the address, plus a delivery day
        # (the engine writes the address, then reads the day back on its own).
        adds_day = (pending == "address_update" and business == "reattempt" and fields.has_date
                    and not fields.has_address)
        if says_yes and not says_no and (agrees or adds_day):
            # "Yes, tomorrow evening is perfect": a yes restating the details. With fields it stays a
            # correction (marked affirmed); the engine executes it only if the fields match the read-back.
            if actionable:
                return result(_correction_intent(fields, ctx), 0.9, affirmed=True)
            return result("affirm", 0.85)
        if not actionable and business == pending and business in ("refuse_rto", "prepaid"):
            return result("affirm", 0.8)  # insisting on the request that was read back is a yes
        if actionable:
            return result(_correction_intent(fields, ctx), 0.9)

    if business:
        return result(business, 0.9 if business != "want_delivery" else 0.85)
    if off_topic:
        return result("off_topic", 0.8, with_fields=False)
    if pure:
        return result(pure, 0.8)
    if _GREETING.match(_strip_punct(norm)) or _IDENTITY.search(low):
        return result("greeting", 0.8, with_fields=False)
    if leading:
        return result(leading, 0.7 if confirming else 0.55)
    return result("unknown", 0.3)
