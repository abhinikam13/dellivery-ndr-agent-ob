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
from typing import Callable

from app.agent.language import detect_language

INTENTS: tuple[str, ...] = (
    "opt_out", "abuse", "off_topic", "discount_request", "human_request", "affirm", "deny",
    "reattempt", "address_update", "prepaid", "refuse_rto", "want_delivery", "unknown",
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


def is_opt_out(text: str) -> bool:
    """True when the whole message (punctuation/case ignored) is an opt-out phrase."""
    norm = _strip_punct(_normalize(text))
    if not norm:
        return False
    if norm in _OPT_OUT_PHRASES:
        return True
    words = norm.split()
    return words[0] == "stop" and all(w in _OPT_OUT_TAIL for w in words[1:])


# ---------------------------------------------------------------------------
# Intent lexicons
# ---------------------------------------------------------------------------

_ABUSE_STRONG = _c(
    r"\bidiots?\b", r"\bstupid\b", r"\bmorons?\b", r"\bbastards?\b", r"\bf+u+c+k\w*", r"\bf\*+k\w*", r"\bf\*{2,}",
    r"\bwtf\b", r"\bbull\s?shit\b", r"\bshit\w*", r"\bgo\s+to\s+hell\b", r"\bdamn\s+you\b",
    r"\bshut\s+up\b", r"\bassholes?\b", r"\bdumb\b", r"\bscumbags?\b", r"\bbloody\b",
    r"\bwasting\s+my\s+time\b", r"\bstop\s+(?:irritating|harass\w*|bothering|disturbing)\b",
    r"\bpaa?gal\b", r"\bchutiy\w*", r"\bmadarchod\w*", r"\bbehen?chod\w*", r"\bkamee?n[ae]\w*",
    r"\bharami\w*", r"\bnalaa?yak\b", r"\bullu\b", r"\bgadh[ae]\b", r"\bsaa?l[ae]\b",
    r"\bbakwaa?s\b", r"\bdimaa?g\s+(?:mat|na)\s+kha\w*", r"\bbhaa?d\s+(?:mein|me|main)\s+ja\w*",
    r"\b(?:tang|pareshaa?n)\s+(?:mat|na)\s+kar\w*",
    r"\bbewa?koo?f\s+(?:ho|hai|hain|log|insaan|company|ladka|ladke|aadmi)\b",
    r"\b(?:tum|tu|aap|sab|you|are|bade|bada|ekdum|bilkul)\s+(?:log\s+)?bewa?koo?f\b",
    DL + r"पागल", DL + r"बकवास", DL + r"(?:परेशान|तंग)\s+मत\s+कर", DL + r"बेवकूफ़?", DL + r"बेवक़ूफ़",
    DL + r"मूर्ख", DL + r"नालायक", DL + r"दिमाग\s+मत\s+खा", DL + r"भाड़\s+में\s+जा", DL + r"कमीन",
    DL + r"हरामी", DL + r"उल्लू" + DR,
    TL + r"பயனற்ற", TL + r"தொல்லை", TL + r"முட்டாள்", TL + r"மடைய", TL + r"லூசு", TL + r"போடா",
    TL + r"நாசமா", TL + r"கேவலம", TL + r"தொந்தரவு\s+செய்யா",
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
    r"\bsasta\b", r"\bmuf+a?t\b",
    DL + r"छूट", DL + r"छुट" + DR, DL + r"डिस्काउंट", DL + r"रिफंड", DL + r"पैसे\s+वापस", DL + r"कैशबैक",
    DL + r"मुफ्त", DL + r"मुफ़्त", DL + r"दाम\s+कम", DL + r"ऑफर",
    TL + r"தள்ளுபடி", TL + r"பணம்\s+திரும்ப", TL + r"ரீஃபண்ட்", TL + r"ரீபண்ட்", TL + r"கேஷ்பேக்",
    TL + r"இலவச", TL + r"ஆஃபர்",
)

_HUMAN = _c(
    r"\b(?:talk|speak|connect|chat)\s+(?:me\s+)?(?:to|with)\s+(?:a\s+|an\s+|some\s+|your\s+|the\s+)?"
    r"(?:human|person|agent|executive|someone|somebody|real\s+person|customer\s+care|manager|"
    r"supervisor|representative|team)\b",
    r"\b(?:real\s+person|human\s+(?:agent|being)|customer\s+(?:care|service|support)|call\s+cent(?:er|re))\b",
    r"\bcall\s+me\b", r"\bgive\s+me\s+a\s+call\b", r"\bphone\s+me\b", r"\bring\s+me\b",
    r"\b(?:insaan|insan|aadmi|banda|kisi|agent|executive|manager)\s+se\s+baa?t\b",
    r"\b(?:call|phone)\s+(?:karo|kijiye|kariye|kar\s+do|kar\s+dena)\b",
    DL + r"(?:इंसान|किसी|एजेंट|आदमी|मैनेजर)\s+से\s+बात", DL + r"(?:कॉल|फ़ोन|फोन)\s+(?:करो|कीजिए|करें|कर\s+दो)",
    TL + r"கால்\s+பண்ணு", TL + r"அழைக்கவும்", TL + r"அழையுங்கள்", TL + r"மனிதரிடம்", TL + r"ஏஜென்ட்",
)

_RTO_STRONG = _c(
    r"\b(?:never|not|didn'?t|did\s+not|haven'?t|have\s+not|dint|didnt|nobody)\s+(?:even\s+)?(?:place\s+an?\s+)?order(?:ed)?\b",
    r"\bnot\s+my\s+(?:order|parcel|package)\b",
    r"\breturn\s+(?:it|this|the\s+\w+|back)\b", r"\bsend\s+(?:it\s+|this\s+)?back\b",
    r"\btake\s+(?:it|this)\s+back\b", r"\bRTO\b", r"\breject\s+(?:it|this|the)\b",
    r"\border\s+(?:hi\s+)?(?:nahi|nahin|nhi|nai)\s+(?:kiya|kia|kara|kiyaa)\b",
    r"\b(?:wapas|waapas|vapas|vaapas)\s+(?:le\s+ja\w*|bhej\w*|kar\w*|le\s+lo|lo)\b",
    DL + r"(?:ऑर्डर|आर्डर)\s+(?:ही\s+)?नहीं\s+किया", DL + r"वापस\s+(?:ले\s+जा|भेज|कर|ले\s+लो)",
    TL + r"ஆர்டர்\s+(?:செய்யவில்லை|பண்ணல|போடவில்லை)", TL + r"திருப்பி\s+(?:அனுப்ப|எடு|கொண்டு)",
)
_RTO_WEAK = _c(
    r"\bcancel\w*", r"\b(?:don'?t|do\s+not|dont|no\s+longer|not)\s+(?:want|need)\b", r"\bnot\s+interested\b",
    r"\b(?:nahi|nahin|nhi|nai|mat)\s+(?:chahiye|chaiye|chahie)\b", r"\bnahi\s+(?:lena|lunga|lungi|leni)\b",
    r"\bcancel\s+kar\w*", r"\breturn\s+kar\w*",
    DL + r"नहीं\s+चाहिए", DL + r"नहीं\s+(?:लेना|लूँगा|लूंगा|लूँगी)", DL + r"रद्द", DL + r"कैंसल", DL + r"कैन्सल",
    TL + r"வேண்டாம்", TL + r"ரத்து", TL + r"கேன்சல்",
)

_PREPAID = _c(
    r"\b(?:pay|payment|paying)\s+(?:it\s+|now\s+|the\s+amount\s+)?(?:online|via\s+upi|by\s+upi|through\s+upi|"
    r"with\s+upi|by\s+card|with\s+card|via\s+card|using\s+upi)\b",
    r"\bonline\s+(?:pay\w*|transfer|bhar\w*|kar\w*|de\s+dunga)\b", r"\bupi\b",
    r"\b(?:payment|pay|upi)\s+link\b", r"\bsend\s+(?:me\s+)?(?:a\s+|the\s+)?link\b", r"\blink\s+(?:bhej\w*|send|de|do)\b",
    r"\bpre-?paid\b", r"\bpre-?pay\b", r"\b(?:g\s?pay|google\s+pay|phone\s?pe|paytm|net\s?banking|bhim)\b",
    r"\b(?:debit|credit)\s+card\b", r"\bcard\s+(?:payment|se)\b", r"\bby\s+card\b",
    r"(?<!ordered\s)(?<!order\s)\bonline\b(?!\s+(?:order|shopping))",
    DL + r"ऑनलाइन", DL + r"यूपीआई", DL + r"लिंक\s+भेज", DL + r"प्रीपेड",
    TL + r"ஆன்லைன", TL + r"யுபிஐ", TL + r"லிங்க்",
)

_WANT_DELIVERY = _c(
    r"\b(?:want|need)\s+(?:it|this|the\s+(?:parcel|order|package|delivery|product|item))\b",
    r"\bplease\s+deliver\b", r"\bdeliver\s+(?:it|again)\b", r"\bsend\s+(?:it\s+)?again\b",
    r"\bre-?attempt\b", r"\bre-?deliver\w*", r"\bcome\s+again\b",
    r"\b(?:will|i'?ll)\s+(?:take|accept|receive|collect)\b",
    r"\bchah?iye\b", r"\bchahie\b", r"\bbhej\s+(?:do|dijiye|dena|dijie)\b", r"\ble\s+(?:lunga|lungi|lenge)\b",
    r"\baa\s+(?:jao|jaiye|jaana|jana)\b", r"\bdeliver\s+kar\w*",
    DL + r"चाहिए", DL + r"भेज\s+(?:दीजिए|दीजिये|दो|देना)", DL + r"आ\s+(?:जाइए|जाओ|जाना)", DL + r"ले\s+लूँगा",
    TL + r"வேண்டும்", TL + r"அனுப்புங்கள்", TL + r"வாருங்கள்", TL + r"டெலிவரி\s+செய்",
)

_OFF_TOPIC = _c(
    r"\b(?:cricket|match|score|ipl|football|movie|film|weather|politics|election|joke|horoscope|recipe)s?\b",
    r"\brecommend\w*", r"\bsuggest\s+(?:a|me|some|any)\b", r"\bwho\s+won\b", r"\bkaun\s+jee?t\w*",
    r"\b(?:good|best|accha|acha|achha|badhiya|nice)\s+(?:phone|mobile|laptop|tv|movie|restaurant)\b",
    r"\b(?:phone|mobile|laptop)\s+(?:batao|bataiye|suggest)\b",
    DL + r"मैच", DL + r"क्रिकेट", DL + r"स्कोर", DL + r"कौन\s+जीत", DL + r"मौसम", DL + r"चुटकुल", DL + r"फ़िल्म",
    DL + r"फिल्म",
    TL + r"மேட்ச்", TL + r"கிரிக்கெட்", TL + r"ஜெயித்த", TL + r"வென்ற", TL + r"வானிலை", TL + r"ஸ்கோர்",
    TL + r"சினிமா",
)

_AFFIRM_WORDS: frozenset[str] = frozenset(unicodedata.normalize("NFC", w) for w in (
    "yes yeah yea yep yup ya yah yess yesss correct right ok okay okk okey k kk sure confirm "
    "confirmed done fine perfect absolutely definitely proceed go ahead haan han haa ha haanji "
    "hanji ji jee sahi theek thik bilkul chalega"
).split() + ["हाँ", "हां", "हा", "जी", "सही", "ठीक", "बिल्कुल", "बिलकुल", "ஆம்", "ஆமா", "ஆமாம்", "சரி",
             "ஓகே", "சரியானது"])
_DENY_WORDS: frozenset[str] = frozenset(unicodedata.normalize("NFC", w) for w in (
    "no nope nah nahi nahin nhi nai na not wrong incorrect galat glt"
).split() + ["नहीं", "नही", "ना", "गलत", "ग़लत", "இல்லை", "தவறு", "வேண்டாம்"])
_FILLER_WORDS: frozenset[str] = frozenset(unicodedata.normalize("NFC", w) for w in (
    "is it its thats that this all good great please pls plz sir madam maam mam bhaiya bhai hai "
    "hain he h ho thanks thank you thankyou very much so everything details the are am one "
    "hmm hm"
).split() + ["है", "हैं", "जी", "धन्यवाद", "ஐயா", "நன்றி", "சார்"])


def _yes_no_tokens(text: str) -> list[str]:
    return _strip_punct(text.replace("👍", " ok ")).split()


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
_TOMORROW_EN = r"\b(?:to?m+[ao]r+o?w|tomm?or+ow|tmrw?|tmrow|tmro|2mor+o?w?|tomo)\b"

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
           TL + r"அடுத்த\s+வாரம்")),
    (2, _c(r"\bday\s+after\s+" + _TOMORROW_EN, r"\bday\s+after\b(?!\s+\d)", r"\bovermorrow\b",
           r"\bpar(?:so|son|soon|su|sun|sho|sõ|soo)\b", DL + r"परसों", DL + r"परसो" + DR, DL + r"परसूं",
           TL + r"நாளை\s*மறு\s*நாள்", TL + r"நாளை\s*மறுதினம்")),
    (1, _c(_TOMORROW_EN, r"\bkal\b", r"\bkl\b(?=\s+(?:subah|sham|shaam|dopahar|aana|aao|aa\s+jao|bhej))",
           DL + r"कल" + DR, TL + r"நாளை")),
    (0, _c(r"\btoday'?s?\b", r"\btonight\b", r"\btonite\b", r"\bthis\s+(?:morning|afternoon|evening)\b",
           r"\baa?j\b", DL + r"आज" + DR, TL + r"இன்று", TL + r"இன்னைக்கு", TL + r"இன்றைக்கு",
           TL + r"இன்னிக்கு")),
]

_WEEKDAY_TABLE: list[tuple[Value, re.Pattern[str]]] = [
    (0, _c(r"\bmonday\b", r"\bsom[vw]aa?r\b", DL + r"सोमवार", TL + r"திங்க")),
    (1, _c(r"\btuesday\b", r"\btues?\b", r"\bmangal(?:[vw]aa?r)?\b", DL + r"मंगलवार", TL + r"செவ்வாய்")),
    (2, _c(r"\bwedn?e?s?day\b", r"\bwensday\b", r"\bwed\b", r"\bbudh(?:[vw]aa?r)?\b", DL + r"बुधवार",
           TL + r"புதன்")),
    (3, _c(r"\bthursday\b", r"\bthurs?\b", r"\bthu\b", r"\bguru[vw]aa?r\b", r"\bbrihaspati[vw]aa?r\b",
           r"\bveer[vw]aa?r\b", DL + r"गुरुवार", DL + r"बृहस्पतिवार", DL + r"वीरवार", TL + r"வியாழ")),
    (4, _c(r"\bfriday\b", r"\bfri\b", r"\bshukra(?:[vw]aa?r)?\b", DL + r"शुक्रवार", TL + r"வெள்ளி")),
    (5, _c(r"\bsaturday\b", r"\bshani(?:[vw]aa?r)?\b", DL + r"शनिवार", TL + r"சனி")),
    (6, _c(r"\bsunday\b", r"\bravi[vw]aa?r\b", r"\b(?:it|et)[vw]aa?r\b", DL + r"रविवार", DL + r"इतवार",
           TL + r"ஞாயிற", TL + r"ஞாயிறு")),
]

_SLOT_TABLE: list[tuple[str, re.Pattern[str]]] = [
    ("morning", _c(r"\bbefore\s+(?:noon|lunch)\b")),
    ("evening", _c(r"\bafter\s+(?:office|work)\b", r"\bevening\w*", r"\bevenin\b", r"\bevn?i?n?g\b",
                   r"\beve\b", r"\bevn\b", r"\bnight\b", r"\bnite\b", r"\bto(?:night|nite)\b",
                   r"\bsh(?:aa|a)m\b", r"\bsaanjh\b", r"\braat\b", DL + r"शाम", DL + r"रात" + DR,
                   DL + r"संध्या", TL + r"மாலை", TL + r"சாயங்காலம்", TL + r"இரவு", TL + r"ராத்திரி")),
    ("afternoon", _c(r"\baft(?:er|r)?\s*noo?n\b", r"\bafternoo?n\b", r"\baftn\b", r"\bnoon\b",
                     r"\blunch(?:\s*time)?\b", r"\bmidday\b", r"\bdo?p(?:a|e)?h(?:a|e)?r\b",
                     r"\bdup(?:a|e)h(?:a|e)?r\b", DL + r"दोपहर", TL + r"மதிய", TL + r"மத்தியான",
                     TL + r"பிற்பகல்")),
    ("morning", _c(r"\bmorn(?:ing|in|ng)?\b", r"\bmrn?g\b", r"\bmrning\b", r"\bmng\b",
                   r"\bsub(?:ah|ha|eh|a)\b", r"\bsa[vw]ere?\b", DL + r"सुबह",
                   DL + r"सवेरे", DL + r"प्रातः", TL + r"காலை")),
]

_CLOCK = _c(
    r"\b(?P<prep>after|before|at|around|by|abt|about|post|baad)?\s*(?P<h>\d{1,2})(?:[:.]\d{2})?\s*"
    r"(?P<suf>am|pm|a\.m\.?|p\.m\.?|baje|bje|o'?clock|बजे|மணி)(?![a-z])",
    r"\b(?P<prep2>after|before|at|around|by)\s+(?P<h2>\d{1,2})(?:[:.]\d{2})?\b(?!\s*(?:days?|din|%|\d))",
)

_NEG_AFTER = _c(r"^\s*,?\s*(?:nahi|nahin|nhi|not|mat)\b", r"^\s*,?\s*(?:नहीं|मत)" + DR, r"^\s*,?\s*(?:இல்லை|வேண்டாம்)")
_NEG_BEFORE = _c(r"(?:\bnot|\bno|\bdon'?t|\bdont|\bna)\s+$", DL + r"(?:नहीं|मत)\s+$")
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


def _extract_slot(text: str) -> str | None:
    slot = _last_value(text, _SLOT_TABLE)  # type: ignore[arg-type]
    if slot is not None:
        return str(slot)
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

_LM_PREFIX = _c(
    r"^(?:(?:and|aur)\s+)?(?:the\s+)?(?:landmark(?:\s+is|\s+hai)?\s*[:\-]?|near(?:\s+to|\s+by)?|nearby|nr\.?|"
    r"opposite(?:\s+to|\s+of)?|opp\.?|behind|next\s+to|beside|besides|close\s+to|in\s+front\s+of|"
    r"infront\s+of)\s+(?:the\s+)?(?P<lm>.+)$",
)
_LM_SUFFIX = _c(
    r"^(?P<lm>.+?)\s+(?:ke|kay|ki)\s+(?:paas|pas|pass|saamne|samne|peeche|piche|bagal\s+(?:mein|me)|"
    r"nazdeek|najdeek|opposite)(?:\s+(?:hai|h))?$",
    r"^(?P<lm2>.+?)\s*के\s+(?:पास|सामने|पीछे|नज़दीक|नजदीक|बगल\s+में)(?:\s+है)?$",
    r"^(?P<lm3>.+?)\s*(?:அருகில்|அருகே|பக்கத்தில்|எதிரில்|எதிரே|பின்னால்|பின்புறம்)$",
)
_LM_INLINE = _c(
    r"^(?P<addr>.*?\S)\s+(?:(?:and|aur)\s+)?(?:landmark(?:\s+is|\s+hai)?\s*[:\-]?|near|opposite|opp\.?|"
    r"behind|next\s+to|beside|close\s+to|in\s+front\s+of)\s+(?P<lm>.+)$",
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
    TL + r"(?:வீடு|தெரு|நகர்|சாலை|காலனி|எண்|அடுக்குமாடி|குடியிருப்பு)",
)
_ADDRESS_TALK = _c(
    r"\b(?:address|addr|adress|addres|location|house\s*(?:no|number)|flat\s*(?:no|number)|"
    r"ghar\s+ka\s+(?:number|no|pata|address))\b",
    DL + r"पता" + DR, TL + r"முகவரி",
)
_CHATTER = _c(
    r"\b(?:wrong|incorrect|incomplete|missing|galat|glt|mistake|not\s+correct|change|update|correction|"
    r"sorry|maaf)\b",
    DL + r"(?:गलत|ग़लत|अधूरा|माफ़|माफ)", TL + r"(?:தவறு|தப்பு|சரியில்லை|மன்னிக்க)",
)
_UNIT_START = r"(?:flat|house|h\.?\s*no|plot|door|shop|villa|room|apt|qtr|quarter|#|no\.|[A-Za-z]?-?\d)"
_LEAD_CUT = _c(
    r"^(?P<pre>.*?(?:\b(?:is|at|to|hai)\b|:|\s[-–]\s|है))\s*(?=" + _UNIT_START + r")",
)
_LEAD_INS = [
    _c(r"^(?:it\s+is|its|this\s+is|here\s+it\s+is|here\s+is|that\s+is)\s+"),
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
_ABBREV_END = _c(r"\b(?:no|nr|opp|st|rd|apt|bldg|flr|h\.no|hno|sec|ph|dr|mr|mrs|ms)\.$")
_FILLER_WORD = (r"(?:sorry|ok|okay|hi|hello|haan|ha|ji|yes|please|pls|sir|madam|bhaiya|bhai|thanks|"
                r"thank\s+you|hai|h|है|जी|धन्यवाद|நன்றி)")
_FILLER_CLAUSE = _c(rf"^{_FILLER_WORD}(?:\s+{_FILLER_WORD})*$")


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
    """Return (pincode as typed, text with the pincode phrase removed)."""
    m = _PIN_KEYWORD.search(text)
    if m:
        pin = next(g for g in (m.group("pin"), m.group("pin2"), m.group("pin3")) if g)
        return pin.replace(" ", ""), f"{text[:m.start()]}, {text[m.end():]}"
    bare = list(_PIN_BARE.finditer(text))
    if bare:
        last = bare[-1]
        return last.group(1), f"{text[:last.start()]} {text[last.end():]}"
    return None, text


def _match_landmark(clause: str) -> tuple[str | None, str | None]:
    """Return (landmark, leftover address text) if the clause names a landmark."""
    m = _LM_PREFIX.match(clause)
    if m:
        return _clean(m.group("lm")), None
    m = _LM_SUFFIX.match(clause)
    if m:
        lm = next(g for g in (m.group("lm"), m.group("lm2"), m.group("lm3")) if g)
        return _clean(lm), None
    m = _LM_INLINE.match(clause)
    if m:
        return _clean(m.group("lm")), _clean(m.group("addr"))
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
    return bool(_last_value(clause, _DAY_TABLE) is not None or _last_value(clause, _SLOT_TABLE) is not None)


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


def _extract_address(text: str) -> _Address:
    pincode, rest = _extract_pincode(text)
    landmark: str | None = None
    line_parts: list[str] = []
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
        if not clauses or not _is_address_sentence(clauses):
            continue
        clauses[0] = _strip_lead_in(clauses[0])
        line_parts.extend(c for c in (_clean(c) for c in clauses) if c)
    line1 = ", ".join(line_parts) or None
    return _Address(line1=line1, landmark=landmark or None, pincode=pincode,
                    talk=bool(_ADDRESS_TALK.search(text)))


def _strong_address(line1: str | None) -> bool:
    return bool(line1 and re.search(r"\d", line1) and _ADDRESS_WORDS.search(line1))


# ---------------------------------------------------------------------------
# parse()
# ---------------------------------------------------------------------------

_ADDRESS_EXPECTING = {"line1", "address", "landmark", "pincode"}
_INTENT_LEXICONS = (_ABUSE_STRONG, _ABUSE_SOFT, _DISCOUNT, _HUMAN, _RTO_STRONG, _RTO_WEAK, _PREPAID,
                    _WANT_DELIVERY, _OFF_TOPIC)


@dataclass
class _Fields:
    day_offset: int | None = None
    weekday: int | None = None
    slot: str | None = None
    line1: str | None = None
    landmark: str | None = None
    pincode: str | None = None

    @property
    def has_date(self) -> bool:
        return self.day_offset is not None or self.weekday is not None or self.slot is not None

    @property
    def has_address(self) -> bool:
        return any(v is not None for v in (self.line1, self.landmark, self.pincode))


def _extract_fields(text: str, ctx: ParseContext) -> _Fields:
    day = _last_value(text, _DAY_TABLE)
    weekday = _last_value(text, _WEEKDAY_TABLE)
    fields = _Fields(day_offset=day if isinstance(day, int) else None,
                     weekday=weekday if isinstance(weekday, int) else None,
                     slot=_extract_slot(text))

    address = _extract_address(_CLOCK.sub(" ", text))
    address_context = (
        ctx.expecting in _ADDRESS_EXPECTING
        or ctx.pending_intent == "address_update"
        or (ctx.reason_code == "ADDRESS_ISSUE" and ctx.state in ("GREETED", "COLLECTING"))
    )
    signal = (address.pincode is not None or address.landmark is not None or address.talk
              or address_context or _strong_address(address.line1))
    if signal:
        fields.pincode = address.pincode
        fields.landmark = address.landmark
        fields.line1 = address.line1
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


def _bare_reply(text: str, ctx: ParseContext, fields: _Fields) -> None:
    """Accept a plain answer to the field the engine asked for (e.g. "SBI ATM" for a landmark)."""
    if fields.has_address or fields.has_date or _pure_yes_no(text) or _leading_yes_no(text):
        return
    if text.rstrip().endswith("?") or any(rx.search(text) for rx in _INTENT_LEXICONS):
        return
    cleaned = _strip_lead_in(_clean(text))
    if not cleaned:
        return
    if ctx.expecting == "landmark" and len(cleaned.split()) <= 8:
        if not _NO_LANDMARK.search(cleaned):
            fields.landmark = cleaned
    elif ctx.expecting in ("line1", "address") and len(cleaned.split()) >= 2:
        fields.line1 = cleaned


def _correction_intent(fields: _Fields, ctx: ParseContext) -> str:
    """Intent of a correction made while confirming (the message carries new fields)."""
    if fields.has_address and (not fields.has_date or ctx.pending_intent == "address_update"):
        return "address_update"
    return "reattempt"


def _business_intent(low: str, fields: _Fields, off_topic: bool) -> str | None:
    if _RTO_STRONG.search(low):
        return "refuse_rto"
    if fields.has_address:
        return "address_update"
    if _PREPAID.search(low):
        return "prepaid"
    if fields.has_date and not (off_topic and fields.slot is None):
        return "reattempt"
    if _RTO_WEAK.search(low):
        return "refuse_rto"
    if _WANT_DELIVERY.search(low):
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

    def result(intent: str, confidence: float, with_fields: bool = True) -> Parsed:
        if not with_fields:
            return Parsed(intent, language, confidence=confidence)
        return Parsed(intent, language, day_offset=fields.day_offset, weekday=fields.weekday,
                      slot=fields.slot, line1=fields.line1, landmark=fields.landmark,
                      pincode=fields.pincode, confidence=confidence)

    if _ABUSE_STRONG.search(low) or (_ABUSE_SOFT.search(low) and not actionable):
        return result("abuse", 0.95, with_fields=False)
    if _DISCOUNT.search(low):
        return result("discount_request", 0.9, with_fields=False)
    if _HUMAN.search(low):
        return result("human_request", 0.9)

    confirming = ctx.state == "CONFIRMING" or ctx.expecting == "confirmation"
    pure = _pure_yes_no(norm)
    leading = _leading_yes_no(norm)
    if confirming:
        if pure:
            return result(pure, 1.0)
        if actionable:
            return result(_correction_intent(fields, ctx), 0.9)

    off_topic = bool(_OFF_TOPIC.search(low))
    business = _business_intent(low, fields, off_topic)
    if business:
        if confirming and leading == "affirm" and business == ctx.pending_intent:
            return result("affirm", 0.85)
        return result(business, 0.9 if business != "want_delivery" else 0.85)
    if off_topic:
        return result("off_topic", 0.8, with_fields=False)
    if pure:
        return result(pure, 0.8)
    if leading:
        return result(leading, 0.7 if confirming else 0.55)
    return result("unknown", 0.3)
