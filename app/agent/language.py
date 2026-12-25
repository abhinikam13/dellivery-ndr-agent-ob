"""Language detection for customer messages (ARCHITECTURE §4.3).

Four reply languages are supported: ``en``, ``hi`` (Devanagari), ``hinglish``
(Hindi written in Roman script) and ``ta`` (Tamil script).

Rules, in order:

1. If the message contains Devanagari or Tamil letters, the dominant non-Latin
   script wins (a Tamil sentence with a Roman address is still ``ta``).
2. Latin text is scored against a weighted Hindi lexicon. Unambiguous Hindi
   words (``haan``, ``kal``, ``chahiye`` ...) weigh 2; words that also occur
   in English or are too short to be sure of (``do``, ``hai``, ``main`` ...)
   weigh 1. A score of 2 or more is ``hinglish``; a single weak cue counts
   only when the message carries no English function words.
3. Short Latin messages without any cue (``ok``, ``STOP``, ``yes``) cannot be
   classified, so the caller's ``fallback`` (usually the conversation's current
   language) is returned. Anything longer is ``en``.
"""
from __future__ import annotations

import re

LANGUAGES: tuple[str, ...] = ("en", "hi", "hinglish", "ta")

_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
_TAMIL = re.compile(r"[஀-௿]")
_LATIN_WORD = re.compile(r"[a-z]+")

# Words that only make sense as Hindi; one hit is enough.
_STRONG_HINDI: frozenset[str] = frozenset(
    """
    haan haanji hanji haa haaan nahi nahin nahii nhi kal parso parson parsoon parsun subah subha subeh
    savere sawere shaam dopahar dopehar dupahar dophar dopahr raat bhaiya bhaiyya bhaiyaa bhai didi
    galat chahiye chaiye chahie theek thik sahi hoon karo karna kijiye kijie dijiye dijie dena dedo
    mein paas paisa paise nakad wapas waapas vapas kyun kyon kyu kya mujhe maine humne hamara
    hamari tum tumhe tumhara aap aapka aapki mera meri tera teri abhi aaj ghar accha acha achha
    batao jao jaao aao aaiye aaye bhej bhejo bhejna bhejiye bhejdo lunga lungi lenge dunga dungi
    chhoot chhut bekaar bekar pagal bakwas dimaag dimag khao kaun jeeta jeeti pehle phir toh sakta
    sakti sakte raha rahi rahe wala wali wale bahut kuch koi kab kahan yahan wahan idhar udhar
    lekin magar zaroor jaldi baje bje matlab samajh pata kaha kitna kitne kaise kaisa wahi yahi
    haanji thoda thodi zyada jyada nahiin bilkul shukriya dhanyavaad dhanyawad ruko rukiye milega
    milegi aayega aayegi aaiyega bolo boliye suno suniye chalega chalo kar dena le jao le jaao
    sab hum unko usko isko inko jab
    """.split()
)

# Words that are Hindi but collide with English or are too short to trust alone.
_WEAK_HINDI: frozenset[str] = frozenset(
    """
    hai hain ho do de ke ka ki ko se pe par mat na ji ha kar ek log tha thi main band
    hun ab bas re yaar yar pass tab
    """.split()
)

# English function words (and address words common in English replies). Weak
# Hindi cues must outnumber these for a message to count as Hinglish.
_ENGLISH_FUNCTION: frozenset[str] = frozenset(
    """
    the a an is are am was were it its i you we my me your to of in on at for please can will
    would could should this that and or but not with from have has had be been what when where
    how why there here them they our us any some deliver delivery come send want tomorrow
    morning evening afternoon address today yes no okay near road street lane flat house floor
    landmark pincode pin opposite behind sector apartment apartments colony
    """.split()
)

# Tamil written in Roman script ("Tanglish"). There are no Roman-Tamil templates, so a Tanglish
# message in a Tamil conversation keeps the Tamil-script replies instead of switching to English.
_TANGLISH: frozenset[str] = frozenset(
    """
    naalai nalai naalaikku nalaikku naalaiku nalaiku naliku inniki inniku innaiku innaikku indru
    vaanga vanga venda vendam vendaam venam sari seri saringa aama aamam aamanga illa illai illainga
    saayangalam sayangalam saayandhiram maalai kaalai kaalaila madhiyam mathiyam anuppunga anuppatheenga
    pannunga pannitten panren thiruppi thirupi kovil pakkathula pakkathil kitta theriyadhu theriyathu
    enakku neenga ungalukku romba nandri manikku
    """.split()
)

# A Latin message with fewer words than this and no Hindi cue is ambiguous.
_MIN_WORDS_FOR_ENGLISH = 3


def _is_hinglish(words: list[str]) -> bool:
    if any(w in _STRONG_HINDI for w in words):
        return True
    weak = sum(1 for w in words if w in _WEAK_HINDI)
    english = sum(1 for w in words if w in _ENGLISH_FUNCTION)
    return weak > english


def detect_language(text: str, fallback: str = "en") -> str:
    """Return ``"en"``, ``"hi"``, ``"hinglish"`` or ``"ta"`` for one customer message.

    ``fallback`` is returned when the message gives no usable signal (empty,
    digits only, or a short Latin word such as "ok" / "STOP" / "yes"). An
    unsupported fallback value is treated as ``"en"``.
    """
    if fallback not in LANGUAGES:
        fallback = "en"
    if not text or not text.strip():
        return fallback

    devanagari = len(_DEVANAGARI.findall(text))
    tamil = len(_TAMIL.findall(text))
    if devanagari or tamil:
        return "ta" if tamil > devanagari else "hi"

    words = _LATIN_WORD.findall(text.lower().replace("'", "").replace("’", ""))
    if not words:
        return fallback
    if _is_hinglish(words):
        return "hinglish"
    if fallback == "ta" and any(w in _TANGLISH for w in words):
        return "ta"  # Tamil typed in Roman script, in a Tamil conversation: keep answering in Tamil
    if len(words) < _MIN_WORDS_FOR_ENGLISH:
        return fallback
    return "en"
