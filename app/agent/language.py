"""Language detection for customer messages (ARCHITECTURE §4.3).

Four reply languages are supported: ``en``, ``hi`` (Devanagari), ``hinglish``
(Hindi written in Roman script) and ``ta`` (Tamil script).

Rules, in order:

1. If the message contains Devanagari or Tamil letters, the dominant non-Latin
   script wins (a Tamil sentence with a Roman address is still ``ta``).
2. Latin text is scored against a Hindi lexicon. One unambiguous Hindi word
   (``haan``, ``kal``, ``chahiye`` ...) makes it ``hinglish``; words that also
   occur in English, place names or too short to be sure of (``do``, ``hai``,
   ``naya`` ...) count only when they outnumber the English function words. Common chat spellings (``krdo``, ``kro``, ``nhi``, ``chaiye``,
   ``kiya`` ...) are cues too; ``h`` counts only beside another cue. In a Hindi
   or Hinglish conversation a tie between weak cues and English words keeps
   Hinglish instead of flipping to English.
3. Short Latin messages without any cue (``ok``, ``STOP``, ``yes``) cannot be
   classified, so the caller's ``fallback`` (usually the conversation's current
   language) is returned, and so is an address typed on its own ("Flat 12, Rose
   Apartments, near City Mall, 411045"). Anything else is ``en``.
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
    krdo krdi krdia krdiya krdena krdijiye krna krni krne krta krti krte krke kro kriye krenge krunga
    krungi krwa krwana krwado krwani krwane karwani karwane karvani kardo kardi kardiya kardena karke karte karta karti karein karunga karungi
    karenge kariye karwa karwana karvana karwado kiya kiye diye hua hui hoga hogi honge hogaya hogya
    gya gyi rha rhi rhe chahta chahti chahte bhejdena bhejdijiye aaega aayenge jayega jaega
    bhi baad sirf apni apne apka apki aapko apko mujhko muje mjhe humko hamko mko mujhse
    badalna badalni badlna badlo badalke badalkar badalwa badalwana badalwado badaldo bdlna bdlni bdlo bdldo
    dusre dusra dusri doosre doosra doosri glt kyaa kese kaisi achcha shayad nahiiin bataiye bataye
    batana btao batado phle kahaan kidhar samjha samjhe smjh
    """.split()
)

# Words that are Hindi but collide with English or are too short to trust alone.
_WEAK_HINDI: frozenset[str] = frozenset(
    """
    hai hain ho do de ke ka ki ko se pe par mat na ji ha kar ek log tha thi main band
    hun ab bas re yaar yar pass tab kr nai kia diya apna mai gaya gayi gaye sham ye yeh wo woh mere lena jana
    ap hu hue aj kl fir naya nayaa nayi naye purana purani badal badle badli alag vala vali vale pta pte
    """.split()
)

# Too ambiguous to count alone ("h" is an initial or a typo in English); a cue only beside another one.
_SUPPORT_ONLY: frozenset[str] = frozenset({"h"})

# Address words common in English replies. They count as English beside other English words, but
# an address alone ("Flat 12, Rose Apartments, near City Mall") is no sign that the customer switched
# to English, so it keeps the conversation's language.
_ADDRESS_VOCAB: frozenset[str] = frozenset(
    """
    address near road street lane flat house floor landmark pincode pin opposite behind sector apartment
    apartments colony rd st cross nagar layout block stage phase plot tower wing society building marg
    """.split()
)

# A house number written "No 15" / "H.No 77" / "Flat No. 5" at the start of an address.
_HOUSE_NO = re.compile(r"(?:^\s*|\b(?:h|flat|house|door|plot|shop|room|bldg|building)\s*\.?\s*)no\b\.?\s*\d",
                       re.IGNORECASE)

# The name after "near" / "opposite" / "landmark" up to the next comma ("near Art of Living").
_LANDMARK_NAME = re.compile(r"\b(?:near|opp|opposite|behind|landmark)\b\.?\s*[:\-]?[^,\n]*", re.IGNORECASE)
# Small words that belong to a landmark's name ("Art of Living", "Bank of Baroda", "The Forum").
_NAME_JOINERS = re.compile(r"\b(?:of|the|and|a|an|in|on|at)\b", re.IGNORECASE)
# "main" in a Bengaluru address ("9th main", "5th A main", "main road") is the road, not Hindi "main" (I).
_ADDRESS_MAIN = re.compile(r"(?:\b\d+\s*(?:st|nd|rd|th)?|\b[a-z])\s+main\b|\bmain\s+(?:road|rd|street|st)\b",
                           re.IGNORECASE)

# English function words (and the address words above). Weak
# Hindi cues must outnumber these for a message to count as Hinglish.
_ENGLISH_FUNCTION: frozenset[str] = frozenset(
    """
    the a an is are am was were it its i you we my me your to of in on at for please can will
    would could should this that and or but not with from have has had be been what when where
    how why there here them they our us any some deliver delivery come send want tomorrow
    morning evening afternoon today yes no okay
    """.split()
) | _ADDRESS_VOCAB

# Tamil written in Roman script ("Tanglish"). There are no Roman-Tamil templates, so a Tanglish
# message in a Tamil conversation keeps the Tamil-script replies instead of switching to English.
_TANGLISH: frozenset[str] = frozenset(
    """
    naalai nalai naalaikku nalaikku naalaiku nalaiku naliku inniki inniku innaiku innaikku indru
    vaanga vanga venda vendam vendaam venam sari seri saringa aama aamam aamanga illa illai illainga
    saayangalam sayangalam saayandhiram maalai kaalai kaalaila madhiyam mathiyam anuppunga anuppatheenga
    pannunga pannitten panren thiruppi thirupi kovil pakkathula pakkathil kitta theriyadhu theriyathu
    enakku neenga ungalukku romba nandri manikku maathanum maathunga maathu maathi maatha maathiten
    maathiduven maathidunga maathikonga matthanum mathanum maaththunga mathunga maatrunga maatranum veetu
    veedu mugavari thappu thavaru puthu pudhu pannanum panni pannidunga maathitom maathittom maathitten
    """.split()
)

# Roman-script words that can only be Tamil (no English or Hindi reading). One of these switches the
# replies to Tamil from any conversation language: a customer writing "sevvai kaalai anuppunga" in a
# conversation that opened in Hindi or English is a Tamil speaker. Ambiguous words ("sari", "illa",
# "veedu"...) stay in _TANGLISH and only count inside a Tamil conversation.
_STRONG_TANGLISH: frozenset[str] = frozenset(
    """
    naalai nalai naalaikku nalaikku naalaiku nalaiku naliku inniki inniku innaiku innaikku
    vaanga vendam vendaam seri saringa aamanga illainga saayangalam sayangalam saayandhiram
    maalai kaalai kaalaila madhiyam mathiyam anuppunga anuppatheenga pannunga thiruppi thirupi
    pakkathula pakkathil theriyadhu theriyathu enakku neenga ungalukku romba nandri maathanum
    maathunga mugavari thingal thingakizhamai sevvai sevvaai sevvaaikizhamai budhan budhankizhamai
    viyazhan viyazhakizhamai velli vellikizhamai nyayiru nyayitrukizhamai
    """.split()
)

# A Latin message with fewer words than this and no Hindi cue is ambiguous.
_MIN_WORDS_FOR_ENGLISH = 3


def _hindi_score(words: list[str]) -> tuple[int, int, int]:
    """(strong Hindi cues, weak Hindi cues, English function words) in a Latin message."""
    strong = sum(1 for w in words if w in _STRONG_HINDI)
    weak = sum(1 for w in words if w in _WEAK_HINDI)
    if strong or weak:
        weak += sum(1 for w in words if w in _SUPPORT_ONLY)  # "address galat h": "h" counts beside a cue
    english = sum(1 for w in words if w in _ENGLISH_FUNCTION)
    return strong, weak, english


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

    lowered = _ADDRESS_MAIN.sub(lambda m: re.sub("main", "road", m.group(0), flags=re.IGNORECASE), text.lower())
    words = _LATIN_WORD.findall(lowered.replace("'", "").replace("’", ""))
    if not words:
        return fallback
    strong, weak, english = _hindi_score(words)
    tanglish = sum(1 for w in words if w in _STRONG_TANGLISH)
    if tanglish and tanglish >= strong:
        return "ta"  # Tamil typed in Roman script: answer in Tamil (script), whatever language came before
    if strong or weak > english:
        return "hinglish"
    if weak and weak >= english and fallback in ("hi", "hinglish"):
        # A Hindi conversation and a Roman message with as many Hindi cues as English words
        # ("address change kar"): keep answering in Hindi (Roman, as the customer typed).
        return "hinglish"
    if fallback == "ta" and any(w in _TANGLISH for w in words):
        return "ta"  # Tamil typed in Roman script, in a Tamil conversation: keep answering in Tamil
    if len(words) < _MIN_WORDS_FOR_ENGLISH:
        return fallback
    house_no = bool(_HOUSE_NO.search(text))  # "No 15, Gandhi Street": here "no" is part of the address
    has_digit = any(ch.isdigit() for ch in text)
    # With a number in it, a landmark's name ("near Art of Living, 560082") and a block letter ("9th A main")
    # are part of the address, not English words.
    plain = _LANDMARK_NAME.sub(lambda m: _NAME_JOINERS.sub(" ", m.group(0)), lowered) if has_digit else lowered
    plain_words = _LATIN_WORD.findall(plain.replace("'", "").replace("’", ""))

    def address_word(w: str) -> bool:
        return w in _ADDRESS_VOCAB or (house_no and w == "no") or (has_digit and len(w) == 1)

    if not weak and any(address_word(w) for w in words) and all(
            address_word(w) or w not in _ENGLISH_FUNCTION for w in plain_words):
        return fallback  # only an address: the customer answered in place, they did not switch language
    return "en"
