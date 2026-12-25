"""Promise guard: the last line of defence against refund/discount/compensation promises (§4.4.1).

Every outbound text goes through `find_promise`: bot messages (rendered from
reviewed templates, so a bad template edit is caught) and messages typed by
desk agents in the ops console (the discovery note's incident: a desk-offered
10% discount the brand billed Dellivery for).

A promise term counts as *negated* only when the negation belongs to it:

* earlier in the same clause ("I can't offer discounts"), or earlier in a
  comma-separated list that the term continues ("can't offer discounts,
  refunds or free delivery");
* right after it in the same clause, as Hindi, Hinglish and Tamil put it
  ("छूट नहीं दे सकते", "discount nahi milega", "தள்ளுபடி தர முடியாது"), or at the
  end of a list it starts ("कोई छूट, रिफंड या मुफ़्त डिलीवरी नहीं दे सकते").

A negation elsewhere in the message ("10% discount, don't worry") does not
count, and a colon or sentence end always separates ("I can't believe it:
full refund approved!").
"""
from __future__ import annotations

import re


class PromiseBlocked(ValueError):
    """An outbound message promises a refund, discount, compensation or similar (never allowed)."""

    def __init__(self, term: str) -> None:
        super().__init__(f"message blocked: it promises something we cannot offer ({term!r}). "
                         "Refunds, discounts, compensation, waivers and guarantees are never offered.")
        self.term = term


_PROMISE_RE = re.compile(
    r"refund\w*|discount\w*|cash\s?-?backs?|money\s+back|compensat\w*|waive\w*|waiver|guarantee\w*"
    r"|free\s+(?:delivery|shipping|gift|product|item|of\s+(?:cost|charge))|for\s+free"
    r"|\d+\s*%|%\s*off|(?:rs\.?|inr|₹)\s*\d+\s*off"
    r"|(?:paise|paisa|rupaye|rupees?|amount|money)\s+(?:\w+\s+)?wapas|\bchhoot\b|\bchhut\b|\bmuft\b"
    r"|\bmuaavz[ae]\b|\bmuawz[ae]\b"
    r"|रिफंड|रिफ़ंड|छूट|डिस्काउंट|कैशबैक|मुफ़्त|मुफ्त|(?:पैसे|पैसा|रुपये|रकम|राशि)\s*(?:\S+\s+)?वापस"
    r"|मुआवज़ा|मुआवजा|गारंटी"
    r"|தள்ளுபடி|ரீஃபண்ட்|பணம்\s*(?:\S+\s+)?திருப்பி|பணத்தைத்?\s*திருப்பி|கேஷ்பேக்|இலவச\w*|இழப்பீடு|உத்தரவாத\w*",
    re.IGNORECASE,
)
_NEGATION_RE = re.compile(
    r"\b(?:cannot|can[’']?t|can\s+not|unable|not\s+able|won[’']?t|will\s+not|wouldn[’']?t|don[’']?t|do\s+not"
    r"|no|not|never|nahi|nahin|nhi|mat)\b|नहीं|नही|मत|முடியாது|இயலாது|இல்லை|மாட்டோம்|கிடையாது",
    re.IGNORECASE,
)
_CONJUNCTION_RE = re.compile(r"\b(?:or|and|nor|ya|aur|any|koi|also)\b|या|और|कोई|அல்லது|மற்றும்|எதுவும்",
                             re.IGNORECASE)
# Sentence/clause separators. A colon, semicolon or sentence end always breaks the scope.
_SENTENCE_SPLIT = re.compile(r"[.!?।:;\n]+")
_WORD = re.compile(r"\S+")
# Words allowed between a promise term and a negation that follows it ("discount nahi de sakte").
_MAX_WORDS_BEFORE_TRAILING_NEGATION = 3


def _strip_list_words(text: str) -> str:
    """`text` without promise terms and list conjunctions (what is left of a list item)."""
    return _CONJUNCTION_RE.sub(" ", _PROMISE_RE.sub(" ", text)).strip(" ,")


def _negated_before(clauses: list[str], idx: int, prefix: str) -> bool:
    """A negation earlier in this clause, or in an earlier clause this list item continues."""
    if _NEGATION_RE.search(prefix):
        return True
    while not _strip_list_words(prefix) and idx > 0:
        idx -= 1
        # Only a list of terms continues across a comma ("can't offer discounts, refunds or ..."): the
        # earlier clause must itself name a term, and the negation must come before it. "No problem,
        # 10% discount for you" and "Nahi yaar, discount de denge" are promises.
        term = _PROMISE_RE.search(clauses[idx])
        if term is None:
            return False
        prefix = clauses[idx][:term.start()]
        if _NEGATION_RE.search(prefix):
            return True
    return False


def _negated_after(clauses: list[str], idx: int, suffix: str) -> bool:
    """A negation right after the term in this clause, or at the end of the list it starts."""
    neg = _NEGATION_RE.search(suffix)
    if neg:
        between = _strip_list_words(suffix[:neg.start()])
        return len(_WORD.findall(between)) <= _MAX_WORDS_BEFORE_TRAILING_NEGATION
    if _strip_list_words(suffix):
        return False
    for nxt in clauses[idx + 1:]:
        if not _PROMISE_RE.search(nxt):
            return False  # the next clause is not part of the list ("..., don't worry")
        neg = _NEGATION_RE.search(nxt)
        if neg:
            between = _strip_list_words(nxt[:neg.start()])
            return len(_WORD.findall(between)) <= _MAX_WORDS_BEFORE_TRAILING_NEGATION
        if _strip_list_words(nxt):
            return False
    return False


def find_promise(text: str) -> str | None:
    """The first promise term in `text` that no negation covers, or None if the text is safe."""
    for sentence in _SENTENCE_SPLIT.split(text or ""):
        clauses = sentence.split(",")
        for idx, clause in enumerate(clauses):
            for m in _PROMISE_RE.finditer(clause):
                if _negated_before(clauses, idx, clause[:m.start()]):
                    continue
                if _negated_after(clauses, idx, clause[m.end():]):
                    continue
                return m.group(0)
    return None
