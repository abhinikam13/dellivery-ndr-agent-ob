"""Every customer-facing sentence the bot can send, in four languages.

The rules decide and this module speaks: the engine picks a template key, and
`render` fills it in. No model ever writes customer text, so a brand can never
be promised a refund or discount by accident (ARCHITECTURE.md §3, §4.4).

Languages
    ``en``        English
    ``hi``        Hindi in Devanagari script
    ``hinglish``  Hindi in Roman script, the way people text it
    ``ta``        Tamil in Tamil script (English loanwords kept where people use them)

Unknown languages fall back to English.

Tones
    ``friendly``  warm, at most one emoji per message
    ``formal``    no emoji, more formal register

Template syntax
    ``{field}``       replaced by the keyword argument of that name
    ``[[ ... ]]``     optional segment, kept only when every field inside it was
                      passed with a non-empty value. This is how a missing
                      ``name`` or ``options`` degrades to a clean sentence
                      instead of "Hi , ..." or "Available days: .".

Callers pass display strings: dates come from ``dates.format_date`` and slots
from the dates module's slot label (e.g. "evening (4-8pm)"). ``amount`` may be a
number (rendered as ₹1,23,456) and ``options`` may be a list (comma-joined).
Missing keyword arguments never raise; they render as blanks.
"""
from __future__ import annotations

import re
import string
from decimal import Decimal, InvalidOperation
from typing import Any, NamedTuple

LANGUAGES: tuple[str, ...] = ("en", "hi", "hinglish", "ta")
TONES: tuple[str, ...] = ("friendly", "formal")
DEFAULT_LANGUAGE = "en"
DEFAULT_TONE = "friendly"


class _Variant(NamedTuple):
    """A template whose formal wording differs from the friendly one."""

    friendly: str
    formal: str


_Text = str | _Variant

# Shared fragments ------------------------------------------------------------

_STOP = {
    "en": "Reply STOP to opt out.",
    "hi": "मैसेज बंद करने के लिए STOP लिखें।",
    "hinglish": "Messages band karne ke liye STOP likhein.",
    "ta": "மெசேஜ் வேண்டாம் என்றால் STOP என்று அனுப்புங்கள்.",
}

_YES_NO = {
    "en": "Shall I confirm? Reply YES or NO.",
    "hi": "क्या मैं पुष्टि कर दूँ? 'हाँ' या 'नहीं' में जवाब दें।",
    "hinglish": "Confirm kar doon? 'Haan' ya 'Nahi' likhiye.",
    "ta": "உறுதி செய்யலாமா? 'ஆம்' அல்லது 'இல்லை' என்று பதில் அனுப்புங்கள்.",
}

_SLOTS_WITH_HOURS = {
    "en": "morning (9am-12pm), afternoon (12-4pm) or evening (4-8pm)",
    "hi": "सुबह (9-12 बजे), दोपहर (12-4 बजे) या शाम (4-8 बजे)",
    "hinglish": "subah (9am-12pm), dopahar (12-4pm) ya shaam (4-8pm)",
    "ta": "காலை (9-12 மணி), மதியம் (12-4 மணி) அல்லது மாலை (4-8 மணி)",
}

# The catalogue -----------------------------------------------------------------
# key -> language -> text (or a friendly/formal pair).

_TEMPLATES: dict[str, dict[str, _Text]] = {
    # --- Openings, one per NDR reason ---------------------------------------
    "greet_not_reachable": {
        "en": _Variant(
            "Hi[[ {name}]] 🙂 This is Dellivery. Our courier came with your[[ {brand}]] order but "
            "couldn't reach you. When should we come again?[[ We can come on {options}.]] Reply with "
            "a day and time, e.g. 'tomorrow evening'. " + _STOP["en"],
            "Hello[[ {name}]], this is Dellivery. Our courier attempted to deliver your[[ {brand}]] "
            "order but could not reach you. When would you like us to deliver again?[[ Available "
            "days: {options}.]] Please reply with a day and time, e.g. 'tomorrow evening'. " + _STOP["en"],
        ),
        "hi": _Variant(
            "नमस्ते[[ {name} जी]] 🙂 Dellivery से संदेश: आपका[[ {brand}]] ऑर्डर देने हमारे कूरियर आए थे, "
            "पर आपसे संपर्क नहीं हो पाया। हम दोबारा कब आएँ?[[ उपलब्ध दिन: {options}।]] दिन और समय "
            "लिखें, जैसे 'कल शाम'। " + _STOP["hi"],
            "नमस्कार[[ {name} जी]], Dellivery की ओर से: आपका[[ {brand}]] ऑर्डर देने हमारे कूरियर आए थे, "
            "किंतु आपसे संपर्क नहीं हो सका। कृपया बताएँ, हम दोबारा कब आएँ?[[ उपलब्ध दिन: {options}।]] "
            "कृपया दिन और समय लिखें, जैसे 'कल शाम'। " + _STOP["hi"],
        ),
        "hinglish": _Variant(
            "Namaste[[ {name} ji]] 🙂 Dellivery se message: aapka[[ {brand}]] order dene courier aaya "
            "tha, par aapse contact nahi ho paya. Dobara kab aayein?[[ Available din: {options}.]] Din "
            "aur time likhiye, jaise 'kal shaam'. " + _STOP["hinglish"],
            "Namaskar[[ {name} ji]], Dellivery ki taraf se: aapka[[ {brand}]] order dene hamare courier "
            "aaye the, lekin aapse contact nahi ho saka. Kripya bataiye, hum dobara kab aayein?"
            "[[ Available din: {options}.]] Din aur time likhiye, jaise 'kal shaam'. " + _STOP["hinglish"],
        ),
        "ta": _Variant(
            "வணக்கம்[[ {name}]] 🙂 இது Dellivery. உங்கள்[[ {brand}]] ஆர்டரை டெலிவரி செய்ய வந்தபோது "
            "உங்களைத் தொடர்பு கொள்ள முடியவில்லை. மீண்டும் எப்போது வரலாம்?[[ கிடைக்கும் நாட்கள்: "
            "{options}.]] நாள், நேரம் அனுப்புங்கள், உதா: 'நாளை மாலை'. " + _STOP["ta"],
            "வணக்கம்[[ {name}]], Dellivery சார்பாகத் தொடர்பு கொள்கிறோம். உங்கள்[[ {brand}]] ஆர்டரை "
            "டெலிவரி செய்ய முயன்றபோது உங்களைத் தொடர்பு கொள்ள இயலவில்லை. மீண்டும் எப்போது வரலாம் என்று "
            "தெரிவிக்கவும்.[[ கிடைக்கும் நாட்கள்: {options}.]] உதா: 'நாளை மாலை'. " + _STOP["ta"],
        ),
    },
    "greet_future_delivery": {
        "en": _Variant(
            "Hi[[ {name}]] 🙂 This is Dellivery. You asked us to deliver your[[ {brand}]] order later. "
            "Which day and time suits you?[[ We can come on {options}.]] Reply with a day and time, "
            "e.g. 'tomorrow evening'. " + _STOP["en"],
            "Hello[[ {name}]], this is Dellivery. You requested a later delivery for your[[ {brand}]] "
            "order. Which day and time would suit you?[[ Available days: {options}.]] Please reply "
            "with a day and time, e.g. 'tomorrow evening'. " + _STOP["en"],
        ),
        "hi": _Variant(
            "नमस्ते[[ {name} जी]] 🙂 Dellivery से संदेश: आपने अपना[[ {brand}]] ऑर्डर बाद में मँगवाने को "
            "कहा था। आपके लिए कौन-सा दिन और समय ठीक रहेगा?[[ उपलब्ध दिन: {options}।]] दिन और समय "
            "लिखें, जैसे 'कल शाम'। " + _STOP["hi"],
            "नमस्कार[[ {name} जी]], Dellivery की ओर से: आपने अपना[[ {brand}]] ऑर्डर बाद में मँगवाने का "
            "अनुरोध किया था। कृपया बताएँ, कौन-सा दिन और समय उचित रहेगा?[[ उपलब्ध दिन: {options}।]] "
            "कृपया दिन और समय लिखें, जैसे 'कल शाम'। " + _STOP["hi"],
        ),
        "hinglish": _Variant(
            "Namaste[[ {name} ji]] 🙂 Dellivery se message: aapne apna[[ {brand}]] order baad mein "
            "mangwane ko kaha tha. Kaunsa din aur time theek rahega?[[ Available din: {options}.]] "
            "Din aur time likhiye, jaise 'kal shaam'. " + _STOP["hinglish"],
            "Namaskar[[ {name} ji]], Dellivery ki taraf se: aapne apna[[ {brand}]] order baad mein "
            "mangwane ka request kiya tha. Kripya bataiye, kaunsa din aur time theek rahega?"
            "[[ Available din: {options}.]] Din aur time likhiye, jaise 'kal shaam'. " + _STOP["hinglish"],
        ),
        "ta": _Variant(
            "வணக்கம்[[ {name}]] 🙂 இது Dellivery. உங்கள்[[ {brand}]] ஆர்டரைப் பிறகு டெலிவரி செய்யச் "
            "சொன்னீர்கள். எந்த நாள், எந்த நேரம் உங்களுக்கு வசதி?[[ கிடைக்கும் நாட்கள்: {options}.]] "
            "உதா: 'நாளை மாலை'. " + _STOP["ta"],
            "வணக்கம்[[ {name}]], Dellivery சார்பாகத் தொடர்பு கொள்கிறோம். உங்கள்[[ {brand}]] ஆர்டரைப் "
            "பிறகு டெலிவரி செய்யக் கேட்டிருந்தீர்கள். உங்களுக்கு வசதியான நாள், நேரத்தைத் தெரிவிக்கவும்."
            "[[ கிடைக்கும் நாட்கள்: {options}.]] உதா: 'நாளை மாலை'. " + _STOP["ta"],
        ),
    },
    "greet_address_issue": {
        "en": _Variant(
            "Hi[[ {name}]] 📦 This is Dellivery. Our courier couldn't find the address for your"
            "[[ {brand}]] order. Could you send your house/flat no. and street, a nearby landmark and "
            "the 6-digit pincode? " + _STOP["en"],
            "Hello[[ {name}]], this is Dellivery. Our courier was unable to locate the address for "
            "your[[ {brand}]] order. Please send your house/flat number and street, a nearby landmark "
            "and the 6-digit pincode. " + _STOP["en"],
        ),
        "hi": _Variant(
            "नमस्ते[[ {name} जी]] 📦 Dellivery से संदेश: आपके[[ {brand}]] ऑर्डर का पता हमारे कूरियर को "
            "नहीं मिल पाया। कृपया मकान/फ्लैट नंबर और गली, पास का कोई लैंडमार्क और 6 अंकों का पिनकोड "
            "भेजें। " + _STOP["hi"],
            "नमस्कार[[ {name} जी]], Dellivery की ओर से: आपके[[ {brand}]] ऑर्डर का पता हमारे कूरियर को "
            "नहीं मिल सका। कृपया मकान/फ्लैट नंबर और गली, पास का कोई लैंडमार्क तथा 6 अंकों का पिनकोड "
            "भेजें। " + _STOP["hi"],
        ),
        "hinglish": _Variant(
            "Namaste[[ {name} ji]] 📦 Dellivery se message: aapke[[ {brand}]] order ka address hamare "
            "courier ko nahi mila. Please ghar/flat number aur gali, paas ka koi landmark aur 6 digit "
            "ka pincode bhejiye. " + _STOP["hinglish"],
            "Namaskar[[ {name} ji]], Dellivery ki taraf se: aapke[[ {brand}]] order ka address hamare "
            "courier ko nahi mil saka. Kripya ghar/flat number aur gali, paas ka koi landmark aur "
            "6 digit ka pincode bhejiye. " + _STOP["hinglish"],
        ),
        "ta": _Variant(
            "வணக்கம்[[ {name}]] 📦 இது Dellivery. உங்கள்[[ {brand}]] ஆர்டருக்கான முகவரியை எங்கள் "
            "கூரியரால் கண்டுபிடிக்க முடியவில்லை. வீடு/ஃப்ளாட் எண், தெரு, அருகிலுள்ள லேண்ட்மார்க், "
            "6 இலக்க பின்கோடு அனுப்புங்கள். " + _STOP["ta"],
            "வணக்கம்[[ {name}]], Dellivery சார்பாகத் தொடர்பு கொள்கிறோம். உங்கள்[[ {brand}]] ஆர்டருக்கான "
            "முகவரியை எங்கள் கூரியரால் கண்டறிய இயலவில்லை. வீடு/ஃப்ளாட் எண், தெரு, அருகிலுள்ள "
            "லேண்ட்மார்க், 6 இலக்க பின்கோடு ஆகியவற்றை அனுப்பவும். " + _STOP["ta"],
        ),
    },
    "greet_cod_not_ready": {
        "en": _Variant(
            "Hi[[ {name}]] 🙂 This is Dellivery. The cash[[ ({amount})]] for your[[ {brand}]] order "
            "wasn't ready at delivery. Pay online via a secure Dellivery link, or pick a new delivery "
            "day?[[ We can come on {options}.]] Reply 'pay online' or a day, e.g. 'tomorrow evening'. "
            + _STOP["en"],
            "Hello[[ {name}]], this is Dellivery. The cash[[ ({amount})]] for your[[ {brand}]] order "
            "was not ready at delivery. Would you prefer to pay online via a secure Dellivery link, or "
            "choose a new delivery day?[[ Available days: {options}.]] Please reply 'pay online' or a "
            "day. " + _STOP["en"],
        ),
        "hi": _Variant(
            "नमस्ते[[ {name} जी]] 🙂 Dellivery से संदेश: आपके[[ {brand}]] ऑर्डर पर[[ {amount} का]] कैश "
            "तैयार नहीं था। Dellivery के सुरक्षित लिंक से ऑनलाइन भुगतान करेंगे, या नया दिन चुनेंगे?"
            "[[ उपलब्ध दिन: {options}।]] 'ऑनलाइन' लिखें या दिन, जैसे 'कल शाम'। " + _STOP["hi"],
            "नमस्कार[[ {name} जी]], Dellivery की ओर से: आपके[[ {brand}]] ऑर्डर पर[[ {amount} का]] नकद "
            "भुगतान तैयार नहीं था। क्या आप Dellivery के सुरक्षित लिंक से ऑनलाइन भुगतान करना चाहेंगे, "
            "या डिलीवरी का नया दिन चुनेंगे?[[ उपलब्ध दिन: {options}।]] 'ऑनलाइन' लिखें या दिन। "
            + _STOP["hi"],
        ),
        "hinglish": _Variant(
            "Namaste[[ {name} ji]] 🙂 Dellivery se message: aapke[[ {brand}]] order ke liye"
            "[[ {amount} ka]] cash ready nahi tha. Secure Dellivery link se online pay karenge, ya "
            "naya din chunenge?[[ Available din: {options}.]] 'Online' likhiye ya din, jaise 'kal "
            "shaam'. " + _STOP["hinglish"],
            "Namaskar[[ {name} ji]], Dellivery ki taraf se: aapke[[ {brand}]] order ke liye"
            "[[ {amount} ka]] cash ready nahi tha. Kya aap Dellivery ke secure link se online payment "
            "karna chahenge, ya naya din chunenge?[[ Available din: {options}.]] 'Online' likhiye ya "
            "din. " + _STOP["hinglish"],
        ),
        "ta": _Variant(
            "வணக்கம்[[ {name}]] 🙂 இது Dellivery. உங்கள்[[ {brand}]] ஆர்டருக்கு[[ {amount}]] கேஷ் "
            "தயாராக இல்லை. பாதுகாப்பான Dellivery லிங்க் மூலம் ஆன்லைனில் செலுத்துகிறீர்களா, அல்லது "
            "புதிய நாள் வேண்டுமா?[[ கிடைக்கும் நாட்கள்: {options}.]] 'ஆன்லைன்' அல்லது ஒரு நாளை "
            "அனுப்புங்கள். " + _STOP["ta"],
            "வணக்கம்[[ {name}]], இது Dellivery. உங்கள்[[ {brand}]] ஆர்டருக்கு[[ {amount}]] கேஷ் "
            "தயாராக இல்லை. பாதுகாப்பான Dellivery லிங்க் மூலம் ஆன்லைனில் செலுத்த விரும்புகிறீர்களா, "
            "அல்லது புதிய நாள் வேண்டுமா?[[ கிடைக்கும் நாட்கள்: {options}.]] 'ஆன்லைன்' அல்லது "
            "ஒரு நாளை அனுப்பவும். " + _STOP["ta"],
        ),
    },
    "greet_refused": {
        "en": _Variant(
            "Hi[[ {name}]], this is Dellivery. Our courier noted that your[[ {brand}]] order was "
            "declined at delivery. Would you still like to receive it? Reply with a day and time to "
            "get it delivered, or 'return' to send it back to the seller. " + _STOP["en"],
            "Hello[[ {name}]], this is Dellivery. Our courier noted that your[[ {brand}]] order was "
            "declined at delivery. Would you still like to receive it? Please reply with a day and "
            "time for delivery, or 'return' to send it back to the seller. " + _STOP["en"],
        ),
        "hi": _Variant(
            "नमस्ते[[ {name} जी]], Dellivery से संदेश: आपका[[ {brand}]] ऑर्डर डिलीवरी के समय लौटा दिया "
            "गया था। क्या आप इसे अब भी लेना चाहेंगे? डिलीवरी के लिए दिन और समय लिखें, या सेलर को "
            "वापस भेजने के लिए 'वापस' लिखें। " + _STOP["hi"],
            "नमस्कार[[ {name} जी]], Dellivery की ओर से: आपका[[ {brand}]] ऑर्डर डिलीवरी के समय अस्वीकार "
            "किया गया था। क्या आप इसे अब भी प्राप्त करना चाहेंगे? कृपया डिलीवरी के लिए दिन और समय "
            "लिखें, या सेलर को वापस भेजने के लिए 'वापस' लिखें। " + _STOP["hi"],
        ),
        "hinglish": _Variant(
            "Namaste[[ {name} ji]], Dellivery se message: aapka[[ {brand}]] order delivery ke time "
            "wapas kar diya gaya tha. Kya aap ise abhi bhi lena chahenge? Delivery ke liye din aur "
            "time likhiye, ya seller ko wapas bhejne ke liye 'wapas' likhiye. " + _STOP["hinglish"],
            "Namaskar[[ {name} ji]], Dellivery ki taraf se: aapka[[ {brand}]] order delivery ke time "
            "lene se mana kiya gaya tha. Kya aap ise abhi bhi lena chahenge? Kripya delivery ke liye "
            "din aur time likhiye, ya seller ko wapas bhejne ke liye 'wapas' likhiye. "
            + _STOP["hinglish"],
        ),
        "ta": _Variant(
            "வணக்கம்[[ {name}]], இது Dellivery. உங்கள்[[ {brand}]] ஆர்டர் டெலிவரியின்போது "
            "மறுக்கப்பட்டது. இன்னும் அது வேண்டுமா? டெலிவரிக்கு நாள், நேரம் அனுப்புங்கள்; "
            "விற்பனையாளருக்குத் திருப்பி அனுப்ப 'ரிட்டர்ன்' என்று அனுப்புங்கள். " + _STOP["ta"],
            "வணக்கம்[[ {name}]], இது Dellivery. உங்கள்[[ {brand}]] ஆர்டர் "
            "டெலிவரியின்போது மறுக்கப்பட்டது. இன்னும் அதைப் பெற விரும்புகிறீர்களா? டெலிவரிக்கு நாள், "
            "நேரம் அனுப்பவும்; விற்பனையாளருக்குத் திருப்பி அனுப்ப 'ரிட்டர்ன்' என்று அனுப்பவும். "
            + _STOP["ta"],
        ),
    },
    # --- Re-attempt ------------------------------------------------------------
    "ask_date_and_slot": {
        "en": "Sure! Which day and time works for you?[[ We can come on {options}.]] Times: "
        + _SLOTS_WITH_HOURS["en"] + ". E.g. reply 'tomorrow evening'.",
        "hi": "ज़रूर! आपके लिए कौन-सा दिन और समय ठीक रहेगा?[[ उपलब्ध दिन: {options}।]] समय: "
        + _SLOTS_WITH_HOURS["hi"] + "। जैसे लिखें 'कल शाम'।",
        "hinglish": "Zaroor! Kaunsa din aur time theek rahega?[[ Available din: {options}.]] Time: "
        + _SLOTS_WITH_HOURS["hinglish"] + ". Jaise likhiye 'kal shaam'.",
        "ta": "சரி! எந்த நாள், எந்த நேரம் உங்களுக்கு வசதி?[[ கிடைக்கும் நாட்கள்: {options}.]] நேரம்: "
        + _SLOTS_WITH_HOURS["ta"] + ". உதா: 'நாளை மாலை'.",
    },
    "ask_slot": {
        "en": "Got it[[, {date}]]. Which time suits you: " + _SLOTS_WITH_HOURS["en"] + "?",
        "hi": "ठीक है[[, {date}]]। कौन-सा समय ठीक रहेगा: " + _SLOTS_WITH_HOURS["hi"] + "?",
        "hinglish": "Theek hai[[, {date}]]. Kaunsa time theek rahega: " + _SLOTS_WITH_HOURS["hinglish"] + "?",
        "ta": "சரி[[, {date}]]. எந்த நேரம் வசதி: " + _SLOTS_WITH_HOURS["ta"] + "?",
    },
    "ask_date": {
        "en": "Got it[[, {slot}]]. Which day should we come?[[ We can come on {options}.]] "
        "E.g. reply 'tomorrow'.",
        "hi": "ठीक है[[, {slot}]]। हम किस दिन आएँ?[[ उपलब्ध दिन: {options}।]] जैसे लिखें 'कल' या 'परसों'।",
        "hinglish": "Theek hai[[, {slot}]]. Hum kis din aayein?[[ Available din: {options}.]] "
        "Jaise likhiye 'kal' ya 'parso'.",
        "ta": "சரி[[, {slot}]]. எந்த நாள் வரலாம்?[[ கிடைக்கும் நாட்கள்: {options}.]] "
        "உதா: 'நாளை' அல்லது 'நாளை மறுநாள்'.",
    },
    "date_sunday": {
        "en": "Sorry, we don't deliver on Sundays[[ ({date})]].[[ The nearest day we can come is {proposal}.]]",
        "hi": "माफ़ कीजिए, रविवार[[ ({date})]] को डिलीवरी नहीं होती।[[ हम सबसे पहले {proposal} को आ सकते हैं।]]",
        "hinglish": "Sorry, Ravivar[[ ({date})]] ko delivery nahi hoti.[[ Sabse paas ka din {proposal} hai.]]",
        "ta": "மன்னிக்கவும், ஞாயிற்றுக்கிழமை[[ ({date})]] டெலிவரி இல்லை.[[ அருகில் உள்ள நாள் {proposal}.]]",
    },
    "date_out_of_window": {
        "en": "Sorry, we can only re-deliver within the next 3 days, excluding Sundays. Please pick "
        "a day[[: {options}]].",
        "hi": "माफ़ कीजिए, दोबारा डिलीवरी केवल अगले 3 दिनों में (रविवार छोड़कर) हो सकती है। कृपया कोई "
        "दिन चुनें[[: {options}]]।",
        "hinglish": "Sorry, dobara delivery sirf agle 3 din mein (Ravivar chhodkar) ho sakti hai. Please "
        "koi din chuniye[[: {options}]].",
        "ta": "மன்னிக்கவும், அடுத்த 3 நாட்களுக்குள் மட்டுமே (ஞாயிறு தவிர) மீண்டும் டெலிவரி செய்ய "
        "முடியும். ஒரு நாளைத் தேர்வு செய்யுங்கள்[[: {options}]].",
    },
    "confirm_reattempt": {
        "en": "Just to confirm: we'll schedule your delivery for[[ {date}]][[, {slot}]]. " + _YES_NO["en"],
        "hi": "एक बार जाँच लें: आपकी डिलीवरी[[ {date}]][[, {slot}]] के लिए तय करें। " + _YES_NO["hi"],
        "hinglish": "Ek baar check kar lijiye: aapki delivery[[ {date}]][[, {slot}]] ke liye schedule karein. "
        + _YES_NO["hinglish"],
        "ta": "சரிபார்க்கவும்: உங்கள் டெலிவரியை[[ {date}]][[, {slot}]] அன்று திட்டமிடுகிறோம். " + _YES_NO["ta"],
    },
    "done_reattempt": {
        "en": "✅ Done. Your delivery is scheduled for[[ {date}]][[, {slot}]]. Please keep your phone handy so "
        "the courier can reach you.",
        "hi": "✅ हो गया। आपकी डिलीवरी[[ {date}]][[, {slot}]] के लिए तय कर दी गई है। कृपया फ़ोन पास रखें ताकि "
        "कूरियर आपसे संपर्क कर सके।",
        "hinglish": "✅ Ho gaya. Aapki delivery[[ {date}]][[, {slot}]] ke liye schedule ho gayi hai. Please phone "
        "paas rakhiye taaki courier aapse contact kar sake.",
        "ta": "✅ முடிந்தது. உங்கள் டெலிவரி[[ {date}]][[, {slot}]] அன்று திட்டமிடப்பட்டுள்ளது. கூரியர் தொடர்பு "
        "கொள்ள உங்கள் ஃபோனை அருகில் வைத்திருங்கள்.",
    },
    # --- Address ----------------------------------------------------------------
    "ask_address": {
        "en": "Please send your full address: house/flat no. and street, a nearby landmark, and the "
        "6-digit pincode.",
        "hi": "कृपया पूरा पता भेजें: मकान/फ्लैट नंबर और गली, पास का कोई लैंडमार्क, और 6 अंकों का पिनकोड।",
        "hinglish": "Please poora address bhejiye: ghar/flat number aur gali, paas ka koi landmark, aur "
        "6 digit ka pincode.",
        "ta": "முழு முகவரியை அனுப்புங்கள்: வீடு/ஃப்ளாட் எண், தெரு, அருகிலுள்ள லேண்ட்மார்க், "
        "6 இலக்க பின்கோடு.",
    },
    "ask_line1": {
        "en": "Please send your house/flat number and street or area.",
        "hi": "कृपया अपना मकान/फ्लैट नंबर और गली/इलाका भेजें।",
        "hinglish": "Please apna ghar/flat number aur gali/area bhejiye.",
        "ta": "உங்கள் வீடு/ஃப்ளாட் எண் மற்றும் தெரு/பகுதியை அனுப்புங்கள்.",
    },
    "ask_landmark": {
        "en": "Thanks! What's a well-known landmark near your address, e.g. a shop, ATM or temple?",
        "hi": "धन्यवाद! आपके पते के पास कोई जानी-मानी जगह (लैंडमार्क) बताइए, जैसे कोई दुकान, ATM या मंदिर।",
        "hinglish": "Shukriya! Aapke address ke paas koi landmark bataiye, jaise koi dukaan, ATM ya mandir.",
        "ta": "நன்றி! உங்கள் முகவரிக்கு அருகில் உள்ள ஒரு லேண்ட்மார்க் சொல்லுங்கள், உதா: கடை, ATM "
        "அல்லது கோயில்.",
    },
    "landmark_required": {
        "en": "A landmark helps the courier find you. Anything close by works: a shop, school, ATM, temple "
        "or bus stop.",
        "hi": "लैंडमार्क से कूरियर आपको आसानी से ढूँढ पाएँगे। पास की कोई भी जगह चलेगी: दुकान, स्कूल, ATM, मंदिर "
        "या बस स्टॉप।",
        "hinglish": "Landmark se courier aapko aasani se dhoondh payenge. Paas ki koi bhi jagah chalegi: dukaan, "
        "school, ATM, mandir ya bus stop.",
        "ta": "லேண்ட்மார்க் இருந்தால் கூரியர் உங்களை எளிதாகக் கண்டுபிடிப்பார். அருகில் உள்ள எதுவும் போதும்: "
        "கடை, பள்ளி, ATM, கோயில் அல்லது பஸ் நிறுத்தம்.",
    },
    "ask_pincode": {
        "en": "What's the 6-digit pincode of this address?",
        "hi": "इस पते का 6 अंकों का पिनकोड क्या है?",
        "hinglish": "Is address ka 6 digit ka pincode kya hai?",
        "ta": "இந்த முகவரியின் 6 இலக்க பின்கோடு என்ன?",
    },
    "pincode_invalid": {
        "en": "The pincode[[ {pincode}]] doesn't look right. A pincode has 6 digits. Could you check "
        "and send it again?",
        "hi": "पिनकोड[[ {pincode}]] सही नहीं लग रहा। पिनकोड में 6 अंक होते हैं। कृपया जाँचकर दोबारा भेजें।",
        "hinglish": "Pincode[[ {pincode}]] sahi nahi lag raha. Pincode mein 6 digit hote hain. Please "
        "check karke dobara bhejiye.",
        "ta": "பின்கோடு[[ {pincode}]] சரியாகத் தெரியவில்லை. பின்கோடில் 6 இலக்கங்கள் இருக்க வேண்டும். "
        "சரிபார்த்து மீண்டும் அனுப்புங்கள்.",
    },
    "pincode_unserviceable": {
        "en": "Sorry, we don't deliver to pincode[[ {pincode}]] yet. Please check and send the correct "
        "6-digit pincode, or reply 'return' to send the parcel back to the seller.",
        "hi": "माफ़ कीजिए, पिनकोड[[ {pincode}]] पर अभी हमारी डिलीवरी नहीं होती। कृपया सही 6 अंकों का "
        "पिनकोड भेजें, या पार्सल सेलर को लौटाने के लिए 'वापस' लिखें।",
        "hinglish": "Sorry, pincode[[ {pincode}]] par abhi hamari delivery nahi hoti. Please sahi 6 digit "
        "ka pincode bhejiye, ya parcel seller ko wapas bhejna ho toh 'wapas' likhiye.",
        "ta": "மன்னிக்கவும், பின்கோடு[[ {pincode}]] பகுதிக்கு தற்போது எங்கள் டெலிவரி இல்லை. சரியான "
        "6 இலக்க பின்கோடை அனுப்புங்கள், அல்லது பார்சலைத் திருப்பி அனுப்ப 'ரிட்டர்ன்' என்று அனுப்புங்கள்.",
    },
    # The house/flat number is missing from the street the customer sent ("7th cross rd hoodi"); the
    # variants also ask for the landmark and/or pincode when those are missing too.
    "ask_house_number": {
        "en": "Got it[[: {line1}]]. What's the house/flat number?",
        "hi": "ठीक है[[: {line1}]]। मकान/फ्लैट नंबर क्या है?",
        "hinglish": "Theek hai[[: {line1}]]. Ghar/flat number kya hai?",
        "ta": "சரி[[: {line1}]]. வீடு/ஃப்ளாட் எண் என்ன?",
    },
    "ask_house_number_landmark": {
        "en": "Got it[[: {line1}]]. Please send the house/flat number and a well-known landmark nearby, e.g. a "
        "shop, ATM or temple.",
        "hi": "ठीक है[[: {line1}]]। कृपया मकान/फ्लैट नंबर और पास का कोई लैंडमार्क (जैसे दुकान, ATM या मंदिर) भेजें।",
        "hinglish": "Theek hai[[: {line1}]]. Please ghar/flat number aur paas ka koi landmark (jaise dukaan, ATM ya "
        "mandir) bhejiye.",
        "ta": "சரி[[: {line1}]]. வீடு/ஃப்ளாட் எண்ணையும் அருகிலுள்ள ஒரு லேண்ட்மார்க்கையும் (உதா: கடை, ATM அல்லது "
        "கோயில்) அனுப்புங்கள்.",
    },
    "ask_house_number_pincode": {
        "en": "Got it[[: {line1}]]. Please send the house/flat number and the 6-digit pincode.",
        "hi": "ठीक है[[: {line1}]]। कृपया मकान/फ्लैट नंबर और 6 अंकों का पिनकोड भेजें।",
        "hinglish": "Theek hai[[: {line1}]]. Please ghar/flat number aur 6 digit ka pincode bhejiye.",
        "ta": "சரி[[: {line1}]]. வீடு/ஃப்ளாட் எண்ணையும் 6 இலக்க பின்கோடையும் அனுப்புங்கள்.",
    },
    "ask_house_number_landmark_pincode": {
        "en": "Got it[[: {line1}]]. Please send the house/flat number, a nearby landmark (e.g. a shop, ATM or "
        "temple) and the 6-digit pincode.",
        "hi": "ठीक है[[: {line1}]]। कृपया मकान/फ्लैट नंबर, पास का कोई लैंडमार्क (जैसे दुकान, ATM या मंदिर) और "
        "6 अंकों का पिनकोड भेजें।",
        "hinglish": "Theek hai[[: {line1}]]. Please ghar/flat number, paas ka koi landmark (jaise dukaan, ATM ya "
        "mandir) aur 6 digit ka pincode bhejiye.",
        "ta": "சரி[[: {line1}]]. வீடு/ஃப்ளாட் எண், அருகிலுள்ள ஒரு லேண்ட்மார்க் (உதா: கடை, ATM அல்லது கோயில்), "
        "6 இலக்க பின்கோடு ஆகியவற்றை அனுப்புங்கள்.",
    },
    # A delivery day came with an address change: it is kept and read back once the address is saved.
    "reattempt_noted": {
        "en": "Noted: delivery[[ on {date}]][[, {slot}]]. Let's update the address first; I'll confirm the "
        "delivery time right after that.",
        "hi": "डिलीवरी का समय नोट कर लिया है:[[ {date}]][[, {slot}]]। पहले पता अपडेट कर लेते हैं, उसके तुरंत बाद "
        "डिलीवरी का समय पक्का करेंगे।",
        "hinglish": "Delivery ka time note kar liya hai:[[ {date}]][[, {slot}]]. Pehle address update kar lete "
        "hain, uske turant baad delivery ka time confirm karenge.",
        "ta": "டெலிவரி நேரத்தைக் குறித்துக்கொண்டோம்:[[ {date}]][[, {slot}]]. முதலில் முகவரியை அப்டேட் "
        "செய்வோம், அதன் பிறகு உடனே டெலிவரி நேரத்தை உறுதி செய்வோம்.",
    },
    # The day that came with the address change is a Sunday: say so now and note the next bookable day.
    "reattempt_noted_sunday": {
        "en": "We don't deliver on Sundays[[ ({asked})]], so I've noted the nearest day instead:[[ {date}]]"
        "[[, {slot}]]. Let's update the address first; I'll confirm the delivery time right after that.",
        "hi": "रविवार[[ ({asked})]] को डिलीवरी नहीं होती, इसलिए सबसे पास का दिन नोट कर लिया है:[[ {date}]]"
        "[[, {slot}]]। पहले पता अपडेट कर लेते हैं, उसके तुरंत बाद डिलीवरी का समय पक्का करेंगे।",
        "hinglish": "Ravivar[[ ({asked})]] ko delivery nahi hoti, isliye sabse paas ka din note kar liya hai:"
        "[[ {date}]][[, {slot}]]. Pehle address update kar lete hain, uske turant baad delivery ka time "
        "confirm karenge.",
        "ta": "ஞாயிற்றுக்கிழமை[[ ({asked})]] டெலிவரி இல்லை, அதனால் அருகில் உள்ள நாளைக் குறித்துக்கொண்டோம்:"
        "[[ {date}]][[, {slot}]]. முதலில் முகவரியை அப்டேட் செய்வோம், அதன் பிறகு உடனே டெலிவரி நேரத்தை "
        "உறுதி செய்வோம்.",
    },
    # The day that came with the address change can't be booked (past or beyond the window).
    "reattempt_noted_unavailable": {
        "en": "We can only re-deliver within the next 3 days, excluding Sundays[[ ({options})]], so I'll ask you "
        "to pick a day right after we update the address.",
        "hi": "दोबारा डिलीवरी केवल अगले 3 दिनों में (रविवार छोड़कर)[[ ({options})]] हो सकती है, इसलिए पता अपडेट "
        "होते ही आपसे दिन पूछेंगे।",
        "hinglish": "Dobara delivery sirf agle 3 din mein (Ravivar chhodkar)[[ ({options})]] ho sakti hai, isliye "
        "address update hote hi aapse din poochhenge.",
        "ta": "அடுத்த 3 நாட்களுக்குள் மட்டுமே (ஞாயிறு தவிர)[[ ({options})]] மீண்டும் டெலிவரி செய்ய முடியும். "
        "முகவரியை அப்டேட் செய்தவுடன் ஒரு நாளைக் கேட்கிறோம்.",
    },
    # Right after the address was saved: the delivery day noted earlier, read back for its own yes.
    "confirm_reattempt_next": {
        "en": "Now the delivery: we'll schedule it for[[ {date}]][[, {slot}]]. " + _YES_NO["en"],
        "hi": "अब डिलीवरी: इसे[[ {date}]][[, {slot}]] के लिए तय करें। " + _YES_NO["hi"],
        "hinglish": "Ab delivery: ise[[ {date}]][[, {slot}]] ke liye schedule karein. " + _YES_NO["hinglish"],
        "ta": "இப்போது டெலிவரி:[[ {date}]][[, {slot}]] அன்று திட்டமிடுகிறோம். " + _YES_NO["ta"],
    },
    "confirm_reattempt_sunday": {
        "en": "Now the delivery: we don't deliver on Sunday[[, {asked}]]. Shall we come on[[ {date}]][[, {slot}]] "
        "instead? Reply YES or NO.",
        "hi": "अब डिलीवरी: रविवार[[, {asked}]] को डिलीवरी नहीं होती। क्या हम[[ {date}]][[, {slot}]] को आएँ? "
        "'हाँ' या 'नहीं' में जवाब दें।",
        "hinglish": "Ab delivery: Ravivar[[, {asked}]] ko delivery nahi hoti. Kya hum[[ {date}]][[, {slot}]] ko "
        "aayein? 'Haan' ya 'Nahi' likhiye.",
        "ta": "இப்போது டெலிவரி: ஞாயிற்றுக்கிழமை[[, {asked}]] டெலிவரி இல்லை. அதற்குப் பதிலாக[[ {date}]][[, {slot}]] "
        "அன்று வரலாமா? 'ஆம்' அல்லது 'இல்லை' என்று பதில் அனுப்புங்கள்.",
    },
    "confirm_address": {
        "en": "Please check the address:\n[[{line1}\n]][[Landmark: {landmark}\n]][[City: {city}\n]]"
        "[[Pincode: {pincode}\n]]" + _YES_NO["en"],
        "hi": "कृपया पता जाँच लें:\n[[{line1}\n]][[लैंडमार्क: {landmark}\n]][[शहर: {city}\n]][[पिनकोड: {pincode}\n]]"
        + _YES_NO["hi"],
        "hinglish": "Please address check kar lijiye:\n[[{line1}\n]][[Landmark: {landmark}\n]][[City: {city}\n]]"
        "[[Pincode: {pincode}\n]]" + _YES_NO["hinglish"],
        "ta": "முகவரியைச் சரிபார்க்கவும்:\n[[{line1}\n]][[லேண்ட்மார்க்: {landmark}\n]][[நகரம்: {city}\n]]"
        "[[பின்கோடு: {pincode}\n]]" + _YES_NO["ta"],
    },
    "done_address": {
        "en": "✅ Done. Address updated:[[ {line1}]][[, near {landmark}]][[, {pincode}]]. The courier "
        "will use it on the next attempt.",
        "hi": "✅ हो गया। पता अपडेट कर दिया गया है:[[ {line1}]][[, {landmark} के पास]][[, {pincode}]]। "
        "अगली कोशिश में कूरियर इसी पते पर आएँगे।",
        "hinglish": "✅ Ho gaya. Address update ho gaya:[[ {line1}]][[, {landmark} ke paas]][[, {pincode}]]. "
        "Agli koshish mein courier isi address par aayenge.",
        "ta": "✅ முடிந்தது. முகவரி அப்டேட் செய்யப்பட்டது:[[ {line1}]][[, {landmark} அருகில்]]"
        "[[, {pincode}]]. அடுத்த முயற்சியில் கூரியர் இந்த முகவரிக்கு வருவார்.",
    },
    # --- Prepaid ----------------------------------------------------------------
    "offer_prepaid": {
        "en": "Would you like to pay[[ {amount}]] online instead? Dellivery will send you a secure "
        "payment link (UPI/card). Reply YES for the link, or tell me a day for cash delivery.",
        "hi": "क्या आप[[ {amount} का]] भुगतान ऑनलाइन करना चाहेंगे? Dellivery आपको सुरक्षित पेमेंट लिंक "
        "(UPI/कार्ड) भेजेगा। लिंक के लिए 'हाँ' लिखें, या कैश के लिए डिलीवरी का दिन बताइए।",
        "hinglish": "Kya aap[[ {amount} ka]] payment online karna chahenge? Dellivery aapko secure payment "
        "link (UPI/card) bhejega. Link ke liye 'Haan' likhiye, ya cash ke liye delivery ka din bataiye.",
        "ta": "[[{amount} ]]ஆன்லைனில் செலுத்த விரும்புகிறீர்களா? Dellivery உங்களுக்குப் பாதுகாப்பான "
        "பேமெண்ட் லிங்க் (UPI/கார்டு) அனுப்பும். லிங்க் வேண்டுமென்றால் 'ஆம்' என்று அனுப்புங்கள், "
        "அல்லது கேஷ் டெலிவரிக்கு ஒரு நாளைச் சொல்லுங்கள்.",
    },
    "confirm_prepaid": {
        "en": "Just to confirm: switch this order[[ ({amount})]] from cash on delivery to online "
        "payment? You'll get a secure link from Dellivery. " + _YES_NO["en"],
        "hi": "एक बार जाँच लें: इस ऑर्डर[[ ({amount})]] का भुगतान कैश ऑन डिलीवरी की जगह ऑनलाइन कर दें? "
        "आपको Dellivery से सुरक्षित लिंक मिलेगा। " + _YES_NO["hi"],
        "hinglish": "Ek baar check kar lijiye: is order[[ ({amount})]] ka payment cash on delivery ki "
        "jagah online kar dein? Aapko Dellivery se secure link milega. " + _YES_NO["hinglish"],
        "ta": "சரிபார்க்கவும்: இந்த ஆர்டரின்[[ ({amount})]] கட்டண முறையை கேஷ் ஆன் டெலிவரியிலிருந்து "
        "ஆன்லைனுக்கு மாற்றலாமா? Dellivery-யிடமிருந்து பாதுகாப்பான லிங்க் வரும். " + _YES_NO["ta"],
    },
    "done_prepaid": {
        "en": "✅ Done. Your order is switched to online payment.[[ Pay securely here: {link}]] Once "
        "paid, the courier won't need to collect cash.",
        "hi": "✅ हो गया। आपका ऑर्डर ऑनलाइन भुगतान पर बदल दिया गया है।[[ यहाँ सुरक्षित भुगतान करें: {link}]] "
        "भुगतान के बाद कूरियर को कैश लेने की ज़रूरत नहीं होगी।",
        "hinglish": "✅ Ho gaya. Aapka order online payment par switch ho gaya hai.[[ Yahan secure payment "
        "kijiye: {link}]] Payment ke baad courier ko cash lene ki zaroorat nahi hogi.",
        "ta": "✅ முடிந்தது. உங்கள் ஆர்டர் ஆன்லைன் பேமெண்ட்டுக்கு மாற்றப்பட்டது.[[ இங்கே பாதுகாப்பாகச் "
        "செலுத்துங்கள்: {link}]] பணம் செலுத்திய பிறகு கூரியர் கேஷ் வாங்க வேண்டியதில்லை.",
    },
    "action_not_allowed": {
        "en": "Sorry, that option isn't available for this order.[[ Here's what I can do: {options}.]]",
        "hi": "माफ़ कीजिए, इस ऑर्डर के लिए यह विकल्प उपलब्ध नहीं है।[[ आप ये चुन सकते हैं: {options}।]]",
        "hinglish": "Sorry, is order ke liye ye option available nahi hai.[[ Aap ye chun sakte hain: {options}.]]",
        "ta": "மன்னிக்கவும், இந்த ஆர்டருக்கு இந்த வசதி இல்லை.[[ நீங்கள் தேர்வு செய்யக்கூடியவை: {options}.]]",
    },
    # --- Refusal / return ----------------------------------------------------------
    "confirm_rto": {
        "en": "No problem. Sometimes a family member places the order, so just checking. Reply YES "
        "to return it to the seller, or tell me a day if you'd like it delivered.",
        "hi": "कोई बात नहीं। कभी-कभी परिवार का कोई सदस्य ऑर्डर कर देता है, इसलिए एक बार पूछ रहे हैं। "
        "पार्सल सेलर को लौटाने के लिए 'हाँ' लिखें, या लेना हो तो डिलीवरी का दिन बताइए।",
        "hinglish": "Koi baat nahi. Kabhi kabhi ghar ka koi aur order kar deta hai, isliye ek baar pooch "
        "rahe hain. Parcel seller ko wapas bhejne ke liye 'Haan' likhiye, ya lena ho toh delivery ka "
        "din bataiye.",
        "ta": "பரவாயில்லை. சில நேரங்களில் குடும்பத்தில் யாராவது ஆர்டர் செய்திருப்பார்கள், அதனால் "
        "ஒருமுறை கேட்கிறோம். விற்பனையாளருக்குத் திருப்பி அனுப்ப 'ஆம்' என்று அனுப்புங்கள், அல்லது "
        "டெலிவரி வேண்டுமென்றால் ஒரு நாளைச் சொல்லுங்கள்.",
    },
    "done_rto": {
        "en": "Done. The parcel will be returned to the seller. Thank you for letting us know.",
        "hi": "हो गया। पार्सल सेलर को वापस भेज दिया जाएगा। बताने के लिए धन्यवाद।",
        "hinglish": "Ho gaya. Parcel seller ko wapas bhej diya jayega. Batane ke liye shukriya.",
        "ta": "முடிந்தது. பார்சல் விற்பனையாளருக்குத் திருப்பி அனுப்பப்படும். தெரிவித்ததற்கு நன்றி.",
    },
    "keep_or_return": {
        "en": "Would you like to keep the order, or return it to the seller? Reply with a day for "
        "delivery, or 'return'.",
        "hi": "क्या आप ऑर्डर लेना चाहेंगे, या इसे सेलर को लौटाना है? डिलीवरी के लिए दिन बताइए, या 'वापस' लिखें।",
        "hinglish": "Kya aap order lena chahenge, ya seller ko wapas bhejna hai? Delivery ke liye din "
        "bataiye, ya 'wapas' likhiye.",
        "ta": "ஆர்டரை வாங்கிக்கொள்கிறீர்களா, அல்லது விற்பனையாளருக்குத் திருப்பி அனுப்பலாமா? டெலிவரிக்கு "
        "ஒரு நாளைச் சொல்லுங்கள், அல்லது 'ரிட்டர்ன்' என்று அனுப்புங்கள்.",
    },
    # --- Safety paths --------------------------------------------------------------
    "opt_out_ack": {
        "en": "You're unsubscribed. You will not receive any more messages about this delivery.",
        "hi": "ठीक है। इस डिलीवरी के बारे में अब आपको कोई मैसेज नहीं भेजा जाएगा।",
        "hinglish": "Theek hai. Is delivery ke baare mein ab aapko koi message nahi bheja jayega.",
        "ta": "சரி. இந்த டெலிவரி பற்றி இனி உங்களுக்கு எந்த மெசேஜும் அனுப்பப்படாது.",
    },
    "abuse_close": {
        "en": "I'm sorry for the trouble. I'll stop here. If you need help with this delivery, please "
        "call our team[[ on {ops_contact}]].",
        "hi": "असुविधा के लिए हमें खेद है। हम यहीं बातचीत रोक रहे हैं। इस डिलीवरी में मदद के लिए कृपया "
        "हमारी टीम को कॉल करें[[: {ops_contact}]]।",
        "hinglish": "Asuvidha ke liye maafi chahte hain. Hum yahin baat rok rahe hain. Is delivery mein "
        "madad ke liye hamari team ko call kijiye[[: {ops_contact}]].",
        "ta": "சிரமத்திற்கு மன்னிக்கவும். இங்கேயே உரையாடலை நிறுத்திக்கொள்கிறோம். இந்த டெலிவரி பற்றி உதவி "
        "தேவைப்பட்டால் எங்கள் குழுவை அழையுங்கள்[[: {ops_contact}]].",
    },
    "redirect": {
        "en": "Sorry, I can only help with this delivery. When should we deliver? Reply with a day "
        "and time (e.g. 'tomorrow evening'), or send the correct address if it was wrong.",
        "hi": "माफ़ कीजिए, हम सिर्फ़ इस डिलीवरी में मदद कर सकते हैं। डिलीवरी कब करें? दिन और समय "
        "लिखें (जैसे 'कल शाम'), या पता गलत हो तो सही पता भेजें।",
        "hinglish": "Sorry, hum sirf is delivery mein madad kar sakte hain. Delivery kab karein? Din "
        "aur time likhiye (jaise 'kal shaam'), ya address galat ho toh sahi address bhejiye.",
        "ta": "மன்னிக்கவும், இந்த டெலிவரி தொடர்பாக மட்டுமே உதவ முடியும். எப்போது டெலிவரி செய்யலாம்? "
        "நாள், நேரம் அனுப்புங்கள் (உதா: 'நாளை மாலை'), அல்லது முகவரி தவறு என்றால் சரியான முகவரியை "
        "அனுப்புங்கள்.",
    },
    "no_promise": {
        "en": "Sorry, I can't offer discounts, refunds or free delivery. I can re-schedule the "
        "delivery for a day that suits you, or return the parcel to the seller. Which would you like?",
        "hi": "माफ़ कीजिए, हम कोई छूट, रिफंड या मुफ़्त डिलीवरी नहीं दे सकते। हम आपकी सुविधा के दिन "
        "डिलीवरी दोबारा तय कर सकते हैं, या पार्सल सेलर को लौटा सकते हैं। आप क्या चाहेंगे?",
        "hinglish": "Sorry, hum koi discount, refund ya free delivery nahi de sakte. Hum aapki pasand ke "
        "din delivery dobara schedule kar sakte hain, ya parcel seller ko wapas bhej sakte hain. Aap "
        "kya chahenge?",
        "ta": "மன்னிக்கவும், தள்ளுபடி, ரீஃபண்ட் அல்லது இலவச டெலிவரி எதுவும் வழங்க முடியாது. உங்களுக்கு "
        "வசதியான நாளில் மீண்டும் டெலிவரி செய்யலாம், அல்லது பார்சலை விற்பனையாளருக்குத் திருப்பி "
        "அனுப்பலாம். எதை விரும்புகிறீர்கள்?",
    },
    "human_handoff": {
        "en": "I'm passing this to our delivery team. Someone will get back to you soon.[[ You can "
        "also call {ops_contact}.]]",
        "hi": "हम आपकी बात अपनी डिलीवरी टीम तक पहुँचा रहे हैं। टीम का कोई सदस्य जल्द आपसे संपर्क करेगा।"
        "[[ आप {ops_contact} पर कॉल भी कर सकते हैं।]]",
        "hinglish": "Hum aapki baat apni delivery team tak pahuncha rahe hain. Team ka koi member jaldi "
        "aapse contact karega.[[ Aap {ops_contact} par call bhi kar sakte hain.]]",
        "ta": "உங்கள் கோரிக்கையை எங்கள் டெலிவரி குழுவிடம் அனுப்புகிறோம். குழுவிலிருந்து ஒருவர் விரைவில் "
        "உங்களைத் தொடர்பு கொள்வார்.[[ நீங்கள் {ops_contact} என்ற எண்ணையும் அழைக்கலாம்.]]",
    },
    "reminder": {
        "en": _Variant(
            "Hi[[ {name}]], a quick reminder about your[[ {brand}]] order 📦 that we couldn't deliver. "
            "Reply here to pick a new delivery day or fix the address. " + _STOP["en"],
            "Hello[[ {name}]], this is a reminder about your[[ {brand}]] order that we could not "
            "deliver. Please reply here to choose a new delivery day or correct the address. "
            + _STOP["en"],
        ),
        "hi": _Variant(
            "नमस्ते[[ {name} जी]], आपके[[ {brand}]] ऑर्डर की याद दिला रहे हैं 📦 जो डिलीवर नहीं हो पाया। "
            "नया दिन चुनने या पता ठीक करने के लिए यहाँ जवाब दें। " + _STOP["hi"],
            "नमस्कार[[ {name} जी]], आपके[[ {brand}]] ऑर्डर के संबंध में स्मरण संदेश, जो डिलीवर नहीं हो "
            "सका। कृपया नया दिन चुनने या पता सुधारने के लिए यहाँ जवाब दें। " + _STOP["hi"],
        ),
        "hinglish": _Variant(
            "Namaste[[ {name} ji]], aapke[[ {brand}]] order ki yaad dila rahe hain 📦 jo deliver nahi "
            "ho paya. Naya din chunne ya address theek karne ke liye yahan reply kijiye. "
            + _STOP["hinglish"],
            "Namaskar[[ {name} ji]], aapke[[ {brand}]] order ke baare mein reminder, jo deliver nahi "
            "ho saka. Kripya naya din chunne ya address theek karne ke liye yahan reply kijiye. "
            + _STOP["hinglish"],
        ),
        "ta": _Variant(
            "வணக்கம்[[ {name}]], டெலிவரி ஆகாத உங்கள்[[ {brand}]] ஆர்டர் பற்றிய நினைவூட்டல் 📦 புதிய "
            "டெலிவரி நாளைத் தேர்வு செய்ய அல்லது முகவரியைச் சரிசெய்ய இங்கே பதில் அனுப்புங்கள். "
            + _STOP["ta"],
            "வணக்கம்[[ {name}]], டெலிவரி செய்ய இயலாத உங்கள்[[ {brand}]] ஆர்டர் பற்றிய நினைவூட்டல். "
            "புதிய டெலிவரி நாளைத் தேர்வு செய்ய அல்லது முகவரியைச் சரிசெய்ய இங்கே பதில் அனுப்பவும். "
            + _STOP["ta"],
        ),
    },
    "didnt_understand": {
        "en": "Sorry, I didn't get that. Please tell me a day and time for delivery (e.g. 'tomorrow "
        "evening'), or ask to talk to our team.",
        "hi": "माफ़ कीजिए, बात समझ नहीं आई। डिलीवरी के लिए दिन और समय लिखें (जैसे 'कल शाम'), या हमारी "
        "टीम से बात करनी हो तो बताइए।",
        "hinglish": "Sorry, baat samajh nahi aayi. Delivery ke liye din aur time likhiye (jaise 'kal "
        "shaam'), ya hamari team se baat karni ho toh bataiye.",
        "ta": "மன்னிக்கவும், புரியவில்லை. டெலிவரிக்கு நாள், நேரம் அனுப்புங்கள் (உதா: 'நாளை மாலை'), "
        "அல்லது எங்கள் குழுவுடன் பேச வேண்டுமென்றால் சொல்லுங்கள்.",
    },
    "ask_what_change": {
        "en": "No problem. What would you like to change?",
        "hi": "कोई बात नहीं। आप क्या बदलना चाहेंगे?",
        "hinglish": "Koi baat nahi. Aap kya badalna chahenge?",
        "ta": "பரவாயில்லை. எதை மாற்ற வேண்டும்?",
    },
    "writeback_failed": {
        "en": "Sorry, our system couldn't save this right now. I've passed it to our team and they "
        "will follow up with you.[[ For help, call {ops_contact}.]]",
        "hi": "माफ़ कीजिए, हमारे सिस्टम में अभी इसे सेव नहीं किया जा सका। हमने इसे अपनी टीम को सौंप दिया "
        "है, वे आपसे संपर्क करेंगे।[[ मदद के लिए {ops_contact} पर कॉल करें।]]",
        "hinglish": "Sorry, hamare system mein abhi ise save nahi kiya ja saka. Humne ise apni team ko "
        "de diya hai, woh aapse contact karenge.[[ Madad ke liye {ops_contact} par call kijiye.]]",
        "ta": "மன்னிக்கவும், எங்கள் சிஸ்டத்தில் இப்போது இதைச் சேமிக்க முடியவில்லை. இதை எங்கள் "
        "குழுவிடம் ஒப்படைத்துள்ளோம், அவர்கள் உங்களைத் தொடர்பு கொள்வார்கள்.[[ உதவிக்கு {ops_contact} "
        "அழையுங்கள்.]]",
    },
    # The customer asks for a delivery (or an address / payment change) after the return was confirmed.
    "already_rto": {
        "en": "This parcel is already being returned to the seller, so I can't book a new delivery for it."
        "[[ If you still want it, please call {ops_contact}.]]",
        "hi": "यह पार्सल पहले ही सेलर को लौटाया जा रहा है, इसलिए इसकी नई डिलीवरी तय नहीं हो सकती।"
        "[[ अगर आपको यह अब भी चाहिए, तो कृपया {ops_contact} पर कॉल करें।]]",
        "hinglish": "Ye parcel pehle hi seller ko wapas bheja ja raha hai, isliye iski nayi delivery schedule "
        "nahi ho sakti.[[ Agar aapko ye abhi bhi chahiye, toh {ops_contact} par call kijiye.]]",
        "ta": "இந்தப் பார்சல் ஏற்கனவே விற்பனையாளருக்குத் திருப்பி அனுப்பப்படுகிறது, அதனால் புதிய டெலிவரி "
        "பதிவு செய்ய முடியாது.[[ இன்னும் வேண்டுமென்றால் {ops_contact} அழையுங்கள்.]]",
    },
    # The TMS did not confirm the write in time. It may still land, so never say it failed.
    "writeback_pending": {
        "en": "I've sent your request, but our system hasn't confirmed it yet. Our team is checking and will "
        "make sure it's done. You don't need to do anything.[[ For help, call {ops_contact}.]]",
        "hi": "हमने आपका अनुरोध भेज दिया है, पर हमारे सिस्टम से अभी पुष्टि नहीं मिली है। हमारी टीम इसे देख रही है "
        "और काम पूरा करवाएगी। आपको कुछ और करने की ज़रूरत नहीं है।[[ मदद के लिए {ops_contact} पर कॉल करें।]]",
        "hinglish": "Humne aapki request bhej di hai, par hamare system se abhi confirmation nahi mila hai. "
        "Hamari team ise check kar rahi hai aur kaam poora karwayegi. Aapko kuch aur karne ki zaroorat nahi "
        "hai.[[ Madad ke liye {ops_contact} par call kijiye.]]",
        "ta": "உங்கள் கோரிக்கையை அனுப்பிவிட்டோம், ஆனால் எங்கள் சிஸ்டத்திலிருந்து இன்னும் உறுதிப்படுத்தல் "
        "வரவில்லை. எங்கள் குழு இதைச் சரிபார்த்து முடித்து வைக்கும். நீங்கள் வேறு எதுவும் செய்ய வேண்டியதில்லை."
        "[[ உதவிக்கு {ops_contact} அழையுங்கள்.]]",
    },
    "already_done": {
        "en": "This is already done[[: {summary}]]. Anything else I can help with?",
        "hi": "यह पहले ही हो चुका है[[: {summary}]]। क्या और कोई मदद चाहिए?",
        "hinglish": "Ye pehle hi ho chuka hai[[: {summary}]]. Aur koi madad chahiye?",
        "ta": "இது ஏற்கனவே முடிந்துவிட்டது[[: {summary}]]. வேறு ஏதாவது உதவி தேவையா?",
    },
    # After a resolution the chat can't be locked (WhatsApp always lets the customer type), so the bot
    # stops answering instead: one wrap-up line for the first reply that asks for nothing new, then
    # silence for "ok" / "thanks"; an unclear message gets one `after_done_hint`, never a loop.
    "all_set": {
        "en": "All done[[: {summary}]]. If you need to change anything, just send the new day or address here.",
        "hi": "सब हो गया है[[: {summary}]]। कुछ बदलना हो तो नया दिन या पता यहीं भेज दें।",
        "hinglish": "Sab ho gaya hai[[: {summary}]]. Kuch badalna ho toh naya din ya address yahin bhej dijiye.",
        "ta": "எல்லாம் முடிந்துவிட்டது[[: {summary}]]. ஏதாவது மாற்ற வேண்டுமென்றால், புதிய நாள் அல்லது முகவரியை "
        "இங்கேயே அனுப்புங்கள்.",
    },
    # The same wrap-up after a return to seller: nothing can be re-booked, so no invitation to change.
    "all_set_rto": {
        "en": "All done: the parcel is being returned to the seller. Thank you![[ For anything else, call "
        "{ops_contact}.]]",
        "hi": "सब हो गया है: पार्सल सेलर को वापस भेजा जा रहा है। धन्यवाद![[ और किसी मदद के लिए {ops_contact} पर "
        "कॉल करें।]]",
        "hinglish": "Sab ho gaya hai: parcel seller ko wapas bheja ja raha hai. Shukriya![[ Aur kisi madad ke "
        "liye {ops_contact} par call kijiye.]]",
        "ta": "எல்லாம் முடிந்துவிட்டது: பார்சல் விற்பனையாளருக்குத் திருப்பி அனுப்பப்படுகிறது. நன்றி![[ வேறு "
        "உதவிக்கு {ops_contact} அழையுங்கள்.]]",
    },
    # An unclear message after the wrap-up ("will the courier call first?"): answered once, so a real
    # question is never ignored, but the bot doesn't repeat itself to every message.
    "after_done_hint": {
        "en": "Sorry, I didn't get that. Your request is already done[[: {summary}]]. To change it, send the new "
        "day or address, or ask to talk to our team.",
        "hi": "माफ़ कीजिए, बात समझ नहीं आई। आपका अनुरोध पूरा हो चुका है[[: {summary}]]। बदलना हो तो नया दिन या "
        "पता भेजें, या हमारी टीम से बात करनी हो तो बताइए।",
        "hinglish": "Sorry, baat samajh nahi aayi. Aapki request ho chuki hai[[: {summary}]]. Badalna ho toh "
        "naya din ya address bhejiye, ya hamari team se baat karni ho toh bataiye.",
        "ta": "மன்னிக்கவும், புரியவில்லை. உங்கள் கோரிக்கை ஏற்கனவே முடிந்துவிட்டது[[: {summary}]]. மாற்ற "
        "வேண்டுமென்றால் புதிய நாள் அல்லது முகவரியை அனுப்புங்கள், அல்லது எங்கள் குழுவுடன் பேச வேண்டுமென்றால் "
        "சொல்லுங்கள்.",
    },
    # "hi" / "who is this?" / "is this a scam?": say who we are and what we need.
    "who_we_are": {
        "en": "This is Dellivery, the delivery partner for your[[ {brand}]] order. Our courier couldn't "
        "complete the delivery, and I can help you fix that here. When should we deliver? Reply with a day "
        "and time (e.g. 'tomorrow evening'), or send the correct address.",
        "hi": "यह Dellivery है, आपके[[ {brand}]] ऑर्डर की डिलीवरी करने वाली कंपनी। हमारा कूरियर डिलीवरी पूरी "
        "नहीं कर पाया, हम यहीं इसे ठीक करने में आपकी मदद कर सकते हैं। डिलीवरी कब करें? दिन और समय लिखें "
        "(जैसे 'कल शाम'), या सही पता भेजें।",
        "hinglish": "Ye Dellivery hai, aapke[[ {brand}]] order ki delivery company. Hamara courier delivery "
        "poori nahi kar paya, hum yahin ise theek karne mein madad kar sakte hain. Delivery kab karein? Din "
        "aur time likhiye (jaise 'kal shaam'), ya sahi address bhejiye.",
        "ta": "இது Dellivery, உங்கள்[[ {brand}]] ஆர்டரின் டெலிவரி நிறுவனம். எங்கள் கூரியரால் டெலிவரி செய்ய "
        "முடியவில்லை; அதை இங்கேயே சரிசெய்ய உதவுகிறோம். எப்போது டெலிவரி செய்யலாம்? நாள், நேரம் "
        "அனுப்புங்கள் (உதா: 'நாளை மாலை'), அல்லது சரியான முகவரியை அனுப்புங்கள்.",
    },
    # "I already paid": we can't see it, so the desk checks; the order is not switched and no link is sent.
    "already_paid": {
        "en": "Thanks for telling us. This order still shows cash on delivery[[ ({amount})]] on our side, "
        "so I've asked our team to check your payment. They'll get back to you soon.[[ You can also call "
        "{ops_contact}.]] Meanwhile, you can tell me a day and time for the delivery.",
        "hi": "बताने के लिए धन्यवाद। हमारे सिस्टम में यह ऑर्डर अभी भी कैश ऑन डिलीवरी[[ ({amount})]] दिख रहा है, "
        "इसलिए हमने अपनी टीम से आपका भुगतान जाँचने को कहा है। वे जल्द आपसे संपर्क करेंगे।[[ आप "
        "{ops_contact} पर कॉल भी कर सकते हैं।]] तब तक आप डिलीवरी का दिन और समय बता सकते हैं।",
        "hinglish": "Batane ke liye shukriya. Hamare system mein ye order abhi bhi cash on delivery"
        "[[ ({amount})]] dikh raha hai, isliye humne team ko aapka payment check karne ko kaha hai. Woh "
        "jaldi aapse contact karenge.[[ Aap {ops_contact} par call bhi kar sakte hain.]] Tab tak aap "
        "delivery ka din aur time bata sakte hain.",
        "ta": "தெரிவித்ததற்கு நன்றி. எங்கள் சிஸ்டத்தில் இந்த ஆர்டர் இன்னும் கேஷ் ஆன் டெலிவரி[[ ({amount})]] "
        "என்றே காட்டுகிறது, அதனால் நீங்கள் செலுத்தியதைச் சரிபார்க்க எங்கள் குழுவிடம் கூறியுள்ளோம். அவர்கள் "
        "விரைவில் உங்களைத் தொடர்பு கொள்வார்கள்.[[ நீங்கள் {ops_contact} என்ற எண்ணையும் அழைக்கலாம்.]] "
        "அதுவரை, டெலிவரிக்கான நாள், நேரத்தைச் சொல்லலாம்.",
    },
    "agent_joined": {
        "en": "A member of our delivery team has joined the chat.",
        "hi": "हमारी डिलीवरी टीम के एक सदस्य चैट में जुड़ गए हैं।",
        "hinglish": "Hamari delivery team ke ek member chat mein jud gaye hain.",
        "ta": "எங்கள் டெலிவரி குழுவைச் சேர்ந்த ஒருவர் சாட்டில் இணைந்துள்ளார்.",
    },
    "agent_left": {
        "en": "Our team member has left the chat. Write here if you need anything else for this delivery.",
        "hi": "हमारी टीम के सदस्य चैट से चले गए हैं। इस डिलीवरी में और मदद चाहिए तो यहीं लिखें।",
        "hinglish": "Hamari team ke member chat se chale gaye hain. Is delivery mein aur madad chahiye "
        "toh yahin likhiye.",
        "ta": "எங்கள் குழு உறுப்பினர் சாட்டிலிருந்து வெளியேறினார். இந்த டெலிவரி பற்றி மேலும் உதவி "
        "தேவைப்பட்டால் இங்கே எழுதுங்கள்.",
    },
    # --- Outbound voice call (spoken, so no emoji and no links) -------------------
    "voice_menu": {
        "en": "Hello, this is Dellivery. Your[[ {brand}]] parcel could not be delivered. Press 1 for "
        "delivery[[ on {date}]] morning, 2 for[[ {date}]] evening, 3 to talk to our team, or 9 to "
        "return the parcel.",
        "hi": "नमस्ते, Dellivery से बोल रहे हैं। आपका[[ {brand}]] पार्सल डिलीवर नहीं हो पाया।"
        "[[ {date}]] सुबह डिलीवरी के लिए 1 दबाएँ,[[ {date}]] शाम के लिए 2, हमारी टीम से बात करने के लिए "
        "3, और पार्सल लौटाने के लिए 9 दबाएँ।",
        "hinglish": "Namaste, Dellivery se bol rahe hain. Aapka[[ {brand}]] parcel deliver nahi ho paya."
        "[[ {date}]] subah delivery ke liye 1 dabaiye,[[ {date}]] shaam ke liye 2, hamari team se baat "
        "karne ke liye 3, aur parcel wapas bhejne ke liye 9 dabaiye.",
        "ta": "வணக்கம், Dellivery-யிலிருந்து அழைக்கிறோம். உங்கள்[[ {brand}]] பார்சலை டெலிவரி செய்ய "
        "முடியவில்லை.[[ {date}]] காலை டெலிவரிக்கு 1 அழுத்துங்கள்,[[ {date}]] மாலைக்கு 2, எங்கள் "
        "குழுவுடன் பேச 3, பார்சலைத் திருப்பி அனுப்ப 9 அழுத்துங்கள்.",
    },
    "voice_reprompt": {
        "en": "Sorry, I didn't catch that.",
        "hi": "माफ़ कीजिए, यह विकल्प समझ नहीं आया।",
        "hinglish": "Sorry, ye option samajh nahi aaya.",
        "ta": "மன்னிக்கவும், அந்தத் தேர்வு புரியவில்லை.",
    },
}

KEYS: tuple[str, ...] = tuple(_TEMPLATES)

# Rendering ---------------------------------------------------------------------

_SEGMENT = re.compile(r"\[\[(.*?)\]\]", re.DOTALL)
_EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿⬀-⯿️‍]")
_FORMATTER = string.Formatter()


def _field_names(fragment: str) -> list[str]:
    return [name for _, name, _, _ in _FORMATTER.parse(fragment) if name]


def _indian_grouping(n: int) -> str:
    """1234567 -> '12,34,567' (lakh/crore grouping)."""
    s = str(abs(n))
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        s = ",".join(groups + [tail])
    return ("-" if n < 0 else "") + s


def _format_amount(value: Any) -> str:
    """Numbers (or numeric strings) become '₹1,299' / '₹1,299.50'; anything else is kept as is."""
    if isinstance(value, bool):
        return str(value)
    try:
        amount = Decimal(str(value).replace(",", "").strip())
    except InvalidOperation:
        return str(value)
    if not amount.is_finite():
        return str(value)
    whole = int(amount)
    if amount == whole:
        return f"₹{_indian_grouping(whole)}"
    paise = abs(amount - whole).quantize(Decimal("0.01"))
    return f"₹{_indian_grouping(whole)}{str(paise)[1:]}"


def _display(field: str, value: Any) -> str:
    """Turn one keyword argument into display text ('' means missing)."""
    if value is None:
        return ""
    if field == "amount" and str(value).strip():
        return _format_amount(value)
    if isinstance(value, (list, tuple, set, frozenset)):
        items = value if not isinstance(value, (set, frozenset)) else sorted(value, key=str)
        return " / ".join(str(v).strip() for v in items if v is not None and str(v).strip())
    return str(value).strip()


class _Blank(dict):
    """format_map mapping that renders unknown fields as empty strings."""

    def __missing__(self, key: str) -> str:
        return ""


def _normalise(text: str) -> str:
    """Tidy whitespace and punctuation left behind by blanks or stripped emoji."""
    lines = []
    for line in text.split("\n"):
        line = re.sub(r"[ \t]{2,}", " ", line)
        line = re.sub(r"[ \t]+([,.!?।;])", r"\1", line)
        line = re.sub(r",(\s*,)+", ",", line)
        line = re.sub(r":\s*,\s*", ": ", line)
        line = re.sub(r":\s*([.।])", r"\1", line)
        line = re.sub(r"(?<!\.)\.\.(?!\.)", ".", line)
        line = re.sub(r"।।", "।", line)
        lines.append(line.strip())
    return "\n".join(lines).strip()


def _template_for(key: str, lang: str, tone: str) -> str:
    entry = _TEMPLATES[key]
    text = entry.get(lang) or entry[DEFAULT_LANGUAGE]
    if isinstance(text, _Variant):
        return text.formal if tone == "formal" else text.friendly
    return text


def render(key: str, lang: str, *, tone: str = DEFAULT_TONE, **kw: Any) -> str:
    """Render template `key` in `lang` with the given keyword arguments.

    Unknown languages fall back to English and unknown tones to friendly.
    Missing or empty keyword arguments never raise: optional ``[[...]]``
    segments that depend on them are dropped, and bare fields render blank.
    Formal tone never contains emoji. Raises KeyError for an unknown `key`,
    which is a programming error rather than a runtime condition.
    """
    if key not in _TEMPLATES:
        raise KeyError(f"unknown template key: {key!r}")
    lang = lang if lang in LANGUAGES else DEFAULT_LANGUAGE
    tone = tone if tone in TONES else DEFAULT_TONE
    template = _template_for(key, lang, tone)

    values = _Blank({name: _display(name, value) for name, value in kw.items()})

    def keep_segment(match: re.Match[str]) -> str:
        fragment = match.group(1)
        return fragment if all(values.get(name) for name in _field_names(fragment)) else ""

    template = _SEGMENT.sub(keep_segment, template)
    text = template.format_map(values)
    if tone == "formal":
        text = _EMOJI.sub("", text)
    return _normalise(text)

