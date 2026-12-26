"""City for an Indian pincode, from its first three digits.

India Post gives every large city its own three-digit sorting code (560xxx is
Bengaluru, 411xxx is Pune...). When a customer sends a new address with only a
pincode, this lets the agent write the right city to the TMS instead of the
city of the original (failed) address. Only unambiguous city codes are listed;
anything else returns None and the caller keeps the city it already had.

The names match `nlu.canonical_city` so the two can be compared directly.
"""
from __future__ import annotations

_CITY_BY_PREFIX: dict[str, str] = {
    "110": "Delhi",
    "122": "Gurugram",
    "160": "Chandigarh",
    "208": "Kanpur",
    "226": "Lucknow",
    "302": "Jaipur",
    "380": "Ahmedabad",
    "390": "Vadodara",
    "395": "Surat",
    "400": "Mumbai",
    "411": "Pune",
    "440": "Nagpur",
    "452": "Indore",
    "462": "Bhopal",
    "500": "Hyderabad",
    "530": "Visakhapatnam",
    "560": "Bengaluru",
    "570": "Mysuru",
    "600": "Chennai",
    "625": "Madurai",
    "641": "Coimbatore",
    "682": "Kochi",
    "700": "Kolkata",
    "751": "Bhubaneswar",
    "800": "Patna",
}


def city_for_pincode(pincode: str | None) -> str | None:
    """"560038" -> "Bengaluru"; None for an unknown prefix or anything that is not 6 digits."""
    pin = (pincode or "").strip()
    if len(pin) != 6 or not pin.isdigit():
        return None
    return _CITY_BY_PREFIX.get(pin[:3])
