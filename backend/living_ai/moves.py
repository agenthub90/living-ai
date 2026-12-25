"""What her hand does with a sentence, when whoever answers did not say: what she was asked to do with it, then what her own words
call for, and now and then the hand of somebody who explains. Only movements the character has (avatar_service/gestures.py)."""
import random
import re

_w = lambda *words: re.compile(r"(?<![א-ת])[ושהבלכמ]{0,2}(?:" + "|".join(words) + r")(?![א-ת])")
ASKED = (                                               # the user asks for the movement itself
    ("wave", _w("נופפי", "תנופפי", "לנופף", "נפנפי", "תנפנפי", "לנפנף")),
    ("good", _w("לייק", "אגודל", "אגודל למעלה")),
    ("two", _w("שתי אצבעות", "שתיים באצבעות", "סימן ניצחון")),
    ("count", _w("אצבע אחת", "תרימי אצבע", "הרימי אצבע")),
    ("heart", _w("יד על הלב")),
    ("show", _w("תזיזי את הידיים", "תזיזי את היד", "תרימי יד", "הרימי יד", "תרימי את היד", "תראי לי את היד", "תזוזי")),
)
SAID = (                                                # her own words
    ("wave", _w("שלום", "היי", "להתראות", "ביי", "נתראה", "לילה טוב", "בוקר טוב", "ערב טוב", "צהריים טובים", "ברוך הבא", "ברוכים הבאים")),
    ("two", _w("שני דברים", "שתי אפשרויות", "שתי דרכים", "שתי סיבות", "שני סוגים", "שניים", "שתיים", "פעמיים")),
    ("count", _w("דבר אחד", "שים לב", "שימי לב", "חשוב לדעת", "חשוב לזכור", "חשוב מאוד", "קודם כול", "קודם כל", "ראשית", "נקודה חשובה", "העיקר")),
    ("shrug", _w("לא יודעת", "לא בטוחה", "אין לי מושג", "קשה לדעת", "קשה לומר", "קשה להגיד", "תלוי", "אולי", "לא ברור", "מי יודע")),
    ("heart", _w("תודה", "מצטערת", "סליחה", "מעריכה", "אוהבת", "מרגש", "מקווה", "בכיף", "שמחה", "נעים", "מבינה אותך")),
    ("good", _w("מעולה", "מצוין", "מצויין", "כל הכבוד", "נהדר", "יופי", "בוצע", "סגור", "בשמחה", "אין בעיה", "בהצלחה", "מושלם", "נשמע טוב", "הצליח")),
)
BEATS = ("show", "talk", "shrug", "turn")               # nothing in the words: as people move a hand while they explain (those she has)
BEAT_S, GAP_S, OFTEN = 1.8, 2.5, .6                     # a sentence this long; this long after her hand went down; how often then


def _first(table, text, have):
    return next((n for n, r in table if n in have and r.search(text)), None)


def asked(text, have):
    """The movement the user asked her for in these words, or None."""
    return _first(ASKED, text or "", have)


def said(text, have):
    return _first(SAID, text or "", have)


class Hands:
    """Chooses for one sentence after the other. have: name -> how many pictures it takes."""

    def __init__(self, rnd=random):
        self.rnd, self.last = rnd, None

    def pick(self, sentence, seconds, have, down_s, wanted=None):
        """seconds: how long the sentence sounds; down_s: for how long her hand has been down (None: it never came up in this
        answer); wanted: what was chosen for her. -> a name, or None."""
        if wanted in have:
            name = wanted
        elif (name := said(sentence, have)) and name == self.last:
            name = None                                 # not the same one twice in a row
        if not name and seconds >= BEAT_S and (down_s is None or down_s >= GAP_S) and self.rnd.random() < OFTEN:
            name = self.rnd.choice([b for b in BEATS if b in have and b != self.last] or [b for b in BEATS if b in have] or [None])
        self.last = name or self.last
        return name
