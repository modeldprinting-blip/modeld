"""
Model D — разбирање на барањето (само stdlib).

Проблем што го решава: корисниците често пишуваат македонски со латиница ("zhelka na karpa"),
а AI тоа погрешно го чита како англиски ("karpa" -> carpet). Затоа:
  * latin_to_cyr: македонска латиница -> кирилица (се праќа до AI како помош, не наместо оригиналот)
  * GLOSSARY: речник на чести предмети за печатење (мк -> en)
  * subject_score: детерминистичка проверка дали предметот што го разбрал AI е од зборовите на корисникот
    (споредба преку "скелет" што е ист за кирилица и латиница: ж/zh/ž -> z, ч/ch/č/ц/c -> c ...)
"""
import re

# ------------------------------------------------------------------ транслитерација
_MULTI = [("dzh", "џ"), ("dž", "џ"), ("zh", "ж"), ("sh", "ш"), ("ch", "ч"), ("kj", "ќ"), ("gj", "ѓ"),
          ("lj", "љ"), ("nj", "њ"), ("dz", "ѕ")]
_SINGLE = {"a": "а", "b": "б", "c": "ц", "d": "д", "e": "е", "f": "ф", "g": "г", "h": "х", "i": "и", "j": "ј",
           "k": "к", "l": "л", "m": "м", "n": "н", "o": "о", "p": "п", "q": "к", "r": "р", "s": "с", "t": "т",
           "u": "у", "v": "в", "w": "в", "x": "кс", "y": "ј", "z": "з", "ž": "ж", "š": "ш", "č": "ч", "ć": "ќ",
           "ḱ": "ќ", "ǵ": "ѓ", "đ": "ѓ"}
_KEEP = {"mm", "cm", "m", "pla", "petg", "abs", "tpu", "stl", "gcode", "x", "3d", "2d", "cad", "usb", "led", "ok"}

_CYR = re.compile(r"[Ѐ-ӿ]")
_LAT = re.compile(r"[a-zA-Zžščćđḱǵ]")
_WORD_SPLIT = re.compile(r"([^\W\d_]+)", re.UNICODE)

_MK_MARKERS = {"na", "so", "za", "od", "vo", "da", "mi", "treba", "sakam", "napravi", "napraj", "sto", "shto", "što",
               "koj", "koja", "koe", "eden", "edna", "edno", "golem", "golema", "mal", "mala", "malo", "visina",
               "visok", "visoka", "shirina", "sirina", "dolzhina", "dolzina", "dlabochina", "ukras", "drzhach",
               "drzac", "kutija", "kako", "ili", "bez", "ima", "nema", "mnogu", "detali", "deteli", "dupka", "dupki",
               "zid", "zidovi", "ke", "kje", "go", "gi", "ja", "ne", "se", "bidat", "bide", "moze", "mozhe", "dom",
               "domashni", "uslovi", "nadvor", "vnatre", "plastika", "pechati", "pecati", "pechatenje"}
_EN_MARKERS = {"the", "and", "with", "of", "for", "make", "want", "please", "height", "width", "high", "tall",
               "inch", "inches", "need", "can", "you", "my", "this", "that", "is", "are", "to", "from", "into"}


def looks_latin_mk(text: str) -> bool:
    """Дали текстот е македонски напишан со латиница (а не англиски или кирилица)."""
    t = (text or "").strip()
    if not t:
        return False
    cyr = len(_CYR.findall(t))
    lat = len(_LAT.findall(t))
    if lat == 0 or cyr > 0.3 * (cyr + lat):
        return False
    words = re.findall(r"[a-zžščćđ]+", t.lower())
    mk = sum(1 for w in words if w in _MK_MARKERS)
    mk += sum(1 for w in words if re.search(r"(zh|sh|ch|kj|gj|dz|ž|š|č)", w))
    en = sum(1 for w in words if w in _EN_MARKERS)
    return mk >= 1 and mk > en


def _translit_word(w: str) -> str:
    low = w.lower()
    if low in _KEEP:
        return w
    out = []
    i = 0
    while i < len(low):
        for lat, cyr in _MULTI:
            if low.startswith(lat, i):
                out.append(cyr)
                i += len(lat)
                break
        else:
            ch = low[i]
            out.append(_SINGLE.get(ch, ch))
            i += 1
    return "".join(out)


def latin_to_cyr(text: str) -> str:
    """Македонска латиница -> кирилица. Бројки, единици (mm, cm) и материјали остануваат исти."""
    parts = _WORD_SPLIT.split(text or "")
    out = []
    for p in parts:
        if p and _LAT.search(p) and not _CYR.search(p):
            out.append(_translit_word(p))
        else:
            out.append(p)
    return "".join(out)


def with_cyr_hint(text: str) -> str:
    """Порака за AI: оригиналот + кирилична верзија ако е македонски на латиница."""
    if looks_latin_mk(text):
        return f"{text}\n[истото на кирилица: {latin_to_cyr(text)}]"
    return text


# ------------------------------------------------------------------ скелет за споредба
_CYR_SK = {"а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "ѓ": "g", "е": "e", "ж": "z", "з": "z", "ѕ": "z",
           "и": "i", "ј": "j", "к": "k", "л": "l", "љ": "l", "м": "m", "н": "n", "њ": "n", "о": "o", "п": "p",
           "р": "r", "с": "s", "т": "t", "ќ": "k", "у": "u", "ф": "f", "х": "h", "ц": "c", "ч": "c", "џ": "g",
           "ш": "s", "й": "j", "ы": "i", "э": "e", "ю": "ju", "я": "ja", "щ": "s", "ь": "", "ъ": "", "ё": "e"}
_LAT_SK_MULTI = [("dzh", "g"), ("dž", "g"), ("zh", "z"), ("sh", "s"), ("ch", "c"), ("kj", "k"), ("gj", "g"),
                 ("lj", "l"), ("nj", "n"), ("dz", "z")]
_LAT_SK_SINGLE = {"ž": "z", "š": "s", "č": "c", "ć": "k", "đ": "g", "ḱ": "k", "ǵ": "g", "y": "j", "w": "v",
                  "q": "k", "x": "ks"}


def skeleton(text: str) -> str:
    """Ист „скелет“ за кирилица и латиница: желка / zhelka / želka / zelka -> zelka."""
    t = (text or "").lower()
    t = "".join(_CYR_SK.get(ch, ch) for ch in t)
    for a, b in _LAT_SK_MULTI:
        t = t.replace(a, b)
    return "".join(_LAT_SK_SINGLE.get(ch, ch) for ch in t)


_STOP = set("""
на со за од во и или што кој која кое еден една едно мал мала мало малку голем голема големо многу
детален детална детално детали украс украсен украсна декоративен декоративна модел фигура предмет
the a an on with of and for in at to small big large little tiny huge cute detailed details many ornate
decorative decoration model figure figurine object item statue sculpture 3d printed printable solid
""".split())


def _content_words(phrase: str) -> list:
    words = []
    for w in re.findall(r"[^\W\d_]+", (phrase or "").lower()):
        if w in _STOP or skeleton(w) in _STOP or len(skeleton(w)) < 3:
            continue
        words.append(w)
    return words


def _stem(word: str) -> str:
    sk = skeleton(word)
    return sk[:max(3, min(len(sk) - 1, 5))]


def subject_score(subject_mk: str, subject_en: str, user_text: str):
    """Колку од зборовите на предметот (според AI) се наоѓаат во текстот на корисникот (0..1).
    Се зема подобриот од македонскиот и англискиот опис. None = нема што да се провери."""
    user_sk = skeleton(user_text)
    scores = []
    for phrase in (subject_mk, subject_en):
        words = _content_words(phrase)
        if not words:
            continue
        hits = sum(1 for w in words if _stem(w) in user_sk)
        scores.append(hits / len(words))
    return max(scores) if scores else None


SUBJECT_OK = 0.66

# ------------------------------------------------------------------ речник (се додава во упатството за AI)
GLOSSARY = (
    "желка=turtle, карпа=rock (НЕ carpet!), камен=stone, куче/кутре=dog/puppy, мачка/маче=cat/kitten, змеј=dragon, "
    "коњ=horse, птица=bird, риба=fish, зајак=rabbit, мечка/мече=bear/teddy bear, лав=lion, тигар=tiger, слон=elephant, "
    "був=owl, лисица=fox, волк=wolf, орел=eagle, пеперутка=butterfly, цвет=flower, дрво=tree, лист=leaf, жаба=frog, "
    "змија=snake, полжав=snail, пчела=bee, бубамара=ladybug, крокодил=crocodile, диносаурус=dinosaur, ајкула=shark, "
    "делфин=dolphin, октопод=octopus, пингвин=penguin, папагал=parrot, кокошка=hen, петел=rooster, свиња=pig, "
    "крава=cow, овца=sheep, коза=goat, магаре=donkey, глушец=mouse, верверица=squirrel, еж=hedgehog, лилјак=bat, "
    "кит=whale, рак=crab, школка=seashell, ѕвезда=star, срце=heart, месечина=moon, сонце=sun, облак=cloud, "
    "планина=mountain, замок=castle, куќа=house, кула=tower, мост=bridge, автомобил/кола=car, камион=truck, "
    "брод=ship, авион=airplane, ракета=rocket, робот=robot, витез=knight, ангел=angel, вештерка=witch, "
    "череп=skull, маска=mask, круна=crown, меч=sword, штит=shield, клуч=key, приврзок=keychain, ваза=vase, "
    "саксија=flower pot, чаша=cup, шолја=mug, чинија=plate, кутија=box, капак=lid, држач=holder, носач=bracket/mount, "
    "кука=hook, закачалка=hanger, рачка=handle, копче=button/knob, прстен=ring, цевка=tube/pipe, полица=shelf, "
    "органајзер=organizer, елка=Christmas tree, снешко=snowman, ирвас=reindeer, дедо мраз=Santa Claus, "
    "статуа/статуетка=statue, бисти/биста=bust, глава=head, рака=hand, нога=leg/foot, крило/крила=wing/wings, "
    "опашка=tail, рог/рогови=horn/horns, гнездо=nest, јајце=egg, печурка=mushroom, кактус=cactus, тиква=pumpkin, "
    "шах=chess, пион=pawn, коцка=cube/dice, топка=ball, ѕвонче=bell, свеќник=candle holder, фенер=lantern, "
    "украс=decoration, подлошка=coaster/washer, лампа=lamp, ламба=lamp"
)
