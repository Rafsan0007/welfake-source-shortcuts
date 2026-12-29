import re, collections

ARTEFACTS = collections.OrderedDict([
    ('Reuters dateline',      (r"\b[A-Z][A-Z .,/'\-]{1,50}\s*\(Reuters\)\s*[-–—]?\s*", 0)),
    ('Reuters mention',       (r"\(?\breuters\b\)?", re.I)),
    ('NYT title suffix',      (r"\s[-–—|]\s*the new york times\b", re.I)),
    ('NYT mention',           (r"\bnew york times\b|\bnytimes(\.com)?\b", re.I)),
    ('Breitbart',             (r"\s[-–—|]\s*breitbart\b|\bbreitbart( news)?(\.com)?\b", re.I)),
    ('21st Century Wire',     (r"\b21st century wire\b|\b21wire\b", re.I)),
    ('Featured image credit', (r"\bfeatured image[^.\n]{0,80}", re.I)),
    ('Photo / Getty credit',  (r"\bgetty images?\b|\b(photo|image|screenshot|screen capture)\s+(by|via|credit|courtesy of)\b[^.\n]{0,60}", re.I)),
    ('Media tag',             (r"[\(\[]\s*(videos?|images?|tweets?|photos?|watch|details|breaking|live)\s*[\)\]]|\bwatch\s*:", re.I)),
    ('Social embed',          (r"\bvia (youtube|twitter|facebook|instagram)\b|pic\.twitter\.com/\S+", re.I)),
    ('URL',                   (r"https?://\S+|www\.\S+|\b\S+\.(com|org|net)/\S*", re.I)),
    ('Twitter handle',        (r"(?<![\w.])@\w{2,}", 0)),
    ('Read more',             (r"\bread more\s*:[^\n]{0,80}", re.I)),
])
PAT = {k: re.compile(p, f) for k, (p, f) in ARTEFACTS.items()}
_ws = re.compile(r'\s+')
def mask(texts):
    out = []
    for t in texts:
        for p in PAT.values(): t = p.sub(' ', t)
        out.append(_ws.sub(' ', t).strip())
    return out
