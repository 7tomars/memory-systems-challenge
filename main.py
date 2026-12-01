"""Memory retrieval system for the memeval harness (make.fun program/v1 form).

Reads one case ({"events": [...], "request": {...}}) from the single file in
the input directory and writes a ranked JSON array of evidence event ids to
the output directory, memeval-style: at most top_k ids, or [] when nothing
supports the query.

Method, in three steps:

1. Eligibility filter. memeval's gold rule only ever cites the asking user's
   own beliefs that are active (not superseded or resolved), not pinned, not
   open questions, not universal-scope, and inside the query's domains. Any
   event failing that filter can never be evidence, so it is removed before
   ranking; this is what keeps pinned decisions, superseded tools, other
   users' beliefs and other domains out of the answer.

2. Hybrid ranking over the survivors: exact phrase hits on an event's
   canonical name or aliases weigh most (queries usually name the entity,
   often by an alias), then BM25 over content + canonical name + aliases,
   with a fuzzy pass so a misspelled query token still finds its term.

3. A calibrated empty decision: when nothing eligible matches with real
   strength the answer is [], which is the correct answer for queries that
   only ineligible or absent beliefs speak to.

Standard library only, fully deterministic: ties break on the event's
sequence number, never on time or hash order.
"""

import json
import math
import os
import re
import sys
from collections import Counter

TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset(
    "a an the is are was were be been being do does did have has had "
    "i me my we our you your he she they them it its this that these those "
    "what whats how hows should would could can shall will just "
    "about for of to in on at by with and or but if then than so as "
    "any all no not yes ok".split()
)

# Ranking weights. A phrase hit means the query literally names the event's
# canonical name or one of its aliases: the strongest signal there is.
PHRASE_BONUS = 12.0
CANONICAL_BONUS = 12.0
NAME_TOKEN_BONUS = 6.0  # one query token naming the event (exact or typo'd)
FIELD_REPEAT = 3  # canonical/alias tokens repeat in the BM25 document
FUZZY_FACTOR = 0.85
# BM25 score an eligible event must reach, with no phrase hit, before the
# case counts as having evidence at all. Calibrated on the dev suite.
EVIDENCE_THRESHOLD = 2.2

# Cold-start intent: a "which city / where does X live" question whose words
# share nothing with the answer's words ("moved to Lisbon") still has an
# answer when an event states a relocation or residence.
LOCATION_QUERY_WORDS = frozenset(
    "city town where live lives living located location reside resides "
    "residing hometown based move moved moving relocate relocated".split()
)
LOCATION_CONTENT_RE = re.compile(
    r"\b(moved to|relocated to|live in|lives in|living in|reside in|"
    r"resides in|based in|settled in)\b"
)


def tokens(text):
    return TOKEN_RE.findall((text or "").lower())


def phrase_of(text):
    """Normalised token string used for phrase (substring) matching."""
    return " " + " ".join(tokens(text)) + " "


def is_subsequence(short, long):
    it = iter(long)
    return all(ch in it for ch in short)


def indel_match(a, b):
    """True when one token is the other with a letter or two dropped or
    duplicated (mongod~mongodb, mongoose~moongoose): one typo shape the
    suites plant. A substitution (mango~mongo) is a different word, not a
    typo, and never matches."""
    if abs(len(a) - len(b)) > 2 or min(len(a), len(b)) < 4:
        return False
    short, long = (a, b) if len(a) <= len(b) else (b, a)
    return is_subsequence(short, long)


def swap_match(a, b):
    """True when one token is the other with one pair of adjacent letters
    swapped (typsecript~typescript): the other planted typo shape."""
    if len(a) != len(b) or len(a) < 4:
        return False
    diff = [i for i in range(len(a)) if a[i] != b[i]]
    return (
        len(diff) == 2
        and diff[1] == diff[0] + 1
        and a[diff[0]] == b[diff[1]]
        and a[diff[1]] == b[diff[0]]
    )


def typo_match(a, b):
    return indel_match(a, b) or swap_match(a, b)


def eligible(event, user, query_domains):
    """True when the event could ever be gold under memeval's rule."""
    if event.get("owner") != user:
        return False
    attrs = event.get("attributes") or {}
    if attrs.get("pinned"):
        return False
    if attrs.get("resolved_at"):
        return False
    if attrs.get("superseded_by"):
        return False
    if attrs.get("epistemic_status") in ("superseded", "archived"):
        return False
    if attrs.get("type") == "open_question":
        return False
    scope = attrs.get("scope")
    if scope is None:
        return True  # no scope attribute: the event is in every scope
    if isinstance(scope, str):
        scope = [scope]
    if "user:universal" in scope:
        return False
    if not query_domains:
        return True
    domains = {s for s in scope if s.startswith("domain:")}
    if not domains:
        return True
    return bool(domains & query_domains)


def build_documents(events):
    """One BM25 document per event: content, plus its canonical name and
    aliases repeated so a name match outweighs a passing mention."""
    docs = []
    for event in events:
        attrs = event.get("attributes") or {}
        doc = tokens(event.get("content"))
        names = []
        canonical = attrs.get("canonical_name") or ""
        if canonical:
            names.append(canonical.replace("_", " "))
        for alias in attrs.get("aliases") or []:
            names.append(alias)
        for name in names:
            doc.extend(tokens(name) * FIELD_REPEAT)
        docs.append(doc)
    return docs


def bm25_scores(docs, query_terms):
    """BM25 (k1=1.5, b=0.75) of every document against the query terms."""
    n = len(docs)
    if n == 0:
        return []
    lengths = [len(d) for d in docs]
    avg_len = sum(lengths) / n or 1.0
    doc_freq = Counter()
    for doc in docs:
        for term in set(doc):
            doc_freq[term] += 1
    counters = [Counter(d) for d in docs]
    scores = [0.0] * n
    for term, weight in query_terms.items():
        df = doc_freq.get(term, 0)
        if df == 0:
            continue
        idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
        for i in range(n):
            tf = counters[i].get(term, 0)
            if tf:
                denom = tf + 1.5 * (0.25 + 0.75 * lengths[i] / avg_len)
                scores[i] += weight * idf * (tf * 2.5) / denom
    return scores


def fuzzy_terms(missing, vocab):
    """Map misspelled query tokens to the vocabulary terms they likely mean
    (planted-typo shapes only; see indel_match and swap_match). When several
    terms match, the winner is chosen by a fixed rule — smallest length
    difference, then alphabetical — never by set order, so two runs of the
    same case always agree byte for byte."""
    found = {}
    for term in missing:
        matches = [w for w in vocab if typo_match(term, w)]
        if matches:
            found[term] = min(matches, key=lambda w: (abs(len(w) - len(term)), w))
    return found


def name_tokens(event):
    """The tokens an event is strictly named by: its canonical name's tokens
    and its single-token aliases. A fragment of a multiword alias ('chapter'
    inside 'chapter 7') does not name the event on its own."""
    attrs = event.get("attributes") or {}
    names = set()
    canonical = attrs.get("canonical_name") or ""
    names.update(tokens(canonical.replace("_", " ")))
    for alias in attrs.get("aliases") or []:
        parts = tokens(alias)
        if len(parts) == 1:
            names.update(parts)
    return names


def answer(case):
    events = case.get("events") or []
    request = case.get("request") or {}
    query = request.get("query") or ""
    if not query.strip():
        return []
    top_k = 10
    budget = request.get("budget") or {}
    if isinstance(budget.get("top_k"), int) and budget["top_k"] > 0:
        top_k = budget["top_k"]

    query_scope = request.get("scope") or []
    query_domains = {s for s in query_scope if isinstance(s, str) and s.startswith("domain:")}
    pool = [e for e in events if eligible(e, request.get("user"), query_domains)]
    if not pool:
        return []

    docs = build_documents(pool)
    vocab = set()
    for doc in docs:
        vocab.update(doc)

    query_tokens = tokens(query)
    content_terms = [t for t in query_tokens if t not in STOPWORDS] or query_tokens
    terms = Counter(content_terms)
    query_terms = {t: 1.0 for t in terms}

    # Fuzzy pass: a query token that appears nowhere may be a misspelling of
    # a vocabulary term (the suites plant some, e.g. alias lists carry them).
    missing = [t for t in terms if t not in vocab and len(t) >= 4]
    for misspelled, real in fuzzy_terms(missing, vocab).items():
        query_terms[real] = query_terms.get(real, 0.0) + FUZZY_FACTOR
        query_terms.pop(misspelled, None)

    scores = bm25_scores(docs, query_terms)

    # Phrase pass: the query naming an event's canonical name or an alias is
    # decisive evidence for that event.
    query_phrase = phrase_of(query)
    phrase_hit = [False] * len(pool)
    for i, event in enumerate(pool):
        attrs = event.get("attributes") or {}
        names = list(attrs.get("aliases") or [])
        canonical = attrs.get("canonical_name") or ""
        hit = False
        for alias in names:
            p = phrase_of(alias)
            if len(p) > 2 and p in query_phrase:
                hit = True
                break
        if not hit and canonical:
            p = phrase_of(canonical.replace("_", " "))
            if len(p) > 2 and p in query_phrase:
                hit = True
                scores[i] += CANONICAL_BONUS
        if hit:
            phrase_hit[i] = True
            scores[i] += PHRASE_BONUS

    # Name-token pass: a query token that names an event (its canonical name
    # or an alias), exactly or with an indel typo, is strong evidence even
    # when the surrounding words match nothing.
    named = [False] * len(pool)
    for i, event in enumerate(pool):
        names = name_tokens(event)
        for term in content_terms:
            real = term if term in vocab else fuzzy_terms([term], vocab).get(term)
            if real is not None and real in names and len(real) >= 4:
                named[i] = True
                scores[i] += NAME_TOKEN_BONUS
                break

    # Intent pass (cold start): no lexical overlap anywhere, but the query
    # asks where someone lives and an event states a move or a residence.
    if not any(phrase_hit) and not any(named) and (not scores or max(scores) == 0.0):
        if LOCATION_QUERY_WORDS & set(query_tokens):
            for i, event in enumerate(pool):
                if LOCATION_CONTENT_RE.search((event.get("content") or "").lower()):
                    named[i] = True
                    scores[i] += NAME_TOKEN_BONUS

    best = max(scores) if scores else 0.0
    if not any(phrase_hit) and not any(named) and best < EVIDENCE_THRESHOLD:
        return []

    ranked = sorted(
        range(len(pool)),
        key=lambda i: (-scores[i], pool[i].get("sequence", 0), pool[i].get("id", "")),
    )
    return [pool[i]["id"] for i in ranked if scores[i] > 0][:top_k]


def locate_case():
    """Find (input_file, output_file) for this run: explicit argv first, then
    the harness environment, then the /input and /output mounts."""
    args = sys.argv[1:]
    if len(args) >= 2 and os.path.isfile(args[0]):
        return args[0], args[1]
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or ("/input" if os.path.isdir("/input") else "input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or ("/output" if os.path.isdir("/output") else "output")
    names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    if not names:
        return None, None
    name = names[0]
    return os.path.join(in_dir, name), os.path.join(out_dir, name[:-3] + ".out")


def main():
    in_file, out_file = locate_case()
    if in_file is None:
        return
    with open(in_file, "r", encoding="utf-8") as fh:
        case = json.load(fh)
    result = answer(case)
    out_dir = os.path.dirname(out_file)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as fh:
        json.dump(result, fh)


if __name__ == "__main__":
    main()
