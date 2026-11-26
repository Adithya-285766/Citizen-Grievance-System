"""M4 priority engine - rule-based / hybrid (design doc 23.7, Algorithm 3).

NOT a trained severity model (no reliable labelled severity data).  Steps:
 1. base priority from the category (Categories.base_priority)
 2. urgency signals, grouped by kind (duration, traffic, health, vulnerable
    people, safety, blockage, explicit urgency).  1-2 distinct kinds -> +1 level,
    >= 3 kinds -> +2 levels; never above High.
 3. hazard overrides set High/Critical; highest matching rule wins; only hazard
    rules produce Critical.  ANY-category rules run even for complaints in review.
 4. community impact: >= 3 open possible duplicates raise one level (max High)
A phrase is ignored if "no"/"not"/"never" appears in the 2 preceding words.
Hazard rules take precedence: a matching rule is recorded as the trigger even
when urgency keywords already reached the same level.
Small spelling mistakes are tolerated ("trafiic" matches "traffic").
"""
import re
from difflib import get_close_matches

LEVELS = ["Low", "Medium", "High", "Critical"]
NEGATORS = {"no", "not", "never", "without", "nor"}
# 2 words: "no fire" / "there is no live wire" are negated, but "not working at night" still counts "night"
NEGATION_WINDOW = 2
STRONG_URGENCY_GROUPS = 3
NO_NEGATION_GROUPS = {"duration"}  # "no water since 3 days": the duration still counts


def _lvl(p):
    return LEVELS.index(p)


def _raise(p, n=1, cap="High"):
    return LEVELS[min(_lvl(p) + n, _lvl(cap))] if _lvl(p) < _lvl(cap) else p


def _not_negated(text, start):
    before = re.findall(r"[a-z']+", text[:start])[-NEGATION_WINDOW:]
    return not NEGATORS.intersection(before)


def find_phrase(text, phrase, check_negation=True):
    """Whole-word/phrase (or 're:' regex) match that is not negated in the 3 preceding words.
    Returns the matched text, or None."""
    if phrase.startswith("re:"):
        pat = phrase[3:]
    else:
        pat = r"(?<![a-z])" + re.escape(phrase.lower()).replace(r"\ ", r"\s+") + r"(?![a-z])"
    for m in re.finditer(pat, text):
        if not check_negation or _not_negated(text, m.start()):
            return m.group(0)
    return None


def _vocab(groups, hazard_rules):
    words = set()
    phrases = [p for g in groups.values() for p in g] + [p for h in hazard_rules for p in h["phrases"]]
    for p in phrases:
        if not p.startswith("re:"):
            words.update(w for w in p.lower().split() if len(w) >= 5)
    return sorted(words)


def normalise(text, vocab):
    """Lower-case, collapse spaces and correct near-miss spellings of rule words."""
    t = " ".join(str(text).lower().split())
    vs = set(vocab)

    def fix(m):
        w = m.group(0)
        if len(w) < 5 or w in vs:
            return w
        close = get_close_matches(w, vocab, n=1, cutoff=0.86)
        return close[0] if close else w
    return re.sub(r"[a-z]+", fix, t)


def _rule_applies(rule_cat, category):
    if rule_cat == "ANY":
        return True
    if isinstance(rule_cat, (list, tuple)):
        return category in rule_cat
    return rule_cat == category


def assign_priority(text, category, base_priority, urgency, hazard_rules, open_duplicates=0):
    """urgency: {group: [phrases]} (or a flat list, treated as one group).
    -> (priority, reason string, triggering rule id)"""
    groups = urgency if isinstance(urgency, dict) else {"keywords": list(urgency)}
    t = normalise(text, _vocab(groups, hazard_rules))
    p = base_priority
    reason = [f"Base {p} ({category})"]
    rule = "BASE"

    matched = {}
    for g, phrases in groups.items():
        for ph in phrases:
            hit = find_phrase(t, ph, check_negation=g not in NO_NEGATION_GROUPS)
            if hit:
                matched[g] = hit
                break
    if matched:
        steps = 2 if len(matched) >= STRONG_URGENCY_GROUPS else 1
        new = _raise(p, steps)
        signals = ", ".join(f"{g}: '{w}'" for g, w in matched.items())
        if new != p:
            reason.append(f"-> {new} by {len(matched)} urgency signal(s) [{signals}]")
            p, rule = new, "URGENCY"
        else:
            reason.append(f"(urgency signals noted [{signals}])")

    best = None
    for h in hazard_rules:
        if not _rule_applies(h["category"], category):
            continue
        hit = next((x for x in (find_phrase(t, ph) for ph in h["phrases"]) if x), None)
        if hit and (best is None or _lvl(h["result"]) > _lvl(best[0]["result"])):
            best = (h, hit)
    if best and _lvl(best[0]["result"]) >= _lvl(p):
        h, hit = best
        if _lvl(h["result"]) > _lvl(p):
            reason.append(f"-> {h['result']} by hazard rule {h['id']} ('{hit}')")
        else:
            reason.append(f"(confirmed by hazard rule {h['id']} ('{hit}'))")
        p, rule = h["result"], h["id"]

    if open_duplicates >= 3:
        new = _raise(p)
        if new != p:
            reason.append(f"-> {new} by community impact ({open_duplicates} possible duplicates)")
            p, rule = new, "COMMUNITY"
    return p, " ".join(reason) + ".", rule
