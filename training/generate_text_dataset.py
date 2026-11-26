"""Build the labelled complaint-TEXT dataset (Objective O2).

Why synthetic?  We found no public, licence-clear dataset of free-text civic
complaints labelled with our 9 categories (open 311 data has categories but only
short, structured descriptions).  As allowed in the design document (Section 16),
we therefore generate data, and label every row with its origin:

  source_type = synthetic_template     generated here from templates + phrase banks
  source_type = synthetic_handwritten  written by hand by the team in different
                                       wording (dataset/text/handwritten_complaints.csv);
                                       used ONLY as an extra out-of-template test set

Leakage control:  every TEMPLATE, PROBLEM PHRASE and IMPACT PHRASE is assigned
to exactly one split (train / val / test, ~70/15/15) before any sentence is
generated.  Validation and test sentences therefore use wording never seen in
training.  Exact duplicates (after normalisation) are removed.  The split is
stored in the `split` column.

Usage:  python training/generate_text_dataset.py
Output: dataset/text/complaints_synthetic.csv
"""
import csv
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dataset" / "text" / "complaints_synthetic.csv"
SEED = 42

LOCATIONS = [
    "near the bus stop", "on 5th cross", "in front of our apartment", "opposite the government school",
    "near the temple", "on the main road", "in our lane", "near the market", "behind the hospital",
    "at the junction near the metro station", "on 12th main road", "outside my house",
    "near the park gate", "in sector 4", "near the petrol bunk", "on the service road",
    "next to the bakery", "in the 3rd block", "near the railway underpass", "at the end of our street",
    "near Ganesha temple", "in Jayanagar 4th block", "on Outer Ring Road", "near the college",
    "in our layout", "beside the playground", "near the water tank", "at the corner of 2nd cross",
]
DURATIONS = [
    "for the last two weeks", "since yesterday", "for more than a month", "since 3 days",
    "from last Monday", "for a week now", "since the last rain", "for many days", "since this morning",
    "for almost 10 days", "", "", "",
]
REQUESTS = [
    "Please take action immediately.", "Kindly fix it as soon as possible.", "Request you to look into this.",
    "Please send someone to check.", "Hope the concerned department will act fast.",
    "Nobody has come even after calling.", "This is very urgent.", "Please resolve at the earliest.",
    "Residents are very upset.", "", "", "",
]

# Per-category phrase banks ---------------------------------------------------
BANK = {
    "Road/Pothole": dict(
        problem=["a huge pothole", "deep potholes", "a big crater in the road", "broken road surface",
                 "a damaged road with cracks", "the road has caved in", "the tar has come off the road",
                 "uneven road with many pits", "a dangerous pothole", "the speed breaker is broken",
                 "the asphalt is completely damaged", "loose gravel and holes on the road",
                 "road dug up and not repaired", "a pothole filled with rain water"],
        impact=["two-wheelers are skidding", "vehicles are getting damaged", "a bike rider fell down",
                "it is causing traffic jams", "autos refuse to come this way", "my car tyre burst",
                "it is very risky at night", "people are twisting their ankles"],
    ),
    "Garbage": dict(
        problem=["garbage is piled up", "a heap of waste", "the dustbin is overflowing",
                 "garbage has not been collected", "trash dumped on the roadside", "plastic waste everywhere",
                 "rotting food waste", "the garbage truck has not come", "a black spot of dumped garbage",
                 "waste bags thrown on the footpath", "construction debris and garbage dumped",
                 "the community bin is full", "dry and wet waste lying uncleared", "litter scattered around"],
        impact=["it is stinking badly", "stray dogs are tearing the bags", "flies and mosquitoes are breeding",
                "people are burning the waste", "the smell is unbearable", "it is a health hazard",
                "cows are eating the plastic", "we cannot walk on the footpath"],
    ),
    "Drainage": dict(
        problem=["the drain is blocked", "the storm water drain is clogged", "the sewage line is choked",
                 "drain water is overflowing onto the road", "the gutter is full of silt", "an open drain",
                 "the manhole is overflowing", "dirty drain water is stagnant", "the drainage is not flowing",
                 "the culvert is blocked with plastic", "sewer water is coming out", "the nala is overflowing",
                 "the drain cover is broken", "water logging due to blocked drain"],
        impact=["the road gets flooded when it rains", "there is a terrible smell", "mosquitoes are breeding",
                "dirty water is entering houses", "children have fallen sick", "the area becomes a pond",
                "people cannot walk on the street", "it is spreading disease"],
    ),
    "Water Leakage/Supply": dict(
        problem=["a water pipeline is leaking", "the main water pipe has burst", "no water supply",
                 "drinking water is being wasted", "a valve is leaking continuously", "low water pressure",
                 "the water connection pipe is broken", "water is gushing out of a broken pipe",
                 "the tap water is muddy", "irregular water supply", "the overhead tank is leaking",
                 "the Cauvery water line is leaking", "contaminated drinking water", "water meter leaking"],
        impact=["litres of clean water are wasted daily", "we have no water to drink", "families are buying tanker water",
                "the road is always wet", "the water smells bad", "people are falling sick",
                "we get water only for 30 minutes", "the leak is getting bigger"],
    ),
    "Streetlight": dict(
        problem=["the streetlight is not working", "street lamps are off", "the streetlight is flickering",
                 "the whole street is dark", "the street light bulb is fused", "lights on the pole are broken",
                 "the streetlight stays on during the day", "several street lights are not glowing",
                 "the LED street lamp is damaged", "no lighting on the road", "the lamp post light is dead",
                 "the high mast light is not working", "street light timer is faulty", "dim street lights"],
        impact=["women feel unsafe walking at night", "chain snatching has happened", "it is pitch dark after 7 pm",
                "accidents can happen in the dark", "people are scared to go out at night", "electricity is wasted in daytime",
                "senior citizens find it hard to walk", "thieves are taking advantage"],
    ),
    "Fallen Tree": dict(
        problem=["a tree has fallen", "a big branch broke and fell", "an uprooted tree", "a tree fell during the storm",
                 "a dead tree is about to fall", "a huge tree trunk is lying", "tree branches have collapsed",
                 "a tree has fallen on the road", "a leaning tree may fall any time", "fallen tree branches",
                 "a coconut tree fell down", "a rotten tree collapsed", "a gulmohar tree fell", "tree uprooted by wind"],
        impact=["the road is fully blocked", "vehicles cannot pass", "it fell on a parked car",
                "it damaged the compound wall", "people are walking around it on the road", "it is blocking the footpath",
                "it can fall on someone", "traffic is diverted"],
    ),
    "Electrical Hazard": dict(
        problem=["an electric wire is hanging low", "a live wire is lying on the road", "the transformer is sparking",
                 "an exposed electric cable", "the electric pole is tilted", "sparks from the overhead lines",
                 "the junction box door is open with wires", "an electric pole is about to fall",
                 "loose power cables are dangling", "the transformer is making a loud noise",
                 "a wire snapped and fell", "current is passing through the metal pole", "short circuit in the feeder pillar",
                 "burning smell from the transformer"],
        impact=["someone could get electrocuted", "children play nearby", "a cow got a shock",
                "it is very dangerous in the rain", "people are afraid to walk there", "there was a small fire",
                "a person got an electric shock", "the area may catch fire"],
    ),
    "Traffic Signal": dict(
        problem=["the traffic signal is not working", "the signal lights are off", "the traffic light is stuck on red",
                 "the signal is blinking yellow all day", "the pedestrian signal is broken", "the signal timer is not working",
                 "the traffic signal pole is damaged", "the green light is not showing", "signal lights are faulty",
                 "the traffic lights are malfunctioning", "the countdown timer at the signal is off",
                 "the signal is showing green on both sides", "the signal is covered by tree branches", "the junction signal is dead"],
        impact=["there is total traffic chaos", "vehicles are jumping across", "a near accident happened",
                "pedestrians cannot cross", "there is a huge traffic jam", "school children struggle to cross",
                "no traffic police is there to manage", "ambulances are getting stuck"],
    ),
    "Other": dict(
        problem=["stray dogs are chasing people", "loud music is played late at night", "illegal parking blocks our gate",
                 "the footpath is encroached by shops", "the public toilet is not maintained", "the park is not maintained",
                 "the bus shelter is broken", "mosquito fogging has not been done", "noise from construction at night",
                 "posters and graffiti on public walls", "the playground equipment is broken", "illegal hoardings put up",
                 "the property tax website is not working", "my birth certificate application is pending"],
        impact=["residents are disturbed", "senior citizens are troubled", "children cannot play",
                "it is very inconvenient", "nobody is responding", "it looks very bad",
                "we cannot sleep", "people are annoyed"],
    ),
}

# Extra problem phrases (wider vocabulary per category)
EXTRA_PROBLEMS = {
    "Road/Pothole": ["the road is full of pits and bumps", "a sinkhole has formed on the road", "the tarmac is peeling off",
                     "potholes are filled with muddy water", "the road was dug for cable work and left open",
                     "the concrete road slab is broken", "a pit in the middle of the lane", "the road has developed deep cracks",
                     "the newly laid road has already broken", "the road edge has collapsed", "the footpath and road are badly damaged",
                     "a manhole cover on the road is sunken creating a pit"],
    "Garbage": ["solid waste has not been cleared", "rubbish is rotting by the roadside", "people dump household waste here",
                "the garbage point is overflowing with bags", "waste collection van skipped our street",
                "piles of trash near the shops", "an illegal dumping spot has formed", "the waste bin is broken and spilling",
                "dead animal carcass and waste lying", "garbage is being burnt in the open", "kitchen waste thrown in the vacant plot",
                "sanitation workers have not swept the street", "the dump yard smell is spreading"],
    "Drainage": ["the sewer chamber is overflowing", "stagnant water due to choked drain", "the side drain is filled with plastic",
                 "the underground drainage is blocked", "drain slab is missing and open", "sewage is backing up into homes",
                 "rain water is not draining", "the storm drain outlet is jammed with mud", "black water flowing from the manhole",
                 "the roadside channel is choked with silt", "the drainage line has collapsed", "flooding because the canal is blocked"],
    "Water Leakage/Supply": ["water is leaking from the underground pipe", "the water supply has stopped completely",
                             "a pipe burst is flooding the street with clean water", "the public tap is leaking non stop",
                             "we are getting very little water", "drinking water has a foul smell", "the water line joint is broken",
                             "no Cauvery water for a week", "water pipeline damaged during road work", "the water valve chamber is overflowing",
                             "yellow dirty water coming from taps", "the water tanker has not come"],
    "Streetlight": ["the street lamps are not glowing at night", "the lamp post bulb has fused", "several poles have no light",
                    "lights keep blinking the whole night", "the street lights are burning during daytime", "the road is in darkness",
                    "the lamp on the pole is broken", "the LED streetlight has stopped working", "the area has no street lighting",
                    "the street light pole has no bulb", "the solar street lamp is dead", "the lights near the park are out"],
    "Fallen Tree": ["a tree trunk fell across the road", "a large branch came down in the wind", "the tree got uprooted in the rain",
                    "a dried tree is about to collapse", "broken branches are lying on the street", "a tree fell on the electric wires",
                    "a big tree crashed on the footpath", "the tree is leaning dangerously", "a fallen tree is blocking the lane",
                    "an old banyan tree fell down", "a heavy bough is hanging and may fall", "tree branches fell on a car"],
    "Electrical Hazard": ["bare electric wires are exposed", "electric cables are hanging dangerously low", "a high tension wire snapped",
                          "the transformer caught fire", "sparking from the electric pole", "electric shock from the street pole",
                          "the meter box is open with live wires", "current leakage from the pole", "a power cable is lying on the footpath",
                          "the electricity pole is broken and bent", "wires are touching each other and sparking",
                          "smoke and sparks from the transformer", "the feeder box door is broken with open connections",
                          "an electrical cable is dangling over the road"],
    "Traffic Signal": ["the signal lights at the junction are dead", "the traffic light is not changing", "the signal is stuck on green",
                       "the signal post was hit by a vehicle", "the pedestrian crossing light is not working", "the junction lights are off",
                       "only the amber light is flashing", "the signal timing is wrong", "the red light is not visible",
                       "the signal display is broken", "traffic lights at the crossing are faulty", "the signal has been off since the power cut"],
    "Other": ["stray dog menace in our area", "loudspeakers are used late at night", "vehicles parked illegally on the footpath",
              "hawkers have encroached the road", "the community hall is not maintained", "the public toilet is dirty and locked",
              "the children's park swings are broken", "monkeys are troubling residents", "no mosquito control in our ward",
              "illegal construction is going on", "my trade licence application is delayed", "the bus stop has no shelter",
              "noise pollution from a factory", "unauthorised banners and flex boards"],
}
for _c, _extra in EXTRA_PROBLEMS.items():
    BANK[_c]["problem"] = BANK[_c]["problem"] + _extra

# Templates -------------------------------------------------------------------
# Shared templates use only {problem}/{impact}; the category signal comes from the
# phrase bank.  Category-specific templates add domain wording.
SHARED_TEMPLATES = [
    "{problem} {loc} {dur}. {impact}. {req}",
    "There is {problem_a} {loc}. {impact_c}. {req}",
    "{loc_c}, {problem} {dur} and {impact}. {req}",
    "Complaint: {problem} {loc}. {req}",
    "{problem_c}. {impact_c}.",
    "Sir/Madam, I want to report that {problem} {loc}. {impact_c}. {req}",
    "{problem} {dur}",
    "pls check {problem} {loc} {impact}",
    "Very bad situation {loc}. {problem_c} {dur}. {req}",
    "Dear team, {problem} {loc} and {impact}. Kindly do the needful.",
    "{impact_c} because {problem} {loc}.",
    "Again reporting: {problem} {loc} {dur}. Earlier complaint was ignored.",
]

SPECIFIC_TEMPLATES = {
    "Road/Pothole": ["Road repair needed {loc}, {problem}.", "Please fill the pothole {loc}. {impact_c}.",
                     "The road {loc} is in terrible condition, {problem}. {req}", "Resurfacing required {loc}. {impact_c}."],
    "Garbage": ["Garbage collection is not happening {loc}. {impact_c}.", "Please clear the waste {loc}. {problem_c}.",
                "Sanitation issue {loc}: {problem}. {req}", "BBMP pourakarmikas have not come {dur}, {problem}."],
    "Drainage": ["Drain cleaning required {loc}. {problem_c}.", "Please desilt the drain {loc}, {impact}.",
                 "Sewage problem {loc}: {problem}. {req}", "Every time it rains {loc} {impact} as {problem}."],
    "Water Leakage/Supply": ["Water problem {loc}: {problem}. {req}", "Please repair the pipeline {loc}, {impact}.",
                             "Water board attention: {problem} {loc} {dur}.", "Kindly restore water supply {loc}. {impact_c}."],
    "Streetlight": ["Street light complaint {loc}: {problem}. {req}", "Please replace the bulb {loc}. {impact_c}.",
                    "Pole number 45 {loc}: {problem} {dur}.", "Our road is dark at night {loc}, {problem}."],
    "Fallen Tree": ["Tree fall {loc}. {impact_c}. {req}", "Please remove the fallen tree {loc}, {impact}.",
                    "After last night's rain {problem} {loc}. {impact_c}.", "Tree cutting team needed {loc}: {problem}."],
    "Electrical Hazard": ["DANGER {loc}: {problem}. {impact_c}!", "Electrical safety issue {loc}, {problem}. {req}",
                          "Please send the electricity lineman {loc}, {problem}.", "Urgent power hazard: {problem} {loc}."],
    "Traffic Signal": ["Signal problem at the junction {loc}: {problem}. {req}", "Traffic light complaint: {problem} {loc}.",
                       "Please repair the signal {loc}. {impact_c}.", "At the crossing {loc} {problem} {dur}."],
    "Other": ["General complaint {loc}: {problem}. {req}", "I have an issue {loc}, {problem}.",
              "Please look into this {loc}: {problem}. {impact_c}.", "Request for help: {problem} {dur}."],
}

TYPOS = {"pothole": "pot hole", "garbage": "garbadge", "streetlight": "streetlite", "street light": "street lite",
         "please": "pls", "water": "watr", "electric": "electic", "signal": "signl", "drain": "drainage",
         "not working": "not wrking", "road": "rd", "tree": "tre"}


def cap(s):
    return s[:1].upper() + s[1:] if s else s


def article(p):
    # "There is {problem_a}" -> keep phrases that already start with "a"/"the" readable
    return p if re.match(r"^(a|an|the|no|some|several)\b", p) else "a problem where " + p


def add_noise(text, rng):
    r = rng.random()
    if r < 0.15:
        text = text.lower()
    elif r < 0.20:
        text = text.upper()
    if rng.random() < 0.25:
        k = rng.choice(list(TYPOS))
        text = re.sub(k, TYPOS[k], text, count=1, flags=re.IGNORECASE)
    if rng.random() < 0.10:
        text = text.replace(".", "")
    if rng.random() < 0.10:
        text += rng.choice([" !!!", " ??", " :(", " #civic", " - resident"])
    return re.sub(r"\s+", " ", text).strip()


def fill(tpl, bank, rng):
    problem, impact = rng.choice(bank["problem"]), rng.choice(bank["impact"])
    loc = rng.choice(LOCATIONS)
    txt = tpl.format(problem=problem, problem_c=cap(problem), problem_a=article(problem),
                     impact=impact, impact_c=cap(impact), loc=loc, loc_c=cap(loc),
                     dur=rng.choice(DURATIONS), req=rng.choice(REQUESTS))
    txt = re.sub(r"\s+([.,!])", r"\1", txt)
    txt = re.sub(r"\.\s*\.", ".", txt)
    return cap(re.sub(r"\s+", " ", txt).strip())


def norm(t):
    return re.sub(r"[^a-z ]", "", t.lower())


def partition(items, rng, fracs=(0.70, 0.15, 0.15)):
    """Assign each phrase/template to exactly one split (leakage control)."""
    items = list(items)
    rng.shuffle(items)
    n = len(items)
    n_val = max(1, round(n * fracs[1]))
    n_test = max(1, round(n * fracs[2]))
    return {"test": items[:n_test], "val": items[n_test:n_test + n_val], "train": items[n_test + n_val:]}


def main():
    rng = random.Random(SEED)
    rows, seen = [], set()
    # shared templates: the same template id goes to the same split for every category
    shared = partition([("S%02d" % i, t) for i, t in enumerate(SHARED_TEMPLATES)], rng)
    target = {"train": 175, "val": 38, "test": 38}  # sentences per category per split
    for cat, bank in BANK.items():
        specific = partition([("C%02d" % i, t) for i, t in enumerate(SPECIFIC_TEMPLATES[cat])], rng,
                             fracs=(0.5, 0.25, 0.25))
        probs = partition(bank["problem"], rng)
        imps = partition(bank["impact"], rng)
        for split in ("train", "val", "test"):
            templates = shared[split] + specific[split]
            sub_bank = {"problem": probs[split], "impact": imps[split]}
            made, tries = 0, 0
            while made < target[split] and tries < target[split] * 30:
                tries += 1
                tid, tpl = templates[tries % len(templates)]
                text = add_noise(fill(tpl, sub_bank, rng), rng)
                key = norm(text)
                if key in seen:
                    continue
                seen.add(key)
                rows.append(dict(complaint_text=text, category=cat, source_type="synthetic_template",
                                 template_group=f"{cat}|{tid}", split=split))
                made += 1
    rng.shuffle(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["complaint_text", "category", "source_type", "template_group", "split"])
        w.writeheader()
        w.writerows(rows)
    from collections import Counter
    print(f"wrote {len(rows)} rows -> {OUT}")
    for k, v in sorted(Counter((r["category"], r["split"]) for r in rows).items()):
        print(f"  {k[0]:22s} {k[1]:5s} {v}")


if __name__ == "__main__":
    main()
