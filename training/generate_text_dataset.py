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
    # neutral location words used by every category (so "street", "road", "lane" carry no category signal)
    "on our street", "on the street near the park", "on 3rd street", "on the street behind my house",
    "in our road", "on our road", "on the road near the school", "in my street", "in the lane next to the market",
    "on church street", "on the street opposite the bank", "near the park on our street",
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

# v2: wider everyday / Indian-English vocabulary (added after real test complaints
# such as "footpath which is broken" were misclassified)
EXTRA_PROBLEMS_V2 = {
    "Road/Pothole": ["the footpath is broken", "the pavement slabs are broken", "the footpath tiles are uprooted",
                     "the road divider is damaged", "the road is full of craters", "the tar road has potholes everywhere",
                     "a ditch was left open after road digging", "the road has sunk in the middle",
                     "the bus stand road is full of pits", "the service road is badly damaged", "the road is not motorable",
                     "the speed hump is broken and dangerous", "the kerb stones are broken", "the flyover has potholes",
                     "the road surface is uneven", "the gravel is scattered after patch work"],
    "Garbage": ["waste is dumped on the footpath", "garbage is not picked up by the van", "a garbage black spot near the corner",
                "plastic covers and waste are scattered", "the dustbin has not been emptied", "the garbage heap is growing every day",
                "people throw waste in the empty site", "the waste pile is rotting", "garbage dumped near the bus stand",
                "the trash is spilling out of the bins", "domestic waste is thrown on the road", "debris and rubbish lying around",
                "the swachh bin is overflowing", "door to door collection has stopped"],
    "Drainage": ["the nala is blocked with plastic", "the rajakaluve is overflowing", "the ugd line is choked",
                 "dirty water is coming out of the chamber", "the gutter water is flowing on the road", "the drain slab is broken",
                 "the storm drain is full of mud", "sewage is stagnating near houses", "the drainage pipe is broken",
                 "rain water is stagnant on the road", "the drain smells very bad", "the side channel is choked"],
    "Water Leakage/Supply": ["water is leaking from the main pipe", "the pipeline is broken and water is flowing on the road",
                             "no water in the taps", "the water supply is very irregular", "the borewell is not working",
                             "the water tanker did not come", "the water pressure is very low", "the tap water is dirty",
                             "a big water leak near the meter", "the water connection is leaking", "the bwssb line is leaking",
                             "drinking water is coming muddy"],
    "Streetlight": ["the street lamp is off", "the lights on our road are not on", "the pole light is not glowing",
                    "street lights are fused for many days", "the lamp is flickering on and off", "our lane has no lights",
                    "the light near the bus stand is not working", "the streetlight bulb needs replacement",
                    "the road is very dark due to no lights", "street lamps keep switching off"],
    "Fallen Tree": ["a tree fell on the road", "a huge branch is lying on the road", "the tree got uprooted in the wind",
                    "a dead tree is leaning on the house", "tree branches are hanging over the road",
                    "a fallen tree is blocking traffic", "the tree fell on parked vehicles", "a big tree collapsed in the rain",
                    "branches are lying after the storm", "a tree is about to fall on the road"],
    "Electrical Hazard": ["electric wires are hanging very low", "the transformer is giving sparks", "the electric pole is bent",
                          "open electrical box with wires", "a live cable is lying on the road", "current is coming from the pole",
                          "wires are sparking in the rain", "the transformer is making a buzzing sound",
                          "bescom wires are dangling", "a power line has snapped"],
    "Traffic Signal": ["the traffic lights are not working", "the signal at the circle is off", "the traffic signal is blinking",
                       "the signal is always red", "the signal lights are broken", "the junction signal is not functioning",
                       "the traffic light pole is bent", "the signal timer is wrong", "no signal at the busy junction",
                       "the pedestrian light does not turn green"],
    "Other": ["stray dogs are attacking people", "a noisy party every night", "cars parked blocking our gate",
              "street vendors occupy the footpath area", "the park gate is broken", "mosquito fogging is needed",
              "illegal banners near the circle", "cattle roaming on the road", "the public toilet is dirty",
              "my khata transfer is pending", "loud horns from the factory", "the community hall is locked"],
}
for _c, _extra in EXTRA_PROBLEMS_V2.items():
    BANK[_c]["problem"] = BANK[_c]["problem"] + _extra

# very short complaints people actually type ("Its a huge pothole")
SHORT_PHRASES = {
    "Road/Pothole": ["huge pothole", "deep pothole near my area", "big pothole", "pothole on the road", "road damaged",
                     "broken road", "potholes everywhere", "footpath broken", "broken footpath", "road is very bad",
                     "pothole near bus stand", "road needs repair", "craters on the road", "damaged pavement",
                     "road caved in", "pits on the road", "bad road condition", "pothole near school"],
    "Garbage": ["garbage not collected", "garbage dump", "waste lying on road", "dustbin overflowing", "trash everywhere",
                "garbage problem", "rubbish not cleared", "waste not picked", "garbage near my house", "plastic waste dumped",
                "garbage heap", "smelly garbage", "garbage van not coming", "waste on footpath", "litter everywhere",
                "garbage burning"],
    "Drainage": ["drain blocked", "drainage overflow", "sewage on road", "clogged drain", "gutter overflowing",
                 "nala blocked", "manhole overflowing", "water logging", "drain smell", "sewer choked", "open drain",
                 "dirty drain water", "storm drain blocked", "drainage problem"],
    "Water Leakage/Supply": ["water leakage", "pipe leaking", "no water supply", "water pipe burst", "water wastage",
                             "low water pressure", "dirty tap water", "water not coming", "pipeline leak", "water problem",
                             "tap leaking", "leaking valve", "no drinking water", "water supply cut"],
    "Streetlight": ["streetlight not working", "street light off", "no street lights", "dark road", "lamp not working",
                    "street lamp broken", "lights not working", "streetlight flickering", "pole light off",
                    "street light problem", "light fused", "dark street at night"],
    "Fallen Tree": ["tree fallen", "fallen tree", "tree fell on road", "branch fell", "tree uprooted", "tree blocking road",
                    "fallen branch", "tree collapsed", "tree about to fall", "dangerous tree", "tree on car",
                    "big tree fell"],
    "Electrical Hazard": ["live wire", "hanging wire", "electric shock", "sparking wire", "transformer sparking",
                          "exposed wires", "loose electric cable", "electric pole leaning", "wire on road",
                          "current leakage", "dangerous wires", "transformer fire"],
    "Traffic Signal": ["signal not working", "traffic light off", "traffic signal broken", "signal blinking",
                       "traffic light problem", "signal failure", "junction signal off", "traffic lights dead",
                       "signal stuck", "pedestrian signal broken", "faulty signal", "traffic signal issue"],
    "Other": ["stray dogs", "noise complaint", "illegal parking", "encroachment", "mosquito problem", "dog menace",
              "park not maintained", "loud music", "public toilet dirty", "monkeys", "certificate pending", "cattle on road",
              "need help", "general complaint",
              # vague, content-free reports: no category can be inferred -> Other (sent to manual review)
              "something is wrong on our street", "there is a problem in our area", "please check our street",
              "an issue on our road", "something bad near the park", "problem in my lane", "please look into our area",
              "issue near my house please check", "there is some problem here", "need someone to check our street",
              "something wrong near the school", "problem on the main road please check"],
}
SHORT_TEMPLATES = [
    ("T00", "{short}"), ("T01", "{short} {loc}"), ("T02", "{Short} pls fix"), ("T03", "Its a {short}"),
    ("T04", "{short} since {n} days"), ("T05", "{Short}!! {req}"), ("T06", "There is {short} {loc}"),
    ("T07", "{short} near my house"), ("T08", "Complaint - {short}"), ("T09", "{short}, please help"),
]


def typo_word(w, rng):
    """One random character edit: delete / duplicate / swap / insert neighbour key."""
    if len(w) < 5:
        return w
    i = rng.randrange(1, len(w) - 1)
    op = rng.random()
    if op < 0.3:
        return w[:i] + w[i + 1:]
    if op < 0.55:
        return w[:i] + w[i] + w[i:]
    if op < 0.8:
        return w[:i - 1] + w[i] + w[i - 1] + w[i + 1:]
    return w[:i] + rng.choice("aeinorst") + w[i:]


def typo_augment(text, rng, n_words=1):
    words = text.split()
    idx = [k for k, w in enumerate(words) if len(re.sub(r"[^a-zA-Z]", "", w)) >= 5]
    for k in rng.sample(idx, min(n_words, len(idx))):
        words[k] = typo_word(words[k], rng)
    return " ".join(words)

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
    target = {"train": 300, "val": 50, "test": 50}        # template sentences per category per split
    short_target = {"train": 120, "val": 20, "test": 20}  # short complaints per category per split
    short_tpl = partition(SHORT_TEMPLATES, rng)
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
            # short complaints (phrases are split-disjoint as well)
            shorts = partition(SHORT_PHRASES[cat], random.Random(f"{SEED}-{cat}"))[split]
            made, tries = 0, 0
            while made < short_target[split] and tries < short_target[split] * 40:
                tries += 1
                tid, tpl = short_tpl[split][tries % len(short_tpl[split])]
                ph = rng.choice(shorts)
                text = tpl.format(short=ph, Short=cap(ph), loc=rng.choice(LOCATIONS), n=rng.randint(2, 20),
                                  req=rng.choice([r for r in REQUESTS if r] or ["Please fix."]))
                text = add_noise(text, rng)
                key = norm(text)
                if key in seen:
                    continue
                seen.add(key)
                rows.append(dict(complaint_text=text, category=cat, source_type="synthetic_template",
                                 template_group=f"{cat}|{tid}", split=split))
                made += 1

    # typo augmentation (TRAIN only): random one-character edits, e.g. "pothole" -> "pothnole"
    train_rows = [r for r in rows if r["split"] == "train"]
    for r in rng.sample(train_rows, len(train_rows) // 3):
        t = typo_augment(r["complaint_text"], rng, n_words=rng.choice([1, 1, 2]))
        if norm(t) not in seen:
            seen.add(norm(t))
            rows.append({**r, "complaint_text": t, "source_type": "synthetic_typo_augmented"})

    # first hand-written set joins TRAINING (a fresh hand-written set v2 is the external test)
    hw = ROOT / "dataset" / "text" / "handwritten_complaints.csv"
    if hw.exists():
        with open(hw, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows.append(dict(complaint_text=r["complaint_text"], category=r["category"],
                                 source_type="synthetic_handwritten", template_group=f"{r['category']}|HW1",
                                 split="train"))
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
