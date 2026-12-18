#!/usr/bin/env python3
# the rq2 prediction is directional, since the injected feature encodes cyp inhibition and
# carries nothing about induction, so inhibition types should gain and induction types should
# not while a capacity effect would lift every group alike
#
# induction is the sharpest control because it is metabolic too, so it rules out the model
# having learned something about metabolism in general as well as a pure capacity story
#
# assignment is by the text of the type description in relation2id.json and is listed in full
# here so it can be audited and disputed

MECHANISM = {
    # ---- CYP inhibition signature: clearance reduced, exposure rises -----
    46: ("INHIBITION", "The metabolism of #Drug2 can be decreased when combined with #Drug1."),
    72: ("INHIBITION", "The serum concentration of #Drug2 can be increased when it is combined with #Drug1."),
    10: ("INHIBITION", "The serum concentration of the active metabolites of #Drug2 can be reduced ... loss in efficacy."),

    # ---- CYP induction signature: clearance raised, exposure falls ------
    3:  ("INDUCTION", "The metabolism of #Drug2 can be increased when combined with #Drug1."),
    74: ("INDUCTION", "The serum concentration of #Drug2 can be decreased when it is combined with #Drug1."),
    76: ("INDUCTION", "The serum concentration of the active metabolites of #Drug2 can be increased ..."),

    # ---- pharmacokinetic but not CYP ------------------------------------
    2:  ("OTHER_PK", "The bioavailability of #Drug2 can be decreased ..."),
    61: ("OTHER_PK", "The bioavailability of #Drug2 can be increased ..."),
    12: ("OTHER_PK", "The absorption of #Drug2 can be decreased ..."),
    17: ("OTHER_PK", "#Drug1 can cause an increase in the absorption of #Drug2 ..."),
    66: ("OTHER_PK", "#Drug1 can cause a decrease in the absorption of #Drug2 ..."),
    64: ("OTHER_PK", "#Drug1 may increase the excretion rate of #Drug2 ..."),
    71: ("OTHER_PK", "#Drug1 may decrease the excretion rate of #Drug2 ..."),
    42: ("OTHER_PK", "The protein binding of #Drug2 can be decreased ..."),

    # ---- mechanism not stated in the label ------------------------------
    48: ("NONSPECIFIC", "The risk or severity of adverse effects can be increased ..."),
    7:  ("NONSPECIFIC", "The therapeutic efficacy of #Drug2 can be increased ..."),
    69: ("NONSPECIFIC", "The therapeutic efficacy of #Drug2 can be decreased ..."),
    44: ("NONSPECIFIC", "#Drug1 may decrease effectiveness of #Drug2 as a diagnostic agent.")
}

# everything else is an effect-level or a risk statement, so pharmacodynamic
PDIDS = [0, 1, 4, 5, 6, 8, 9, 11, 13, 14, 15, 16, 18, 19, 20, 21, 22, 23, 24,
         25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41,
         43, 45, 47, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 62, 63,
         65, 67, 68, 70, 73, 75, 77, 78, 79, 80, 81, 82, 83, 84, 85]

for pdId in PDIDS:
    MECHANISM.setdefault(pdId, ("PD", ""))

GROUPS = ["INHIBITION", "INDUCTION", "OTHER_PK", "PD", "NONSPECIFIC"]


def groupOf(rid):
    return MECHANISM.get(int(rid), ("UNASSIGNED", ""))[0]


if __name__ == "__main__":
    import collections
    counts = collections.Counter()
    for entry in MECHANISM.values():
        counts[entry[0]] += 1
    print(f"{len(MECHANISM)} types assigned")
    for group in GROUPS:
        print(f"  {group:<12s} {counts[group]:>3d} types")
    missing = set(range(86)) - set(MECHANISM)
    print("unassigned ids:", sorted(missing) if missing else "none")
