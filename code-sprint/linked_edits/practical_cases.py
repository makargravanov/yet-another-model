"""Independent mini-functions with English requests and explicit contrast probes."""
FIXTURES = (
    ("quota", """def solve(tickets, warning_limit, hard_limit):
    if tickets > hard_limit:
        return 'blocked'
    if tickets >= warning_limit:
        return 'warning'
    return 'ok'
""", (
        ("Start blocking at the hard limit itself, while the warning policy stays the same.",
         ">", ">=", [([10,7,10],"blocked"),([7,7,10],"warning"),([9,7,10],"warning"),([6,7,10],"ok"),([11,7,10],"blocked")]),
        ("A count right on the warning threshold should still be marked OK. Keep the existing hard limit behavior.",
         ">=", ">", [([7,7,10],"ok"),([8,7,10],"warning"),([6,7,10],"ok"),([10,7,10],"warning"),([11,7,10],"blocked")]),
    )),
    ("refund", """def solve(price, refunded, cap, status):
    if status != 'approved':
        return 0
    return min(price - refunded, cap)
""", (
        ("For this revision only calculate an amount for records which are not approved; approved records should give zero.",
         "!=", "==", [([12,2,8,"approved"],0),([12,2,8,"pending"],8),([5,2,8,"pending"],3),([5,2,8,"approved"],0)]),
        ("The policy value should now serve as a floor for the calculated refund, rather than a cap. Non-approved records still give zero.",
         "min", "max", [([12,2,8,"approved"],10),([5,2,8,"approved"],8),([12,2,8,"pending"],0),([12,4,8,"approved"],8)]),
    )),
    ("admission", """def solve(ages, age_limit, invited, fallback):
    hits = [age for age in ages if age < age_limit]
    if invited and len(hits) >= 1:
        return hits
    return fallback
""", (
        ("When building the admissions list, treat someone whose age equals the cutoff as eligible too.",
         "<", "<=", [([[17,18,19],18,True,[]],[17,18]),([[18,22],18,True,[9]],[18]),([[17,18],18,False,[9]],[9]),([[21],18,True,[9]],[9])]),
        ("Only expose the list if it has more than one eligible name; when there is just one, use the fallback.",
         ">=", ">", [([[17,18,19],18,True,[9]],[9]),([[10,17,18],18,True,[9]],[10,17]),([[10,17,18],18,False,[9]],[9]),([[30],18,True,[9]],[9])]),
    )),
    ("label", """def solve(region, prefix, number, official):
    if official == 'approved':
        return region.lower() + str(number)
    return prefix + str(number)
""", (
        ("The officially approved labels need capitals in their region portion, with unofficial labels unchanged.",
         "lower", "upper", [(["nE","TMP",5,"approved"],"NE5"),(["nE","TMP",5,"draft"],"TMP5"),(["south","tmp",2,"approved"],"SOUTH2"),(["south","tmp",2,"draft"],"tmp2")]),
        ("Switch the two audiences: approved labels should use the prefixed form; draft labels should include the normalized region.",
         "==", "!=", [(["nE","TMP",5,"approved"],"TMP5"),(["nE","TMP",5,"draft"],"ne5"),(["south","tmp",2,"approved"],"tmp2"),(["south","tmp",2,"draft"],"south2")]),
    )),
    ("dispatch", """def solve(weights, cutoff, handling):
    charge = 1
    for weight in weights:
        if weight <= cutoff:
            charge += handling
    return charge
""", (
        ("Do not charge handling on parcels right at the cutoff. The parcels lighter than the cutoff still get the fee.",
         "<=", "<", [([[1,2,3],2,5],6),([[2],2,5],1),([[1,1],2,7],15),([[],2,5],1)]),
        ("The flat fee before handling should now be three, including on an empty dispatch.",
         "1", "3", [([[1,2,3],2,5],13),([[2],2,5],8),([[1,1],2,7],17),([[],2,5],3)]),
    )),
    ("ranking", """def solve(counts, minimum, active):
    candidates = [count for count in counts if count > minimum]
    if active and candidates:
        return min(candidates)
    return 0
""", (
        ("Select the strongest eligible value rather than the weakest eligible value. Keep the existing minimum screen.",
         "min", "max", [([[1,5,7,9],5,True],9),([[1,5],5,True],0),([[5,7,9],5,False],0),([[9],5,True],9)]),
        ("Counts exactly at the minimum should join the candidate list. Keep the existing winner rule.",
         ">", ">=", [([[1,5,7,9],5,True],5),([[1,5],5,True],5),([[5,7,9],5,False],0),([[9],5,True],9)]),
    )),
    ("stocktaking", """def solve(expected, actual, reserve):
    if actual < expected:
        return max(expected - actual, reserve)
    return 0
""", (
        ("If the count matches the expectation exactly, still enter the replenishment branch. Counts above expectation stay unaltered.",
         "<", "<=", [([5,5,3],3),([5,4,3],3),([5,7,3],0),([5,1,3],4)]),
        ("Reserve is now a ceiling: if the shortage is larger than reserve, only replenish up to the reserve. Keep the trigger.",
         "max", "min", [([5,5,3],0),([5,4,3],1),([5,7,3],0),([5,1,3],3)]),
    )),
    ("scope", """def solve(name, changed, prefix):
    if name.isupper():
        return prefix + name
    if changed:
        return name.upper()
    return name
""", (
        ("Attach the prefix only to all-lowercase names rather than all-uppercase names; the other two branches stay as before.",
         "isupper", "islower", [(["alpha",True,"tmp"],"tmpalpha"),(["OMEGA",False,"tmp"],"OMEGA"),(["AlPhA",True,"tmp"],"ALPHA"),(["OMEGA",True,"tmp"],"OMEGA")]),
        ("The normalization in the changed-only branch should output lower case, without changing which names get a prefix.",
         "upper", "lower", [(["alpha",True,"tmp"],"alpha"),(["OMEGA",False,"tmp"],"tmpOMEGA"),(["AlPhA",True,"tmp"],"alpha"),(["OMEGA",True,"tmp"],"tmpOMEGA")]),
    )),
)
