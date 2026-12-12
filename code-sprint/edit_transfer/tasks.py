"""Small hand-written transfer set: two different requirements per Python source."""

# Each fixture contains the visible source, then two alternative requests and
# independently hand-specified input/output probes. None comes from OCI.
FIXTURES = (
    ("inventory", """def solve(stock, reorder_at, target):
    if stock <= reorder_at:
        return max(target - stock, 0)
    return stock - stock
""", (
        ("Only reorder once stock has actually fallen below the reorder point. Exactly at that point, return no order.",
         "<=", "<", [([3,3,11],0), ([2,3,11],9), ([2,3,1],0), ([4,3,11],0)]),
        ("When reorder is triggered, order at least one unit even if the target is already reached. If reorder is not triggered, continue returning no order.",
         "0", "1", [([3,3,11],8), ([2,3,2],1), ([2,3,1],1), ([4,3,11],0)]),
    )),
    ("invoice", """def solve(total, membership, threshold):
    if total > threshold and membership == 'member':
        return total - 2
    return total
""", (
        ("A member who spends exactly the qualifying amount now gets the discount too.",
         ">", ">=", [([10,"member",10],8),([9,"member",10],9),([11,"member",10],9),([11,"visitor",10],11)]),
        ("The promotion is now for visitors rather than members. Keep the existing spending cutoff.",
         "==","!=", [([12,"visitor",10],10),([12,"member",10],12),([10,"visitor",10],10),([5,"visitor",10],5)]),
    )),
    ("support", """def solve(minutes, priority, urgent):
    if minutes >= 15:
        return max(priority, urgent)
    return priority
""", (
        ("At minute fifteen, return the original priority, just as on minute fourteen. Escalation should kick in after that.",
         ">=",">", [([15,1,7],1),([16,1,7],7),([14,1,7],1),([18,9,7],9)]),
        ("For the aged-ticket branch pick whichever numeric code denotes higher urgency. In this system a smaller number means more urgent.",
         "max","min", [([15,4,7],4),([16,8,2],2),([14,8,2],8),([17,5,5],5)]),
    )),
    ("export", """def solve(values, full_name, verbose):
    if len(values) < 3 and verbose == 'yes':
        return full_name.lower()
    return full_name.strip()
""", (
        ("Verbose mode may use the normalized spelling when there are exactly three items as well as when there are fewer.",
         "<","<=", [([[1,2,3],"AbC","yes"],"abc"),([[1,2,3,4],"AbC","yes"],"AbC"),([[1,2],"AbC","yes"],"abc"),([[2,3,4],"AbC","no"],"AbC")]),
        ("The verbose branch must export capitals. Leave the fallback spelling untouched.",
         "lower","upper", [([[1,2],"AbC","yes"],"ABC"),([[1,2,3],"AbC","yes"],"AbC"),([[1,2],"AbC","no"],"AbC"),([[],"one","yes"],"ONE")]),
    )),
    ("retry", """def solve(error_codes, permanent, delay):
    attempts = 1
    for status in error_codes:
        if status != permanent:
            attempts += delay
    return attempts
""", (
        ("Permanent failures should be the only failures that count toward the retry score. Leave the base score alone.",
         "!=","==", [([[3,4,3],3,2],5),([[4,4],3,2],1),([[3],3,7],8),([[],3,4],1)]),
        ("Use three attempts as the starting value instead of the current default. Keep the existing retryable-status rule.",
         "1","3", [([[3,4,3],3,2],5),([[4,4],3,2],7),([[3],3,7],3),([[],3,4],3)]),
    )),
    ("auction", """def solve(amounts, reserve, fallback):
    winning = fallback
    eligible = [bid for bid in amounts if bid > reserve]
    if eligible:
        winning = min(eligible)
    return winning
""", (
        ("An offer that exactly matches the reserve should be eligible rather than ignored. Do not change how an eligible bid is chosen.",
         ">",">=", [([[4,5,8],5,0],5),([[4,5],5,11],5),([[4],5,11],11),([[8,7],5,11],7)]),
        ("When there are qualifying offers the highest one should win, not the lowest one. Keep the existing reserve rule.",
         "min","max", [([[4,5,8,9],5,0],9),([[4,5],5,11],11),([[4,9],5,11],9),([[8,7],5,11],8)]),
    )),
    ("shipment", """def solve(parcel_weights, cutoff, surcharge):
    cost = 2
    for weight in parcel_weights:
        if weight >= cutoff:
            cost += surcharge
    return cost
""", (
        ("Use a base dispatch fee of four even if nothing is shipped. Keep the surcharge conditions as they are.",
         "2","4", [([[],3,10],4),([[2,3,5],3,10],24),([[1,2],3,10],4),([[4],3,7],11)]),
        ("A parcel that weighs exactly the cutoff should not receive a surcharge. Heavier parcels still do.",
         ">=",">", [([[],3,10],2),([[2,3,5],3,10],12),([[1,2,3],3,10],2),([[4],3,7],9)]),
    )),
    ("badge", """def solve(ids, expected, alias):
    if len(ids) <= 2 and alias.islower():
        return ids.count(expected)
    return len(ids)
""", (
        ("The short-list branch should apply only below two entries, not when there are exactly two.",
         "<=","<", [([["a","b"],"a","live"],2),([["b"],"a","live"],0),([["b"],"a","LIVE"],1),([["a","b","c"],"a","live"],3)]),
        ("The short-list branch should now recognize all-capital aliases, not lower-case ones. Keep its size limit unchanged.",
         "islower","isupper", [([["a","b"],"a","LIVE"],1),([["a","b"],"a","live"],2),([["b"],"a","LIVE"],0),([["a","b","c"],"a","LIVE"],3)]),
    )),
)
