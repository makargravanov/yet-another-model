"""Operations on small tables represented as lists of rows."""
from .task import Task, column

QUOTES = [
    ([], 2, -1, -1), ([[5, 1], [5, 2]], 2, 0, 1),
    ([[0, 0], [3, 5], [-1, 2]], 2, -1, -1), ([[8, 2], [4, 3], [8, 1]], 2, 0, 2),
    ([[9, 1], [4, 2], [5, 2]], 2, 1, 1), ([[1, 1], [1, 0], [1, 0]], 0, 1, 2),
    ([[3, 1]], 1, 0, 0), ([[3, 2], [2, 2], [2, 3], [2, 1]], 2, 1, 3),
    ([[1, 2], [1, 1], [1, 0]], 2, 0, 2),
]
BIDS = ("Each quote is [price, delivery_days]. Ignore nonpositive prices and deliveries "
        "taking more than days. Return the zero-based index of the cheapest eligible quote, "
        "breaking ties in favor of the {} one listed. Return -1 if none qualifies.")

TASKS = [
    Task("vendor-early", "quotes, days", BIDS.format("first"),
         """
         best = -1
         for i in range(len(quotes)):
             price = quotes[i][0]
             if price > 0 and quotes[i][1] <= days:
                 if best < 0 or price < quotes[best][0]:
                     best = i
         return best
         """, column(QUOTES, 0), "quotes"),

    Task("vendor-late", "quotes, days", BIDS.format("last"),
         """
         best = -1
         for i in range(len(quotes)):
             price = quotes[i][0]
             if price > 0 and quotes[i][1] <= days:
                 if best < 0 or price <= quotes[best][0]:
                     best = i
         return best
         """, column(QUOTES, 1), "quotes"),

    Task("delivery-gaps", "rows",
         "A delivery log contains [ordered, received] pairs. Negative received counts mean "
         "unreported. Return only confirmed shortages, as [zero-based row index, missing units] "
         "pairs in the original order.",
         """
         gaps = []
         for i in range(len(rows)):
             order = rows[i]
             if 0 <= order[1] < order[0]:
                 gaps = gaps + [[i, order[0] - order[1]]]
         return gaps
         """,
         [([], []), ([[4, 4], [4, 6]], []), ([[2, 0]], [[0, 2]]),
          ([[4, -1], [8, 2]], [[1, 6]]), ([[1, 0], [0, 0], [4, 1]], [[0, 1], [2, 3]]),
          ([[8, -3]], []), ([[3, 2], [3, 2]], [[0, 1], [1, 1]]),
          ([[2, 1], [6, 8], [5, 0]], [[0, 1], [2, 5]])]),

    Task("shift-report", "sales, departments",
         "Sales rows look like [department, units]. For each department requested, return its "
         "total positive units sold, ignoring returns. Keep request order and repeats, and use "
         "zero for unknown departments.",
         """
         totals = []
         for name in departments:
             total = sum([r[1] for r in sales if r[0] == name and r[1] > 0])
             totals = totals + [total]
         return totals
         """,
         [([], [], []), ([], ["d"], [0]), ([["x", 1]], [], []),
          ([["a", 3], ["a", -1]], ["a", "b"], [3, 0]),
          ([["A", 3], ["a", 4]], ["a", "A", "A"], [4, 3, 3]),
          ([["a", 2], ["z", 1], ["a", 8]], ["z", "a"], [1, 10]),
          ([["c", -1], ["b", 0]], ["c", "b"], [0, 0]),
          ([["", 1], ["b", 4]], ["b", "", "a"], [4, 1, 0])]),

    Task("preferred-contact", "contacts, person",
         "A directory contains [name, contact] strings, oldest entry first. For an exact name "
         "match, return the latest nonblank contact with its ends trimmed. Return an empty string "
         "if no usable contact exists.",
         """
         latest = ''
         for row in contacts:
             if row[0] == person and row[1].strip():
                 latest = row[1].strip()
         return latest
         """,
         [([], "Jo", ""), ([["Jo", " desk "], ["Jo", ""]], "Jo", "desk"),
          ([["Jo", "a"], ["Jo", " b "]], "Jo", "b"),
          ([["jo", "a"]], "Jo", ""), ([["Leo", "  "]], "Leo", ""),
          ([["B", "x"], ["A", "y"], ["B", "  "]], "B", "x"),
          ([["A", "x  y"]], "A", "x  y"), ([["A", "0"], ["A", "z"]], "A", "z")]),

    Task("inventory-adjustments", "initial, edits",
         "Start with a nonnegative stock level. Apply signed adjustments in order but reject "
         "any edit that would take stock below zero. Return [final stock, number of rejected edits].",
         """
         rejects = 0
         for edit in edits:
             if initial + edit < 0:
                 rejects += 1
             else:
                 initial += edit
         return [initial, rejects]
         """,
         [(0, [], [0, 0]), (2, [-3, 1, -3], [0, 1]), (0, [-1, -2, 2], [2, 2]),
          (7, [-7], [0, 0]), (1, [0, 0], [1, 0]), (10, [2, -20, -1], [11, 1]),
          (4, [-5, -4, 5, -6], [5, 2]), (7, [-7, -1, 2, -2], [0, 1])]),

    Task("meeting-seats", "requests, seats",
         "Each request gives the positive size of a party waiting for seats. Seat whole parties "
         "in order. Stop at the first one that cannot fit. Return [parties seated, seats left].",
         """
         done = 0
         for size in requests:
             if size > seats:
                 return [done, seats]
             done += 1
             seats -= size
         return [done, seats]
         """,
         [([], 5, [0, 5]), ([2], 0, [0, 0]), ([1, 2], 3, [2, 0]),
          ([5, 1], 3, [0, 3]), ([2, 5, 1], 4, [1, 2]), ([1, 1, 1], 8, [3, 5]),
          ([4, 1, 1], 4, [1, 0]), ([2, 2, 3], 6, [2, 2])]),

    Task("batch-labels", "labels",
         "An empty string on a parcel means repeat the most recent nonempty label. "
         "Before the first real label, use '?'. Return the expanded list without trimming anything.",
         """
         active = '?'
         output = []
         for label in labels:
             if label:
                 active = label
             output = output + [active]
         return output
         """,
         [([], []), ([""], ["?"]), (["a", "", "b"], ["a", "a", "b"]),
          (["", "", "x", ""], ["?", "?", "x", "x"]), ([" ", ""], [" ", " "]),
          (["a", "a"], ["a", "a"]), (["0", "", ""], ["0", "0", "0"]),
          (["?", "Z", "", "a", ""], ["?", "Z", "Z", "a", "a"])]),

    Task("training-roster", "names, absent",
         "Remove absent names from a class roster and keep only the first occurrence of "
         "each remaining name. Match names exactly. Return the surviving names in roster order.",
         """
         result = []
         for name in names:
             if name not in absent and name not in result:
                 result = result + [name]
         return result
         """,
         [([], ["A"], []), (["A", "A"], [], ["A"]), (["A"], ["A"], []),
          (["A", "a", "A"], ["a"], ["A"]), (["B", "A", "C", "B"], ["A"], ["B", "C"]),
          (["B", "A", "C", "B"], ["C", "B"], ["A"]),
          (["A", "B", "A", "C"], ["Z"], ["A", "B", "C"]),
          (["Z", "X", "Y"], ["X", "X"], ["Z", "Y"])]),

    Task("basket-total", "lines, code",
         "A shopping basket has rows [product code, unit price, quantity]. For the requested "
         "code return the net cost, counting negative quantities as returns. Ignore rows with "
         "a negative unit price.",
         "return sum([r[1] * r[2] for r in lines if r[0] == code and r[1] >= 0])",
         [([], "A", 0), ([["A", 2, 3]], "A", 6), ([["B", 3, 2]], "A", 0),
          ([["A", -1, 5], ["A", 3, 1]], "A", 3), ([["A", 4, -2]], "A", -8),
          ([["A", 2, 2], ["a", 2, 2], ["A", 1, -1]], "A", 3),
          ([["X", 0, 3], ["X", 7, 0]], "X", 0),
          ([["Q", 6, 2], ["Q", 5, -1], ["Q", 3, 4]], "Q", 19)]),
]
