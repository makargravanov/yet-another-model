"""Prices, allocations and order handling. All money amounts are integer cents."""
from .task import Task, column

# subtotal, coupon, minimum for free shipping, fee, pre-discount answer, post-discount answer
COUPONS = [
    (100, 25, 100, 8, 75, 83), (130, 30, 100, 8, 100, 100),
    (90, 30, 100, 8, 68, 68), (10, 20, 10, 5, 0, 5),
    (0, 0, 0, 12, 0, 0), (101, 2, 100, 3, 99, 102),
    (80, 5, 75, 8, 75, 75), (0, 10, 5, 2, 2, 2),
    (20, 20, 1, 0, 0, 0), (45, 50, 20, 4, 0, 4),
]
DELIVERY = ("At checkout, subtract the coupon from the subtotal, stopping at zero. "
            "Add the fee unless the {} subtotal reaches the free shipping minimum. "
            "Return the final bill in cents. All inputs are nonnegative.")

TASKS = [
    Task("dispatch-before", "subtotal, coupon, minimum, fee", DELIVERY.format("pre-discount"),
         """
         due = max(0, subtotal - coupon)
         return due if subtotal >= minimum else due + fee
         """, column(COUPONS, 0), "shipping"),

    Task("dispatch-after", "subtotal, coupon, minimum, fee", DELIVERY.format("post-discount"),
         """
         due = max(0, subtotal - coupon)
         return due if due >= minimum else due + fee
         """, column(COUPONS, 1), "shipping"),

    Task("sheet-tray", "jobs",
         "A duplex printer starts each job on a fresh sheet. Return the number of sheets "
         "used for these page counts. Ignore cancelled jobs marked by negative counts.",
         "return sum([(pages + 1) // 2 for pages in jobs if pages > 0])",
         [([], 0), ([0], 0), ([-3, -1], 0), ([1, 1], 2), ([2, 4], 3),
          ([5, 3, 0], 5), ([-2, 6, 1], 4), ([1, 2, 3, 4, 5], 9)]),

    Task("counter-refill", "on_hand, target, pack",
         "The shop can only order whole packs. How many individual items should it order "
         "to reach at least the target stock? Buy none if already stocked. Pack size is positive.",
         """
         gap = max(0, target - on_hand)
         return (gap + pack - 1) // pack * pack
         """,
         [(1, 7, 3, 6), (0, 0, 8, 0), (9, 4, 2, 0), (7, 8, 3, 3),
          (2, 11, 4, 12), (0, 1, 20, 20), (1, 9, 1, 8), (8, 8, 7, 0)]),

    Task("divide-gratuity", "cents, staff, start",
         "Share the nonnegative tip equally among staff. Hand out leftover cents one at a time, "
         "starting at index start and wrapping to the first person. Return amounts in original "
         "staff order. Staff is a positive count and start a valid zero-based index.",
         """
         base = cents // staff
         extra = cents % staff
         return [base + (1 if (i - start) % staff < extra else 0) for i in range(staff)]
         """,
         [(7, 3, 1, [2, 3, 2]), (8, 3, 2, [3, 2, 3]), (8, 4, 3, [2, 2, 2, 2]),
          (0, 2, 1, [0, 0]), (1, 4, 0, [1, 0, 0, 0]), (19, 1, 0, [19]),
          (3, 5, 4, [1, 1, 0, 0, 1]), (23, 5, 2, [4, 4, 5, 5, 5])]),

    Task("bundled-service", "minutes, included, rate, cap",
         "Return the service surcharge in cents. After the included minutes, bill each started "
         "15-minute block at rate cents. The surcharge must not exceed cap. All inputs are nonnegative.",
         """
         extra = max(minutes - included, 0)
         return min(cap, (extra + 14) // 15 * rate)
         """,
         [(5, 10, 3, 9, 0), (10, 10, 3, 9, 0), (11, 10, 4, 20, 4),
          (25, 10, 4, 20, 4), (26, 10, 4, 20, 8), (90, 0, 5, 19, 19),
          (75, 0, 0, 10, 0), (75, 0, 4, 0, 0)]),

    Task("third-item", "prices",
         "The cashier groups the items in scan order, three at a time. In each complete "
         "group the cheapest item is free. Return the total charge, including any leftovers.",
         """
         charge = sum(prices)
         for i in range(0, len(prices) - 2, 3):
             charge -= min(prices[i:i + 3])
         return charge
         """,
         [([], 0), ([9], 9), ([4, 1], 5), ([4, 1, 5], 9), ([6, 6, 6, 7], 19),
          ([2, 8, 1, 9, 9, 5], 28), ([0, 1, 2, 4, 1], 8),
          ([2, 3, 5, 1, 4, 2, 3], 17)]),

    Task("expense-policy", "claims, daily_cap",
         "Each inner list holds one day's receipt amounts. Skip zero and negative receipts, "
         "apply the daily cap separately to each day's total, then return the whole trip's reimbursement.",
         """
         approved = 0
         for day in claims:
             approved += min(daily_cap, sum([x for x in day if x > 0]))
         return approved
         """,
         [([], 3, 0), ([[]], 4, 0), ([[4, 2], [1]], 5, 6), ([[-2, 5, 0]], 4, 4),
          ([[0], [1, 2], [3, 9]], 3, 6), ([[7], [7]], 0, 0),
          ([[10], [], [-2, 2]], 9, 11), ([[1, 1], [1], [1]], 5, 4)]),

    Task("queue-limits", "sizes, capacity",
         "Fill a van from this queue of positive parcel sizes. Skip parcels that would not fit "
         "and keep trying later ones. Return the zero-based indices of parcels taken, in queue order.",
         """
         taken = []
         for i in range(len(sizes)):
             if sizes[i] <= capacity:
                 taken = taken + [i]
                 capacity -= sizes[i]
         return taken
         """,
         [([], 5, []), ([5], 4, []), ([3, 1, 3], 4, [0, 1]), ([8, 2, 2], 4, [1, 2]),
          ([2, 7, 3], 5, [0, 2]), ([1, 1], 0, []), ([2, 2, 2], 4, [0, 1]),
          ([3, 2, 5, 1], 4, [0, 3])]),

    Task("credit-expiry", "charges, credit",
         "Apply a nonnegative credit to positive charges from left to right. Refunds (negative "
         "amounts) pass through unchanged and do not restore credit. Return the adjusted list.",
         """
         result = []
         for amount in charges:
             used = min(credit, max(amount, 0))
             result = result + [amount - used]
             credit -= used
         return result
         """,
         [([], 10, []), ([3, 5], 4, [0, 4]), ([5, -2, 4], 5, [0, -2, 4]),
          ([-3, 7], 2, [-3, 5]), ([2, 0, 1], 4, [0, 0, 0]),
          ([0, -5], 7, [0, -5]), ([1, 2, 3], 0, [1, 2, 3]),
          ([8, 5, 1], 10, [0, 3, 1])]),
]
