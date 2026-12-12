"""Short runs, shift scheduling and bounded time-series summaries."""
from .task import Task, column

RUNS = [
    ([], 2, 0, 0), ([2, 2, 3], 2, 3, 1), ([0, 0], 0, 2, 0),
    ([1, 3, 4, 0, 5], 2, 2, 2), ([3, -1, 3, 3], 3, 2, 0),
    ([-1, -1], 0, 0, 0), ([5, 6, 6, 5], 5, 4, 2), ([0, -1, 1, 0], 0, 2, 1),
    ([1, 2, 3, 2, 1, 3], 2, 3, 1),
]
STREAK = ("Daily attendance is listed in order. Return the longest run of consecutive "
          "days with attendance {} the target. Missing days marked -1 break a run. "
          "The target is nonnegative. Return zero if no day qualifies.")

TASKS = [
    Task("run-inclusive", "attendance, target", STREAK.format("at least"),
         """
         longest = 0
         run = 0
         for day in attendance:
             run = run + 1 if day >= target else 0
             longest = max(longest, run)
         return longest
         """, column(RUNS, 0), "attendance"),

    Task("run-exclusive", "attendance, target", STREAK.format("strictly above"),
         """
         longest = 0
         run = 0
         for day in attendance:
             run = run + 1 if day > target else 0
             longest = max(longest, run)
         return longest
         """, column(RUNS, 1), "attendance"),

    Task("quarterly-report", "months",
         "Convert monthly balances into consecutive three-month totals starting at month zero. "
         "Skip the incomplete quarter at the end and keep negative balances.",
         "return [sum(months[i:i + 3]) for i in range(0, len(months) - 2, 3)]",
         [([], []), ([1], []), ([1, 2], []), ([1, -2, 3], [2]),
          ([2, 2, 2, 9], [6]), ([1, -1, 0, 7, -9, 0], [0, -2]),
          ([1, 2, 3, 4, 5, 6, 7, 8], [6, 15]), ([-1, -1, -1], [-3])]),

    Task("desk-window", "slots, length",
         "Desk slots are 0 for free and 1 for booked. Find the first place to fit length "
         "consecutive free slots. Return its zero-based start or -1. Length is positive.",
         """
         free = 0
         for i in range(len(slots)):
             free = free + 1 if slots[i] == 0 else 0
             if free == length:
                 return i - length + 1
         return -1
         """,
         [([], 1, -1), ([0], 1, 0), ([1, 1], 1, -1), ([0, 1, 0, 0], 2, 2),
          ([0, 0, 0, 1, 0, 0], 2, 0), ([1, 0, 1, 0], 2, -1),
          ([1, 1, 0, 0, 0], 3, 2), ([0, 0], 3, -1)]),

    Task("studio-visits", "minutes, gap",
         "A studio logs check-ins in nondecreasing minutes. The first check-in opens a visit. "
         "Start another whenever the gap from the previous check-in exceeds gap. "
         "Return the number of visits, or zero for an empty log.",
         """
         visits = 1 if minutes else 0
         for i in range(1, len(minutes)):
             if minutes[i] - minutes[i - 1] > gap:
                 visits += 1
         return visits
         """,
         [([], 10, 0), ([0], 0, 1), ([7, 7], 0, 1), ([1, 6, 11], 5, 1),
          ([1, 7, 13], 5, 3), ([0, 1, 1, 2], 0, 3), ([3, 30, 31, 32, 90], 20, 3),
          ([10, 30, 50, 80], 20, 2)]),

    Task("bike-return", "start, end, grace",
         "Bike pickup and return are minutes after midnight. An earlier return time means "
         "the next day, equal times mean a zero-length rental. Subtract the free grace minutes "
         "then return how many started hours to bill, never below zero.",
         """
         duration = (end - start) % 1440
         return (max(0, duration - grace) + 59) // 60
         """,
         [(10, 10, 5, 0), (10, 11, 0, 1), (10, 70, 0, 1), (10, 71, 0, 2),
          (1410, 30, 5, 1), (1435, 6, 11, 0), (1350, 35, 4, 3),
          (0, 30, 60, 0), (0, 1439, 0, 24)]),

    Task("shared-shift", "first, second",
         "Two shifts are given as [start, end] minutes on one day, with start no later than end. "
         "Return the number of full 15-minute meetings that fit back-to-back in their overlap. "
         "Touching shifts have no overlap.",
         """
         low = max(first[0], second[0])
         high = min(first[1], second[1])
         return max(0, high - low) // 15
         """,
         [([0, 30], [30, 40], 0), ([0, 15], [0, 15], 1), ([1, 8], [2, 20], 0),
          ([0, 80], [5, 50], 3), ([12, 12], [0, 40], 0), ([90, 120], [0, 40], 0),
          ([20, 100], [10, 51], 2), ([10, 51], [20, 100], 2)]),

    Task("reading-drop", "readings, limit",
         "Return the zero-based index of the first reading that fell by more than limit "
         "from the immediately preceding reading. Ignore pairs with any negative reading "
         "and return -1 if there is no such drop. Limit is nonnegative.",
         """
         for i in range(1, len(readings)):
             if readings[i] >= 0 and readings[i - 1] - readings[i] > limit:
                 return i
         return -1
         """,
         [([], 1, -1), ([12], 0, -1), ([10, 7], 3, -1), ([10, 6], 3, 1),
          ([10, -1, 1], 5, -1), ([-1, 5, 3, 2], 1, 2), ([4, 4, 3], 0, 2),
          ([1, 5, 3, 0], 1, 2), ([3, -2, 3, 0], 2, 3)]),

    Task("daily-handover", "events",
         "A blank event marks the end of a day. Return the last nonempty event of each "
         "nonempty day, including an unfinished day at the end. Use only the empty string "
         "as the day separator.",
         """
         records = []
         last = ''
         for event in events + ['']:
             if event:
                 last = event
             elif last:
                 records = records + [last]
                 last = ''
         return records
         """,
         [([], []), (["", ""], []), (["A", "B"], ["B"]), (["x", "", "y"], ["x", "y"]),
          (["", "x", "", "", "x", ""], ["x", "x"]), ([" ", "a", "", " "], ["a", " "]),
          (["A", "B", "", "C", "D", ""], ["B", "D"]), (["A", ""], ["A"])]),

    Task("rest-day", "start, offset, closed",
         "Weekdays run from 0 to 6. Move offset calendar days from start, wrapping weekly. "
         "If that weekday is closed, advance to the next open one. Return the weekday number "
         "or -1 when every day is closed. Negative offsets are allowed.",
         """
         for delay in range(7):
             day = (start + offset + delay) % 7
             if day not in closed:
                 return day
         return -1
         """,
         [(0, 0, [], 0), (6, 2, [], 1), (4, 1, [5, 6], 0),
          (6, 0, [0, 6, 1], 2), (1, -3, [5], 6), (0, 7, [0, 1, 2, 3, 4, 5, 6], -1),
          (2, 21, [2, 2], 3), (0, -1, [6, 0], 1)]),
]
