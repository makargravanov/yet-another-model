"""Short text fields and customer-facing formatting."""
from .task import Task, column

LABELS = [
    ("  Blue | Green | Red ", "Blue", "Red"), ("|  |Berry|", "Berry", "Berry"),
    ("", "", ""), ("|  |", "", ""), ("A | | B", "A", "B"),
    ("  tiny   hut | oak  ", "tiny   hut", "oak"), ("  0  ", "0", "0"),
    ("| NORTH|East||south |", "NORTH", "south"), ("red|red|red", "red", "red"),
]
DISPLAY = ("A product may have several labels separated by |. Trim each label, ignore blank "
           "ones and return the {} remaining label exactly as written. Return an empty string "
           "if there is none.")

TASKS = [
    Task("catalog-primary", "field", DISPLAY.format("first"),
         """
         for part in field.split('|'):
             if part.strip():
                 return part.strip()
         return ''
         """, column(LABELS, 0), "catalog"),

    Task("catalog-recent", "field", DISPLAY.format("last"),
         """
         result = ''
         for part in field.split('|'):
             if part.strip():
                 result = part.strip()
         return result
         """, column(LABELS, 1), "catalog"),

    Task("badge", "name",
         "Make an uppercase badge from the first and last whitespace-separated words' initials. "
         "Use just one letter for a single word, and an empty string for a blank name.",
         """
         words = name.split()
         if len(words) < 2:
             return name.strip()[:1].upper()
         return (words[0][0] + words[-1][0]).upper()
         """,
         [("", ""), ("   ", ""), ("hayden", "H"), ("  al Kim  ", "AK"),
          ("a d b", "AB"), ("Jo-Anne  jones", "JJ"), ("m\tn", "MN"), ("bo bo", "BB")]),

    Task("packing-notes", "lines",
         "Prepare a packing slip from a list of notes. On each line discard the first # "
         "and everything after it. Trim the result, drop empty lines, then join the rest with '; '.",
         """
         notes = [line.split('#')[0].strip() for line in lines]
         return '; '.join([x for x in notes if x])
         """,
         [([], ""), (["", "  ", "#x"], ""), (["cold#fragile"], "cold"),
          (["  red  ", " blue #1", "  "], "red; blue"), (["a#b#c", "a"], "a; a"),
          (["#a", " small  box "], "small  box"), (["x", "#", "y#"], "x; y"),
          (["a;b", " 0 "], "a;b; 0")]),

    Task("empty-columns", "line",
         "Clean a simple comma-separated row with no quoted fields. Trim each field and replace "
         "every empty field with a dash. Return a list, keeping leading and trailing columns.",
         "return [part.strip() or '-' for part in line.split(',')]",
         [("", ["-"]), (",", ["-", "-"]), ("  a , b ", ["a", "b"]), ("a,,b", ["a", "-", "b"]),
          ("  ,  3 ,", ["-", "3", "-"]), ("-", ["-"]), (" x y ", ["x y"]),
          (",z,,", ["-", "z", "-", "-"])]),

    Task("narrow-sign", "label, width",
         "Trim whitespace from both ends of a sign. If it exceeds width characters, keep its "
         "beginning and end it with one '~' inside the limit. A nonpositive width gives an empty string.",
         """
         text = label.strip()
         if width <= 0:
             return ''
         return text if len(text) <= width else text[:width - 1] + '~'
         """,
         [("  a  ", 1, "a"), ("ab", 1, "~"), ("abc", 3, "abc"), (" abcdef ", 4, "abc~"),
          (" b c ", 2, "b~"), (" zero", 0, ""), ("  ", 6, ""), ("a", -1, "")]),

    Task("shelf-code", "label, width",
         "For a shelf label made of ASCII characters, discard punctuation and spaces, keeping only "
         "letters and digits. Return the final width characters in uppercase. Width is nonnegative. "
         "Return an empty string when width is zero.",
         """
         code = ''.join([ch for ch in label if ch.isalnum()])
         return code[-width:].upper() if width else ''
         """,
         [("", 2, ""), (" Ab-23 ", 3, "B23"), ("a-00_z", 8, "A00Z"), ("%%% ", 2, ""),
          ("0-1", 0, ""), ("ReD! ?", 2, "ED"), ("x9-8.", 1, "8"), ("a / b", 2, "AB")]),

    Task("topic-index", "post",
         "From a space-separated post, take words beginning with #, remove only that first #, "
         "and lowercase the rest. Ignore bare # and repeated topics. Return topics in first-seen order.",
         """
         topics = []
         for word in post.split():
             topic = word[1:].lower()
             if word.startswith('#') and topic and topic not in topics:
                 topics = topics + [topic]
         return topics
         """,
         [("", []), ("# a b", []), ("#Pie #pie #Jam", ["pie", "jam"]),
          ("cake#red #blue", ["blue"]), ("##One #Two #", ["#one", "two"]),
          ("  #z   #A #Z ", ["z", "a"]), ("x #0 #0", ["0"]),
          ("#Pie, #pie", ["pie,", "pie"])]),

    Task("short-headline", "note",
         "Return the part of a note before the first period or exclamation mark, whichever "
         "comes first. Trim surrounding whitespace. Keep the whole trimmed note if neither occurs.",
         "return note.split('.')[0].split('!')[0].strip()",
         [("", ""), ("  Hi  ", "Hi"), ("hello! Again.", "hello"), ("A.B!", "A"),
          ("!wow", ""), (" Hello  world .  ", "Hello  world"), ("what? why!", "what? why"),
          (" .a.b", "")]),

    Task("guest-label", "entry",
         "A guest entry is either a display name or 'family, given' with a single comma. "
         "Return given then family, trimming each part and placing one space between nonempty "
         "parts. For a display name just trim the ends.",
         """
         parts = entry.split(',')
         if len(parts) == 1:
             return entry.strip()
         return (parts[1].strip() + ' ' + parts[0].strip()).strip()
         """,
         [("Fox, Ann", "Ann Fox"), (" Li , Bo ", "Bo Li"), (" Young ,", "Young"),
          (",  Jo ", "Jo"), ("  One   Word ", "One   Word"), (",", ""),
          ("Vega, Ana  Rosa", "Ana  Rosa Vega"), ("   ", "")]),
]
