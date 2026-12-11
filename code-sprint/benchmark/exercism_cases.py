"""Independent, literal exercise checks. Not copied code or a native test runner."""


def truth(results):
    inputs = ((False, False), (False, True), (True, False), (True, True))
    return [(list(args), result) for args, result in zip(inputs, results, strict=True)]


# Cases supplement any direct literal doctests. A disagreement with an upstream
# demonstration excludes the entire reference, rather than dropping the test.
FIXTURES = {
    "ghost-gobble-arcade-game": {
        "eat_ghost": truth([False, False, False, True]),
        "score": truth([False, True, True, True]),
        "lose": truth([False, True, False, False]),
    },
    "electric-bill": {
        "get_extra_hours": [([0], 3), ([21], 0), ([27], 6), ([49], 4)],
        "get_kW_amount": [([0], 0.0), ([2500], 2.5), ([1472], 1.5), ([920], 0.9)],
        "get_efficiency": [([0.0], 0.0), ([25.0], 0.25), ([50.0], 0.5), ([100.0], 1.0)],
    },
    "currency-exchange": {
        "exchange_money": [([0.0, 5.0], 0.0), ([75.0, 2.0], 37.5),
                           ([4.0, 0.25], 16.0), ([8.0, 1.0], 8.0)],
        "get_change": [([0.0, 0.0], 0.0), ([18.5, 2.0], 16.5),
                       ([12.0, 12.0], 0.0), ([50.0, 37.25], 12.75)],
        "get_value_of_bills": [([1, 0], 0), ([2, 8], 16), ([25, 4], 100), ([10, 3], 30)],
        "get_number_of_bills": [([0.0, 10], 0), ([9.75, 5], 1), ([12.0, 3], 4), ([4.0, 5], 0)],
        "get_leftover_of_bills": [([0.0, 5], 0.0), ([9.5, 5], 4.5),
                                  ([12.0, 3], 0.0), ([4.0, 5], 4.0)],
    },
    "little-sisters-essay": {
        "check_sentence_ending": [([""], False), (["End."], True),
                                  (["Really?"], False), (["One. Two"], False)],
        "clean_up_spacing": [([""], ""), (["\t A  b \n"], "A  b"), (["   "], ""), (["ok"], "ok")],
    },
    "little-sisters-vocab": {
        "add_prefix_un": [(["fair"], "unfair"), (["wrap"], "unwrap"),
                          (["known"], "unknown"), (["lock"], "unlock")],
        "make_word_groups": [([["re", "start", "write"]], "re :: restart :: rewrite"),
                             ([["dis", "like"]], "dis :: dislike"),
                             ([["pre", "view", "pay", "heat"]], "pre :: preview :: prepay :: preheat"),
                             ([["un", "furl", "do"]], "un :: unfurl :: undo")],
        "remove_suffix_ness": [(["illness"], "ill"), (["emptiness"], "empty"),
                               (["kindness"], "kind"), (["silliness"], "silly")],
        "adjective_to_verb": [(["Make it soft.", -1], "soften"), (["Wood looks dark now.", 2], "darken"),
                              (["Ties are tight.", 2], "tighten"), (["It is short today.", -2], "shorten")],
    },
    "card-games": {
        "get_rounds": [([3], [3, 4, 5]), ([17], [17, 18, 19]),
                       ([98], [98, 99, 100]), ([101], [101, 102, 103])],
        "concatenate_rounds": [([[], []], []), ([[8], [9]], [8, 9]),
                               ([[], [3, 4]], [3, 4]), ([[5, 6], [7, 8]], [5, 6, 7, 8])],
        "list_contains_round": [([[], 7], False), ([[4, 6, 8], 4], True),
                                ([[3, 5, 7], 7], True), ([[1, 2], 5], False)],
        "card_average": [([[2]], 2.0), ([[3, 5, 7]], 5.0), ([[2, 3]], 2.5), ([[4, 4, 4]], 4.0)],
    },
    "chaitanas-colossal-coaster": {
        "find_my_friend": [([["Ada"], "Ada"], 0), ([["A", "B", "C"], "C"], 2),
                           ([["D", "E", "D"], "D"], 0), ([["Alex", "Bo", "Kim"], "Bo"], 1)],
        "how_many_namefellows": [([[], "Kai"], 0), ([["Jo", "Jo"], "Jo"], 2),
                                 ([["Ari", "Rin", "Kai"], "Kai"], 1), ([["A", "B"], "C"], 0)],
    },
    "making-the-grade": {
        "count_failed_students": [([[]], 0), ([[39, 40, 41]], 2),
                                  ([[50, 100]], 0), ([[0, 1, 40, 0]], 4)],
    },
}

# Clarify details missing from short docstrings, not alternative implementations.
DETAILS = {
    "eat_ghost": "Both contact and an active pellet are required.",
    "get_extra_hours": "Include three extra hours, then report the hours left after full 24-hour days.",
    "get_kW_amount": "Round the result to one decimal place.",
    "get_efficiency": "The input is a percentage and the output should be a ratio.",
    "get_number_of_bills": "Include only whole bills.",
    "make_word_groups": "Start with the prefix alone, then each prefixed word, joining entries with ' :: '.",
    "remove_suffix_ness": "Drop 'ness' and change a resulting final 'i' to 'y'.",
    "adjective_to_verb": "Use the word at the given index, drop any final period and append 'en'.",
    "find_my_friend": "Use the first match; the friend is in the queue.",
    "count_failed_students": "A score of 40 or below is a failure.",
}
