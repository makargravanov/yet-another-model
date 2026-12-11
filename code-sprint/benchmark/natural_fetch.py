"""Fetch only allowlisted educational modules, verifying every pinned Git blob."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

REVISION = "9059f70e80e3be3c987b9e7c20d63f5053b0d440"
LICENSE_GIT_SHA1 = "de631c3ef33374d91a78dca3a656806e4e3bb890"
SOURCES_DIGEST = "ca912f759235b693b5c70dc54627001dbe5c34765ebaea9ab67aa856c4cf7ede"
CACHE = Path(__file__).with_name("cache") / "natural"
RAW = f"https://raw.githubusercontent.com/TheAlgorithms/Python/{REVISION}"
TREES = {
    "maths": "75a17dfede135d01a8d935920d82d8285e5f57c8",
    "strings": "5ef0fe276bb677b98d945c62e0c7246f6e2c5ec5",
    "sorts": "209009341e98a87a2188fd0cf6aa96d2891a0a07",
    "conversions": "28dca18a777d684a3ee0288509aad84e11ccbab2",
    "dynamic_programming": "90631de5a9193e227c53f6b0d6014af72e6490c0",
    "matrix": "eaee5f36a66761e2cbfb7d7ddadffb33201a67d9",
}
ALLOW = {
    "maths": """
        abs aliquot_sum allocation_number arc_length area average_absolute_deviation
        average_mean average_median average_mode base_neg2_conversion basic_maths
        binary_exponentiation binary_multiplication binomial_coefficient binomial_distribution
        binomial_expansion ceil chebyshev_distance check_polygon collatz_sequence combinations
        continued_fraction decimal_isolate decimal_to_fraction derangement digital_root
        disarium double_factorial euclidean_distance factorial factors fibonacci find_max
        find_min floor gcd_of_n_numbers geometric_mean greatest_common_divisor
        integer_square_root interquartile_range is_int_palindrome is_square_free
        jaccard_similarity josephus_problem juggler_sequence keith_number
        kth_lexicographic_permutation least_common_multiple line_length lucas_series
        manhattan_distance max_sum_sliding_window ncr_combinations number_of_digits
        padovan_sequence pell_number perfect_cube perfect_number perfect_square persistence
        polynomial_evaluation power_using_recursion pythagoras radians recursive_digit_sum
        remove_digit reverse_factorial_recursive shoelace_area signum sock_merchant
        sum_of_arithmetic_series sum_of_digits sum_of_geometric_progression
        sum_of_harmonic_series sumset sylvester_sequence three_sum trailing_zeroes triplet_sum
        two_pointer two_sum volume weighted_average
    """.split(),
    "strings": """
        alternative_string_arrange camel_case_to_snake_case
        can_string_be_rearranged_as_palindrome capitalize check_anagrams count_vowels
        count_vowels_consonants damerau_levenshtein_distance edit_distance hamming_distance
        is_contains_unique_chars is_isogram is_isomorphic is_pangram join
        largest_smallest_words levenshtein_distance longest_word_in_sentence lower manacher
        min_window_substring naive_string_search ngram palindrome pig_latin prefix_function
        remove_duplicate reverse_letters reverse_words snake_case_to_camel_pascal_case split
        string_is_valid_number string_switch_case strip text_justification title
        top_k_frequent_words upper wave_string wildcard_pattern_matching word_occurrence
        word_patterns z_function
    """.split(),
    "sorts": """
        binary_insertion_sort bubble_sort bucket_sort cocktail_shaker_sort comb_sort
        counting_sort cycle_sort cyclic_sort double_sort dutch_national_flag_sort
        exchange_sort gnome_sort insertion_sort iterative_merge_sort merge_sort natural_sort
        odd_even_sort pancake_sort pigeon_sort pigeonhole_sort quick_sort radix_sort
        recursive_insertion_sort reverse_selection reversort selection_sort shell_sort
        strand_sort wiggle_sort
    """.split(),
    "conversions": """
        binary_to_decimal binary_to_hexadecimal binary_to_octal decimal_to_any
        decimal_to_binary decimal_to_hexadecimal decimal_to_octal excel_title_to_column
        hex_to_bin hex_to_rgb hexadecimal_to_decimal octal_to_binary octal_to_decimal
        octal_to_hexadecimal roman_numerals temperature_conversions
    """.split(),
    "dynamic_programming": """
        catalan_numbers climbing_stairs edit_distance factorial fibonacci fizz_buzz
        integer_partition longest_common_subsequence longest_common_substring
        longest_increasing_subsequence longest_increasing_subsequence_iterative
        max_non_adjacent_sum max_product_subarray max_subarray_sum minimum_coin_change
        minimum_cost_path minimum_partition minimum_size_subarray_sum minimum_steps_to_one
        narcissistic_number range_sum_query subset_generation sum_of_subset trapped_water
        tribonacci word_break
    """.split(),
    "matrix": """
        binary_search_matrix count_negative_numbers_in_sorted_matrix count_paths
        largest_square_area_in_matrix median_matrix pascal_triangle rotate_matrix
        searching_in_sorted_matrix similar_matrices validate_sudoku_board
    """.split(),
}


def get(url, limit):
    error = None
    for attempt in range(3):
        try:
            request = Request(url, headers={"User-Agent": "yam-code-sprint-training-data"})
            with urlopen(request, timeout=25) as response:
                raw = response.read(limit + 1)
            if len(raw) > limit:
                raise ValueError(f"Oversize response: {url}")
            return raw
        except (URLError, TimeoutError, ConnectionError) as exc:
            error = exc
            time.sleep(1 + attempt)
    raise RuntimeError(f"Unable to read {url}: {error}")


def pinned(cache, offline):
    """Tree metadata provides hashes, not source. Only selected stems are downloaded."""
    manifest = cache / "trees.json"
    if manifest.exists():
        tree = json.loads(manifest.read_text())
    elif offline:
        raise FileNotFoundError(manifest)
    else:
        tree = {}
        for folder, tree_id in TREES.items():
            url = f"https://api.github.com/repos/TheAlgorithms/Python/git/trees/{tree_id}"
            index = json.loads(get(url, 250_000))
            wanted = {name + ".py" for name in ALLOW[folder]}
            tree[folder] = [row for row in index["tree"] if row["path"] in wanted]
        manifest.write_text(json.dumps(tree))
    selected = {}
    for folder, stems in ALLOW.items():
        blobs = {e["path"]: e["sha"] for e in tree[folder] if e["type"] == "blob"}
        for stem in stems:
            selected[f"{folder}/{stem}.py"] = blobs[stem + ".py"]
    digest = hashlib.sha256(json.dumps(sorted(selected.items())).encode()).hexdigest()
    if digest != SOURCES_DIGEST:
        raise ValueError("Pinned module digest mismatch")
    return selected


def materialize(cache, relative, sha, offline):
    path = cache / relative
    if path.exists():
        raw = path.read_bytes()
    elif offline:
        raise FileNotFoundError(path)
    else:
        raw = get(f"{RAW}/{relative}", 50_000)
    git_hash = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    if git_hash != sha:
        raise ValueError(f"Git blob mismatch: {relative}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return path


def fetch(cache=CACHE, offline=False, workers=5):
    cache.mkdir(parents=True, exist_ok=True)
    license_path = materialize(cache, "LICENSE.md", LICENSE_GIT_SHA1, offline)
    if "MIT License" not in license_path.read_text(encoding="utf-8"):
        raise ValueError("Unexpected license")
    selected = pinned(cache, offline)

    def download(item):
        relative, sha = item
        return relative, materialize(cache, relative, sha, offline)

    results = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (name, path) in enumerate(pool.map(download, sorted(selected.items())), 1):
            results[name] = path
            if i % 25 == 0 and not offline:
                print(f"{i}/{len(selected)} verified modules", file=sys.stderr, flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    print(len(fetch(offline=args.offline)), "pinned source files")
