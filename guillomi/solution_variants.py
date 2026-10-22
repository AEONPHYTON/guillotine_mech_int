"""The spellings under which a solution is looked up in the vocabulary.

Single source of truth for scripts/01_token_check.py and scripts/03_pilot.py.

Why `space_as_written` is the primary one: the first pilot lowercased every solution, but the
dataset has one solution that is not lowercase ("PC", guillo_10). Looking up " pc" instead of
" PC" put the right token at rank 22 instead of 3 on Gemma and turned a pass of the sanitize
gate into a fail. The leading space is there because after "Answer:" the model predicts
" word", with the space attached (checked on both tokenizers).
"""

SOLUTION_VARIANTS = {
    "space_as_written": lambda w: " " + w,          # PRIMARY: the spelling used in the dataset
    "space_lower": lambda w: " " + w.lower(),       # sensitivity: first spelling used in the pilot
    "space_capitalized": lambda w: " " + w.capitalize(),
    "nospace_lower": lambda w: w.lower(),           # what Study 1 looked up (wrong token, flaw F4)
    "space_upper": lambda w: " " + w.upper(),
}
