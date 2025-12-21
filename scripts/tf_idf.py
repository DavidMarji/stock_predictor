import math
import numpy as np
from numpy.typing import NDArray

import re

# term is the word and doc is the string we will be searching
def calculate_tf(term : str, doc : str) -> float:
    term = term.lower()
    doc = doc.lower()

    # only counts the term if it is surrounded by whitespace, or
    # it has whitespace behind and a symbold infront
    # for example, if the term was see, it would not count seek this way
    found = re.findall(f"(?<!\w){term}(?!\w)", doc)
    num_found = len(found)

    # only takes words and not punctuation
    # instead of using .split(), this ensures that we only take words into consideration
    # when counting the number of terms in the document
    words = re.findall(r"[a-z]+", doc)

    return float(len(num_found) / len(words))

# assume term is the string and docs is a 1D numpy array of the different docs
def calculate_idf(term : str, docs : NDArray) -> float:

    pattern = re.compile(fr"(?<!\w){re.escape(term)}(?!\w)")
    num_docs_with_term = sum(pattern.search(doc) is not None for doc in docs)

    return math.log(
        len(docs) / (1 + num_docs_with_term),
        math.e
        )

def calculate_tf_idf(term : str, doc : str, docs : NDArray) -> float:

    return calculate_tf(term, doc) * calculate_idf(term, docs)


# def dataset_calculate_tf_idf(term : str, doc : str, docs : NDArray)