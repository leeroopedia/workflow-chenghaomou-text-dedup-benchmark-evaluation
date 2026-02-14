"""
Text preprocessing functions for benchmark datasets.

Provides normalization and cleaning routines used by the CORE and NEWS-COPY
benchmark datasets before deduplication evaluation.
"""

import regex as re


DIGIT_RE = re.compile(r"\d")
PUNCT_OR_NON_PRINTING_CHARS_RE = re.compile(r"[\p{P}\p{C}\p{S}]+")


def normalize(line: str) -> str:
    """Normalize a line of text by lowercasing, replacing digits, and removing punctuation.

    Based on the cc_net text normalizer from Facebook Research.

    Parameters
    ----------
    line : str
        The line of text to normalize.

    Returns
    -------
    str
        The normalized line of text.

    Examples
    --------
    >>> normalize("Hello, world!")
    'hello world'
    >>> normalize("Hello, 123!")
    'hello 000'
    """
    line = line.strip()
    if not line:
        return line
    line = line.lower()
    line = DIGIT_RE.sub("0", line)
    line = PUNCT_OR_NON_PRINTING_CHARS_RE.sub("", line)
    return line


def news_copy_preprocessing(text: str) -> str:
    """Preprocess text for the NEWS-COPY benchmark.

    Removes special characters, joins hyphenated line breaks, strips
    non-ASCII characters. This matches the preprocessing used in the
    original NEWS-COPY evaluation.

    Parameters
    ----------
    text : str
        The input text to be processed.

    Returns
    -------
    str
        The processed text.
    """
    chars_to_remove = r'"#$%&\()*+/:;<=>@[\\]^_`{|}~.?,!\''
    text = text.replace("-\n", "").replace("\n", " ")
    text = text.translate(str.maketrans("", "", chars_to_remove))
    text = text.encode("ascii", "ignore").decode()
    return text
