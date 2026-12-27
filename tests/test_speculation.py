import random

from flux.scheduler import Request
from flux.speculation import guess


def test_guesses_what_followed_the_last_time():
    text = [1, 2, 3, 4, 5, 6, 1, 2, 3, 7, 8, 9, 0, 1, 2, 3]
    assert guess(Request(0, text, 1), 4) == (7, 8, 9, 0)
    assert guess(Request(0, text, 1), 2) == (7, 8)


def test_new_text_and_short_text_give_no_guess():
    assert guess(Request(0, [1, 2, 3, 4, 5], 1), 4) == ()
    assert guess(Request(0, [1, 1], 1), 4) == ()


def test_a_loop_is_continued_past_its_end():
    assert guess(Request(0, [5, 6, 7, 5, 6, 7], 1), 7) == (5, 6, 7, 5, 6, 7, 5)
    assert guess(Request(0, [4, 4, 4, 4], 1), 3) == (4, 4, 4)


def test_growing_text_gives_the_same_guesses_as_reading_it_afresh():
    rng = random.Random(0)
    growing = Request(0, [rng.randrange(4) for _ in range(5)], 1)
    for _ in range(300):
        growing.tokens += [rng.randrange(4) for _ in range(rng.randint(1, 4))]
        text = growing.tokens
        ends = [e for e in range(3, len(text)) if text[e - 3 : e] == text[-3:]]
        expected = tuple(text[ends[-1] :] * 5)[:5] if ends else ()
        assert guess(growing, 5) == expected
