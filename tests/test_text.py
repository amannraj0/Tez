from tez.text import clean, code_mixing_index, script


def test_clean_repairs_mojibake_and_strips_links():
    assert clean("tou ðŸ˜… https // t . co / hBg7zS0viy") == "tou 😅"
    assert clean("@ abc @ def hello") == "@user hello"
    assert "co /" not in clean("khus rakhe.. Ameen co / A0F")


def test_script_and_cmi():
    assert script("यह अच्छा है") == "devanagari"
    assert script("yeh accha hai") == "latin"
    assert script("yeh अच्छा hai") == "mixed"
    assert code_mixing_index(["Hin", "Hin", "Hin"]) == 0.0
    assert code_mixing_index(["Hin", "Eng", "O"]) == 50.0
