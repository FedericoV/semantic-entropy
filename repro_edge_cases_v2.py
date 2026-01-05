
from utils.parsing import check_answer_correct, normalize_answer

print("--- Testing Edge Cases with New Normalization ---")

def test(ans, aliases):
    norm_ans = normalize_answer(ans)
    norm_alias = normalize_answer(aliases[0])
    print(f"Answer: '{ans}' -> Norm: '{norm_ans}'")
    print(f"Alias: '{aliases[0]}' -> Norm: '{norm_alias}'")
    match = check_answer_correct(ans, aliases)
    print(f"Match: {match}")
    print("-" * 20)

test("A.I.", ["A.I."])
test("St Louis", ["St. Louis"])
test("C++", ["C++"])
test("Cat", ["Caterpillar"]) # Should be False
test("Obama", ["Barack Obama"]) # Should be True
test("Barack Obama", ["Obama"]) # Should be True
