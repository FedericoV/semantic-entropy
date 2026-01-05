from utils.parsing import check_answer_correct

print("---"Testing Edge Cases"---")

# Case 1: Punctuation at boundaries (Fails with \b)
ans = "A.I."
alias = ["A.I."]
print(f"Answer: '{ans}', Alias: {alias}")
print(f"Match: {check_answer_correct(ans, alias)} (Expected: True)")

# Case 2: Punctuation differences (Fails without punctuation removal)
ans = "St Louis"
alias = ["St. Louis"]
print(f"\nAnswer: '{ans}', Alias: {alias}")
print(f"Match: {check_answer_correct(ans, alias)} (Expected: True)")

# Case 3: Symbol endings
ans = "C++"
alias = ["C++"]
print(f"\nAnswer: '{ans}', Alias: {alias}")
print(f"Match: {check_answer_correct(ans, alias)} (Expected: True)")
