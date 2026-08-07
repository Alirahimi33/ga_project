import re

def simplify_and_dedupe(solutions):
    unique_solutions = {}
    for sol in solutions:
        comp, mse32, mse64, formula = sol
        # نرمال‌سازی ساده برای تشخیص جابه‌جایی عملوندها
        normalized_form = "".join(sorted(formula.replace(" ", "").split("+")))
        key = (comp, round(mse32, 5))
        if key not in unique_solutions:
            unique_solutions[key] = (comp, mse32, mse64, formula)
    return list(unique_solutions.values())
