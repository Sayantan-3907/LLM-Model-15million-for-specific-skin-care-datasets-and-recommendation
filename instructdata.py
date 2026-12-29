import json
import os
import random

os.makedirs("data", exist_ok=True)

qa_pairs = [
    ("What is the best skincare routine for dry skin?",
     "For dry skin, use a creamy non-foaming cleanser, apply hyaluronic acid on damp skin, seal it in with a rich ceramide moisturizer, and finish with a hydrating broad-spectrum SPF 30+ sunscreen in the morning."),
    ("Recommend the best skin care for dry skin",
     "Start with a gentle hydrating cleanser, layer a hyaluronic acid serum on damp skin, use a thick moisturizer with ceramides and squalane, and wear sunscreen every morning. Avoid harsh foaming cleansers and over-exfoliating."),
    ("What skincare should I use for oily and acne-prone skin?",
     "Use a gentle foaming cleanser, treat with 2% salicylic acid (BHA) 2 to 4 nights a week to unclog pores, apply a lightweight niacinamide moisturizer, and finish with a non-comedogenic sunscreen in the morning."),
    ("How do I build a routine for sensitive skin?",
     "Keep it minimal: use a fragrance-free creamy cleanser, a soothing barrier moisturizer with ceramides and panthenol, and a mineral sunscreen with zinc oxide. Avoid strong acids, fragrance, and high-strength retinol at first."),
    ("What does salicylic acid do?",
     "Salicylic acid is an oil-soluble beta hydroxy acid (BHA) that penetrates into pores to dissolve excess oil and dead skin cells. It is typically used at 0.5% to 2% for oily, blackhead-prone, and acne-prone skin."),
    ("What does niacinamide do for skin?",
     "Niacinamide (vitamin B3) helps regulate oil production, calm redness, strengthen the skin barrier, and minimize the appearance of pores. It pairs well with hyaluronic acid, ceramides, and salicylic acid."),
    ("Can I use retinol and benzoyl peroxide together?",
     "Avoid layering retinol and benzoyl peroxide at the exact same time because they can cause significant dryness and irritation and reduce effectiveness. Use benzoyl peroxide in the morning or alternate nights with retinol."),
    ("Can I mix retinol with AHAs or BHAs?",
     "It is generally best to avoid layering retinol with strong AHAs like glycolic acid or BHAs like salicylic acid in the same routine to prevent barrier irritation. Alternate them on different nights and wear SPF 30+ during the day."),
    ("How should I use hyaluronic acid?",
     "Apply hyaluronic acid to slightly damp skin so it can bind water effectively, then immediately follow with a moisturizer containing ceramides or occlusives to lock in the hydration."),
    ("What is the difference between glycolic acid and lactic acid?",
     "Both are alpha hydroxy acids (AHAs) that exfoliate the skin surface. Glycolic acid has a smaller molecule and penetrates deeper for stronger exfoliation, while lactic acid is gentler and better suited for dry or sensitive skin."),
    ("What should I do for severe cystic acne or a spreading rash?",
     "If you have severe cystic acne, spreading rashes, swelling, or signs of infection, consult a board-certified dermatologist rather than relying on over-the-counter skincare products."),
    ("What ingredients pair well with niacinamide?",
     "Niacinamide pairs well with hyaluronic acid, ceramides, salicylic acid, zinc, and most gentle hydrators.")
]

# Repeat slightly with minor prompt variations so the tiny model learns the chat format cleanly
prefixes = ["", "Can you help me: ", "Question: ", "Please tell me, "]
with open("data/instruct.jsonl", "w", encoding="utf-8") as f:
    for _ in range(30):
        for prompt, response in qa_pairs:
            p = random.choice(prefixes) + prompt
            f.write(json.dumps({"prompt": p, "response": response}) + "\n")

print("Saved data/instruct.jsonl")