import os
from datasets import load_dataset

os.makedirs("data", exist_ok=True)

# 1. Core skincare seed knowledge (add more scraped text here later)
skincare_seed = """
Salicylic acid is a beta hydroxy acid (BHA) that is oil-soluble. It penetrates deep into pores to dissolve excess sebum and dead skin cells, making it ideal for oily, blackhead-prone, and acne-prone skin. Typical over-the-counter concentration is 0.5% to 2%.
Niacinamide is a form of vitamin B3 that helps regulate oil production, minimize the appearance of pores, reduce redness, and strengthen the skin barrier. It pairs well with hyaluronic acid, ceramides, and salicylic acid.
Retinol is a vitamin A derivative that speeds up cell turnover and boosts collagen production. It helps with fine lines, uneven texture, and acne. Avoid layering retinol in the same routine with strong AHAs, BHAs, or benzoyl peroxide to prevent irritation. Always wear broad-spectrum SPF 30 or higher during the day when using retinol.
Hyaluronic acid is a humectant that attracts and binds water to the skin. Apply it to damp skin and seal it in with a moisturizer containing ceramides or occlusives.
Benzoyl peroxide is an antibacterial agent used for inflammatory acne. It kills acne-causing bacteria inside pores but can bleach fabrics and cause dryness. Avoid applying it at the exact same time as retinol or tretinoin.
Glycolic acid and lactic acid are alpha hydroxy acids (AHAs) that exfoliate the surface of the skin to improve brightness and texture. Lactic acid is gentler and better suited for dry or sensitive skin.
Ceramides are lipids naturally found in the skin barrier. Moisturizers with ceramides help repair damaged, dry, or irritated skin barriers.
For oily and acne-prone skin, use a gentle foaming cleanser, a 2% salicylic acid treatment 2 to 4 nights a week, a lightweight niacinamide moisturizer, and a non-comedogenic sunscreen in the morning.
For dry and sensitive skin, use a creamy non-foaming cleanser, a hyaluronic acid serum on damp skin, a rich ceramide moisturizer, and a mineral sunscreen with zinc oxide.
If a user has severe cystic acne, spreading rashes, swelling, or signs of infection, they should consult a board-certified dermatologist rather than relying on over-the-counter skincare recommendations.
"""

print("Writing skincare seed data...")
with open("data/corpus.txt", "w", encoding="utf-8") as f:
    # Repeat seed block slightly for the initial smoke test
    for _ in range(20):
        f.write(skincare_seed.strip() + "\n\n")

    print("Downloading small general English subset (TinyStories) for grammar...")
    ds = load_dataset("roneneldan/TinyStories", split="train[:5000]")
    for row in ds:
        f.write(row["text"].strip() + "\n\n")

size_mb = os.path.getsize("data/corpus.txt") / (1024 * 1024)
print(f"Done! Saved data/corpus.txt ({size_mb:.2f} MB)")