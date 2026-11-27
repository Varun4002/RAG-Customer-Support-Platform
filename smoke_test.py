"""Quick end-to-end verification against the KB example scenarios."""

from bot.rag import NovaCartBot, index_path

CASES = [
    ("A", "I returned my headphones. When will I get my money?"),
    ("B", "My payment failed but Rs 3,000 was deducted. What should I do?"),
    ("C", "Can I return a product after 45 days?"),
    ("D", "A support agent asked for my OTP. Should I give it to them?"),
    ("E", "What is NovaCart's refund policy for orders purchased using cryptocurrency?"),
    ("F", "Can I change the delivery address for an order that has already shipped?"),
    ("G", "How do I track my order?"),
]

bot = NovaCartBot.load_or_build(index_path())

for label, question in CASES:
    result = bot.answer(question)
    print(f"\n=== {label}: {question}")
    print(f"score={result['score']:.3f} fallback={result['fallback']}")
    print("sources:", result["sources"])
    print("reply:", result["reply"])