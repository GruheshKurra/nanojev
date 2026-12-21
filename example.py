import sys

from transformers import AutoTokenizer

from finetune import ETTIN, MAX_LEN
from nanojev.heads import load_decision_model
from nanojev.predict import decide

state = {
    "customer": "Priya Shah, customer for 3 years, no previous refunds",
    "order": {"item": "wireless headphones", "price_gbp": 75, "delivered": "6 days ago"},
    "message": "The left earbud stopped working after two days. I'd like my money back please.",
    "policy": "Refunds up to £100 are approved without review within 30 days of delivery for faulty items.",
}
questions = {
    "refund": {"type": "noul", "instructions": "Should the refund be approved?"},
    "action": {
        "type": "choice",
        "instructions": "What should the agent do next?",
        "criteria": {
            "approve_refund": "Approve the refund now",
            "request_photo": "Ask the customer for a photo of the fault",
            "escalate": "Send the case to a human supervisor",
        },
    },
    "urgency": {
        "type": "score",
        "instructions": "How urgent is this case?",
        "criteria": ["Not urgent", "Somewhat urgent", "Urgent", "Very urgent"],
    },
}

path = sys.argv[1] if len(sys.argv) > 1 else "runs/ft-mac10m/final.pt"
repo, revision = ETTIN.split("@")
tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision)
model = load_decision_model(path).eval()
answers = decide(model, tokenizer, state, questions, max_len=MAX_LEN)

print("model:", path)
for name, answer in answers.items():
    probs = ", ".join(f"{k} {v:.2f}" for k, v in answer["probabilities"].items())
    print(f"{name} ({answer['type']}): {probs}  confidence {answer['confidence']:.2f}")
