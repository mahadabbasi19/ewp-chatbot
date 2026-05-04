"""
Elliott Wave Pakistan (B&B Academy) — Production AI Chatbot
Flask backend + Semantic FAQ matching (sentence-transformers)
"""

import re
import numpy as np
from flask import Flask, render_template, request, jsonify
from sentence_transformers import SentenceTransformer, util

# ── 1. KNOWLEDGE BASE ─────────────────────────────────────────────────────────

FAQ_DATA = [
    {
        "tags": ["greeting", "hello", "hi", "salaam", "assalam", "hey", "aoa"],
        "patterns": ["hello", "hi", "hey", "assalam o alaikum", "aoa", "salam",
                     "is this the trading academy", "is this b&b academy", "are you teaching forex"],
        "answer": "Assalam o Alaikum! 👋 You've reached *Elliott Wave Pakistan (B&B Academy)*. How can I help you today?\n\nYou can ask me about:\n• Our courses\n• Fees & enrollment\n• Online/Onsite classes\n• Certifications\n• Batch timings"
    },
    {
        "tags": ["courses", "what courses", "course list", "what do you teach", "course details"],
        "patterns": ["what courses do you offer", "what do you teach", "course list", "course details",
                     "which course", "courses available", "kya courses hain", "course batao",
                     "our courses", "tell me about courses"],
        "answer": "We offer the following professional trading courses:\n\n• 📊 *Technical Analysis (Price Action)*\n• 🌊 *Elliott Wave Principle — Level 1 & 2*\n\nBoth courses include:\n• Live market training\n• Real chart analysis\n• Post-course community support\n\nWhich one interests you?"
    },
    {
        "tags": ["elliott wave", "what is elliott wave", "explain elliott wave", "wave theory"],
        "patterns": ["what is elliott wave", "explain elliott wave", "how does elliott wave work",
                     "elliott wave theory", "elliott wave kya hai"],
        "answer": "📈 *Elliott Wave Theory* is a market analysis method that identifies price movements as structured wave patterns.\n\nKey benefits:\n• Identify high-probability market turning points\n• Precise entry & exit positions\n• Understand trend vs reversal\n• Works on Forex, Crypto, Stocks\n\nWe teach it from basic to advanced with live market examples."
    },
    {
        "tags": ["fee", "fees", "cost", "price", "how much", "kitna", "charges", "fee structure"],
        "patterns": ["what is the fee", "how much does it cost", "fees structure", "price of course",
                     "fee kitni hai", "charges kya hain", "course ki fee", "kitna paisa", "fee structure"],
        "answer": "💰 Our fee depends on the specific course and your current experience level.\n\nTo give you accurate details — *do you have any previous trading experience?*\n\nOnce confirmed, our team will share the full fee structure with you directly on this chat."
    },
    {
        "tags": ["discount", "offer", "promotion", "concession", "chhoot"],
        "patterns": ["any discount", "is there a discount", "any offer", "promotional discount",
                     "discount available", "koi discount hai", "chhoot milegi", "any discounts"],
        "answer": "🎉 Yes! We offer *promotional discounts on selected batches*.\n\nAvailability is limited — contact us directly on WhatsApp to check current offers and secure your discounted seat before it's gone!"
    },
    {
        "tags": ["installment", "installments", "payment plan", "qiston", "kiston mein"],
        "patterns": ["do you offer installments", "installment plan", "can i pay in installments",
                     "payment plan", "kiston mein hoga", "qiston mein"],
        "answer": "✅ Yes, *installment options are available for selected batches*.\n\nPlease contact us on WhatsApp and our team will share the available payment plan for the current batch."
    },
    {
        "tags": ["online", "onsite", "location", "address", "classes", "remote", "ghar se"],
        "patterns": ["do you offer online classes", "where is onsite", "can i learn from home",
                     "branch address", "location", "online available", "ghar se seekh sakta",
                     "online ya onsite", "difference between online and onsite", "which is better",
                     "online classes", "bahria town"],
        "answer": "📍 We offer *both Online and Onsite* classes:\n\n• 🏫 *Onsite* — Bahria Town Karachi\n• 💻 *Online* — Available for students across Pakistan\n\nBoth follow the same structured curriculum. The onsite option gives face-to-face learning while online gives flexibility. Choose based on your preference!"
    },
    {
        "tags": ["duration", "how long", "timings", "schedule", "classes per week", "kitne din"],
        "patterns": ["how long is the course", "course duration", "classes per week", "timings",
                     "how many classes", "course kitna lamba hai", "kitne din", "schedule"],
        "answer": "🗓️ *Course Details:*\n\n• Duration: ~1.5 to 2 months\n• Classes: 3 per week\n• Timings: Vary by batch\n\nOur team will share the exact schedule for the upcoming batch when you register."
    },
    {
        "tags": ["beginner", "zero knowledge", "no experience", "newbie", "starter", "naya"],
        "patterns": ["can beginners join", "i have zero knowledge", "is it for experts", "newbie friendly",
                     "i am a beginner", "no trading experience", "naya hun", "bilkul naya"],
        "answer": "✅ Absolutely! Our course is designed for *complete beginners to advanced learners*.\n\nWe start from absolute zero — no prior trading or financial knowledge required. We guide you step by step:\n• Basics → Intermediate → Advanced\n• Real market practice throughout\n• No prerequisites at all"
    },
    {
        "tags": ["earn", "profit", "income", "money", "kamai", "salary", "guarantee"],
        "patterns": ["can i earn after this course", "is trading profitable", "how much will i make",
                     "job guarantee", "kamai hogi", "paise milenge", "how long to become profitable"],
        "answer": "💡 Trading is a *skill-based profession* — not a get-rich-quick scheme.\n\nWith proper learning, consistent practice, and discipline:\n• It becomes a long-term income skill\n• Many students trade independently after completing\n• Profitability depends on your dedication & consistency\n\n*The skill is real — the results require commitment.*"
    },
    {
        "tags": ["certificate", "certification", "sdc", "recognized", "verify"],
        "patterns": ["do you provide certificates", "is the course certified", "what is sdc certification",
                     "how to verify certificate", "sdc kya hai", "government registered",
                     "officially sdc certified", "benefit of sdc"],
        "answer": "🏅 Upon completion you receive *two certificates:*\n\n1. 🎓 *SDC Certificate* — Skill Development Council (Government-recognized body in Pakistan)\n2. 📜 *B&B Academy Certificate* — Our institutional certification\n\nSDC certification adds professional credibility to your skills and is verifiable."
    },
    {
        "tags": ["support", "community", "after course", "live sessions", "practice"],
        "patterns": ["will there be live trading sessions", "real market practice", "support after classes",
                     "student community", "live market", "post course support"],
        "answer": "🤝 Yes, we provide full support:\n\n• 📺 Live market analysis sessions\n• 📊 Real chart & trade practice\n• 👥 Connected student community\n• 🔄 Post-course guidance & mentorship\n\nYou're never alone in your trading journey with us."
    },
    {
        "tags": ["different", "why join", "benefits", "why you", "unique"],
        "patterns": ["what makes your institute different", "why should i join", "benefits of joining",
                     "why elliott wave pakistan", "kya khas hai"],
        "answer": "🌟 *Why Elliott Wave Pakistan?*\n\n• ✅ SDC Government-recognized certification\n• 📊 Structured curriculum (beginner → advanced)\n• 🎯 Practical live market training (not just theory)\n• 🧠 Trading psychology & risk management\n• 👥 Student community support\n• 🔄 Post-course mentorship\n\nWe build *real traders*, not just theory learners."
    },
    {
        "tags": ["batch size", "students", "seats", "limited seats"],
        "patterns": ["batch size", "how many students", "limited seats", "kitne students"],
        "answer": "We keep *limited seats per batch* to maintain quality learning and personal attention for every student.\n\nTo check current availability, contact us on WhatsApp."
    },
    {
        "tags": ["enroll", "enrollment", "register", "join", "book seat", "confirm seat"],
        "patterns": ["how can i enroll", "how to join", "registration process", "book a seat",
                     "confirm seat", "apply", "enroll karna hai", "join karna hai"],
        "answer": "🎯 To enroll, simply *contact us here on WhatsApp* and our team will guide you through:\n\n1. Course selection\n2. Batch timing confirmation\n3. Fee & payment details\n4. Registration completion\n\n*Seats are limited — secure yours today!* 🔒"
    },
]

FALLBACK = (
    "I'm here to help with information about *Elliott Wave Pakistan (B&B Academy)*.\n\n"
    "You can ask me about:\n"
    "• 📚 Our courses\n"
    "• 💰 Fees & installments\n"
    "• 🏫 Online / Onsite classes\n"
    "• 🏅 Certifications\n"
    "• 📅 Duration & timings\n"
    "• ✅ Enrollment process\n\n"
    "How can I assist you?"
)

# ── 2. SEMANTIC INDEX ──────────────────────────────────────────────────────────

print("⚡ Loading semantic model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

all_patterns: list[tuple[str, int]] = []
for idx, faq in enumerate(FAQ_DATA):
    for p in faq["patterns"] + faq["tags"]:
        all_patterns.append((p, idx))

pattern_texts = [p[0] for p in all_patterns]
pattern_embeddings = model.encode(pattern_texts, convert_to_tensor=True, show_progress_bar=False)
print(f"✅ Ready — {len(pattern_texts)} patterns across {len(FAQ_DATA)} FAQs\n")

THRESHOLD = 0.38

# ── 3. MATCHING ────────────────────────────────────────────────────────────────

def detect_urdu(text: str) -> bool:
    if re.search(r"[\u0600-\u06FF]", text):
        return True
    return bool(re.search(
        r"\b(kya|hai|hain|mujhe|meri|mera|aap|yeh|woh|nahi|hoga|hogi|"
        r"kitna|paisa|seekhna|chahta|chahiye|batao|bata)\b", text, re.I))

def get_reply(user_input: str) -> str:
    query_emb = model.encode(user_input, convert_to_tensor=True, show_progress_bar=False)
    scores = util.cos_sim(query_emb, pattern_embeddings)[0].cpu().numpy()
    best_idx = int(np.argmax(scores))
    best_score = float(scores[best_idx])
    if best_score < THRESHOLD:
        return FALLBACK
    answer = FAQ_DATA[all_patterns[best_idx][1]]["answer"]
    if detect_urdu(user_input):
        answer = "جی، آپ کا سوال بالکل درست ہے! 😊\n\n" + answer + "\n\n_Koi aur sawaal? Zaroor poochein!_ 😊"
    return answer

# ── 4. FLASK APP ───────────────────────────────────────────────────────────────

app = Flask(__name__)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(force=True)
    user_msg = (data.get("message") or "").strip()
    if not user_msg:
        return jsonify({"reply": "Please type your question. 😊"})
    return jsonify({"reply": get_reply(user_msg)})

# ── 5. ENTRY POINT ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import webbrowser, threading
    def _open():
        import time; time.sleep(1.2)
        webbrowser.open("http://localhost:5000")
    threading.Thread(target=_open, daemon=True).start()
    print("🚀 Elliott Wave Pakistan Chatbot → http://localhost:5000\n")
    app.run(host="0.0.0.0", port=5000, debug=False)

