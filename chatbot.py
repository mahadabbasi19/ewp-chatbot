"""
Elliott Wave Pakistan (B&B Academy) — Production AI Chatbot
Flask backend + Semantic FAQ matching (sentence-transformers)
"""

import re
import numpy as np
from flask import Flask, render_template_string, request, jsonify, Response
from twilio.twiml.messaging_response import MessagingResponse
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

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Elliott Wave Pakistan — AI Assistant</title>
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet" />
<style>
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
  html, body { height: 100%; font-family: 'Inter', sans-serif; background: #0f1923; }
  .shell { height: 100vh; display: flex; flex-direction: column; max-width: 820px; margin: 0 auto; padding: 16px 16px 0; gap: 12px; }
  .header { background: linear-gradient(135deg, #172B4D 0%, #0d6e32 100%); border-radius: 16px; padding: 18px 24px; display: flex; align-items: center; gap: 16px; flex-shrink: 0; box-shadow: 0 4px 24px rgba(0,0,0,0.4); border: 1px solid rgba(255,255,255,0.07); }
  .header-icon { width: 52px; height: 52px; background: rgba(255,255,255,0.12); border-radius: 14px; display: flex; align-items: center; justify-content: center; font-size: 1.8rem; flex-shrink: 0; }
  .header-text h1 { color: #fff; font-size: 1.25rem; font-weight: 700; letter-spacing: -0.3px; line-height: 1.2; }
  .header-text p { color: rgba(255,255,255,0.6); font-size: 0.78rem; margin-top: 3px; font-weight: 400; }
  .header-badge { margin-left: auto; background: rgba(10,138,62,0.3); border: 1px solid rgba(10,138,62,0.6); color: #4ade80; font-size: 0.7rem; font-weight: 600; padding: 4px 10px; border-radius: 20px; display: flex; align-items: center; gap: 5px; flex-shrink: 0; }
  .badge-dot { width: 6px; height: 6px; background: #4ade80; border-radius: 50%; animation: pulse 2s infinite; }
  @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.3; } }
  .chips-bar { display: flex; gap: 8px; flex-wrap: nowrap; overflow-x: auto; padding-bottom: 2px; flex-shrink: 0; scrollbar-width: none; }
  .chips-bar::-webkit-scrollbar { display: none; }
  .chip { background: #1a2535; border: 1px solid #2a3a50; color: #94a3b8; font-size: 0.75rem; padding: 6px 14px; border-radius: 20px; white-space: nowrap; cursor: pointer; transition: all 0.18s; font-family: inherit; font-weight: 500; }
  .chip:hover { background: #0A8A3E; border-color: #0A8A3E; color: #fff; transform: translateY(-1px); }
  .chat-window { flex: 1; background: #141e2c; border: 1px solid #1e2d3d; border-radius: 16px; overflow-y: auto; padding: 20px 16px; display: flex; flex-direction: column; gap: 14px; scroll-behavior: smooth; }
  .chat-window::-webkit-scrollbar { width: 4px; }
  .chat-window::-webkit-scrollbar-track { background: transparent; }
  .chat-window::-webkit-scrollbar-thumb { background: #2a3a50; border-radius: 4px; }
  .msg-row { display: flex; gap: 10px; align-items: flex-end; animation: fadeUp 0.25s ease; }
  @keyframes fadeUp { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: translateY(0); } }
  .msg-row.user { flex-direction: row-reverse; }
  .avatar { width: 32px; height: 32px; border-radius: 10px; display: flex; align-items: center; justify-content: center; font-size: 0.9rem; flex-shrink: 0; }
  .avatar.bot { background: linear-gradient(135deg, #172B4D, #0A8A3E); }
  .avatar.user { background: #1E87D0; }
  .bubble { max-width: 78%; padding: 12px 16px; border-radius: 16px; font-size: 0.875rem; line-height: 1.6; word-break: break-word; }
  .bubble.bot { background: #1a2535; color: #e2e8f0; border: 1px solid #1e2d3d; border-bottom-left-radius: 4px; }
  .bubble.user { background: #1E87D0; color: #fff; border-bottom-right-radius: 4px; }
  .bubble ul { padding-left: 18px; margin-top: 4px; }
  .bubble li { margin-bottom: 3px; }
  .bubble strong { color: #fff; }
  .bubble.bot strong { color: #7dd3ac; }
  .typing-row { display: flex; gap: 10px; align-items: flex-end; }
  .typing-bubble { background: #1a2535; border: 1px solid #1e2d3d; border-radius: 16px; border-bottom-left-radius: 4px; padding: 14px 18px; display: flex; gap: 5px; align-items: center; }
  .dot { width: 7px; height: 7px; background: #4ade80; border-radius: 50%; animation: bounce 1.2s infinite; }
  .dot:nth-child(2) { animation-delay: 0.2s; }
  .dot:nth-child(3) { animation-delay: 0.4s; }
  @keyframes bounce { 0%,60%,100% { transform: translateY(0); } 30% { transform: translateY(-6px); } }
  .input-bar { background: #141e2c; border: 1px solid #1e2d3d; border-radius: 16px; padding: 10px 10px 10px 16px; display: flex; align-items: center; gap: 10px; flex-shrink: 0; margin-bottom: 16px; transition: border-color 0.2s; }
  .input-bar:focus-within { border-color: #0A8A3E; box-shadow: 0 0 0 3px rgba(10,138,62,0.15); }
  .input-bar textarea { flex: 1; background: transparent; border: none; outline: none; color: #e2e8f0; font-family: inherit; font-size: 0.9rem; resize: none; max-height: 120px; line-height: 1.5; }
  .input-bar textarea::placeholder { color: #4a5568; }
  .send-btn { width: 40px; height: 40px; background: #1E87D0; border: none; border-radius: 12px; cursor: pointer; display: flex; align-items: center; justify-content: center; transition: all 0.18s; flex-shrink: 0; }
  .send-btn:hover { background: #166fb0; transform: scale(1.05); }
  .send-btn:active { transform: scale(0.96); }
  .send-btn svg { width: 18px; height: 18px; fill: #fff; }
  @media (max-width: 600px) { .shell { padding: 10px 10px 0; } .bubble { max-width: 88%; } .header-badge { display: none; } .header-text h1 { font-size: 1rem; } }
</style>
</head>
<body>
<div class="shell">
  <div class="header">
    <div class="header-icon">🌊</div>
    <div class="header-text">
      <h1>Elliott Wave Pakistan</h1>
      <p>B&amp;B Academy — Professional Forex Trading Courses</p>
    </div>
    <div class="header-badge"><span class="badge-dot"></span> Online</div>
  </div>
  <div class="chips-bar" id="chips">
    <button class="chip" onclick="sendChip(this)">📚 Our Courses</button>
    <button class="chip" onclick="sendChip(this)">💰 Fee Structure</button>
    <button class="chip" onclick="sendChip(this)">🏫 Online Classes</button>
    <button class="chip" onclick="sendChip(this)">✅ Can Beginners Join?</button>
    <button class="chip" onclick="sendChip(this)">🏅 Certification</button>
    <button class="chip" onclick="sendChip(this)">📅 Course Duration</button>
    <button class="chip" onclick="sendChip(this)">🎉 Any Discounts?</button>
    <button class="chip" onclick="sendChip(this)">📝 How to Enroll</button>
  </div>
  <div class="chat-window" id="chat">
    <div class="msg-row bot" id="welcome-row">
      <div class="avatar bot">🤖</div>
      <div class="bubble bot" id="welcome-bubble"></div>
    </div>
  </div>
  <div class="input-bar">
    <textarea id="input" rows="1" placeholder="Ask about courses, fees, enrollment…" onkeydown="handleKey(event)" oninput="autoResize(this)"></textarea>
    <button class="send-btn" onclick="sendMessage()" title="Send">
      <svg viewBox="0 0 24 24"><path d="M2.01 21L23 12 2.01 3 2 10l15 2-15 2z"/></svg>
    </button>
  </div>
</div>
<script>
  const WELCOME = "Assalam o Alaikum! 👋 Welcome to *Elliott Wave Pakistan (B&B Academy)*.\n\nI'm your AI Assistant. Ask me anything about:\n• Courses  • Fees  • Online/Onsite  • Certificates  • Enrollment\n\nHow can I help you today?";
  document.getElementById('welcome-bubble').innerHTML = formatText(WELCOME);
  function formatText(text) {
    return text.replace(/\*(.+?)\*/g, '<strong>$1</strong>').replace(/\n•/g, '<br>•').replace(/\n/g, '<br>');
  }
  function autoResize(el) { el.style.height = 'auto'; el.style.height = Math.min(el.scrollHeight, 120) + 'px'; }
  function handleKey(e) { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMessage(); } }
  function sendChip(btn) {
    const text = btn.textContent.replace(/^[^\\w\\u0600-\\u06FF]+/, '').trim();
    document.getElementById('input').value = text;
    sendMessage();
  }
  function appendMessage(text, role) {
    const chat = document.getElementById('chat');
    const row = document.createElement('div'); row.className = 'msg-row ' + role;
    const avatar = document.createElement('div'); avatar.className = 'avatar ' + role; avatar.textContent = role === 'bot' ? '🤖' : '🧑';
    const bubble = document.createElement('div'); bubble.className = 'bubble ' + role; bubble.innerHTML = formatText(text);
    row.appendChild(avatar); row.appendChild(bubble);
    chat.appendChild(row); chat.scrollTop = chat.scrollHeight;
  }
  function showTyping() {
    const chat = document.getElementById('chat');
    const row = document.createElement('div'); row.className = 'typing-row'; row.id = 'typing';
    row.innerHTML = '<div class="avatar bot">🤖</div><div class="typing-bubble"><span class="dot"></span><span class="dot"></span><span class="dot"></span></div>';
    chat.appendChild(row); chat.scrollTop = chat.scrollHeight;
  }
  function hideTyping() { const t = document.getElementById('typing'); if (t) t.remove(); }
  async function sendMessage() {
    const input = document.getElementById('input');
    const text = input.value.trim();
    if (!text) return;
    input.value = ''; input.style.height = 'auto';
    appendMessage(text, 'user'); showTyping();
    try {
      const res = await fetch('/chat', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ message: text }) });
      const data = await res.json();
      hideTyping(); appendMessage(data.reply, 'bot');
    } catch { hideTyping(); appendMessage('Sorry, something went wrong. Please try again.', 'bot'); }
  }
</script>
</body>
</html>"""

@app.route("/")
def index():
    return render_template_string(HTML)

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(force=True)
    user_msg = (data.get("message") or "").strip()
    if not user_msg:
        return jsonify({"reply": "Please type your question. 😊"})
    return jsonify({"reply": get_reply(user_msg)})

@app.route("/whatsapp", methods=["POST"])
def whatsapp():
    user_msg = request.form.get("Body", "").strip()
    reply = get_reply(user_msg)
    # Remove markdown formatting for WhatsApp plain text
    reply = reply.replace("*", "")
    resp = MessagingResponse()
    resp.message(reply)
    return Response(str(resp), mimetype="application/xml")

# ── 5. ENTRY POINT ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import webbrowser, threading
    def _open():
        import time; time.sleep(1.2)
        webbrowser.open("http://localhost:5000")
    threading.Thread(target=_open, daemon=True).start()
    print("🚀 Elliott Wave Pakistan Chatbot → http://localhost:5000\n")
    app.run(host="0.0.0.0", port=5000, debug=False)

