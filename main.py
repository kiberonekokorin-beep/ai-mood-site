
from flask import Flask, render_template, request
from transformers import pipeline,AutoTokenizer,AutoModelForCausalLM
import re

app = Flask(__name__)

sentiment_analyzer = pipeline(
    "sentiment-analysis",
    model="blanchefort/rubert-base-cased-sentiment"
)

def extract(generated_text: str) -> str:
    if not generated_text:
        return ""

    m = re.search(r'"([^"]{2,100})"', generated_text)
    if m:
        return m.group(1).strip()

    return generated_text.strip().splitlines()[0][:80].strip()

def generate_recomendations(mood):
    prompt = (f"recomendations for {mood} mood")
    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(
        max_length=70,
        do_sample=True,
        top_p=0.7,
        temperature=0.5,
        num_return_sequences=1
    )
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return text[len(prompt):].strip(0)

@app.route("/", methods=["GET", "POST"])
def index():
    recommendation = ""
    user_text = ""

    if request.method == "POST":
        user_text = request.form["message"]

        result = sentiment_analyzer(user_text)[0]
        label = result["label"]

        if label == "POSITIVE":
            mood = "У тебя отличное настроение!"
        elif label == "NEGATIVE":
            mood = "Ты немного грустишь."
        else:
            mood = "Нейтральное настроение."

            ai_text = extract(generate_recomendations(mood))

    return render_template("index.html", recommendation=recommendation, user_text=user_text)
    recomendation = f"mood: {mood}.<br>recomendations: {ai_text}"

if __name__ == "__main__":
    app.run(debug=True)
