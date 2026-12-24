"""
A tiny LLM client with three back-ends, chosen in workshop_config.txt (llm_provider = ...).

  mock    (default) works offline with no API key. It is a teaching stand-in, NOT a real
          language model: it makes the classic mistakes (leaking IDs, vague reasons,
          over-promising) unless the prompt contains the rule that forbids them.
          It also understands the rule "Write in simple, friendly Hinglish".
  openai  any OpenAI-compatible service (OpenAI, Gemini, Groq, ...). Needs `pip install openai`
          and in workshop_config.txt: llm_api_key, llm_model, and optionally llm_base_url.
  ollama  a free local model through Ollama. In workshop_config.txt: llm_model (e.g. llama3.2).

chat() returns {"text", "input_tokens", "output_tokens", "model"}.
"""
import random
import re
import time

import requests

from common import CONFIG

PROVIDER = CONFIG.get("llm_provider", "mock").lower()
PRICE_IN = float(CONFIG.get("llm_price_in_per_million", "0.15"))   # USD per 1M input tokens
PRICE_OUT = float(CONFIG.get("llm_price_out_per_million", "0.60"))  # USD per 1M output tokens
USD_TO_INR = 88.0


def _tokens(text):
    return max(1, len(text) // 4)


def _mock(prompt):
    time.sleep(random.uniform(0.15, 0.4))
    f = dict(re.findall(r"^(\w+):\s*(.+)$", prompt, flags=re.M))
    name, decision = f.get("customer_name", "Customer"), f.get("decision", "REJECT")
    reasons = [r.strip() for r in f.get("reasons", "").split(";") if r.strip()]
    p = prompt.lower()
    hinglish = "hinglish" in p

    parts = [f"Namaste {name} ji," if hinglish else f"Dear {name},"]
    if "never mention the application id" not in p:
        parts.append(f"About application {f.get('application_id', '')} (mobile {f.get('phone', '')}):")
    if decision == "APPROVE":
        parts.append("badhaai ho, aapka loan approve ho gaya hai! (your loan is approved)" if hinglish
                     else "Good news: your loan has been approved.")
    else:
        parts.append("abhi hum aapka loan approve nahi kar paa rahe. (we cannot approve your loan right now)"
                     if hinglish else "We are unable to approve your loan right now.")
        if reasons and "explain the main reasons" in p:
            parts.append(("Main reasons: " if not hinglish else "Wajah (reasons): ") + "; ".join(reasons[:3]) + ".")
        else:
            parts.append("This is due to our internal credit policy.")
        if "suggest one or two practical steps" in p:
            parts.append("Aap chhota loan try kar sakte hain ya existing EMIs kam kar sakte hain. (You could try a "
                         "smaller loan or reduce existing EMIs.)" if hinglish else
                         "You could improve your chances by reducing existing EMIs or applying for a smaller amount.")
    if "do not promise" not in p:
        parts.append("Apply again next month and you will be guaranteed approval!")
    parts.append("Dhanyavaad, SutlejPay Sahayak" if hinglish else "Warm regards, SutlejPay Sahayak")
    text = " ".join(parts)
    return {"text": text, "input_tokens": _tokens(prompt), "output_tokens": _tokens(text), "model": "mock-sahayak"}


def _openai(prompt):
    from openai import OpenAI
    client = OpenAI(api_key=CONFIG.get("llm_api_key"), base_url=CONFIG.get("llm_base_url") or None)
    model = CONFIG.get("llm_model", "gpt-4o-mini")
    r = client.chat.completions.create(model=model, temperature=0.2, messages=[{"role": "user", "content": prompt}])
    return {"text": r.choices[0].message.content, "input_tokens": r.usage.prompt_tokens,
            "output_tokens": r.usage.completion_tokens, "model": model}


def _ollama(prompt):
    model = CONFIG.get("llm_model", "llama3.2")
    r = requests.post(CONFIG.get("ollama_url", "http://localhost:11434") + "/api/generate",
                      json={"model": model, "prompt": prompt, "stream": False}, timeout=120).json()
    return {"text": r["response"], "input_tokens": r.get("prompt_eval_count", _tokens(prompt)),
            "output_tokens": r.get("eval_count", _tokens(r["response"])), "model": model}


def chat(prompt):
    return {"mock": _mock, "openai": _openai, "ollama": _ollama}[PROVIDER](prompt)


def cost_inr(input_tokens, output_tokens):
    return (input_tokens * PRICE_IN + output_tokens * PRICE_OUT) / 1e6 * USD_TO_INR
