import argparse
import json
import re
import urllib.request
from pathlib import Path
import pytest


CASES = [
    {"id": 1, "q": "What does CPU stand for?", "ref": "Central Processing Unit.", "must": ["central processing unit"]},
    {"id": 2, "q": "What is RAM used for?", "ref": "RAM temporarily stores data and programs in use.", "must": ["tempor", "data"]},
    {"id": 3, "q": "What does ROM mean?", "ref": "Read Only Memory.", "must": ["read only memory"]},
    {"id": 4, "q": "What is an operating system?", "ref": "An OS manages computer hardware and software.", "must": ["hardware", "software"]},
    {"id": 5, "q": "What is an algorithm?", "ref": "An algorithm is a sequence of steps to solve a problem.", "must": ["steps", "problem"]},
    {"id": 6, "q": "What is a variable?", "ref": "A named location to store a value.", "must": ["store", "value"]},
    {"id": 7, "q": "What is a loop in programming?", "ref": "A structure that repeats a block of code.", "must": ["repeat", "code"]},
    {"id": 8, "q": "What is a function?", "ref": "A reusable block of code that performs a specific task.", "must": ["code"]},
    {"id": 9, "q": "What does OOP stand for?", "ref": "Object-Oriented Programming.", "must": ["object-oriented programming"]},
    {"id": 10, "q": "What is a class in OOP?", "ref": "A blueprint used for creating objects.", "must": ["blueprint", "objects"]},
    {"id": 11, "q": "What is an object in OOP?", "ref": "An instance of a class.", "must": ["instance", "class"]},
    {"id": 12, "q": "What is inheritance?", "ref": "A mechanism where a class can reuse properties of another class.", "must": ["class", "reuse"]},
    {"id": 13, "q": "What is encapsulation?", "ref": "Wrapping data and methods together and restricting direct access.", "must": ["data", "access"]},
    {"id": 14, "q": "What is polymorphism?", "ref": "Allowing entities to have different implementations.", "must": ["different", "implementations"]},
    {"id": 15, "q": "What is a database?", "ref": "An organized collection of data.", "must": ["collection", "data"]},
    {"id": 16, "q": "What does SQL stand for?", "ref": "Structured Query Language.", "must": ["structured query language"]},
    {"id": 17, "q": "What does SELECT do in SQL?", "ref": "Retrieves data from a database table.", "must": ["retrieve", "data"]},
    {"id": 18, "q": "What is a primary key?", "ref": "A column that uniquely identifies each row.", "must": ["uniquely", "row"]},
    {"id": 19, "q": "What is a foreign key?", "ref": "A field that links a row to a key in another table.", "must": ["links", "key"]},
    {"id": 20, "q": "What is an IP address?", "ref": "An identifier assigned to each device on a network.", "must": ["device", "network"]},
    {"id": 21, "q": "What is HTTP?", "ref": "A network protocol used for web communication.", "must": ["protocol", "web"]},
    {"id": 22, "q": "What is HTTPS?", "ref": "HTTP with TLS encryption for security.", "must": ["http", "tls"]},
    {"id": 23, "q": "What is encryption?", "ref": "Securing data so only holders of a key can read it.", "must": ["data", "key"]},
    {"id": 24, "q": "What is a hash function?", "ref": "Maps arbitrary input data into a fixed size output.", "must": ["input", "fixed"]},
    {"id": 25, "q": "What is machine learning?", "ref": "Algorithms that learn patterns from data.", "must": ["learn", "data"]},
    {"id": 26, "q": "What is supervised learning?", "ref": "Training models on labelled examples.", "must": ["label", "examples"]},
    {"id": 27, "q": "What is overfitting?", "ref": "When a model memorizes training data but fails to generalize.", "must": ["training", "generalize"]},
    {"id": 28, "q": "What is a neural network?", "ref": "A computational model made of connected units.", "must": ["model", "connected"]},
    {"id": 29, "q": "What is an API?", "ref": "Defines rules for how software components communicate.", "must": ["software", "communicate"]},
    {"id": 30, "q": "What is version control?", "ref": "Tracks changes made to files over time.", "must": ["changes", "files"]}
]


def check_answer(answer, must_contain):
    """Check if all required keywords exist in the answer."""
    answer_lower = answer.lower()
    missing = [w for w in must_contain if w.lower() not in answer_lower]
    return len(missing) == 0, missing


def call_ollama(prompt, model="llama3.1:8b"):
    """Send a prompt to the local Ollama API."""
    data = json.dumps({"model": model, "prompt": prompt, "stream": False}).encode("utf-8")
    req = urllib.request.Request("http://localhost:11434/api/generate", data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))["response"].strip()


def judge_answer(question, reference, answer, model="llama3.1:8b"):
    """LLM-as-a-judge: score answer from 1 to 5."""
    prompt = f"""You are grading a student's short CS answer. Rate it from 1 to 5.
5 = perfect and complete, 4 = minor omission, 3 = partially correct, 2 = mostly wrong, 1 = completely wrong.
Return ONLY a single integer (1-5).

Question: {question}
Reference: {reference}
Student Answer: {answer}
Score:"""
    resp = call_ollama(prompt, model=model)
    m = re.search(r"\b([1-5])\b", resp)
    return int(m.group(1)) if m else 1



@pytest.mark.parametrize("case", CASES)
def test_reference_answers_pass(case):
    """Pytest checks that every reference answer passes its keyword assertions."""
    passed, missing = check_answer(case["ref"], case["must"])
    assert passed, f"Case {case['id']} missed: {missing}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ollama", action="store_true", help="Run with local Ollama model")
    parser.add_argument("--model", default="llama3.1:8b", help="Model name")
    args = parser.parse_args()

    results = []
    print(f"Running evaluation (mode: {'Ollama' if args.ollama else 'Smoke Test'})...")

    for c in CASES:
        if args.ollama:
            try:
                ans = call_ollama(f"Answer briefly in one or two sentences: {c['q']}", model=args.model)
                score = judge_answer(c["q"], c["ref"], ans, model=args.model)
            except Exception as e:
                ans, score = "", 0
                print(f"Error on case {c['id']}: {e}")
        else:
            ans = c["ref"]
            score = None

        passed, missing = check_answer(ans, c["must"])
        results.append({
            "id": c["id"],
            "question": c["q"],
            "answer": ans,
            "passed": passed,
            "missing": missing,
            "judge_score": score
        })

    total = len(results)
    passed_count = sum(1 for r in results if r["passed"])
    pass_rate = passed_count / total

    scores = [r["judge_score"] for r in results if r["judge_score"]]
    avg_score = round(sum(scores) / len(scores), 2) if scores else None

    report = {
        "total": total,
        "passed": passed_count,
        "pass_rate": round(pass_rate, 3),
        "avg_judge_score": avg_score,
        "results": results
    }
    Path("milestone_2_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\nResults:")
    print(f"- Pass Rate: {passed_count}/{total} ({pass_rate:.1%})")
    if avg_score:
        print(f"- Average Judge Score: {avg_score}/5.0")
    print("Saved to milestone_2_results.json")


if __name__ == "__main__":
    main()
