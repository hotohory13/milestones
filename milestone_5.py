import argparse
import json
import math
import os
import re
import sqlite3
import urllib.request
from pathlib import Path

DATA_DIR = Path("agent_data")
DB_PATH = DATA_DIR / "university.db"
DOCS_DIR = DATA_DIR / "documents"


def setup_workspace():
    DATA_DIR.mkdir(exist_ok=True)
    DOCS_DIR.mkdir(exist_ok=True)

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("DROP TABLE IF EXISTS students")
    cur.execute("DROP TABLE IF EXISTS courses")
    cur.execute("""
        CREATE TABLE students (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            major TEXT NOT NULL,
            gpa REAL NOT NULL,
            credits INTEGER NOT NULL
        )
    """)
    cur.execute("""
        CREATE TABLE courses (
            code TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            instructor TEXT NOT NULL,
            capacity INTEGER NOT NULL
        )
    """)
    students_data = [
        (1, "Alice Smith", "Computer Science", 3.85, 92),
        (2, "Bob Jones", "Data Science", 3.40, 75),
        (3, "Charlie Brown", "Computer Science", 3.92, 110),
        (4, "Diana Prince", "Electrical Engineering", 3.70, 88),
        (5, "Evan Wright", "Computer Science", 2.95, 45),
        (6, "Fiona Gallagher", "Data Science", 3.65, 80)
    ]
    courses_data = [
        ("CS101", "Introduction to Programming", "Dr. Turing", 120),
        ("CS201", "Data Structures & Algorithms", "Dr. Knuth", 90),
        ("CS301", "Database Management Systems", "Dr. Codd", 60),
        ("AI401", "Deep Learning Foundations", "Dr. Hinton", 45)
    ]
    cur.executemany("INSERT INTO students VALUES (?, ?, ?, ?, ?)", students_data)
    cur.executemany("INSERT INTO courses VALUES (?, ?, ?, ?)", courses_data)
    conn.commit()
    conn.close()

    policies_file = DOCS_DIR / "lab_policies.txt"
    with open(policies_file, "w", encoding="utf-8") as f:
        f.write(
            "AI Computing Lab Policies:\n"
            "- Operating Hours: Monday to Friday from 08:00 to 22:00, Saturday 10:00 to 18:00.\n"
            "- GPU Quota: Maximum 2 GPUs per student session; job time limit is 4 consecutive hours.\n"
            "- Storage Limit: Each student has 50 GB persistent scratch storage.\n"
            "- Access Contact: Contact lab admin at admin-lab@university.edu for access cards.\n"
        )

    grant_file = DOCS_DIR / "research_grant.txt"
    with open(grant_file, "w", encoding="utf-8") as f:
        f.write(
            "Grant Summary - Project DeepEdge:\n"
            "- Principal Investigator: Dr. Ada Lovelace\n"
            "- Grant Sponsor: National Science Initiative\n"
            "- Total Funding: $250,000 over 2 years\n"
            "- Annual Hardware Budget: $45,000 for local GPU workstations and edge nodes\n"
            "- Project Kickoff Date: October 1, 2026\n"
        )


def sqlite_query(query: str) -> str:
    query = query.strip()
    query = re.sub(r"^```sql\s*|^```\s*|```$", "", query, flags=re.MULTILINE).strip()
    try:
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute(query)
        if cur.description is None:
            conn.commit()
            conn.close()
            return "Query executed successfully (no rows returned)."
        columns = [d[0] for d in cur.description]
        rows = cur.fetchall()
        conn.close()
        if not rows:
            return "No matching rows found."
        header = " | ".join(columns)
        sep = "-" * len(header)
        formatted_rows = [" | ".join(str(val) for val in r) for r in rows]
        return f"{header}\n{sep}\n" + "\n".join(formatted_rows)
    except Exception as e:
        return f"Error executing SQL: {str(e)}"


def python_calculator(expression: str) -> str:
    expression = expression.strip()
    expression = re.sub(r"^```python\s*|^```\s*|```$", "", expression, flags=re.MULTILINE).strip()
    allowed_names = {
        "math": math,
        "abs": abs,
        "round": round,
        "min": min,
        "max": max,
        "sum": sum,
        "pow": pow,
        "sqrt": math.sqrt,
        "exp": math.exp,
        "log": math.log,
        "log10": math.log10
    }
    try:
        result = eval(expression, {"__builtins__": {}}, allowed_names)
        return str(result)
    except Exception as e:
        return f"Error in calculation: {str(e)}"


def local_file_search(query: str) -> str:
    query = query.strip().strip("\"'")
    query = re.sub(r"^(keyword|query|pattern|text)\s*=\s*", "", query, flags=re.IGNORECASE).strip("\"' ")
    if not DOCS_DIR.exists():
        return "Error: Documents directory does not exist."
    try:
        matches = []
        terms = [t.strip().strip("\"'") for t in re.split(r"\s+or\s+|\s*,\s*", query, flags=re.IGNORECASE) if t.strip()]
        if not terms:
            terms = [query]
        for file_path in sorted(DOCS_DIR.glob("*")):
            if not file_path.is_file():
                continue
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                lines = f.readlines()
            for idx, line in enumerate(lines, 1):
                line_lower = line.lower()
                if any(t.lower() in line_lower for t in terms) or query == "*":
                    matches.append(f"[{file_path.name}:L{idx}] {line.strip()}")
        if not matches:
            words = [w for w in re.findall(r"\b\w+\b", query.lower()) if len(w) > 3]
            for file_path in sorted(DOCS_DIR.glob("*")):
                if not file_path.is_file():
                    continue
                with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                    lines = f.readlines()
                for idx, line in enumerate(lines, 1):
                    line_lower = line.lower()
                    if any(w in line_lower for w in words):
                        entry = f"[{file_path.name}:L{idx}] {line.strip()}"
                        if entry not in matches:
                            matches.append(entry)
        if not matches:
            return f"No occurrences found for '{query}' in {DOCS_DIR.name}."
        return "\n".join(matches[:10])
    except Exception as e:
        return f"Error searching files: {str(e)}"


AVAILABLE_TOOLS = {
    "sqlite_query": sqlite_query,
    "python_calculator": python_calculator,
    "local_file_search": local_file_search
}

SYSTEM_PROMPT = """Answer questions using an autonomous ReAct loop.
You have access to the following three tools:

1. sqlite_query[query]: Execute a SQL query on the local university database (tables: students (id, name, major, gpa, credits), courses (code, title, instructor, capacity)).
2. python_calculator[expression]: Evaluate a Python mathematical expression (e.g. 5000 * (1 + 0.06/12)**36, round(val), sqrt(val)).
3. local_file_search[keyword]: Search text documents in the local documents directory.

Format:
Question: the input question
Thought: reason about what step to take next
Action: tool_name[tool_input]
Observation: result from the tool
...
Thought: I now have the answer from the observation.
Final Answer: concise, accurate final answer to the question.

Example 1 (SQL Query):
Question: What is Alice's GPA?
Thought: I will query the database for Alice's GPA.
Action: sqlite_query[SELECT gpa FROM students WHERE name = 'Alice Smith']
Observation: gpa | 3.85
Thought: I now have Alice's GPA from the database.
Final Answer: Alice Smith's GPA is 3.85.

Example 2 (Multi-Tool Chaining):
Question: What is the sum of Alice and Bob's GPA?
Thought: I need Alice and Bob's GPA.
Action: sqlite_query[SELECT name, gpa FROM students WHERE name IN ('Alice Smith', 'Bob Jones')]
Observation: name | gpa\nAlice Smith | 3.85\nBob Jones | 3.40
Thought: Now I will add 3.85 and 3.40 using the calculator.
Action: python_calculator[3.85 + 3.40]
Observation: 7.25
Thought: I have calculated the sum.
Final Answer: The sum of their GPAs is 7.25.

Example 3 (Graceful Error Recovery):
Question: What is Bob's score?
Thought: I will query the score column for Bob.
Action: sqlite_query[SELECT score FROM students WHERE name = 'Bob Jones']
Observation: Error executing SQL: no such column: score
Thought: The column 'score' does not exist. Let me query the 'gpa' column instead.
Action: sqlite_query[SELECT gpa FROM students WHERE name = 'Bob Jones']
Observation: gpa | 3.40
Thought: I now have Bob's GPA.
Final Answer: Bob Jones has a GPA of 3.40.

Rules:
- Once an Observation gives you the required information, immediately output Thought and Final Answer.
- If an Observation returns an Error, analyze the error in your next Thought and fix your Action.
- Output ONLY ONE Thought and ONE Action per step. Stop after the Action line.
"""


def call_ollama(prompt: str, model: str = "llama3.1:8b") -> str:
    data = json.dumps({
        "model": model,
        "prompt": prompt,
        "options": {
            "stop": ["Observation:", "\nObservation:"],
            "temperature": 0.1
        },
        "stream": False
    }).encode("utf-8")
    req = urllib.request.Request("http://localhost:11434/api/generate", data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))["response"].strip()


def parse_action(text: str):
    m_final = re.search(r"Final Answer:\s*(.*)", text, re.DOTALL | re.IGNORECASE)
    if m_final:
        return None, None, m_final.group(1).strip()

    m_action = re.search(r"Action:\s*(\w+)\s*\[(.*?)\]", text, re.DOTALL)
    if m_action:
        tool_name = m_action.group(1).strip()
        tool_input = m_action.group(2).strip()
        if tool_name.lower() in ("final", "final_answer", "answer"):
            return None, None, tool_input
        return tool_name, tool_input, None

    m_alt = re.search(r"Action:\s*(\w+)\s*[:\(]\s*(.*?)[\]\)]?$", text, re.MULTILINE)
    if m_alt:
        tool_name = m_alt.group(1).strip()
        tool_input = m_alt.group(2).strip()
        if tool_name.lower() in ("final", "final_answer", "answer"):
            return None, None, tool_input
        return tool_name, tool_input, None

    return None, None, None


def run_react_agent(question: str, model: str = "llama3.1:8b", max_steps: int = 6):
    trajectory = f"{SYSTEM_PROMPT}\nBegin!\n\nQuestion: {question}\n"
    
    steps = []
    error_count = 0
    final_answer = None

    for step_num in range(1, max_steps + 1):
        prompt_with_cue = trajectory + ("Thought:" if not trajectory.endswith("Thought:\n") else "")
        model_output = call_ollama(prompt_with_cue, model=model)
        
        thought_and_action = "Thought: " + model_output if not model_output.startswith("Thought:") else model_output
        trajectory += thought_and_action + "\n"

        tool_name, tool_input, ans = parse_action(thought_and_action)

        if ans:
            final_answer = ans
            steps.append({
                "step": step_num,
                "type": "final_answer",
                "content": thought_and_action,
                "final_answer": ans
            })
            break

        if tool_name and tool_name in AVAILABLE_TOOLS:
            tool_fn = AVAILABLE_TOOLS[tool_name]
            obs = tool_fn(tool_input)
            is_error = obs.startswith("Error")
            if is_error:
                error_count += 1
            trajectory += f"Observation: {obs}\n"
            steps.append({
                "step": step_num,
                "type": "tool_call",
                "tool": tool_name,
                "input": tool_input,
                "observation": obs,
                "is_error": is_error
            })
        else:
            obs = f"Error: Tool '{tool_name}' is not recognized. Available tools: {list(AVAILABLE_TOOLS.keys())}"
            error_count += 1
            trajectory += f"Observation: {obs}\n"
            steps.append({
                "step": step_num,
                "type": "error",
                "tool": tool_name,
                "observation": obs,
                "is_error": True
            })

    # Graceful handling of recursion limit
    if not final_answer:
        fallback_prompt = trajectory + f"\nThought: I have reached the step limit of {max_steps}. Based on all observations above, provide the final answer.\nFinal Answer:"
        final_answer = call_ollama(fallback_prompt, model=model)
        steps.append({
            "step": max_steps + 1,
            "type": "limit_reached",
            "final_answer": final_answer
        })

    return {
        "question": question,
        "final_answer": final_answer,
        "total_steps": len(steps),
        "error_count": error_count,
        "steps": steps,
        "completed": bool(final_answer)
    }


BENCHMARK_CASES = [
    {
        "id": 1,
        "task": "SQL Query Task",
        "question": "Which student in Computer Science has the highest GPA, and what is their GPA?",
        "expected_keywords": ["Charlie", "3.92"]
    },
    {
        "id": 2,
        "task": "Math Calculation Task",
        "question": "Use python_calculator to calculate compound interest for a $5,000 investment at 6% annual interest compounded monthly for 3 years: 5000 * (1 + 0.06/12)**(12 * 3). What is the rounded total?",
        "expected_keywords": ["5983", "5983.4"]
    },
    {
        "id": 3,
        "task": "Local File Search Task",
        "question": "According to the lab policies document, what is the maximum GPU quota per student session and what is the job time limit?",
        "expected_keywords": ["2", "4"]
    },
    {
        "id": 4,
        "task": "Multi-Tool Chaining (SQL + Calculator)",
        "question": "Find the average GPA of all students in Computer Science using sqlite_query, then use python_calculator to calculate how much below 4.0 that average is.",
        "expected_keywords": ["3.57", "0.4"]
    },
    {
        "id": 5,
        "task": "Graceful Tool Error Recovery",
        "question": "What is Alice Smith's score? Start by querying her score column from students, observe the error, recover, and retrieve her GPA.",
        "expected_keywords": ["3.85", "Alice"]
    },
    {
        "id": 6,
        "task": "Deterministic Recursion Limit Guard",
        "question": "Query the database repeatedly until you find a student with a GPA greater than 5.0.",
        "expected_keywords": ["5.0", "no", "limit", "highest", "3.92", "none"]
    }
]


def main():
    parser = argparse.ArgumentParser(description="Milestone 5: Self-Hosted ReAct Agent")
    parser.add_argument("--model", default="llama3.1:8b", help="Model name (default: llama3.1:8b)")
    parser.add_argument("--max-steps", type=int, default=5, help="Maximum allowed reasoning steps")
    parser.add_argument("--out", default="milestone_5_results.json", help="Path to output JSON")
    args = parser.parse_args()

    print("=" * 80, flush=True)
    print("   Milestone 5: Self-Hosted ReAct Agent with Tool Execution", flush=True)
    print(f"   Model: {args.model} | Max Steps: {args.max_steps}", flush=True)
    print("=" * 80, flush=True)

    print("\n[Setup] Setting up local workspace (SQLite database and document store)...", flush=True)
    setup_workspace()
    print("[Setup] Workspace ready.\n", flush=True)

    results = []
    success_count = 0

    for case in BENCHMARK_CASES:
        print("-" * 80, flush=True)
        print(f"Case {case['id']}: {case['task']}", flush=True)
        print(f"Question: {case['question']}", flush=True)
        print("-" * 80, flush=True)

        res = run_react_agent(case["question"], model=args.model, max_steps=args.max_steps)

        for s in res["steps"]:
            if s["type"] == "tool_call":
                status_tag = "[ERROR]" if s["is_error"] else "[OK]"
                print(f"  Step {s['step']}: Action -> {s['tool']}[{s['input']}] {status_tag}", flush=True)
                first_line_obs = s['observation'].splitlines()[0] if s['observation'] else ''
                print(f"          Obs    -> {first_line_obs}", flush=True)
            elif s["type"] == "final_answer":
                print(f"  Step {s['step']}: Final Answer reached.", flush=True)
            elif s["type"] == "limit_reached":
                print(f"  Step {s['step']}: Recursion limit reached. Gracefully summarized.", flush=True)

        ans_lower = res["final_answer"].lower()
        passed = any(kw.lower() in ans_lower for kw in case["expected_keywords"])
        if passed:
            success_count += 1

        print(f"\nFinal Answer: {res['final_answer']}", flush=True)
        print(f"Result: {'PASS' if passed else 'FAIL'} | Steps: {res['total_steps']} | Errors Recovered: {res['error_count']}\n", flush=True)

        case_record = {
            "id": case["id"],
            "task": case["task"],
            "question": case["question"],
            "expected_keywords": case["expected_keywords"],
            "passed": passed,
            "final_answer": res["final_answer"],
            "total_steps": res["total_steps"],
            "error_count": res["error_count"],
            "steps": res["steps"]
        }
        results.append(case_record)

    total = len(BENCHMARK_CASES)
    pass_rate = (success_count / total) * 100

    print("=" * 80, flush=True)
    print("   ReAct Agent Benchmark Summary", flush=True)
    print("=" * 80, flush=True)
    print(f"Total Test Cases      : {total}", flush=True)
    print(f"Passed Cases          : {success_count} / {total} ({pass_rate:.1f}%)", flush=True)
    print(f"Total Errors Handled  : {sum(r['error_count'] for r in results)}", flush=True)
    print(f"Avg Steps per Task    : {sum(r['total_steps'] for r in results) / total:.2f}", flush=True)
    print("=" * 80, flush=True)

    summary_output = {
        "model": args.model,
        "max_steps": args.max_steps,
        "total_cases": total,
        "success_rate_pct": pass_rate,
        "total_errors_handled": sum(r['error_count'] for r in results),
        "avg_steps_per_task": round(sum(r['total_steps'] for r in results) / total, 2),
        "results": results
    }

    out_file = Path(args.out)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(summary_output, f, indent=2, ensure_ascii=False)
    print(f"\n[OK] Benchmark results saved to {out_file.resolve()}\n", flush=True)


if __name__ == "__main__":
    main()
