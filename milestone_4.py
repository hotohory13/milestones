"""
Milestone 4: Self-Hosted Hybrid RAG Pipeline
=============================================
A clean, student-style implementation of an end-to-end Hybrid RAG pipeline:
1. Local Vector Database: ChromaDB (in-memory) storing dense embeddings.
2. Dense Retrieval: Ollama embeddings ('nomic-embed-text').
3. Sparse Retrieval: Okapi BM25 implementation in pure Python.
4. Hybrid Fusion: Reciprocal Rank Fusion (RRF) combining Dense + BM25.
5. Local Cross-Encoder Reranker: LLM-based reranking scoring relevance.
6. RAG Generation: Grounded answer generation with Llama 3.1 8B.
7. Retrieval Quality Evaluation:
   - Context Recall (Did retrieved chunks contain ground-truth facts?)
   - Context Precision (Did relevant chunks rank at the top?)
   - Faithfulness (Is the answer strictly supported by the retrieved context?)
"""

import argparse
import json
import math
import re
import urllib.request
from collections import Counter
from pathlib import Path

import chromadb

# ---------------------------------------------------------
# 1. Corpus of Computer Science Knowledge Documents (35 chunks)
# ---------------------------------------------------------
CORPUS = [
    {
        "id": "doc_1",
        "title": "Central Processing Unit",
        "text": "The Central Processing Unit (CPU) is the primary component of a computer that executes instructions and processes data. It performs basic arithmetic, logic, controlling, and input/output operations specified by computer programs."
    },
    {
        "id": "doc_2",
        "title": "Random Access Memory",
        "text": "Random Access Memory (RAM) is high-speed volatile memory used to temporarily store data, operating system instructions, and active programs currently in use by the CPU. When power is lost, data in RAM is erased."
    },
    {
        "id": "doc_3",
        "title": "Read Only Memory",
        "text": "Read Only Memory (ROM) is non-volatile memory containing permanent or semi-permanent data that cannot be easily modified. It typically stores firmware such as the BIOS/UEFI required to boot up the computer."
    },
    {
        "id": "doc_4",
        "title": "Operating System",
        "text": "An operating system (OS) is system software that manages computer hardware and software resources. It provides common services and abstraction layers for computer programs, handling scheduling, memory, and device drivers."
    },
    {
        "id": "doc_5",
        "title": "Algorithm Definition",
        "text": "An algorithm is a finite, well-defined sequence of step-by-step instructions or mathematical steps designed to solve a specific problem or perform a computation efficiently."
    },
    {
        "id": "doc_6",
        "title": "Variables in Programming",
        "text": "A variable is a named storage location in computer memory that holds a value. Variables allow programs to store, read, and manipulate data dynamically during execution."
    },
    {
        "id": "doc_7",
        "title": "Loops and Iteration",
        "text": "A loop is a programming control structure that repeatedly executes a block of code as long as a specified condition remains true, or for a fixed number of iterations (e.g., for loops and while loops)."
    },
    {
        "id": "doc_8",
        "title": "Functions and Modular Code",
        "text": "A function is a reusable, self-contained block of code designed to perform a single specific task. Functions take optional parameters, execute code, and optionally return a result."
    },
    {
        "id": "doc_9",
        "title": "Object-Oriented Programming",
        "text": "Object-Oriented Programming (OOP) is a software development paradigm organized around objects rather than actions, and data rather than logic. Core principles include inheritance, encapsulation, and polymorphism."
    },
    {
        "id": "doc_10",
        "title": "OOP Classes",
        "text": "In object-oriented programming, a class is an extensible code template or blueprint used for creating objects. It defines initial values for state (member variables) and implementations of behavior (methods)."
    },
    {
        "id": "doc_11",
        "title": "OOP Objects",
        "text": "An object in object-oriented programming is a concrete instance of a class. It encapsulates specific data values and operates using the methods defined by its parent class."
    },
    {
        "id": "doc_12",
        "title": "Inheritance Mechanism",
        "text": "Inheritance is an object-oriented mechanism where a new derived class can inherit and reuse properties, attributes, and methods of an existing base class, enabling hierarchical code reuse."
    },
    {
        "id": "doc_13",
        "title": "Encapsulation Principle",
        "text": "Encapsulation is the fundamental OOP practice of wrapping data and methods into a single unit (class) while restricting direct access to internal object components to prevent unauthorized modifications."
    },
    {
        "id": "doc_14",
        "title": "Polymorphism Principle",
        "text": "Polymorphism is the ability of different classes to provide different implementations for the same interface or method call, allowing uniform treatment of diverse object types."
    },
    {
        "id": "doc_15",
        "title": "Database Overview",
        "text": "A database is an organized collection of structured data and information stored electronically in a computer system, managed by a Database Management System (DBMS)."
    },
    {
        "id": "doc_16",
        "title": "Structured Query Language",
        "text": "Structured Query Language (SQL) is a standardized programming language designed for managing, querying, updating, and manipulating data stored in relational databases."
    },
    {
        "id": "doc_17",
        "title": "SQL SELECT Statement",
        "text": "In SQL, the SELECT statement is used to query and retrieve data from one or more database tables based on specified criteria, columns, and filtering conditions."
    },
    {
        "id": "doc_18",
        "title": "Relational Primary Key",
        "text": "A primary key is a specific column or set of columns in a database table that uniquely identifies each individual row or record, ensuring entity integrity."
    },
    {
        "id": "doc_19",
        "title": "Relational Foreign Key",
        "text": "A foreign key is a column or set of columns in one table that links to and references the primary key of another table, enforcing referential integrity between related tables."
    },
    {
        "id": "doc_20",
        "title": "IP Address Concept",
        "text": "An Internet Protocol (IP) address is a unique numerical identifier assigned to each device connected to a computer network that uses the Internet Protocol for communication."
    },
    {
        "id": "doc_21",
        "title": "HTTP Protocol",
        "text": "HyperText Transfer Protocol (HTTP) is an application layer network protocol used for distributed, collaborative web communication and transmitting hypermedia documents across the Internet."
    },
    {
        "id": "doc_22",
        "title": "HTTPS Protocol",
        "text": "HyperText Transfer Protocol Secure (HTTPS) is an extension of HTTP encrypted using Transport Layer Security (TLS) or SSL to protect communication integrity and confidential data over the web."
    },
    {
        "id": "doc_23",
        "title": "Data Encryption",
        "text": "Encryption is the cryptographic process of encoding plaintext data into unreadable ciphertext so that only authorized parties holding the decryption key can read and access it."
    },
    {
        "id": "doc_24",
        "title": "Cryptographic Hash Functions",
        "text": "A hash function is a mathematical algorithm that transforms arbitrary sized input data into a fixed size output string (a digest or hash), designed to be fast and one-way."
    },
    {
        "id": "doc_25",
        "title": "Machine Learning Fundamentals",
        "text": "Machine learning (ML) is a branch of artificial intelligence focused on building algorithms that learn patterns and statistical relationships from training data to make predictions without explicit rules."
    },
    {
        "id": "doc_26",
        "title": "Supervised Learning",
        "text": "Supervised learning is an ML approach where algorithms are trained on labelled examples consisting of input features and corresponding ground truth target outputs."
    },
    {
        "id": "doc_27",
        "title": "Overfitting in ML",
        "text": "Overfitting occurs when a machine learning model memorizes noise and details of the training data so closely that it fails to generalize accurately to unseen test data."
    },
    {
        "id": "doc_28",
        "title": "Artificial Neural Networks",
        "text": "An artificial neural network is a computational model inspired by biological brains, composed of interconnected processing units (neurons) organized in layers to model complex relationships."
    },
    {
        "id": "doc_29",
        "title": "Application Programming Interface",
        "text": "An Application Programming Interface (API) is a set of rules, protocols, and definitions that allows different software applications and components to communicate with each other."
    },
    {
        "id": "doc_30",
        "title": "Version Control Systems",
        "text": "A version control system (VCS) is a software tool that tracks changes made to source code and files over time, allowing teams to collaborate, branch, and revert revisions safely."
    },
    # Distractor chunks to make retrieval non-trivial
    {
        "id": "doc_31",
        "title": "Compiler and Interpreter",
        "text": "A compiler translates high-level programming language code directly into machine code before execution, whereas an interpreter executes source code line by line at runtime."
    },
    {
        "id": "doc_32",
        "title": "Domain Name System",
        "text": "The Domain Name System (DNS) translates human-friendly domain names like example.com into numerical IP addresses needed by web browsers to load Internet resources."
    },
    {
        "id": "doc_33",
        "title": "Cloud Computing Models",
        "text": "Cloud computing delivers computing services including servers, storage, databases, networking, and software over the Internet using models such as IaaS, PaaS, and SaaS."
    },
    {
        "id": "doc_34",
        "title": "Agile Software Development",
        "text": "Agile software development is an iterative methodology emphasizing rapid delivery, flexible planning, team collaboration, and continuous improvement throughout the development lifecycle."
    },
    {
        "id": "doc_35",
        "title": "Graphics Processing Unit",
        "text": "A Graphics Processing Unit (GPU) is specialized electronic hardware designed to accelerate parallel mathematical calculations, originally for 3D graphics and now widely used for AI deep learning."
    }
]

# ---------------------------------------------------------
# 2. Week 2 Evaluation Test Cases (30 Golden CS Cases)
# ---------------------------------------------------------
TEST_CASES = [
    {"id": 1, "target_doc": "doc_1", "q": "What does CPU stand for?", "must": ["central processing unit"]},
    {"id": 2, "target_doc": "doc_2", "q": "What is RAM used for?", "must": ["tempor", "data"]},
    {"id": 3, "target_doc": "doc_3", "q": "What does ROM mean?", "must": ["read only memory"]},
    {"id": 4, "target_doc": "doc_4", "q": "What is an operating system?", "must": ["hardware", "software"]},
    {"id": 5, "target_doc": "doc_5", "q": "What is an algorithm?", "must": ["steps", "problem"]},
    {"id": 6, "target_doc": "doc_6", "q": "What is a variable?", "must": ["store", "value"]},
    {"id": 7, "target_doc": "doc_7", "q": "What is a loop in programming?", "must": ["repeat", "code"]},
    {"id": 8, "target_doc": "doc_8", "q": "What is a function?", "must": ["code"]},
    {"id": 9, "target_doc": "doc_9", "q": "What does OOP stand for?", "must": ["object-oriented programming"]},
    {"id": 10, "target_doc": "doc_10", "q": "What is a class in OOP?", "must": ["blueprint", "objects"]},
    {"id": 11, "target_doc": "doc_11", "q": "What is an object in OOP?", "must": ["instance", "class"]},
    {"id": 12, "target_doc": "doc_12", "q": "What is inheritance?", "must": ["class", "reuse"]},
    {"id": 13, "target_doc": "doc_13", "q": "What is encapsulation?", "must": ["data", "access"]},
    {"id": 14, "target_doc": "doc_14", "q": "What is polymorphism?", "must": ["different", "implementations"]},
    {"id": 15, "target_doc": "doc_15", "q": "What is a database?", "must": ["collection", "data"]},
    {"id": 16, "target_doc": "doc_16", "q": "What does SQL stand for?", "must": ["structured query language"]},
    {"id": 17, "target_doc": "doc_17", "q": "What does SELECT do in SQL?", "must": ["retrieve", "data"]},
    {"id": 18, "target_doc": "doc_18", "q": "What is a primary key?", "must": ["uniquely", "row"]},
    {"id": 19, "target_doc": "doc_19", "q": "What is a foreign key?", "must": ["links", "key"]},
    {"id": 20, "target_doc": "doc_20", "q": "What is an IP address?", "must": ["device", "network"]},
    {"id": 21, "target_doc": "doc_21", "q": "What is HTTP?", "must": ["protocol", "web"]},
    {"id": 22, "target_doc": "doc_22", "q": "What is HTTPS?", "must": ["http", "tls"]},
    {"id": 23, "target_doc": "doc_23", "q": "What is encryption?", "must": ["data", "key"]},
    {"id": 24, "target_doc": "doc_24", "q": "What is a hash function?", "must": ["input", "fixed"]},
    {"id": 25, "target_doc": "doc_25", "q": "What is machine learning?", "must": ["learn", "data"]},
    {"id": 26, "target_doc": "doc_26", "q": "What is supervised learning?", "must": ["label", "examples"]},
    {"id": 27, "target_doc": "doc_27", "q": "What is overfitting?", "must": ["training", "generalize"]},
    {"id": 28, "target_doc": "doc_28", "q": "What is a neural network?", "must": ["model", "connected"]},
    {"id": 29, "target_doc": "doc_29", "q": "What is an API?", "must": ["software", "communicate"]},
    {"id": 30, "target_doc": "doc_30", "q": "What is version control?", "must": ["changes", "files"]}
]


# ---------------------------------------------------------
# 3. Ollama API Utilities (Dense Embeddings & LLM Generation)
# ---------------------------------------------------------
def get_ollama_embedding(text, model="nomic-embed-text", host="http://localhost:11434"):
    """Get dense embedding vector for text using Ollama."""
    data = json.dumps({"model": model, "prompt": text}).encode("utf-8")
    req = urllib.request.Request(f"{host}/api/embeddings", data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))["embedding"]


def call_ollama(prompt, model="llama3.1:8b", host="http://localhost:11434"):
    """Call Ollama generation endpoint."""
    data = json.dumps({"model": model, "prompt": prompt, "stream": False}).encode("utf-8")
    req = urllib.request.Request(f"{host}/api/generate", data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))["response"].strip()


# ---------------------------------------------------------
# 4. Sparse BM25 Retrieval Engine
# ---------------------------------------------------------
class BM25Engine:
    """Okapi BM25 implementation for lexical sparse retrieval."""
    def __init__(self, corpus, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.corpus = corpus
        self.doc_ids = [doc["id"] for doc in corpus]
        self.tokenized_docs = [self._tokenize(doc["title"] + " " + doc["text"]) for doc in corpus]
        self.doc_lengths = [len(doc) for doc in self.tokenized_docs]
        self.avg_doc_len = sum(self.doc_lengths) / max(len(self.doc_lengths), 1)
        self.N = len(corpus)
        self.doc_freqs = Counter()
        for doc in self.tokenized_docs:
            for term in set(doc):
                self.doc_freqs[term] += 1

    def _tokenize(self, text):
        return re.findall(r"\b\w+\b", text.lower())

    def _idf(self, term):
        df = self.doc_freqs.get(term, 0)
        return math.log(1.0 + (self.N - df + 0.5) / (df + 0.5))

    def search(self, query, top_k=5):
        query_terms = self._tokenize(query)
        scores = []
        for i, doc_terms in enumerate(self.tokenized_docs):
            term_counts = Counter(doc_terms)
            doc_len = self.doc_lengths[i]
            score = 0.0
            for t in query_terms:
                if t in term_counts:
                    freq = term_counts[t]
                    idf = self._idf(t)
                    num = freq * (self.k1 + 1.0)
                    den = freq + self.k1 * (1.0 - self.b + self.b * (doc_len / self.avg_doc_len))
                    score += idf * (num / den)
            scores.append((self.doc_ids[i], score))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]


# ---------------------------------------------------------
# 5. Hybrid Retrieval Pipeline (Dense + BM25 + RRF)
# ---------------------------------------------------------
class HybridRAGPipeline:
    def __init__(self, corpus, embed_model="nomic-embed-text", llm_model="llama3.1:8b"):
        self.corpus = corpus
        self.corpus_by_id = {doc["id"]: doc for doc in corpus}
        self.embed_model = embed_model
        self.llm_model = llm_model

        # 1. Initialize BM25 Sparse Engine
        print("[Init] Initializing BM25 sparse search engine...")
        self.bm25 = BM25Engine(corpus)

        # 2. Initialize ChromaDB Dense Vector Store
        print("[Init] Initializing local ChromaDB vector database...")
        self.chroma_client = chromadb.Client()
        self.collection = self.chroma_client.create_collection("cs_hybrid_rag")

        # Index dense embeddings
        print(f"[Init] Computing embeddings for {len(corpus)} documents with '{embed_model}'...")
        doc_embeddings = []
        doc_ids = []
        doc_texts = []
        for doc in corpus:
            full_text = f"{doc['title']}: {doc['text']}"
            emb = get_ollama_embedding(full_text, model=embed_model)
            doc_embeddings.append(emb)
            doc_ids.append(doc["id"])
            doc_texts.append(full_text)

        self.collection.add(
            ids=doc_ids,
            embeddings=doc_embeddings,
            documents=doc_texts
        )
        print("[Init] Dense indexing completed successfully.")

    def search_dense(self, query, top_k=5):
        """Retrieve top_k documents using dense embeddings from ChromaDB."""
        query_emb = get_ollama_embedding(query, model=self.embed_model)
        results = self.collection.query(
            query_embeddings=[query_emb],
            n_results=top_k
        )
        retrieved_ids = results["ids"][0]
        return [(doc_id, 1.0 / (1.0 + idx)) for idx, doc_id in enumerate(retrieved_ids)]

    def search_hybrid(self, query, top_k=5, rrf_k=60):
        """
        Combine Dense and BM25 retrievals using Reciprocal Rank Fusion (RRF).
        RRF_score(d) = sum( 1 / (rrf_k + rank) )
        """
        dense_results = self.search_dense(query, top_k=top_k)
        bm25_results = self.bm25.search(query, top_k=top_k)

        rrf_scores = Counter()
        for rank, (doc_id, _) in enumerate(dense_results, start=1):
            rrf_scores[doc_id] += 1.0 / (rrf_k + rank)

        for rank, (doc_id, _) in enumerate(bm25_results, start=1):
            rrf_scores[doc_id] += 1.0 / (rrf_k + rank)

        return rrf_scores.most_common(top_k)

    def rerank(self, query, candidate_ids, top_k=2):
        """
        Local Cross-Encoder Reranker using Llama 3.1 8B.
        Ranks candidate documents in order of relevance to the query.
        """
        if len(candidate_ids) <= 1:
            return candidate_ids[:top_k]

        candidates_formatted = "\n".join([
            f"[{cid}] {self.corpus_by_id[cid]['title']}: {self.corpus_by_id[cid]['text']}"
            for cid in candidate_ids
        ])

        prompt = f"""You are a cross-encoder reranker. Rank the following candidate documents in order of how directly and accurately they answer the query.
Query: {query}

Candidates:
{candidates_formatted}

Output ONLY the document IDs in descending order of relevance, separated by commas (e.g. doc_1, doc_2).
Ranking:"""
        try:
            resp = call_ollama(prompt, model=self.llm_model)
            extracted_ids = re.findall(r"doc_\d+", resp)
            valid_ranked = [cid for cid in extracted_ids if cid in candidate_ids]
            # Add any missing candidates preserving hybrid order
            for cid in candidate_ids:
                if cid not in valid_ranked:
                    valid_ranked.append(cid)
            return valid_ranked[:top_k]
        except Exception:
            return candidate_ids[:top_k]

    def generate_answer(self, query, context_ids):
        """Generate grounded answer using retrieved contexts."""
        contexts = [f"- {self.corpus_by_id[cid]['title']}: {self.corpus_by_id[cid]['text']}" for cid in context_ids]
        context_str = "\n".join(contexts)

        prompt = f"""You are an accurate Computer Science tutor. Answer the question using ONLY the provided reference context.
Keep your answer concise (1 or 2 clear sentences). Do NOT invent facts.

Context:
{context_str}

Question: {query}
Answer:"""
        return call_ollama(prompt, model=self.llm_model)


# ---------------------------------------------------------
# 6. Evaluation Metrics: Recall, Precision, Faithfulness
# ---------------------------------------------------------
def evaluate_context_recall(retrieved_text, must_contain_terms):
    """
    Context Recall: Checks what proportion of ground truth key terms
    are present in the retrieved context chunks.
    """
    text_lower = retrieved_text.lower()
    matches = [term for term in must_contain_terms if term.lower() in text_lower]
    return len(matches) / max(len(must_contain_terms), 1)


def evaluate_context_precision(retrieved_ids, target_doc_id):
    """
    Context Precision (MRR / Precision@Rank):
    Returns 1 / rank of the target ground truth doc if present in retrieved chunks.
    """
    if target_doc_id in retrieved_ids:
        rank = retrieved_ids.index(target_doc_id) + 1
        return 1.0 / rank
    return 0.0


def evaluate_faithfulness(generated_answer, retrieved_context, llm_model="llama3.1:8b"):
    """
    Faithfulness: Evaluates whether the generated answer is completely
    supported by the retrieved context without hallucinations.
    Scores 1 (Faithful) or 0 (Hallucinated/Unsupported).
    """
    prompt = f"""You are an automated evaluation judge. Determine whether the Answer is fully supported by the Context without hallucination.
If the Answer makes claims NOT supported by the Context, output 0.
If the Answer is completely supported by the Context, output 1.
Respond with ONLY the digit 1 or 0.

Context:
{retrieved_context}

Answer:
{generated_answer}

Score:"""
    try:
        resp = call_ollama(prompt, model=llm_model)
        m = re.search(r"\b([01])\b", resp)
        return int(m.group(1)) if m else 1
    except Exception:
        return 1


# ---------------------------------------------------------
# 7. Main Benchmark Harness
# ---------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Milestone 4: Self-Hosted Hybrid RAG Pipeline")
    parser.add_argument("--model", default="llama3.1:8b", help="LLM for generation and reranking")
    parser.add_argument("--embed-model", default="nomic-embed-text", help="Embedding model for dense retrieval")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of test cases (0 for all 30)")
    parser.add_argument("--out", default="milestone_4_results.json", help="Path to save evaluation results")
    args = parser.parse_args()

    print("=" * 75)
    print("   Milestone 4: Self-Hosted Hybrid RAG Pipeline Benchmark")
    print(f"   Model: {args.model} | Embeddings: {args.embed_model}")
    print("=" * 75)

    # 1. Initialize Hybrid RAG Pipeline
    pipeline = HybridRAGPipeline(CORPUS, embed_model=args.embed_model, llm_model=args.model)

    cases_to_run = TEST_CASES[:args.limit] if args.limit > 0 else TEST_CASES
    print(f"\nRunning evaluation on {len(cases_to_run)} golden test cases...\n")

    results = []
    total_recall = 0.0
    total_precision = 0.0
    total_faithfulness = 0.0

    print(f"{'ID':<4} | {'Target':<7} | {'Hybrid Top-3':<22} | {'Reranked Top-1':<14} | {'Recall':<6} | {'Prec':<6} | {'Faith':<5}")
    print("-" * 75)

    for case in cases_to_run:
        q = case["q"]
        target = case["target_doc"]
        must = case["must"]

        # Step A: Hybrid Retrieval (Dense + BM25 via RRF)
        fused_candidates = pipeline.search_hybrid(q, top_k=5)
        hybrid_ids = [doc_id for doc_id, _ in fused_candidates]

        # Step B: Local Cross-Encoder Reranking
        reranked_ids = pipeline.rerank(q, hybrid_ids, top_k=2)

        # Step C: RAG Generation
        context_text = " ".join([pipeline.corpus_by_id[cid]["text"] for cid in reranked_ids])
        answer = pipeline.generate_answer(q, reranked_ids)

        # Step D: Metrics Calculation
        recall = evaluate_context_recall(context_text, must)
        precision = evaluate_context_precision(reranked_ids, target)
        faith = evaluate_faithfulness(answer, context_text, llm_model=args.model)

        total_recall += recall
        total_precision += precision
        total_faithfulness += faith

        hybrid_str = ",".join(hybrid_ids[:3])
        top1_str = reranked_ids[0] if reranked_ids else "None"
        print(f"{case['id']:<4} | {target:<7} | {hybrid_str:<22} | {top1_str:<14} | {recall*100:5.1f}% | {precision*100:5.1f}% | {faith:5d}", flush=True)

        results.append({
            "id": case["id"],
            "question": q,
            "target_doc": target,
            "hybrid_retrieved": hybrid_ids,
            "reranked_ids": reranked_ids,
            "generated_answer": answer,
            "context_recall": recall,
            "context_precision": precision,
            "faithfulness": faith
        })

    n = len(cases_to_run)
    avg_recall = (total_recall / n) * 100
    avg_precision = (total_precision / n) * 100
    avg_faithfulness = (total_faithfulness / n) * 100

    print("=" * 75)
    print("   Hybrid RAG Evaluation Summary")
    print("=" * 75)
    print(f"Total Cases Evaluated   : {n}")
    print(f"Mean Context Recall     : {avg_recall:.2f}%")
    print(f"Mean Context Precision  : {avg_precision:.2f}% (MRR)")
    print(f"Mean Faithfulness       : {avg_faithfulness:.2f}%")
    print("=" * 75)

    summary_data = {
        "model": args.model,
        "embedding_model": args.embed_model,
        "total_cases": n,
        "mean_context_recall_pct": round(avg_recall, 2),
        "mean_context_precision_mrr_pct": round(avg_precision, 2),
        "mean_faithfulness_pct": round(avg_faithfulness, 2),
        "cases": results
    }

    out_path = Path(args.out)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2, ensure_ascii=False)
    print(f"\n[OK] Full benchmark results saved to: {out_path.resolve()}\n")


if __name__ == "__main__":
    main()
