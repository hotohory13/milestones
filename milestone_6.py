import argparse
import json
import random
import re
import time
import urllib.request
from pathlib import Path

DEFAULT_BASE_MODEL = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
DEFAULT_ADAPTER_DIR = "lora_adapter"
DEFAULT_DATA_DIR = "milestone_6_data"
DEFAULT_OUT_FILE = "milestone_6_results.json"
OLLAMA_URL = "http://localhost:11434/api/generate"

SYSTEM_MSG = (
    "You are a concise Computer Science tutor. "
    "Answer each computer science question clearly and accurately in one or two sentences."
)

# Exact 30 Week 2 evaluation cases from milestone_2.py
WEEK2_CASES = [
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
    {"id": 30, "q": "What is version control?", "ref": "Tracks changes made to files over time.", "must": ["changes", "files"]},
]


# Curated CS domain knowledge base: (term, short, domain, definition, role, example, key_fact)
CS_CONCEPTS = [
    # Computer Architecture
    ("Central Processing Unit", "CPU", "Computer Architecture",
     "CPU stands for Central Processing Unit, the main processor that executes program instructions.",
     "It coordinates arithmetic, logic, control, and input/output operations across the computer.",
     "Modern desktop processors such as Intel Core and AMD Ryzen are multi-core CPUs.",
     "Clock speed, core count, and cache size strongly affect CPU throughput."),
    ("Random Access Memory", "RAM", "Computer Architecture",
     "RAM stands for Random Access Memory, fast volatile memory that temporarily stores active data and programs.",
     "It lets the CPU read and write working data much faster than accessing a disk drive.",
     "When you open a web browser, its running tabs and variables are loaded into RAM.",
     "RAM loses all stored contents as soon as the computer loses electrical power."),
    ("Read Only Memory", "ROM", "Computer Architecture",
     "ROM stands for Read Only Memory, non-volatile memory that holds permanent firmware data.",
     "It stores low-level boot instructions needed to initialize hardware before the OS starts.",
     "A motherboard BIOS or UEFI chip is a common example of Read Only Memory.",
     "Unlike RAM, Read Only Memory retains its contents even when power is turned off."),
    ("CPU Cache", "Cache", "Computer Architecture",
     "CPU cache is a small, ultra-fast SRAM memory layer located close to the processor cores.",
     "It stores frequently accessed instructions and data to reduce slow trips to main RAM.",
     "Modern processors organize cache into L1, L2, and shared L3 levels.",
     "High cache hit rates dramatically lower effective memory access latency."),
    ("Graphics Processing Unit", "GPU", "Computer Architecture",
     "GPU stands for Graphics Processing Unit, specialized hardware designed for massive parallel math.",
     "It executes thousands of lightweight threads simultaneously for graphics and matrix workloads.",
     "Training and running neural networks relies heavily on GPU tensor operations.",
     "GPUs prioritize high memory bandwidth and parallel throughput over single-thread latency."),
    ("Arithmetic Logic Unit", "ALU", "Computer Architecture",
     "The ALU, or Arithmetic Logic Unit, is the digital circuit inside a CPU that performs math and logic operations.",
     "It executes addition, subtraction, comparisons, and bitwise AND, OR, and XOR instructions.",
     "Evaluating a condition like x < 10 inside a loop uses the CPU ALU.",
     "The ALU works directly with CPU registers to store inputs and immediate results."),
    ("CPU Register", "Register", "Computer Architecture",
     "A CPU register is a tiny, fastest-tier storage slot built directly inside the processor.",
     "It holds active operands, memory addresses, and status flags during instruction execution.",
     "The program counter register tracks the memory address of the next instruction to fetch.",
     "Registers can be accessed in a single clock cycle, faster than L1 cache or RAM."),
    ("Solid State Drive", "SSD", "Computer Architecture",
     "An SSD, or Solid State Drive, is non-volatile storage that uses NAND flash memory with no moving parts.",
     "It provides fast persistent storage for operating systems, applications, and user files.",
     "NVMe SSDs connect over PCIe lanes for multi-gigabyte-per-second read speeds.",
     "SSDs offer lower latency and better shock resistance than spinning hard disk drives."),
    ("Virtual Memory", "Virtual Memory", "Computer Architecture",
     "Virtual memory is a memory management technique that gives each process its own isolated address space.",
     "It maps virtual addresses to physical RAM or disk swap space using page tables.",
     "An OS can run programs whose combined memory exceeds physical RAM via demand paging.",
     "Virtual memory protects processes from overwriting each other's memory regions."),
    ("Instruction Pipelining", "Pipelining", "Computer Architecture",
     "Instruction pipelining overlaps the fetch, decode, execute, and writeback stages of multiple instructions.",
     "It increases CPU instruction throughput without requiring a faster clock for each stage.",
     "While instruction 1 executes, instruction 2 is decoded and instruction 3 is fetched.",
     "Pipeline hazards such as data dependencies and branch mispredictions can cause stalls."),

    # Operating Systems
    ("Operating System", "OS", "Operating Systems",
     "An operating system is system software that manages computer hardware and software resources.",
     "It schedules processes, allocates memory, controls devices, and provides interfaces for applications.",
     "Linux, Windows, and macOS are widely used general-purpose operating systems.",
     "The operating system isolates user programs from direct, unsafe hardware access."),
    ("Process", "Process", "Operating Systems",
     "A process is an independent running instance of a program with its own isolated memory space.",
     "The OS allocates each process a PID, virtual address space, open files, and execution state.",
     "Launching two separate browser windows or Python scripts creates distinct OS processes.",
     "Switching between processes requires saving and restoring full address space context."),
    ("Thread", "Thread", "Operating Systems",
     "A thread is the smallest unit of execution inside a process that shares memory with sibling threads.",
     "Threads allow a single application to perform concurrent tasks like UI rendering and network I/O.",
     "A web server often spawns worker threads to handle multiple client requests in parallel.",
     "Because threads share heap memory, they need synchronization to avoid race conditions."),
    ("Deadlock", "Deadlock", "Operating Systems",
     "Deadlock is a state where two or more processes wait forever for resources held by each other.",
     "It halts progress when mutual exclusion, hold-and-wait, no preemption, and circular wait all hold.",
     "Thread A holds Lock 1 waiting for Lock 2 while Thread B holds Lock 2 waiting for Lock 1.",
     "Imposing a strict global lock acquisition order prevents circular wait deadlocks."),
    ("CPU Scheduling", "Scheduling", "Operating Systems",
     "CPU scheduling is the OS mechanism that decides which ready process runs on a CPU core next.",
     "It balances fairness, throughput, response time, and CPU utilization across competing tasks.",
     "Round-robin scheduling gives each runnable process a fixed time slice in turn.",
     "Preemptive schedulers can pause a running task to keep interactive systems responsive."),
    ("OS Kernel", "Kernel", "Operating Systems",
     "The kernel is the core privileged component of an operating system that controls hardware directly.",
     "It handles interrupts, memory management, process scheduling, and device driver communication.",
     "The Linux kernel runs in ring 0 while user applications run in unprivileged user space.",
     "User programs request privileged kernel operations through controlled system calls."),
    ("System Call", "Syscall", "Operating Systems",
     "A system call is the programmatic interface through which a user process requests a kernel service.",
     "It safely transitions execution from user mode to kernel mode for I/O or process control.",
     "Calling open(), read(), write(), or fork() in POSIX invokes an OS system call.",
     "System calls enforce security boundaries so user code cannot corrupt hardware state."),
    ("Mutex", "Mutex", "Operating Systems",
     "A mutex, or mutual exclusion lock, ensures only one thread enters a critical section at a time.",
     "It prevents concurrent threads from corrupting shared data structures during updates.",
     "Locking a mutex before incrementing a shared bank balance avoids lost updates.",
     "Only the thread that acquired a mutex is permitted to unlock it."),
    ("Semaphore", "Semaphore", "Operating Systems",
     "A semaphore is a synchronization counter used to control access to a pool of shared resources.",
     "Wait decrements the counter and blocks at zero, while signal increments it to wake waiters.",
     "A counting semaphore initialized to 10 limits a database pool to 10 concurrent connections.",
     "Unlike a mutex, a semaphore can be signaled by a different thread than the one waiting."),
    ("Context Switch", "Context Switch", "Operating Systems",
     "A context switch saves the CPU state of one running task and restores the state of another.",
     "It enables multitasking by letting multiple processes share a limited number of CPU cores.",
     "When a process blocks on disk I/O, the OS context-switches to another ready process.",
     "Excessive context switching adds overhead and reduces CPU cache locality."),

    # Programming Fundamentals
    ("Algorithm", "Algorithm", "Programming Fundamentals",
     "An algorithm is a finite, well-defined sequence of steps designed to solve a specific problem.",
     "It transforms valid inputs into the desired output deterministically in finite time.",
     "Binary search and merge sort are classic computer science algorithms.",
     "Algorithms are evaluated by both time complexity and space complexity."),
    ("Variable", "Variable", "Programming Fundamentals",
     "A variable is a named storage location in memory used to store and update a value in a program.",
     "It lets code reference, read, and modify data cleanly without hardcoding raw addresses.",
     "Writing count = 10 in Python binds the variable name count to the integer value 10.",
     "Every variable has a scope that determines where in the program it can be accessed."),
    ("Loop", "Loop", "Programming Fundamentals",
     "A loop is a programming control structure that repeats a block of code while a condition holds.",
     "It automates repetitive tasks over collections or counters without duplicating code.",
     "A for loop can iterate over every student record in a list to compute an average grade.",
     "Every loop needs a clear termination condition to prevent infinite execution."),
    ("Function", "Function", "Programming Fundamentals",
     "A function is a reusable block of code designed to perform a specific task and optionally return a value.",
     "Functions break large programs into modular, testable, and maintainable code units.",
     "Defining def square(x): return x * x creates a reusable code block for squaring numbers.",
     "Functions accept parameters as inputs and isolate local variables from outside code."),
    ("Recursion", "Recursion", "Programming Fundamentals",
     "Recursion is a programming technique where a function solves a problem by calling itself on smaller inputs.",
     "It naturally expresses problems with self-similar subproblems such as trees and divide-and-conquer.",
     "Computing factorial(n) as n * factorial(n - 1) with base case factorial(0) = 1 uses recursion.",
     "A missing or unreachable base case causes infinite recursion and a stack overflow error."),
    ("Compiler", "Compiler", "Programming Fundamentals",
     "A compiler is a program that translates entire high-level source code into machine code before execution.",
     "It performs lexical analysis, parsing, optimization, and native code generation.",
     "GCC and Clang compile C and C++ source files into standalone executable binaries.",
     "Compiled programs typically execute faster at runtime because translation happens ahead of time."),
    ("Interpreter", "Interpreter", "Programming Fundamentals",
     "An interpreter executes source code or bytecode directly step by step at runtime without full ahead-of-time compilation.",
     "It simplifies interactive debugging and cross-platform portability across operating systems.",
     "Standard CPython interprets Python bytecode line by line inside its virtual machine.",
     "Interpreted code usually starts quickly but runs slower than optimized native binaries."),
    ("Pointer", "Pointer", "Programming Fundamentals",
     "A pointer is a variable that stores the memory address of another variable or data structure.",
     "It enables dynamic memory allocation, linked structures, and efficient pass-by-reference.",
     "In C, int *ptr = &x; stores the address of integer x inside ptr.",
     "Dereferencing a null or dangling pointer leads to undefined behavior or crashes."),
    ("Garbage Collection", "GC", "Programming Fundamentals",
     "Garbage collection is automatic memory management that reclaims heap objects no longer reachable by code.",
     "It reduces manual memory leaks and use-after-free bugs in managed languages.",
     "Java, C#, and Python automatically free unreferenced objects using garbage collectors.",
     "Garbage collection trades small periodic runtime pauses for safer memory management."),
    ("Big-O Notation", "Big-O", "Programming Fundamentals",
     "Big-O notation describes the asymptotic upper bound on an algorithm's runtime or memory growth.",
     "It lets engineers compare algorithm scalability independently of specific hardware speeds.",
     "Binary search runs in O(log n) time, whereas linear search runs in O(n) time.",
     "Big-O drops constant factors and lower-order terms to focus on large input sizes."),

    # Data Structures
    ("Array", "Array", "Data Structures",
     "An array is a contiguous block of memory storing elements of the same type indexed by position.",
     "It provides O(1) constant-time random access to any element using its integer index.",
     "Storing 100 daily temperatures in an array lets you read day 42 directly with temps[42].",
     "Inserting or deleting in the middle of a fixed array takes O(n) time due to shifting."),
    ("Linked List", "Linked List", "Data Structures",
     "A linked list is a linear data structure of nodes where each node holds data and a pointer to the next node.",
     "It supports O(1) insertions and deletions when a reference to the target node is already known.",
     "Music playlists and undo chains are classic applications modeled with doubly linked lists.",
     "Accessing the k-th element requires O(k) sequential traversal from the head node."),
    ("Stack", "Stack", "Data Structures",
     "A stack is a linear data structure that follows the Last-In, First-Out (LIFO) ordering principle.",
     "Both push and pop operations happen at the top of the stack in O(1) time.",
     "Programming languages use a call stack to track active function frames and return addresses.",
     "Stacks are also ideal for balanced parentheses checking and depth-first traversal."),
    ("Queue", "Queue", "Data Structures",
     "A queue is a linear data structure that follows the First-In, First-Out (FIFO) ordering principle.",
     "New items are enqueued at the rear and removed from the front in O(1) time.",
     "Print spoolers, task schedulers, and breadth-first search all rely on queues.",
     "FIFO ordering guarantees requests are served in the exact order they arrived."),
    ("Hash Table", "Hash Table", "Data Structures",
     "A hash table stores key-value pairs by mapping keys to bucket indices using a hash function.",
     "It delivers O(1) average-time lookup, insertion, and deletion for dictionary workloads.",
     "Python dict and Java HashMap are built on hash table implementations.",
     "Hash collisions are resolved using techniques like separate chaining or open addressing."),
    ("Binary Search Tree", "BST", "Data Structures",
     "A Binary Search Tree is a binary tree where left descendants are smaller and right descendants are larger than each node.",
     "It supports ordered traversal and O(log n) search, insert, and delete when kept balanced.",
     "An in-order traversal of a BST visits all stored keys in sorted ascending order.",
     "An unbalanced BST can degrade into a linked list with O(n) worst-case lookup time."),
    ("Heap", "Heap", "Data Structures",
     "A heap is a complete binary tree that maintains either the min-heap or max-heap ordering property.",
     "It gives O(1) access to the minimum or maximum element and O(log n) insertion and removal.",
     "Priority queues and Dijkstra's shortest-path algorithm use binary heaps for fast extraction.",
     "Heaps are usually stored compactly inside an array without explicit node pointers."),
    ("Graph", "Graph", "Data Structures",
     "A graph is a non-linear data structure consisting of vertices (nodes) connected by edges.",
     "It models complex relationships such as road maps, social networks, and dependency trees.",
     "GPS navigation represents intersections as vertices and weighted roads as edges.",
     "Graphs can be directed or undirected and are represented via adjacency lists or matrices."),
    ("Trie", "Trie", "Data Structures",
     "A trie, or prefix tree, is a tree data structure that stores strings character by character along paths.",
     "It enables fast O(L) prefix searches where L is the length of the query word.",
     "Search bar autocomplete and spell checkers use tries to match shared word prefixes.",
     "Tries trade extra pointer memory for very fast dictionary and prefix lookups."),
    ("Breadth-First Search", "BFS", "Data Structures",
     "Breadth-First Search explores a graph level by level starting from a source vertex using a queue.",
     "It guarantees finding the shortest path in terms of edge count in an unweighted graph.",
     "Finding degrees of separation between two users on a social network uses BFS.",
     "BFS runs in O(V + E) time and tracks visited nodes to avoid cycles."),

    # Object-Oriented Programming
    ("Object-Oriented Programming", "OOP", "Object-Oriented Programming",
     "OOP stands for Object-Oriented Programming, a paradigm that organizes software around objects containing data and methods.",
     "It promotes modularity and maintainability through encapsulation, inheritance, polymorphism, and abstraction.",
     "Java, C++, and Python support Object-Oriented Programming for structuring large applications.",
     "Objects model real-world or domain entities by combining state and behavior together."),
    ("Class", "Class", "Object-Oriented Programming",
     "In OOP, a class is a blueprint or template used for creating objects with shared attributes and methods.",
     "It defines the structure of data fields and the behavior functions every created object will have.",
     "A Student class defines fields like name and gpa alongside methods like calculate_honors().",
     "A class itself is a definition; memory for object state is allocated when objects are instantiated."),
    ("Object", "Object", "Object-Oriented Programming",
     "In OOP, an object is a concrete instance of a class holding specific attribute values and behavior.",
     "Multiple objects created from the same class each maintain their own independent state.",
     "alice = Student('Alice', 3.9) creates an object instance of the Student class.",
     "Objects interact with one another by invoking methods defined on their classes."),
    ("Inheritance", "Inheritance", "Object-Oriented Programming",
     "In OOP, inheritance is a mechanism where a subclass inherits and reuses properties and methods from a parent class.",
     "It reduces code duplication and models 'is-a' hierarchies between general and specialized classes.",
     "A SavingsAccount class can inherit balance tracking from a base BankAccount class and reuse its methods.",
     "Subclasses can extend parent behavior or override inherited methods when needed."),
    ("Encapsulation", "Encapsulation", "Object-Oriented Programming",
     "Encapsulation wraps data and methods together inside a class while restricting direct access to internal state.",
     "It protects object invariants by exposing controlled getter, setter, or public interface methods.",
     "Making a bank account balance private prevents external code from setting it to a negative number directly.",
     "Encapsulation lets developers change internal implementation details without breaking callers."),
    ("Polymorphism", "Polymorphism", "Object-Oriented Programming",
     "Polymorphism allows different classes or entities to provide different implementations behind a shared interface.",
     "It lets calling code invoke the same method name on diverse object types without type-specific branches.",
     "Circle and Rectangle classes can each provide different implementations of an area() method.",
     "Runtime polymorphism is commonly achieved through method overriding and dynamic dispatch."),
    ("Abstraction", "Abstraction", "Object-Oriented Programming",
     "Abstraction hides complex internal implementation details and exposes only essential high-level operations.",
     "It lowers cognitive load by letting developers use a component through a clean contract.",
     "Calling sort() on a list uses abstraction without requiring knowledge of Timsort internals.",
     "Abstract classes and interfaces formalize abstraction boundaries in OOP languages."),
    ("Interface", "Interface", "Object-Oriented Programming",
     "An interface defines a contract of method signatures that implementing classes must provide.",
     "It decouples code from concrete implementations and enables flexible plugin architectures.",
     "A PaymentProcessor interface might declare charge() implemented by Stripe and PayPal classes.",
     "Interfaces allow unrelated classes to share common behavior without deep inheritance trees."),
    ("Constructor", "Constructor", "Object-Oriented Programming",
     "A constructor is a special method automatically invoked when a new object instance of a class is created.",
     "It initializes required member attributes so every object starts in a valid state.",
     "In Python, the __init__ method acts as the constructor for initializing instance fields.",
     "Constructors can accept arguments and validate inputs before the object is used."),
    ("Composition", "Composition", "Object-Oriented Programming",
     "Composition builds complex classes by combining references to smaller helper objects ('has-a' relationship).",
     "It offers greater flexibility and looser coupling than deep multi-level class inheritance.",
     "A Car class composed of an Engine object and four Wheel objects uses composition.",
     "Many software engineers prefer composition over inheritance to keep designs modular."),

    # Databases & SQL
    ("Database", "Database", "Databases & SQL",
     "A database is an organized collection of structured data stored electronically for efficient access and management.",
     "It allows applications to store, query, update, and persist data reliably at scale.",
     "An e-commerce site uses a database to store products, customers, and order history.",
     "Databases are managed by a Database Management System (DBMS) such as PostgreSQL or SQLite."),
    ("Structured Query Language", "SQL", "Databases & SQL",
     "SQL stands for Structured Query Language, the standard language for querying and managing relational databases.",
     "It provides statements to define schemas, insert records, update rows, and query tables.",
     "Running SELECT name FROM students WHERE gpa > 3.5; uses SQL to filter table rows.",
     "SQL is declarative: you specify what data you want rather than how to scan disk blocks."),
    ("SQL SELECT", "SELECT", "Databases & SQL",
     "In SQL, the SELECT statement retrieves specific columns and rows of data from one or more database tables.",
     "It supports filtering with WHERE, grouping with GROUP BY, sorting with ORDER BY, and joining tables.",
     "SELECT title, instructor FROM courses WHERE capacity > 50; retrieves matching course rows.",
     "SELECT is a read-only query operation and does not modify stored table data."),
    ("Primary Key", "Primary Key", "Databases & SQL",
     "A primary key is a column or set of columns in a database table that uniquely identifies each row.",
     "It enforces entity integrity by forbidding duplicate values and NULL entries in that column.",
     "A student_id column serves as the primary key so every row in the students table is unique.",
     "Relational databases automatically index primary keys for fast row lookups."),
    ("Foreign Key", "Foreign Key", "Databases & SQL",
     "A foreign key is a column in one table that links a row to the primary key of another table.",
     "It enforces referential integrity so child rows cannot point to nonexistent parent records.",
     "An enrollments.student_id foreign key links each enrollment row to a valid key in students.",
     "Foreign keys model one-to-many and many-to-many relationships across relational tables."),
    ("Database Index", "Index", "Databases & SQL",
     "A database index is an auxiliary data structure, typically a B-Tree, that speeds up row lookups on indexed columns.",
     "It avoids full table scans by letting the DBMS jump directly to matching record locations.",
     "Creating an index on users.email makes login lookups fast even with millions of rows.",
     "Indexes accelerate read queries but add slight storage and write overhead on inserts and updates."),
    ("Database Normalization", "Normalization", "Databases & SQL",
     "Normalization organizes relational tables to reduce data redundancy and prevent update anomalies.",
     "It splits repeating groups and partial dependencies into cleanly linked tables via normal forms.",
     "Storing instructor details in a separate instructors table avoids repeating office numbers in every course row.",
     "Most transactional schemas target Third Normal Form (3NF) for consistency."),
    ("ACID Properties", "ACID", "Databases & SQL",
     "ACID stands for Atomicity, Consistency, Isolation, and Durability, the guarantees of reliable database transactions.",
     "It ensures multi-step updates either complete wholly or roll back cleanly even during crashes.",
     "Transferring money between two bank accounts uses an ACID transaction so funds cannot vanish.",
     "Isolation prevents concurrent transactions from reading uncommitted dirty data."),
    ("SQL JOIN", "JOIN", "Databases & SQL",
     "A SQL JOIN combines rows from two or more tables based on a matching related column such as a foreign key.",
     "It reconstructs connected views of normalized relational data in a single query.",
     "An INNER JOIN between students and enrollments lists only students who have active courses.",
     "LEFT JOIN keeps all rows from the left table even when no matching row exists on the right."),
    ("NoSQL Database", "NoSQL", "Databases & SQL",
     "A NoSQL database stores non-relational data using document, key-value, wide-column, or graph models.",
     "It offers flexible schemas and straightforward horizontal scaling for high-volume workloads.",
     "MongoDB stores JSON-like documents while Redis stores fast in-memory key-value pairs.",
     "NoSQL systems often trade strict multi-table joins for horizontal scalability and schema flexibility."),

    # Computer Networks
    ("IP Address", "IP Address", "Computer Networks",
     "An IP address is a unique numerical identifier assigned to each device connected to a computer network.",
     "It enables routers to identify source and destination hosts and forward packets across networks.",
     "192.168.1.10 is an IPv4 address, whereas 2001:db8::1 is an IPv6 address.",
     "IPv4 uses 32-bit addresses while IPv6 expands to 128-bit addresses to prevent exhaustion."),
    ("Hypertext Transfer Protocol", "HTTP", "Computer Networks",
     "HTTP stands for Hypertext Transfer Protocol, the application-layer network protocol used for web communication.",
     "It defines stateless request-response messages such as GET, POST, PUT, and DELETE between clients and servers.",
     "When a browser loads a webpage, it sends an HTTP GET request and receives HTML in response.",
     "Plain HTTP transmits data in cleartext without encryption on the wire."),
    ("Hypertext Transfer Protocol Secure", "HTTPS", "Computer Networks",
     "HTTPS is HTTP protected with TLS encryption for secure, confidential, and authenticated web communication.",
     "It encrypts traffic in transit, verifies server identity via certificates, and prevents tampering.",
     "Online banking and login pages require HTTPS so passwords cannot be sniffed on public Wi-Fi.",
     "HTTPS runs HTTP over TLS, typically on TCP port 443."),
    ("Domain Name System", "DNS", "Computer Networks",
     "DNS stands for Domain Name System, the hierarchical directory that translates domain names into IP addresses.",
     "It lets users type human-readable names instead of memorizing numerical network addresses.",
     "DNS resolves example.com to its server IP address before the browser opens a connection.",
     "DNS results are cached at multiple layers using TTL values to reduce lookup latency."),
    ("Transmission Control Protocol", "TCP", "Computer Networks",
     "TCP stands for Transmission Control Protocol, a connection-oriented transport protocol that guarantees reliable, ordered delivery.",
     "It uses a three-way handshake, sequence numbers, acknowledgments, and congestion control.",
     "Web browsing (HTTP/HTTPS), SSH, and file transfers rely on TCP so no bytes are lost.",
     "TCP trades slightly higher latency for guaranteed error-free byte streams."),
    ("User Datagram Protocol", "UDP", "Computer Networks",
     "UDP stands for User Datagram Protocol, a lightweight connectionless transport protocol with minimal overhead.",
     "It sends independent datagrams without handshakes, retransmissions, or delivery ordering guarantees.",
     "Live video calls, online gaming, and DNS queries prefer UDP for low latency.",
     "Applications using UDP handle any needed reliability or ordering themselves."),
    ("OSI Model", "OSI Model", "Computer Networks",
     "The OSI Model is a seven-layer conceptual framework describing how data moves across a computer network.",
     "It separates concerns from Physical and Data Link up through Network, Transport, and Application layers.",
     "IP operates at Layer 3 (Network), TCP at Layer 4 (Transport), and HTTP at Layer 7 (Application).",
     "Layering lets protocols at one layer evolve independently of other layers."),
    ("Firewall", "Firewall", "Computer Networks",
     "A firewall is a network security system that monitors and filters incoming and outgoing traffic using rules.",
     "It blocks unauthorized connections while allowing legitimate ports and protocols through.",
     "A server firewall may allow port 443 for HTTPS while blocking direct public access to port 5432.",
     "Stateful firewalls track active connection sessions rather than inspecting packets in isolation."),
    ("Load Balancer", "Load Balancer", "Computer Networks",
     "A load balancer distributes incoming network traffic evenly across multiple backend application servers.",
     "It improves throughput, prevents single-server overload, and routes around unhealthy instances.",
     "Nginx and HAProxy distribute web requests across a cluster of API servers using round-robin or least-connections.",
     "Health checks let load balancers automatically stop sending traffic to crashed nodes."),
    ("REST API", "REST", "Computer Networks",
     "REST stands for Representational State Transfer, an architectural style for stateless HTTP web APIs.",
     "It exposes resources at clean URLs manipulated via standard HTTP methods like GET, POST, PUT, and DELETE.",
     "Sending GET /api/students/3 returns a JSON representation of student 3.",
     "Stateless REST requests carry all required context so any backend server can serve them."),

    # Cybersecurity & Cryptography
    ("Encryption", "Encryption", "Cybersecurity",
     "Encryption secures data by converting readable plaintext into unreadable ciphertext so only holders of a key can read it.",
     "It protects confidentiality for sensitive data both stored on disk and transmitted over networks.",
     "AES-256 encrypts files and TLS encrypts web traffic between browsers and servers.",
     "Strong encryption relies on keeping the cryptographic key secret, not hiding the algorithm."),
    ("Hash Function", "Hash Function", "Cybersecurity",
     "A cryptographic hash function maps arbitrary-size input data into a fixed-size output digest.",
     "It is deterministic and one-way, making it infeasible to reverse the original input from the digest.",
     "SHA-256 produces a 256-bit fixed-size fingerprint used to verify file downloads and Git commits.",
     "Even a one-bit change in the input causes a completely different hash output (avalanche effect)."),
    ("Symmetric Encryption", "Symmetric Encryption", "Cybersecurity",
     "Symmetric encryption uses the same shared secret key for both encrypting plaintext and decrypting ciphertext.",
     "It is very fast and well suited for encrypting bulk files, disks, and network data streams.",
     "AES and ChaCha20 are widely used modern symmetric encryption algorithms.",
     "The main challenge of symmetric encryption is securely distributing the shared key beforehand."),
    ("Asymmetric Encryption", "Public-Key Crypto", "Cybersecurity",
     "Asymmetric encryption uses a mathematically linked key pair: a public key to encrypt and a private key to decrypt.",
     "It enables secure key exchange and digital signatures across untrusted networks without pre-shared secrets.",
     "RSA and Elliptic Curve Cryptography (ECC) are standard asymmetric cryptographic schemes.",
     "Asymmetric encryption is slower than symmetric encryption, so TLS uses it mainly during the handshake."),
    ("Digital Signature", "Digital Signature", "Cybersecurity",
     "A digital signature uses a sender's private key to prove message authenticity, integrity, and non-repudiation.",
     "Recipients verify the signature with the sender's public key to confirm the data was not altered.",
     "Software package managers verify digital signatures before installing updates.",
     "Digital signatures typically sign the cryptographic hash of a document rather than the raw file."),
    ("SQL Injection", "SQLi", "Cybersecurity",
     "SQL injection is a security vulnerability where untrusted user input alters the structure of a backend SQL query.",
     "Attackers exploit string-concatenated queries to bypass logins, read private data, or delete tables.",
     "Entering ' OR '1'='1 into an unsanitized login field can bypass authentication checks.",
     "Using parameterized queries (prepared statements) completely prevents SQL injection."),
    ("Authentication", "AuthN", "Cybersecurity",
     "Authentication verifies the identity of a user, device, or service attempting to access a system.",
     "It answers 'who are you?' using credentials such as passwords, tokens, biometrics, or MFA.",
     "Entering a username, password, and one-time authenticator code completes multi-factor authentication.",
     "Authentication must happen before the system decides what actions a user is authorized to perform."),
    ("Authorization", "AuthZ", "Cybersecurity",
     "Authorization determines what resources and actions an authenticated user is permitted to access.",
     "It answers 'what are you allowed to do?' through roles, permissions, and access control lists.",
     "A student account may view grades while only an instructor role is authorized to edit them.",
     "Applying the principle of least privilege limits damage if an account is compromised."),
    ("Cross-Site Scripting", "XSS", "Cybersecurity",
     "Cross-Site Scripting (XSS) injects malicious JavaScript into trusted web pages viewed by other users.",
     "It can steal session cookies, hijack user accounts, or alter page content inside the victim's browser.",
     "Rendering an unescaped comment containing <script> tags directly into HTML creates stored XSS.",
     "Context-aware output escaping and Content Security Policy (CSP) headers defend against XSS."),
    ("TLS Handshake", "TLS", "Cybersecurity",
     "Transport Layer Security (TLS) establishes an encrypted, authenticated channel over an insecure network.",
     "During the TLS handshake, client and server verify certificates and negotiate symmetric session keys.",
     "Every HTTPS connection performs a TLS handshake before exchanging HTTP headers or payloads.",
     "TLS 1.3 reduces handshake round trips and removes outdated weak cipher suites."),

    # Machine Learning & Software Engineering
    ("Machine Learning", "ML", "Machine Learning",
     "Machine learning is a field of AI where algorithms learn patterns from data to make predictions or decisions.",
     "Instead of following hand-coded rules, models adjust parameters automatically from observed examples.",
     "Spam filters and product recommendation engines use machine learning trained on historical data.",
     "Model quality depends heavily on clean, representative training data and proper evaluation."),
    ("Supervised Learning", "Supervised Learning", "Machine Learning",
     "Supervised learning trains machine learning models on labelled examples containing inputs paired with target outputs.",
     "The model minimizes prediction error on known labels so it can predict labels for unseen inputs.",
     "Training an email classifier on emails labelled as spam or ham is supervised learning.",
     "Classification predicts discrete categories while regression predicts continuous numeric values."),
    ("Unsupervised Learning", "Unsupervised Learning", "Machine Learning",
     "Unsupervised learning discovers hidden structure, clusters, or representations in unlabelled data.",
     "It requires no manual target labels and helps with exploratory analysis and dimensionality reduction.",
     "K-means clustering and Principal Component Analysis (PCA) are common unsupervised algorithms.",
     "Evaluating unsupervised models often relies on cluster cohesion metrics or downstream tasks."),
    ("Overfitting", "Overfitting", "Machine Learning",
     "Overfitting occurs when a model memorizes training data and noise so closely that it fails to generalize to new data.",
     "It appears as very low training loss paired with poor accuracy or high loss on a validation set.",
     "A deep decision tree with no max depth can memorize every training row and fail on test data.",
     "Regularization, dropout, early stopping, and more training data help prevent overfitting."),
    ("Neural Network", "Neural Network", "Machine Learning",
     "A neural network is a computational model made of layers of connected units (neurons) with learned weights.",
     "Non-linear activation functions let stacked layers learn complex representations directly from raw inputs.",
     "Transformers and convolutional neural networks power modern language and vision systems.",
     "Neural networks are trained by computing gradients with backpropagation and updating weights."),
    ("Gradient Descent", "Gradient Descent", "Machine Learning",
     "Gradient descent is an optimization algorithm that iteratively updates model parameters to minimize a loss function.",
     "At each step, it moves weights in the opposite direction of the gradient scaled by the learning rate.",
     "Stochastic Gradient Descent (SGD) and Adam optimize neural networks on mini-batches of data.",
     "Too large a learning rate causes divergence, while too small a rate slows convergence."),
    ("LoRA", "LoRA", "Machine Learning",
     "LoRA stands for Low-Rank Adaptation, a parameter-efficient fine-tuning method that trains small rank-decomposed adapter matrices.",
     "It freezes the large pretrained base weights and injects trainable low-rank updates into linear layers.",
     "Fine-tuning an 8B model with LoRA rank 16 trains less than 1% of total parameters.",
     "QLoRA combines 4-bit NF4 base quantization with LoRA adapters to fine-tune 7B/8B models on consumer GPUs."),
    ("Application Programming Interface", "API", "Software Engineering",
     "An API, or Application Programming Interface, defines the rules and endpoints for how software components communicate.",
     "It lets applications request data or invoke functionality from another service without exposing internal code.",
     "Ollama exposes a local HTTP API at /api/generate so Python scripts can call Llama models.",
     "Well-designed APIs keep contracts stable so clients and servers can evolve independently."),
    ("Version Control", "VCS", "Software Engineering",
     "Version control tracks changes made to source code and files over time in a structured commit history.",
     "It allows developers to branch safely, collaborate in teams, review diffs, and revert broken changes.",
     "Git and GitHub are the industry-standard tools for distributed version control.",
     "Every commit records who changed which files, when, and why."),
    ("Unit Testing", "Unit Testing", "Software Engineering",
     "Unit testing verifies that individual functions or modules behave correctly in isolation using automated checks.",
     "It catches regressions early whenever code is refactored or new features are added.",
     "Running pytest on keyword assertion checks validates deterministic functions automatically.",
     "Fast, deterministic unit tests form the base of reliable continuous integration pipelines."),
]

# Curated comparison pairs: (item_a, item_b, domain, comparison_answer)
CS_COMPARISONS = [
    ("RAM", "ROM", "Computer Architecture",
     "RAM is volatile read-write memory that temporarily stores active data and programs, whereas ROM is non-volatile Read Only Memory that holds permanent boot firmware."),
    ("CPU", "GPU", "Computer Architecture",
     "A CPU has fewer fast cores optimized for sequential logic and OS tasks, whereas a GPU has thousands of smaller cores optimized for massive parallel math."),
    ("SSD", "HDD", "Computer Architecture",
     "An SSD uses fast NAND flash memory with no moving parts, whereas an HDD uses spinning magnetic platters that have higher latency and lower cost per gigabyte."),
    ("L1 Cache", "RAM", "Computer Architecture",
     "L1 cache is tiny, ultra-fast SRAM inside the CPU core accessed in a few cycles, whereas RAM is much larger DRAM with significantly higher access latency."),
    ("Process", "Thread", "Operating Systems",
     "A process has its own isolated virtual memory space, whereas threads run inside the same process and share heap memory with lighter context switching."),
    ("Mutex", "Semaphore", "Operating Systems",
     "A mutex is a binary ownership lock that only the locking thread can release, whereas a semaphore is a signaling counter that manages a pool of N resources."),
    ("Kernel Mode", "User Mode", "Operating Systems",
     "Kernel mode has unrestricted access to CPU hardware and memory, whereas user mode restricts applications so they must use system calls for privileged operations."),
    ("Paging", "Segmentation", "Operating Systems",
     "Paging divides memory into fixed-size blocks called pages to eliminate external fragmentation, whereas segmentation divides memory into variable-size logical sections."),
    ("Compiler", "Interpreter", "Programming Fundamentals",
     "A compiler translates the whole program into native machine code before execution, whereas an interpreter executes source or bytecode step by step at runtime."),
    ("Recursion", "Iteration", "Programming Fundamentals",
     "Recursion solves a problem by having a function call itself using the call stack, whereas iteration repeats a block of code with loops and constant stack space."),
    ("Pass by Value", "Pass by Reference", "Programming Fundamentals",
     "Pass by value copies the argument's value into the function so changes stay local, whereas pass by reference passes the memory address so changes affect the caller's variable."),
    ("Syntax Error", "Runtime Error", "Programming Fundamentals",
     "A syntax error violates language grammar rules and is caught before execution, whereas a runtime error occurs while valid code is running, such as dividing by zero."),
    ("Array", "Linked List", "Data Structures",
     "An array stores elements contiguously for O(1) index access, whereas a linked list connects scattered nodes via pointers for O(1) insertion when the node is known."),
    ("Stack", "Queue", "Data Structures",
     "A stack uses Last-In, First-Out (LIFO) ordering where items leave from the top, whereas a queue uses First-In, First-Out (FIFO) ordering where items leave from the front."),
    ("BFS", "DFS", "Data Structures",
     "BFS explores a graph level by level using a queue and finds shortest unweighted paths, whereas DFS explores deeply along each branch using a stack or recursion."),
    ("Hash Table", "Binary Search Tree", "Data Structures",
     "A hash table provides O(1) average lookup without key ordering, whereas a balanced Binary Search Tree provides O(log n) lookup while keeping keys sorted."),
    ("Min-Heap", "Max-Heap", "Data Structures",
     "A min-heap keeps the smallest element at the root for fast minimum extraction, whereas a max-heap keeps the largest element at the root."),
    ("Class", "Object", "Object-Oriented Programming",
     "A class is an abstract blueprint defining attributes and methods, whereas an object is a concrete runtime instance created from that class."),
    ("Inheritance", "Composition", "Object-Oriented Programming",
     "Inheritance reuses code via an 'is-a' parent-child class hierarchy, whereas composition builds behavior via a 'has-a' relationship by combining helper objects."),
    ("Encapsulation", "Abstraction", "Object-Oriented Programming",
     "Encapsulation bundles data and methods while restricting direct access to internal state, whereas abstraction hides complex implementation details behind a simplified interface."),
    ("Method Overloading", "Method Overriding", "Object-Oriented Programming",
     "Method overloading defines multiple methods with the same name and different parameter lists in one class, whereas method overriding redefines a parent method in a subclass."),
    ("Abstract Class", "Interface", "Object-Oriented Programming",
     "An abstract class can hold shared state and partial method implementations, whereas an interface strictly defines a contract of method signatures for implementing classes."),
    ("Primary Key", "Foreign Key", "Databases & SQL",
     "A primary key uniquely identifies each row in its own table, whereas a foreign key links a row to the primary key of another table to enforce referential integrity."),
    ("SQL", "NoSQL", "Databases & SQL",
     "SQL databases use structured relational tables with ACID transactions and joins, whereas NoSQL databases offer flexible non-relational schemas designed for horizontal scale."),
    ("INNER JOIN", "LEFT JOIN", "Databases & SQL",
     "INNER JOIN returns only rows that match in both tables, whereas LEFT JOIN returns all rows from the left table with NULLs where the right table has no match."),
    ("WHERE", "HAVING", "Databases & SQL",
     "In SQL, WHERE filters individual rows before aggregation, whereas HAVING filters grouped results produced by GROUP BY."),
    ("DELETE", "TRUNCATE", "Databases & SQL",
     "SQL DELETE removes specific rows matching a WHERE clause one by one and can be rolled back, whereas TRUNCATE rapidly removes all rows from a table."),
    ("HTTP", "HTTPS", "Computer Networks",
     "HTTP transmits web requests and responses in unencrypted cleartext, whereas HTTPS wraps HTTP inside TLS encryption for confidentiality and server authentication."),
    ("TCP", "UDP", "Computer Networks",
     "TCP is connection-oriented and guarantees reliable, ordered delivery with retransmissions, whereas UDP is connectionless and prioritizes minimal latency over reliability."),
    ("IPv4", "IPv6", "Computer Networks",
     "IPv4 uses 32-bit addresses supporting about 4.3 billion addresses, whereas IPv6 uses 128-bit hexadecimal addresses providing a vastly larger address space."),
    ("GET", "POST", "Computer Networks",
     "HTTP GET requests retrieve a resource without modifying server state and pass parameters in the URL, whereas POST submits payload data in the request body to create or process resources."),
    ("Router", "Switch", "Computer Networks",
     "A switch forwards Ethernet frames between devices inside a local network using MAC addresses, whereas a router forwards IP packets between different networks."),
    ("Symmetric Encryption", "Asymmetric Encryption", "Cybersecurity",
     "Symmetric encryption uses one shared secret key for fast bulk encryption, whereas asymmetric encryption uses a public-private key pair for key exchange and signatures."),
    ("Encryption", "Hashing", "Cybersecurity",
     "Encryption is reversible so ciphertext can be decrypted back with a key, whereas hashing is a one-way transformation into a fixed-size digest that cannot be reversed."),
    ("Authentication", "Authorization", "Cybersecurity",
     "Authentication verifies who a user is via credentials, whereas authorization checks what actions and resources that verified user is allowed to access."),
    ("SQL Injection", "XSS", "Cybersecurity",
     "SQL injection targets backend databases by injecting malicious SQL into queries, whereas XSS targets client browsers by injecting malicious JavaScript into web pages."),
    ("Supervised Learning", "Unsupervised Learning", "Machine Learning",
     "Supervised learning trains models on labelled input-output examples, whereas unsupervised learning discovers clusters or patterns in unlabelled data."),
    ("Overfitting", "Underfitting", "Machine Learning",
     "Overfitting happens when a model memorizes training noise and fails to generalize, whereas underfitting happens when a model is too simple to capture the training patterns."),
    ("Classification", "Regression", "Machine Learning",
     "Classification predicts discrete class labels such as spam or not spam, whereas regression predicts continuous numeric values such as house prices."),
    ("Precision", "Recall", "Machine Learning",
     "Precision measures the fraction of positive predictions that are actually correct, whereas recall measures the fraction of actual positive cases that the model found."),
    ("Full Fine-Tuning", "QLoRA", "Machine Learning",
     "Full fine-tuning updates all billions of model weights requiring huge VRAM, whereas QLoRA quantizes base weights to 4-bit and trains small LoRA adapters with far less VRAM."),
    ("RAG", "Fine-Tuning", "Machine Learning",
     "RAG injects up-to-date external facts into the prompt at query time, whereas fine-tuning adapts model weights to teach domain style, terminology, and behavior."),
    ("Git Pull", "Git Fetch", "Software Engineering",
     "git fetch downloads remote commits without changing your local working branch, whereas git pull fetches remote commits and immediately merges or rebases them."),
    ("Unit Test", "Integration Test", "Software Engineering",
     "A unit test verifies a single isolated function or class, whereas an integration test verifies that multiple components such as an API and database work together."),
    ("Dense Retrieval", "BM25", "Machine Learning",
     "Dense retrieval matches semantic meaning using neural embeddings, whereas BM25 matches exact lexical keywords weighted by term frequency and inverse document frequency."),
]

# Applied CS Q&A pairs for extra domain breadth
CS_APPLIED_QA = [
    ("Why should passwords be hashed with a salt instead of encrypted?",
     "Hashing with a unique salt prevents attackers from reversing passwords or using precomputed rainbow tables if the database leaks."),
    ("What is the time complexity of looking up a key in a hash table on average?",
     "Average-case lookup in a hash table takes O(1) constant time, though poor hash distribution can degrade worst-case lookup to O(n)."),
    ("Why do databases use B-Tree indexes instead of scanning every row?",
     "B-Tree indexes allow O(log n) sorted lookups and range queries while minimizing slow disk page reads."),
    ("What happens during a TCP three-way handshake?",
     "The client sends SYN, the server replies with SYN-ACK, and the client confirms with ACK to establish a synchronized connection."),
    ("What HTTP status code means a requested resource was not found?",
     "HTTP status code 404 Not Found indicates that the server could not locate the requested resource at that URL."),
    ("What HTTP status code indicates an unexpected server-side failure?",
     "HTTP status code 500 Internal Server Error indicates an unhandled error on the server while processing the request."),
    ("How does a parameterized SQL query stop SQL injection?",
     "Parameterized queries send the SQL structure and user data separately so input values are never parsed as executable SQL commands."),
    ("Why does a stack overflow happen in recursive functions?",
     "Each recursive call pushes a frame onto the fixed-size call stack, so missing or deep base cases exhaust available stack memory."),
    ("What does the SQL GROUP BY clause do?",
     "GROUP BY groups rows sharing identical column values so aggregate functions like COUNT, SUM, and AVG can summarize each group."),
    ("What is the purpose of a foreign key constraint with ON DELETE CASCADE?",
     "ON DELETE CASCADE automatically deletes dependent child rows when their referenced parent row is deleted, preserving referential integrity."),
    ("How do you detect overfitting while training a neural network?",
     "Overfitting is detected when training loss keeps decreasing while validation loss stops improving and begins to rise."),
    ("What is the role of the learning rate hyperparameter in gradient descent?",
     "The learning rate controls the step size of each weight update along the negative gradient during training."),
    ("Why does QLoRA use 4-bit NormalFloat (NF4) quantization?",
     "NF4 is an information-theoretically optimal 4-bit data type for normally distributed neural network weights, shrinking memory with minimal accuracy loss."),
    ("What does the LoRA rank parameter r control?",
     "The LoRA rank r sets the inner dimension of the low-rank adapter matrices, balancing adapter capacity against trainable parameter count."),
    ("Why is prompt token masking with label -100 used in supervised fine-tuning?",
     "Setting prompt labels to -100 tells CrossEntropyLoss to ignore input prompt tokens so the model optimizes loss strictly on assistant answers."),
    ("What is the difference between a cold start and a warm request in local LLM inference?",
     "A cold start includes loading model weights from disk into GPU VRAM, whereas a warm request reuses already-loaded weights for much lower TTFT."),
    ("Why does Time To First Token (TTFT) grow quickly at 8,192 context length?",
     "Self-attention computes pairwise interactions across all prompt tokens during prefill, scaling quadratically as O(N^2) with context length."),
    ("What is Reciprocal Rank Fusion (RRF) used for in Hybrid RAG?",
     "RRF combines ranked lists from dense vector search and sparse BM25 using 1 / (k + rank) without needing to normalize incompatible raw scores."),
    ("Why does a cross-encoder reranker outperform a bi-encoder on top-K candidates?",
     "A cross-encoder attends jointly across query and document tokens together, capturing fine-grained relevance that separate embeddings miss."),
    ("What is the purpose of stop sequences in a ReAct agent loop?",
     "Stop sequences halt LLM generation at 'Observation:' so the host code executes the real tool and injects the true output instead of letting the model hallucinate it."),
    ("Why is a recursion limit required in autonomous AI agents?",
     "A deterministic recursion limit caps the maximum reasoning steps so an agent cannot get stuck in an infinite loop on unsolvable tasks."),
    ("What does a Git branch allow a developer to do?",
     "A Git branch creates an isolated line of commits so developers can build and test changes without destabilizing the main branch."),
    ("What is a merge conflict in version control?",
     "A merge conflict occurs when two branches edit the same lines of a file differently and require manual resolution before completing the merge."),
    ("What is the purpose of a Docker container in software deployment?",
     "A Docker container packages application code with its exact runtime dependencies so it runs consistently across development and production machines."),
    ("What does CI/CD stand for in software engineering?",
     "CI/CD stands for Continuous Integration and Continuous Delivery/Deployment, automating code testing and software releases."),
    ("Why is binary search faster than linear search on a sorted list?",
     "Binary search halves the remaining search interval on every comparison, achieving O(log n) time instead of checking every element in O(n)."),
    ("What does it mean for a sorting algorithm to be stable?",
     "A stable sorting algorithm preserves the original relative order of elements that have equal sort keys."),
    ("What is dynamic programming in algorithm design?",
     "Dynamic programming solves problems with overlapping subproblems by caching subproblem results via memoization or tabulation."),
    ("What is a race condition in concurrent programming?",
     "A race condition occurs when program behavior depends unpredictably on the timing order of concurrent threads accessing shared mutable state."),
    ("How does virtual memory paging translate addresses?",
     "The Memory Management Unit (MMU) translates virtual page numbers to physical frame numbers using page tables cached in the TLB."),
    ("What is thrashing in an operating system?",
     "Thrashing occurs when active processes need more memory than physical RAM, causing constant page swapping and collapsing CPU productivity."),
    ("What is the purpose of DNS caching?",
     "DNS caching stores recent domain-to-IP mappings locally for a TTL duration so repeated requests avoid extra network lookups."),
    ("What is a subnet mask used for in IP networking?",
     "A subnet mask separates the network prefix from the host identifier inside an IP address to determine local vs. routed traffic."),
    ("Why is UTF-8 the dominant text encoding on the web?",
     "UTF-8 is backward-compatible with ASCII while compactly encoding every Unicode character across world languages."),
    ("What does JSON stand for and why is it popular for APIs?",
     "JSON stands for JavaScript Object Notation, a lightweight human-readable data interchange format supported natively across programming languages."),
    ("Why is schema-constrained decoding useful when extracting JSON from an LLM?",
     "Grammar-guided FSM decoding restricts token sampling to valid schema tokens, guaranteeing zero JSON syntax errors and eliminating retry latency."),
    ("What is the role of an activation function like ReLU in a neural network?",
     "Activation functions introduce non-linearity so stacked neural layers can approximate complex functions instead of collapsing into one linear transform."),
    ("What is a confusion matrix used for in machine learning evaluation?",
     "A confusion matrix tabulates true positives, false positives, true negatives, and false negatives to inspect classification errors in detail."),
    ("Why do we split a dataset into training, validation, and test sets?",
     "The training set fits weights, the validation set tunes hyperparameters, and the held-out test set measures unbiased generalization."),
    ("What is data leakage in machine learning?",
     "Data leakage occurs when information from the evaluation set accidentally enters training, producing artificially inflated benchmark scores."),
]


def normalize_text(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def generate_raw_dataset():
    rows = []

    for term, short, domain, definition, role, example, key_fact in CS_CONCEPTS:
        rows.append({
            "instruction": f"Define {term} in computer science.",
            "input": "",
            "output": definition,
            "category": domain,
        })
        rows.append({
            "instruction": f"Briefly explain {term} in the context of {domain}.",
            "input": "",
            "output": f"{definition} {role}",
            "category": domain,
        })
        rows.append({
            "instruction": f"Why is {term} important in {domain}?",
            "input": "",
            "output": f"{role} {key_fact}",
            "category": domain,
        })
        rows.append({
            "instruction": f"Give a practical computer science example of {term}.",
            "input": "",
            "output": example,
            "category": domain,
        })
        rows.append({
            "instruction": f"What is a key property or trade-off of {term}?",
            "input": "",
            "output": key_fact,
            "category": domain,
        })
        rows.append({
            "instruction": f"Summarize {term} in one or two sentences for a CS exam.",
            "input": "",
            "output": definition,
            "category": domain,
        })
        rows.append({
            "instruction": f"Explain {term} to a computer science student with an example.",
            "input": "",
            "output": f"{definition} {example}",
            "category": domain,
        })
        rows.append({
            "instruction": f"In {domain}, what does {term} refer to?",
            "input": "",
            "output": f"{definition} {key_fact}",
            "category": domain,
        })
        rows.append({
            "instruction": f"How does {term} work in practice?",
            "input": "",
            "output": f"{role} {example}",
            "category": domain,
        })
        if short.lower() != term.lower():
            rows.append({
                "instruction": f"In computer science, what does {short} stand for and what does it do?",
                "input": "",
                "output": f"{definition} {role}",
                "category": domain,
            })
            rows.append({
                "instruction": f"Briefly define {short} in {domain}.",
                "input": "",
                "output": definition,
                "category": domain,
            })

    for a, b, domain, answer in CS_COMPARISONS:
        rows.append({
            "instruction": f"What is the difference between {a} and {b} in {domain}?",
            "input": "",
            "output": answer,
            "category": f"{domain} (Comparison)",
        })
        rows.append({
            "instruction": f"Compare {a} and {b} briefly.",
            "input": "",
            "output": answer,
            "category": f"{domain} (Comparison)",
        })
        rows.append({
            "instruction": f"How does {a} differ from {b}?",
            "input": "",
            "output": answer,
            "category": f"{domain} (Comparison)",
        })

    for q, ans in CS_APPLIED_QA:
        rows.append({
            "instruction": q,
            "input": "",
            "output": ans,
            "category": "Applied CS",
        })

    return rows


def clean_dataset(raw_rows, eval_cases=WEEK2_CASES):
    eval_keys = {normalize_key(c["q"]) for c in eval_cases}
    seen_instructions = set()
    clean_rows = []
    stats = {
        "raw_count": len(raw_rows),
        "removed_invalid": 0,
        "removed_duplicates": 0,
        "removed_eval_leakage": 0,
        "clean_count": 0,
    }

    for row in raw_rows:
        inst = normalize_text(str(row.get("instruction", "")))
        inp = normalize_text(str(row.get("input", "")))
        out = normalize_text(str(row.get("output", "")))
        cat = normalize_text(str(row.get("category", "General CS")))

        if len(inst) < 10 or len(out) < 15 or len(out) > 1500:
            stats["removed_invalid"] += 1
            continue

        key = normalize_key(inst)
        if key in eval_keys:
            stats["removed_eval_leakage"] += 1
            continue

        if key in seen_instructions:
            stats["removed_duplicates"] += 1
            continue

        seen_instructions.add(key)
        clean_rows.append({
            "instruction": inst,
            "input": inp,
            "output": out,
            "category": cat,
        })

    stats["clean_count"] = len(clean_rows)
    return clean_rows, stats


def write_jsonl(path: Path, rows):
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def prepare_dataset(data_dir: Path, input_jsonl: str = None, seed: int = 42):
    data_dir.mkdir(parents=True, exist_ok=True)
    if input_jsonl:
        raw_rows = read_jsonl(Path(input_jsonl))
    else:
        raw_rows = generate_raw_dataset()

    clean_rows, stats = clean_dataset(raw_rows, eval_cases=WEEK2_CASES)

    rng = random.Random(seed)
    rng.shuffle(clean_rows)

    split_idx = int(len(clean_rows) * 0.9)
    train_rows = clean_rows[:split_idx]
    val_rows = clean_rows[split_idx:]

    stats["train_count"] = len(train_rows)
    stats["val_count"] = len(val_rows)
    stats["avg_output_words"] = round(
        sum(len(r["output"].split()) for r in clean_rows) / max(len(clean_rows), 1), 2
    )

    write_jsonl(data_dir / "cs_dataset_clean.jsonl", clean_rows)
    write_jsonl(data_dir / "cs_dataset_train.jsonl", train_rows)
    write_jsonl(data_dir / "cs_dataset_val.jsonl", val_rows)
    (data_dir / "cs_dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print("=" * 72)
    print("   Milestone 6 — Stage 1: Instruction Dataset Curation & Cleaning")
    print("=" * 72)
    print(f"Raw curated examples    : {stats['raw_count']}")
    print(f"Removed invalid/short   : {stats['removed_invalid']}")
    print(f"Removed duplicates      : {stats['removed_duplicates']}")
    print(f"Removed eval leakage    : {stats['removed_eval_leakage']}")
    print(f"Clean unique examples   : {stats['clean_count']}")
    print(f"Train / Val split (90/10): {stats['train_count']} / {stats['val_count']}")
    print(f"Avg output length       : {stats['avg_output_words']} words")
    print(f"Saved to directory      : {data_dir.resolve()}")
    print("=" * 72)
    return stats


def format_chat_prompt(tokenizer, question: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_MSG},
        {"role": "user", "content": question},
    ]
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return f"System: {SYSTEM_MSG}\nUser: {question}\nAssistant:"


def load_4bit_model_and_tokenizer(base_model: str):
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    except ImportError as e:
        raise RuntimeError(
            f"Missing ML library ({e}). Install QLoRA dependencies on a CUDA GPU machine:\n"
            "  pip install torch transformers peft bitsandbytes accelerate"
        ) from e

    if not torch.cuda.is_available():
        raise RuntimeError(
            "No CUDA GPU detected on this machine. "
            "Run --train and --eval on a CUDA GPU (e.g., Google Colab free T4 15GB or local NVIDIA GPU)."
        )

    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    major_cc = torch.cuda.get_device_capability(0)[0]
    compute_dtype = torch.bfloat16 if major_cc >= 8 else torch.float16

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model.config.use_cache = False
    return model, tokenizer, compute_dtype


def tokenize_sft_dataset(rows, tokenizer, max_length=384):
    encoded = []
    eos = tokenizer.eos_token or ""
    for r in rows:
        prompt_text = format_chat_prompt(tokenizer, r["instruction"])
        answer_text = r["output"] + eos

        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        answer_ids = tokenizer(answer_text, add_special_tokens=False)["input_ids"]

        input_ids = (prompt_ids + answer_ids)[:max_length]
        # Mask prompt tokens with -100 so loss is computed only on the assistant answer
        labels = ([-100] * len(prompt_ids) + answer_ids)[:max_length]
        attention_mask = [1] * len(input_ids)

        if any(tok != -100 for tok in labels):
            encoded.append({
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
            })
    return encoded


def train_qlora(
    base_model: str,
    data_dir: Path,
    adapter_dir: Path,
    epochs: int = 2,
    lr: float = 2e-4,
    lora_r: int = 16,
    batch_size: int = 2,
    grad_accum: int = 4,
    max_length: int = 384,
):
    train_path = data_dir / "cs_dataset_train.jsonl"
    val_path = data_dir / "cs_dataset_val.jsonl"
    if not train_path.exists():
        prepare_dataset(data_dir)

    train_rows = read_jsonl(train_path)
    val_rows = read_jsonl(val_path)

    print("=" * 72)
    print("   Milestone 6 — Stage 2: QLoRA 4-bit Fine-Tuning")
    print(f"   Base Model: {base_model} | LoRA r={lora_r} | Epochs={epochs}")
    print("=" * 72)

    try:
        import torch
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import Trainer, TrainingArguments
    except ImportError as e:
        raise SystemExit(
            f"[Error] Missing ML library ({e}). Install QLoRA dependencies on a CUDA GPU machine:\n"
            "  pip install torch transformers peft bitsandbytes accelerate"
        )

    start_time = time.perf_counter()
    model, tokenizer, compute_dtype = load_4bit_model_and_tokenizer(base_model)
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)
    trainable_params, total_params = model.get_nb_trainable_parameters()
    print(f"Trainable params: {trainable_params:,} / {total_params:,} ({100 * trainable_params / total_params:.2f}%)")

    train_data = tokenize_sft_dataset(train_rows, tokenizer, max_length=max_length)
    val_data = tokenize_sft_dataset(val_rows, tokenizer, max_length=max_length)

    class SimpleListDataset(torch.utils.data.Dataset):
        def __init__(self, items):
            self.items = items
        def __len__(self):
            return len(self.items)
        def __getitem__(self, idx):
            return self.items[idx]

    def collate_fn(batch):
        max_len = max(len(x["input_ids"]) for x in batch)
        pad_id = tokenizer.pad_token_id
        input_ids, attn_masks, labels = [], [], []
        for x in batch:
            pad_n = max_len - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [pad_id] * pad_n)
            attn_masks.append(x["attention_mask"] + [0] * pad_n)
            labels.append(x["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_masks, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    training_args = TrainingArguments(
        output_dir=str(adapter_dir / "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        optim="paged_adamw_8bit",
        fp16=(compute_dtype == torch.float16),
        bf16=(compute_dtype == torch.bfloat16),
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="no",
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=SimpleListDataset(train_data),
        eval_dataset=SimpleListDataset(val_data),
        data_collator=collate_fn,
    )

    train_out = trainer.train()
    eval_out = trainer.evaluate()
    elapsed_sec = round(time.perf_counter() - start_time, 2)

    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    train_stats = {
        "base_model": base_model,
        "lora_r": lora_r,
        "lora_alpha": lora_r * 2,
        "epochs": epochs,
        "learning_rate": lr,
        "train_examples": len(train_data),
        "val_examples": len(val_data),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": round(100 * trainable_params / total_params, 3),
        "train_loss": round(float(train_out.training_loss), 4),
        "eval_loss": round(float(eval_out.get("eval_loss", 0.0)), 4),
        "train_time_sec": elapsed_sec,
        "gpu_name": torch.cuda.get_device_name(0),
    }
    (adapter_dir / "training_stats.json").write_text(json.dumps(train_stats, indent=2), encoding="utf-8")

    print("\n[OK] LoRA adapter saved to:", adapter_dir.resolve())
    print(f"     Train Loss: {train_stats['train_loss']} | Val Loss: {train_stats['eval_loss']} | Time: {elapsed_sec}s")
    return train_stats


def check_answer(answer: str, must_contain):
    answer_lower = answer.lower()
    missing = [w for w in must_contain if w.lower() not in answer_lower]
    return len(missing) == 0, missing


def ollama_available(model="llama3.1:8b"):
    try:
        req = urllib.request.Request("http://localhost:11434/api/tags")
        with urllib.request.urlopen(req, timeout=2) as resp:
            tags = json.loads(resp.read().decode("utf-8"))
            names = [m.get("name", "") for m in tags.get("models", [])]
            return any(model in n for n in names)
    except Exception:
        return False


def call_ollama(prompt: str, model="llama3.1:8b") -> str:
    data = json.dumps({"model": model, "prompt": prompt, "stream": False, "options": {"temperature": 0.0}}).encode("utf-8")
    req = urllib.request.Request(OLLAMA_URL, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))["response"].strip()


def generate_hf_answer(model, tokenizer, prompt: str, max_new_tokens: int = 96) -> str:
    import torch
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def judge_answer(question, reference, answer, use_ollama=False, judge_model=None, judge_tokenizer=None, ollama_model="llama3.1:8b"):
    prompt = (
        "You are grading a student's short CS answer. Rate it from 1 to 5.\n"
        "5 = perfect and complete, 4 = minor omission, 3 = partially correct, "
        "2 = mostly wrong, 1 = completely wrong.\n"
        "Return ONLY a single integer (1-5).\n\n"
        f"Question: {question}\n"
        f"Reference: {reference}\n"
        f"Student Answer: {answer}\n"
        "Score:"
    )
    try:
        if use_ollama:
            resp = call_ollama(prompt, model=ollama_model)
        else:
            chat_p = format_chat_prompt(judge_tokenizer, prompt)
            resp = generate_hf_answer(judge_model, judge_tokenizer, chat_p, max_new_tokens=8)
        m = re.search(r"\b([1-5])\b", resp)
        return int(m.group(1)) if m else 1
    except Exception:
        return 1


def evaluate_model_on_week2(model, tokenizer, cases, label, use_ollama_judge=False, judge_model=None):
    rows = []
    print(f"\nEvaluating [{label}] on {len(cases)} Week 2 cases...")
    for c in cases:
        prompt = format_chat_prompt(tokenizer, f"Answer briefly in one or two sentences: {c['q']}")
        t0 = time.perf_counter()
        ans = generate_hf_answer(model, tokenizer, prompt, max_new_tokens=96)
        latency = round(time.perf_counter() - t0, 3)

        passed, missing = check_answer(ans, c["must"])
        score = judge_answer(
            c["q"], c["ref"], ans,
            use_ollama=use_ollama_judge,
            judge_model=judge_model,
            judge_tokenizer=tokenizer,
        )
        rows.append({
            "id": c["id"],
            "question": c["q"],
            "answer": ans,
            "passed": passed,
            "missing": missing,
            "judge_score": score,
            "latency_sec": latency,
            "word_count": len(ans.split()),
        })
        status = "PASS" if passed else "FAIL"
        print(f"  Case {c['id']:2d} | {status} | Judge: {score}/5 | {latency:5.2f}s | {c['q']}", flush=True)
    return rows


def summarize_eval(rows):
    n = max(len(rows), 1)
    passed = sum(1 for r in rows if r["passed"])
    return {
        "total": len(rows),
        "passed": passed,
        "pass_rate_pct": round(100.0 * passed / n, 2),
        "avg_judge_score": round(sum(r["judge_score"] for r in rows) / n, 2),
        "avg_latency_sec": round(sum(r["latency_sec"] for r in rows) / n, 3),
        "avg_word_count": round(sum(r["word_count"] for r in rows) / n, 1),
    }


def run_ablation(base_model: str, adapter_dir: Path, out_file: Path, limit: int = 0):
    if not adapter_dir.exists():
        raise FileNotFoundError(
            f"Adapter directory '{adapter_dir}' not found. Run 'python milestone_6.py --train' first."
        )

    try:
        from peft import PeftModel
    except ImportError as e:
        raise SystemExit(
            f"[Error] Missing ML library ({e}). Install QLoRA dependencies on a CUDA GPU machine:\n"
            "  pip install torch transformers peft bitsandbytes accelerate"
        )

    cases = WEEK2_CASES[:limit] if limit > 0 else WEEK2_CASES
    use_ollama_judge = ollama_available("llama3.1:8b")

    print("=" * 76)
    print("   Milestone 6 — Stage 3: Quantitative Ablation (Base vs. QLoRA Fine-Tuned)")
    print(f"   Base Model: {base_model} | Adapter: {adapter_dir}")
    print(f"   Judge Mode: {'Local Ollama (llama3.1:8b)' if use_ollama_judge else 'Base Model (adapter disabled)'}")
    print("=" * 76)

    base, tokenizer, _ = load_4bit_model_and_tokenizer(base_model)
    base.config.use_cache = True
    base.eval()

    # 1. Evaluate Base Model
    base_rows = evaluate_model_on_week2(
        base, tokenizer, cases, label="Base Model",
        use_ollama_judge=use_ollama_judge, judge_model=base,
    )

    # 2. Load QLoRA Adapter onto Base Model and Evaluate
    ft_model = PeftModel.from_pretrained(base, str(adapter_dir))
    ft_model.eval()

    ft_rows = []
    print(f"\nEvaluating [Fine-Tuned QLoRA] on {len(cases)} Week 2 cases...")
    for c in cases:
        prompt = format_chat_prompt(tokenizer, f"Answer briefly in one or two sentences: {c['q']}")
        t0 = time.perf_counter()
        ans = generate_hf_answer(ft_model, tokenizer, prompt, max_new_tokens=96)
        latency = round(time.perf_counter() - t0, 3)

        passed, missing = check_answer(ans, c["must"])
        if use_ollama_judge:
            score = judge_answer(c["q"], c["ref"], ans, use_ollama=True)
        else:
            with ft_model.disable_adapter():
                score = judge_answer(c["q"], c["ref"], ans, use_ollama=False, judge_model=ft_model, judge_tokenizer=tokenizer)

        ft_rows.append({
            "id": c["id"],
            "question": c["q"],
            "answer": ans,
            "passed": passed,
            "missing": missing,
            "judge_score": score,
            "latency_sec": latency,
            "word_count": len(ans.split()),
        })
        status = "PASS" if passed else "FAIL"
        print(f"  Case {c['id']:2d} | {status} | Judge: {score}/5 | {latency:5.2f}s | {c['q']}", flush=True)

    base_summary = summarize_eval(base_rows)
    ft_summary = summarize_eval(ft_rows)

    improved, regressed, both_pass, both_fail = [], [], [], []
    per_case_diff = []
    for b, f in zip(base_rows, ft_rows):
        if not b["passed"] and f["passed"]:
            outcome = "improved"
            improved.append(b["id"])
        elif b["passed"] and not f["passed"]:
            outcome = "regressed"
            regressed.append(b["id"])
        elif b["passed"] and f["passed"]:
            outcome = "both_pass"
            both_pass.append(b["id"])
        else:
            outcome = "both_fail"
            both_fail.append(b["id"])

        per_case_diff.append({
            "id": b["id"],
            "question": b["question"],
            "outcome": outcome,
            "base_passed": b["passed"],
            "ft_passed": f["passed"],
            "base_judge": b["judge_score"],
            "ft_judge": f["judge_score"],
            "base_answer": b["answer"],
            "ft_answer": f["answer"],
        })

    delta_pass = round(ft_summary["pass_rate_pct"] - base_summary["pass_rate_pct"], 2)
    delta_judge = round(ft_summary["avg_judge_score"] - base_summary["avg_judge_score"], 2)

    print("\n" + "=" * 76)
    print("   QUANTITATIVE ABLATION REPORT: BASE MODEL vs. QLORA FINE-TUNED")
    print("=" * 76)
    print(f"{'Metric':<28} | {'Base Model':<14} | {'Fine-Tuned':<14} | {'Delta':<10}")
    print("-" * 76)
    print(f"{'Assertion Pass Rate (%)':<28} | {base_summary['pass_rate_pct']:<14.2f} | {ft_summary['pass_rate_pct']:<14.2f} | {delta_pass:+.2f}%")
    print(f"{'Passed Cases':<28} | {base_summary['passed']}/{base_summary['total']:<11} | {ft_summary['passed']}/{ft_summary['total']:<11} | {ft_summary['passed'] - base_summary['passed']:+d}")
    print(f"{'Avg Judge Score (1-5)':<28} | {base_summary['avg_judge_score']:<14.2f} | {ft_summary['avg_judge_score']:<14.2f} | {delta_judge:+.2f}")
    print(f"{'Avg Latency (sec)':<28} | {base_summary['avg_latency_sec']:<14.3f} | {ft_summary['avg_latency_sec']:<14.3f} | {ft_summary['avg_latency_sec'] - base_summary['avg_latency_sec']:+.3f}s")
    print(f"{'Avg Answer Length (words)':<28} | {base_summary['avg_word_count']:<14.1f} | {ft_summary['avg_word_count']:<14.1f} | {ft_summary['avg_word_count'] - base_summary['avg_word_count']:+.1f}")
    print("-" * 76)
    print(f"Case Breakdown -> Improved: {len(improved)} {improved} | Regressed: {len(regressed)} {regressed} | Both Pass: {len(both_pass)} | Both Fail: {len(both_fail)}")
    print("=" * 76)

    train_stats_path = adapter_dir / "training_stats.json"
    train_stats = json.loads(train_stats_path.read_text(encoding="utf-8")) if train_stats_path.exists() else {}

    report = {
        "base_model": base_model,
        "adapter_dir": str(adapter_dir),
        "training_stats": train_stats,
        "base_summary": base_summary,
        "finetuned_summary": ft_summary,
        "delta": {
            "pass_rate_pct": delta_pass,
            "passed_cases": ft_summary["passed"] - base_summary["passed"],
            "avg_judge_score": delta_judge,
        },
        "outcome_counts": {
            "improved": len(improved),
            "regressed": len(regressed),
            "both_pass": len(both_pass),
            "both_fail": len(both_fail),
        },
        "per_case_comparison": per_case_diff,
    }
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[OK] Ablation report saved to {out_file.resolve()}\n")
    return report


def main():
    parser = argparse.ArgumentParser(description="Milestone 6: Domain LoRA Adapter & Evaluation Ablation")
    parser.add_argument("--prepare", action="store_true", help="Curate and clean the 1,000+ CS instruction dataset")
    parser.add_argument("--train", action="store_true", help="Fine-tune a 7B/8B model with 4-bit QLoRA")
    parser.add_argument("--eval", action="store_true", help="Run Base vs. Fine-Tuned ablation on Week 2 benchmark")
    parser.add_argument("--all", action="store_true", help="Run prepare, train, and eval end-to-end")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL, help="Hugging Face 7B/8B model ID")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="Directory for curated dataset files")
    parser.add_argument("--input-jsonl", default=None, help="Optional external raw JSONL file to clean")
    parser.add_argument("--adapter-dir", default=DEFAULT_ADAPTER_DIR, help="Directory to save/load LoRA adapter")
    parser.add_argument("--epochs", type=int, default=2, help="Number of QLoRA training epochs")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank r")
    parser.add_argument("--batch-size", type=int, default=2, help="Per-device batch size")
    parser.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps")
    parser.add_argument("--limit", type=int, default=0, help="Limit eval cases (0 for all 30)")
    parser.add_argument("--out", default=DEFAULT_OUT_FILE, help="Path to output ablation JSON")
    args = parser.parse_args()

    if not any([args.prepare, args.train, args.eval, args.all]):
        args.prepare = True
        print("[Info] No stage flag given; running --prepare. Use --train, --eval, or --all on a CUDA GPU.\n")

    data_dir = Path(args.data_dir)
    adapter_dir = Path(args.adapter_dir)

    if args.prepare or args.all:
        prepare_dataset(data_dir, input_jsonl=args.input_jsonl)

    if args.train or args.all:
        train_qlora(
            base_model=args.base_model,
            data_dir=data_dir,
            adapter_dir=adapter_dir,
            epochs=args.epochs,
            lr=args.lr,
            lora_r=args.lora_r,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
        )

    if args.eval or args.all:
        run_ablation(
            base_model=args.base_model,
            adapter_dir=adapter_dir,
            out_file=Path(args.out),
            limit=args.limit,
        )


if __name__ == "__main__":
    main()
