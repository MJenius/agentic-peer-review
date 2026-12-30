#  Agentic Socratic Peer Review

**A Multi-Agent System for Rigorous Research Idea Validation**

![License](https://img.shields.io/badge/license-MIT-blue) ![Python](https://img.shields.io/badge/python-3.10%2B-green) ![LangGraph](https://img.shields.io/badge/LangGraph-0.1-orange) ![Groq](https://img.shields.io/badge/Groq-GPT--OSS--120B-blueviolet)

This project implements a **"Socratic Peer Review Ring"** where multiple AI agents, each with a distinct persona and goal, debate your research ideas in real-time. Instead of a simple "yes/no" feedback loop, the system simulates a rigorous academic defense to help you identify novelty, technical debt, and logical fallacies before you write a single line of code.

---

##  Architecture

The system uses a **Hub-and-Spoke** architecture managed by a Supervisor agent.

```mermaid
graph TD
    User([👤 User Input]) --> Supervisor{🧠 Supervisor}
    
    Supervisor -->|New Idea?| Novelty[🕵️ Novelty Detector]
    Supervisor -->|Fact Check| Librarian[📚 Librarian]
    Supervisor -->|Feasibility?| Auditor[⚙️ Methodology Auditor]
    Supervisor -->|Attack| Critic[👩‍⚖️ The Critic]
    Supervisor -->|Defend| Proponent[👷 The Proponent]
    
    Novelty -->|Report| Supervisor
    Librarian -->|Report| Supervisor
    Auditor -->|Report| Supervisor
    Critic -->|Rebuttal| Supervisor
    Proponent -->|Defense| Supervisor
    
    subgraph Tools
    Librarian -.-> ArXiv
    Librarian -.-> SemanticScholar
    Novelty -.-> ArXiv
    Novelty -.-> SemanticScholar
    end

```


##  The Agents

The system consists of six specialized agents, each with a distinct role and set of permissions:

* **Supervisor (The Router)**
    * **Role:** Analyzes the current state of the debate and determines which agent should speak next.
    * **Logic:** It enforces a "Hub-and-Spoke" workflow, ensuring that factual disputes are routed to the Librarian and logical fallacies are sent to the Critic.

* **Novelty Detector (The Gatekeeper)**
    * **Role:** Performs an initial scan to verify if the proposed idea has already been published.
    * **Tools:** ArXiv, Semantic Scholar.
    * **Goal:** To prevent the user from "reinventing the wheel" and force early differentiation from existing literature.

* **The Critic (Reviewer #2)**
    * **Role:** Relentlessly attacks the user's logic, identifies missing constraints, and highlights potential failure modes.
    * **Goal:** To simulate a harsh peer review process and expose weak arguments.

* **The Proponent (The Architect)**
    * **Role:** "Steel-mans" the user's concept. It proposes solutions to the Critic's attacks and pivots the idea to address flaws while maintaining the original vision.
    * **Goal:** To construct the strongest possible version of the research proposal.

* **The Librarian (The Researcher)**
    * **Role:** A purely objective agent that fetches live papers to verify claims or find prior art.
    * **Tools:** ArXiv, Semantic Scholar.
    * **Goal:** To ground the debate in reality and prevent hallucinated facts.

* **Methodology Auditor (The Engineer)**
    * **Role:** Ignores the abstract "vision" and focuses strictly on technical feasibility, including cost, latency, and computational complexity.
    * **Goal:** To flag "cool" ideas that are technically unbuildable or prohibitively expensive.

---

##  Screenshots

### Example prompt sent by user. Proponent responds by finding strengths in the idea.
### Librarian Tool called (semanticScholar, arXiv API)
<img width="2879" height="1585" alt="image" src="https://github.com/user-attachments/assets/43c042fd-3580-4f2f-aa9a-750519381b46" />

### Critic fires back with flaws in the user's idea.
<img width="2879" height="1585" alt="image" src="https://github.com/user-attachments/assets/f82e8326-c876-48fc-8855-3b4b56ffb937" />

### Proponent takes criticism into account and creates an improved plan.
<img width="2879" height="1590" alt="image" src="https://github.com/user-attachments/assets/76b646ca-267d-4413-9857-b69159d6dd07" />
<img width="2879" height="1575" alt="image" src="https://github.com/user-attachments/assets/90580e06-a16c-49dc-b515-0bba35e939fd" />

### Summary of the overall idea.
<img width="2879" height="1587" alt="image" src="https://github.com/user-attachments/assets/c269693e-7313-4930-aebe-cc7c6f9d9f00" />







## Runtime and offline verification

The checked-in implementation uses LangChain's `ChatGroq` provider with
`openai/gpt-oss-120b`; it does not currently invoke Gemini. Set
`GROQ_API_KEY` in your local environment to run the Chainlit application.

Each completed specialist turn increments the same bounded debate counter
(maximum 10 turns). Unsupported supervisor routes end safely; literature
search returns a matching tool result for every call, including unknown tools
and failures. Search synthesis uses the unbound model, so it cannot make
recursive tool calls. Missing search evidence is not proof of novelty.

Run the credential-free regression tests:

```bash
python -m unittest discover -s tests -v
```

These tests use stubbed model and tool responses; they cover turn limits,
compiled-graph termination, invalid routes, tool-call IDs and failures, and
tool-free synthesis. They do not measure live-model quality or actual novelty.

Run the deterministic review-quality rubric:

```bash
python -m evaluation.evaluate
```

The command writes `evaluation/results.json` and prints the same results.
`evaluation/cases.json` contains three review scenarios and paired calibration
examples; the report includes phrase-coverage and perfect-response rates plus
a SHA-256 digest of the rubric input. To score model outputs, provide a JSON
object mapping scenario IDs to arrays of `{"id": "run-name", "text": "..."}`:

```bash
python -m evaluation.evaluate --responses path\to\responses.json --output evaluation\candidate-results.json
```

This is a reproducible lexical-coverage proxy, not a semantic or expert
assessment. The bundled examples only verify that the rubric distinguishes
actionable, calibrated responses from shallow controls; live response quality
requires collecting outputs and human/expert review.

The existing team/agent role descriptions and screenshot content are
preserved. No contributor identities are inferred from the model provider.
