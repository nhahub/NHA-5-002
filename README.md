# Adaptive AI Personal Life & Study Coach
### An Agentic and Generative AI System featuring Continuous Personal Behavioral Adaptation
**Track:** Advanced Graduation Project (Option C — Egyptian DEPI)

---

## 🌟 The Core Innovation & USP

Most AI study planners generate a schedule once and reactively reschedule only after a student has already failed or fallen behind. They treat every student identically and use generic algorithms.

This project delivers a **Generative AI Personal Life & Study Coach** where the primary innovation and Unique Selling Proposition (USP) is **Adaptive Behavior driven by a Personal Adaptive Model**:

> *"An AI system that doesn't just create a plan for you, but continuously learns how you work, predicts where you might struggle, and adapts its strategy to help you achieve your goals."*

### The Core 6-Stage Closed Loop
```
Collect Behavior ➔ Understand User ➔ Predict Problems ➔ Adapt Strategy ➔ Execute ➔ Measure ➔ Learn Again
```

---

## 🤖 The 5 Cooperating Specialized Agents

| # | Agent Name | Directory | Primary Role & Core Contribution |
|---|---|---|---|
| **1** | **Generative Learning Model / AI Tutor** | `ai_depi/` | Grounded explanations, summaries, flashcards, citations, and hybrid retrieval from the user's uploaded course files only. |
| **2** | **Assessment Agent** | `Abdelrahman_quiz_agent.ipynb` | Groq-backed MCQs from the user's selected uploaded lecture, immediate feedback, grading, and weak-topic reporting. |
| **3** | **Personal Planning Agent** | `personal-planning-agent-main/` | Native deterministic schedule optimizer, attention-span task splitting, and schedule telemetry. Gemini is used for task deconstruction when configured. |
| **4** | **Goal & Life Coach Agent** | `Goal-Life-Coach-Agent-main/` | Structured goal decomposition, reflection analysis, deterministic wellbeing scores, gamification, and accountability responses. |
| **5** | **Adaptive Manager Agent** *(Orchestrator & USP)* | `adaptive-manager-agent/` | Learns from recorded behavior, predicts friction, updates the personal model, and coordinates planner, assessment, and coach interventions. |

---

## 🚀 How to Run the Platform

### Single Command Launch
From the project root:
```bash
python run.py
```

### Access Points
- **Web Application Dashboard:** [http://localhost:8000](http://localhost:8000)
- **Interactive Swagger API Documentation:** [http://localhost:8000/docs](http://localhost:8000/docs)
- **Health Check Endpoint:** [http://localhost:8000/api/health](http://localhost:8000/api/health)

---

## 🖥️ Web Frontend Architecture ("فرونت لذيذ كده وتظهر عليه النتائج")

The frontend provides the user's study workspace, planning, goals, assessments, and adaptive profile. First launch starts empty: the user creates their own subjects, uploads their own materials, and adds schedule, tasks, and goals. AI features use those inputs and report when provider setup is missing; the UI does not rely on bundled student/demo records.

---

## 📁 System Architecture & What Was Integrated

```
Road Masr proj/
├── backend/
│   ├── app/
│   │   ├── config.py                 # Unified settings & LLM configuration
│   │   ├── database.py               # Unified persistent JSON/SQLite storage
│   │   ├── core_loop.py              # Closed-Loop Multi-Agent Orchestrator
│   │   ├── agents/
│   │   │   ├── learning_agent.py     # Agent 1 (ai_depi RAG adapter; user uploads only)
│   │   │   ├── quiz_agent.py         # Agent 2 (Abdelrahman Quiz Agent Pipeline)
│   │   │   ├── planner.py            # Agent 3 (Personal Planning 5-Step Optimizer)
│   │   │   ├── goal_coach.py         # Agent 4 (Goal & Life Coach & Gamification)
│   │   │   └── adaptive_manager.py   # Agent 5 (Adaptive Manager & Struggle Predictor)
│   │   ├── routers/
│   │   │   ├── adaptive.py           # Personal Model, Predictions & behavior-event endpoints
│   │   │   ├── planning.py           # Calendar, Optimizer, Tasks & Deconstruction
│   │   │   ├── goals.py              # Goals, Milestones, Reflections & Gamification
│   │   │   ├── assessment.py         # Diagnostic quizzes, evaluation & error analysis
│   │   │   └── tutor.py              # RAG study chat, explanations, flashcards, summaries
│   │   └── main.py                   # Unified FastAPI App mounting all routers & static SPA
├── frontend/
│   ├── index.html                    # Single Page Application (Calm dark theme)
│   ├── css/style.css                 # Glassmorphic responsive dark theme
│   └── js/app.js                     # State management, API client & reactive views
├── data/uploads/                     # User-uploaded course materials used by RAG and quizzes
├── data/state_store.json             # Persistent user state (starts without bundled demo content)
└── run.py                            # Unified application runner
```

---

## AI runtime setup

Install the combined runtime requirements with `python -m pip install -r requirements.txt`, copy `.env.example` to `.env`, and configure the provider keys and Ollama model listed in [AI_AGENTS_SETUP.md](AI_AGENTS_SETUP.md). The dashboard and `GET /api/agents/status` show missing keys, runtime services, and user inputs. Generated study material is not available until an LLM provider is configured; tests/demo fallbacks are not presented as real AI output.
