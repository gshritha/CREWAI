# CrewAI Multi-Agent Projects

Five CrewAI projects in **one FastAPI backend**, with a demo dashboard.
Open the deployed link in a browser, pick a project, type an input and see the output.

**Live demo:** `https://crewai-p6cs.onrender.com/` (replace after deploying)

| Route | Project | CrewAI pattern |
|---|---|---|
| `POST /agent1` | Blog Post Crew | Sequential crew: Researcher, Writer, Editor |
| `POST /agent2` | Competitor Analysis Crew | Hierarchical crew with a manager agent: Site Scraper, Pricing Analyst, News Analyst, Strategist |
| `POST /agent6` | Resume Screening Flow | Flow with a router: score 7 or more is shortlisted (Summary Crew), otherwise a rejection email |
| `POST /agent7` | Bug Triage Flow | Flow with a router: bug, feature or question, each handled by its own crew |
| `POST /agent10` | Approval Report Flow | Flow with human review: Research Crew, Writing Crew, human approves or asks for changes (Revision Crew) |

Other URLs: `/` dashboard, `/docs` interactive API docs, `/health` status.

## API format

Every route is a **POST** with a JSON body containing one text field, and returns one text field.

```json
{ "input": "AI in farming" }
```
```json
{ "output": "...the agents' result in Markdown..." }
```

Plain text works for simple inputs. For projects with several fields, put JSON text inside `input`:

| Route | `input` |
|---|---|
| `/agent1` | `AI in farming` |
| `/agent2` | URLs, one per line (1 to 5), or `{"competitors": ["https://a.com", "https://b.com"]}` |
| `/agent6` | `{"job_description": "...", "resume_text": "...", "candidate_name": "..."}`, or plain text `JOB DESCRIPTION: ... RESUME: ...`. Several resumes: `"resumes": [{"candidate_name": "...", "resume_text": "..."}]` (max 5). PDFs: `"resume_pdf_base64"` |
| `/agent7` | `{"title": "...", "body": "..."}`, or plain text where the first line is the title |
| `/agent10` | Step 1: `{"topic": "...", "audience": "..."}` returns a draft. Step 2: send the same plus `"draft"`, `"feedback"` (what to change, or `approve`) and `"revisions"` |

If the input is missing or unclear, the route replies with a short usage message instead of failing.

### Project 10: how the human step works over HTTP

The notebook paused on `input()`, which a web server cannot do. Here the pause is the gap between two requests:
request 1 researches and writes the draft, you review it, and request 2 sends your feedback to the `check_decision`
router, which either publishes (approved) or runs the Revision Crew and returns the new draft for another review.
Approval words: `approve`, `yes`, `ok`, `looks good`, `publish`, or empty feedback. After 5 revisions the latest version is published.

## Run locally

```bash
python -m venv venv
venv\Scripts\activate          # Windows (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
set GEMINI_API_KEY=your-key    # Windows (macOS/Linux: export GEMINI_API_KEY=your-key)
uvicorn app:app --reload
```

Open http://127.0.0.1:8000. Get a free key at https://aistudio.google.com/apikey.

## Deploy on Render

1. Push this folder to GitHub (only `app.py`, `requirements.txt`, `README.md`).
2. Render dashboard: **New + > Web Service**, connect the repo.
3. Settings: Runtime **Python 3**, Build Command `pip install -r requirements.txt`,
   Start Command `uvicorn app:app --host 0.0.0.0 --port $PORT`.
4. Environment variables: `GEMINI_API_KEY` = your key, `PYTHON_VERSION` = `3.11.9`.
5. Deploy. The backend URL (for example `https://crewai-xxxx.onrender.com`) is what you submit.

Optional variables: `GEMINI_MODEL` (default `gemini-3.1-flash-lite`), `GEMINI_BACKUP_MODEL`
(default `gemini-2.5-flash-lite`), `MAX_CONCURRENT_RUNS` (default 2).

## Test in Postman

Method **POST**, URL `https://YOUR-SERVICE.onrender.com/agent7`, Body > raw > JSON:

```json
{ "input": "{\"title\": \"Export crashes\", \"body\": \"The app closes when I export to CSV.\"}" }
```

## Notes

- Free Render services sleep when idle, so the first request can take about a minute. Runs take 30 to 120 seconds
  because several agents work one after another.
- Files the notebooks used to save (`results.csv`, `triage_log.csv`, `final.md`) are written to a temporary folder on the
  server and are lost on restart. The dashboard has Copy and Download buttons for every output.
- The Gemini key is read only from the `GEMINI_API_KEY` environment variable. Never commit it.
- The competitor tool only fetches public websites (local and private addresses are blocked).
- Resume screening gives AI suggestions only; a person should make the final hiring decision.
