"""
CrewAI Multi-Agent Projects - one FastAPI app for five projects.

    POST /agent1    Project 1   Blog Post Crew          (sequential crew)
    POST /agent2    Project 2   Competitor Analysis     (hierarchical crew)
    POST /agent6    Project 6   Resume Screening Flow   (router flow)
    POST /agent7    Project 7   Bug Triage Flow         (router flow + crews)
    POST /agent10   Project 10  Approval Report Flow    (human-feedback flow)

Every route accepts   {"input": "..."}   and returns   {"output": "..."}.
Open the root URL ("/") in a browser for an interactive demo dashboard.
Interactive API docs are at "/docs".
"""
import os

# Must be set BEFORE crewai is imported: stops CrewAI from asking questions
# (tracing / telemetry prompts) that would freeze a headless server.
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

import re
import io
import csv
import json
import time
import socket
import base64
import logging
import tempfile
import ipaddress
import threading
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from pypdf import PdfReader
from ddgs import DDGS

from crewai import Agent, Task, Crew, LLM, Process
from crewai.tools import tool
from crewai.flow.flow import Flow, listen, or_, router, start
from crewai_tools import ScrapeWebsiteTool, FileWriterTool

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("crewai-projects")

# ----------------------------------------------------------------------------
# Settings (all overridable with environment variables)
# ----------------------------------------------------------------------------
def _model_name(name: str) -> str:
    name = name.strip()
    return name if name.startswith("gemini/") else f"gemini/{name}"


# NOTE: "gemini-3.1-flash-lite-preview" (used in the Colab notebooks) was shut
# down by Google on 25 May 2026. The stable "gemini-3.1-flash-lite" replaces it.
PRIMARY_MODEL = _model_name(os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite"))
BACKUP_MODEL = _model_name(os.getenv("GEMINI_BACKUP_MODEL", "gemini-2.5-flash-lite"))

MAX_CONCURRENT_RUNS = int(os.getenv("MAX_CONCURRENT_RUNS", "2"))
QUEUE_WAIT_SECONDS = int(os.getenv("QUEUE_WAIT_SECONDS", "90"))
MAX_REVISIONS = 5
MAX_RESUMES = 5
MAX_COMPETITORS = 5
MAX_RESUME_CHARS = 20000

# Folder for the files the original notebooks saved (blog_post.md, report.md,
# results.csv, triage_log.csv, final.md). The server's disk is temporary.
OUT_DIR = os.getenv("OUTPUT_DIR") or os.path.join(tempfile.gettempdir(), "crewai_outputs")
os.makedirs(OUT_DIR, exist_ok=True)
CSV_LOCK = threading.Lock()
RUN_SLOTS = threading.BoundedSemaphore(MAX_CONCURRENT_RUNS)


# ----------------------------------------------------------------------------
# Errors, LLM helpers
# ----------------------------------------------------------------------------
class MissingKey(RuntimeError):
    """GEMINI_API_KEY is not configured."""


class UserError(Exception):
    """Something is wrong with the input the user sent (HTTP 400)."""


def api_key() -> str:
    key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    if not key:
        raise MissingKey(
            "GEMINI_API_KEY is not set. Add it as an environment variable "
            "(Render dashboard -> Environment) and restart the service."
        )
    return key


def make_llm(temperature: float = 0.3, backup: bool = False) -> LLM:
    return LLM(
        model=BACKUP_MODEL if backup else PRIMARY_MODEL,
        api_key=api_key(),
        temperature=temperature,
    )


_AUTH_HINTS = ("api key not valid", "api_key_invalid", "permission_denied", "unauthenticated")
_FATAL_HINTS = _AUTH_HINTS + ("is not found", "not_found", "no longer available")


def _is_auth_error(exc: Exception) -> bool:
    return any(h in str(exc).lower() for h in _AUTH_HINTS)


def _is_fatal(exc: Exception) -> bool:
    """Errors that retrying the SAME model will never fix (bad key, unknown model, ...)."""
    if isinstance(exc, (MissingKey, UserError)):
        return True
    return any(h in str(exc).lower() for h in _FATAL_HINTS)


def with_retry(func, tries: int = 3, wait: int = 4):
    """Retry on temporary errors (503 overloaded, 429 rate limit)."""
    for attempt in range(1, tries + 1):
        try:
            return func()
        except Exception as exc:
            if _is_fatal(exc) or attempt == tries:
                raise
            log.warning("Attempt %s failed (%s). Retrying...", attempt, str(exc)[:120])
            time.sleep(wait * attempt)


def safe_llm_call(prompt: str, temperature: float = 0.3) -> str:
    """Direct LLM call: primary model first, then the backup model."""
    try:
        return str(with_retry(lambda: make_llm(temperature).call(prompt), tries=3)).strip()
    except Exception as exc:
        if isinstance(exc, (MissingKey, UserError)) or _is_auth_error(exc):
            raise                      # a different model will not fix a bad key
        log.warning("Switching to backup model: %s", str(exc)[:120])
        return str(with_retry(lambda: make_llm(temperature, backup=True).call(prompt), tries=3)).strip()


def run_crew(crew: Crew, inputs: dict | None = None) -> str:
    result = with_retry(lambda: crew.kickoff(inputs=inputs) if inputs else crew.kickoff(), tries=3)
    return str(result.raw).strip()


def friendly_error(exc: Exception) -> tuple[int, str]:
    text = str(exc)
    low = text.lower()
    if "429" in low or "resource_exhausted" in low or "quota" in low or "rate limit" in low:
        return 429, ("The Gemini free-tier rate limit was reached. Please wait about a minute "
                     "and try again.")
    if "api key not valid" in low or "api_key_invalid" in low or "permission_denied" in low:
        return 503, "The Gemini API key was rejected. Check GEMINI_API_KEY in the server settings."
    if "not found" in low and "model" in low:
        return 503, ("The Gemini model name was not found. Set GEMINI_MODEL to a model that "
                     "is available to your key (for example gemini-3.1-flash-lite).")
    if "503" in low or "unavailable" in low or "overloaded" in low:
        return 503, "The Gemini service is busy right now. Please try again in a moment."
    return 500, f"The agents could not finish this run. Details: {text[:400]}"


# ----------------------------------------------------------------------------
# Shared tool: DuckDuckGo search (same as the notebooks)
# ----------------------------------------------------------------------------
@tool("DuckDuckGo Search")
def duckduckgo_search(query: str) -> str:
    """Search the web using DuckDuckGo. Input is a search query string."""
    try:
        results = DDGS().text(query, max_results=5)
        out = [f"Title: {r['title']}\nLink: {r['href']}\nSummary: {r['body']}" for r in results]
        return "\n\n".join(out) if out else "No results found."
    except Exception as e:
        return f"Search failed: {e}"


def new_run_dir(prefix: str) -> str:
    return tempfile.mkdtemp(prefix=prefix + "_", dir=OUT_DIR)


def read_if_exists(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return ""


# ----------------------------------------------------------------------------
# Input helpers
# ----------------------------------------------------------------------------
def parse_input(raw: str) -> tuple[dict, str]:
    """The API takes one text field. Plain text works; JSON text gives named fields."""
    text = raw.strip()
    if text.startswith("{"):
        try:
            value = json.loads(text)
            if isinstance(value, dict):
                return value, text
        except json.JSONDecodeError:
            pass
    return {}, text


def as_text(value) -> str:
    return "" if value is None else str(value).strip()


# ============================================================================
# PROJECT 1 - Blog Post Crew (sequential): Researcher -> Writer -> Editor
# ============================================================================
USAGE_1 = ("**Project 1 - Blog Post Crew**\n\nSend a topic, for example:\n\n"
           '`{"input": "AI in farming"}`')


def run_blog_post(data: dict, text: str) -> str:
    topic = as_text(data.get("topic")) or (text if not data else "")
    if not topic:
        return USAGE_1
    run_dir = new_run_dir("blog")
    llm = make_llm(0.7)

    researcher = Agent(
        role="Blog Researcher",
        goal="Research the given topic and find useful facts, examples and sources",
        backstory=("You are a careful researcher. You use web search to gather "
                   "relevant information and do not invent facts or sources."),
        llm=llm, tools=[duckduckgo_search], verbose=False, allow_delegation=False,
    )
    writer = Agent(
        role="Blog Writer",
        goal="Write an informative blog post of around 600 words",
        backstory=("You turn research notes into interesting, clear and well-organized "
                   "blog posts that general readers can understand."),
        llm=llm, verbose=False, allow_delegation=False,
    )
    editor = Agent(
        role="Blog Editor",
        goal="Check facts, improve tone and polish the blog post",
        backstory=("You are an experienced editor who improves grammar, accuracy, "
                   "tone, clarity and readability before publication."),
        llm=llm, tools=[FileWriterTool()], verbose=False, allow_delegation=False,
    )

    research_task = Task(
        description=("Research the topic '{topic}' using the DuckDuckGo Search tool. "
                     "Find important facts, examples, benefits, challenges and relevant "
                     "source links. Use the search results as evidence and do not invent "
                     "information."),
        expected_output="Research notes containing key facts, examples and source links.",
        agent=researcher,
    )
    writing_task = Task(
        description=("Using the research notes, write a blog post of around 600 words "
                     "about '{topic}'. Include a suitable title, introduction, clear "
                     "headings, main content and conclusion. Keep the language engaging "
                     "and easy to understand. Include relevant source links from the research."),
        expected_output="A complete blog post of around 600 words in Markdown format.",
        agent=writer, context=[research_task],
    )
    editing_task = Task(
        description=("Edit the Writer's blog post. Check factual claims against the "
                     "research, improve tone and clarity, correct grammar, and remove "
                     "unnecessary repetition. Preserve useful source links. "
                     "Then use the FileWriterTool to save the complete final edited "
                     "Markdown content in a file named blog_post.md in the directory '"
                     + run_dir + "'. Provide the complete edited content to the tool. "
                     "Return the final edited blog post."),
        expected_output=("A polished final blog post saved as blog_post.md, with the "
                         "complete edited Markdown content returned."),
        agent=editor, context=[writing_task],
    )
    crew = Crew(agents=[researcher, writer, editor],
                tasks=[research_task, writing_task, editing_task], verbose=False)

    final_blog = run_crew(crew, {"topic": topic})
    saved = read_if_exists(os.path.join(run_dir, "blog_post.md"))
    if len(final_blog) < 300 and saved:      # agent only said "saved it"
        final_blog = saved
    return final_blog


# ============================================================================
# PROJECT 2 - Competitor Analysis Crew (hierarchical, manager_llm)
# ============================================================================
USAGE_2 = ("**Project 2 - Competitor Analysis Crew**\n\nSend 1 to 5 competitor website URLs "
           "(one per line), for example:\n\n"
           '`{"input": "https://www.notion.so\\nhttps://www.asana.com\\nhttps://trello.com"}`')


def _is_public_host(host: str) -> bool:
    """Block localhost / private network addresses (protects the server)."""
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        return False
    for info in infos:
        try:
            if not ipaddress.ip_address(info[4][0]).is_global:
                return False
        except ValueError:
            return False
    return bool(infos)


def clean_url(raw: str) -> str:
    url = raw.strip().strip(",;")
    if not url:
        return ""
    if not re.match(r"^https?://", url, re.I):
        url = "https://" + url
    parsed = urlparse(url)
    if not parsed.hostname:
        return ""
    if "." not in parsed.hostname:
        # "hello" is not a website; "http://localhost" is an explicit attempt to reach this server
        if re.match(r"^https?://", raw.strip(), re.I):
            raise UserError(f"'{raw}' is not a public website.")
        return ""
    if not _is_public_host(parsed.hostname):
        raise UserError(f"'{raw}' could not be reached or is not a public website.")
    return url


def parse_competitors(data: dict, text: str) -> list[str]:
    value = data.get("competitors") or data.get("urls") or data.get("urls_text")
    if isinstance(value, list):
        tokens = [str(v) for v in value]
    else:
        source = str(value) if value else (text if not data else "")
        tokens = []
        for line in source.splitlines():
            line = re.sub(r"^\s*\d+[.)]\s*", "", line)
            tokens += [t for t in re.split(r"[\s,;]+", line) if t]
    urls = []
    for t in tokens:
        u = clean_url(t)
        if u and u not in urls:
            urls.append(u)
    return urls


def run_competitor_analysis(data: dict, text: str) -> str:
    urls = parse_competitors(data, text)
    if not urls:
        return USAGE_2
    if len(urls) > MAX_COMPETITORS:
        raise UserError(f"Please send at most {MAX_COMPETITORS} competitor URLs.")
    competitors = "\n".join(f"{i + 1}. {u}" for i, u in enumerate(urls))
    run_dir = new_run_dir("competitors")

    llm = make_llm(0.3)
    manager_llm = make_llm(0.2)
    scrape_tool = ScrapeWebsiteTool()

    site_scraper = Agent(
        role="Site Scraper",
        goal="Read competitor websites and collect what products and features they offer",
        backstory="You are a careful web researcher who reads websites and reports only what is actually on the page.",
        llm=llm, tools=[scrape_tool], verbose=False, allow_delegation=False, max_iter=5, memory=False,
    )
    pricing_analyst = Agent(
        role="Pricing Analyst",
        goal="Find the plans and prices of each competitor",
        backstory="You are an analyst who reads pricing pages and compares plans, limits and costs.",
        llm=llm, tools=[ScrapeWebsiteTool()], verbose=False, allow_delegation=False, max_iter=5, memory=False,
    )
    news_analyst = Agent(
        role="News Analyst",
        goal="Find the latest news and announcements about each competitor",
        backstory="You are a market researcher who tracks recent launches, funding and updates.",
        llm=llm, tools=[duckduckgo_search], verbose=False, allow_delegation=False, max_iter=5, memory=False,
    )
    strategist = Agent(
        role="Strategist",
        goal="Turn the research into a clear SWOT analysis and save it as report.md",
        backstory="You are a business strategist who writes short, practical competitor reports.",
        llm=llm, tools=[FileWriterTool()], verbose=False, allow_delegation=False, max_iter=5, memory=False,
    )

    scrape_task = Task(
        description=("Visit each of these competitor websites and note their main products, "
                     "key features and target customers:\n{competitors}"),
        expected_output="For each competitor: 3-4 bullet points on products and features.",
        agent=site_scraper,
    )
    pricing_task = Task(
        description=("Find the pricing plans of each of these competitors "
                     "(look for their pricing page):\n{competitors}"),
        expected_output="For each competitor: plan names with prices and key limits. Say 'not found' if unavailable.",
        agent=pricing_analyst,
    )
    news_task = Task(
        description="Search the web for the latest news about each of these competitors:\n{competitors}",
        expected_output="For each competitor: 2-3 recent news points with source links.",
        agent=news_analyst,
    )
    report_task = Task(
        description=("Using the research on features, pricing and news, build a SWOT analysis "
                     "for each competitor. Then save the final report as 'report.md' in the "
                     "directory '" + run_dir + "' using the file writer tool. "
                     "Return the complete report."),
        expected_output="A markdown report with a SWOT table per competitor, saved as report.md.",
        agent=strategist, context=[scrape_task, pricing_task, news_task],
    )

    crew = Crew(
        agents=[site_scraper, pricing_analyst, news_analyst, strategist],
        tasks=[scrape_task, pricing_task, news_task, report_task],
        process=Process.hierarchical,
        manager_llm=manager_llm,
        verbose=False,
        max_rpm=10,   # keeps you inside the Gemini free-tier limit
    )
    report = run_crew(crew, {"competitors": competitors})
    saved = read_if_exists(os.path.join(run_dir, "report.md"))
    if len(report) < 300 and saved:
        report = saved
    return report


# ============================================================================
# PROJECT 6 - Resume Screening Flow (router: score >= 7 -> shortlist)
# ============================================================================
USAGE_6 = ("**Project 6 - Resume Screening Flow**\n\nSend JSON text with a job description and "
           "a resume:\n\n"
           '`{"input": "{\\"job_description\\": \\"Python developer with FastAPI\\", '
           '\\"resume_text\\": \\"Jane Doe ... 3 years of Python ...\\"}"}`\n\n'
           "Or plain text using the labels `JOB DESCRIPTION:` and `RESUME:`.")


class ResumeState(BaseModel):
    candidate_name: str = ""
    job_description: str = ""
    resume_text: str = ""
    resume_pdf_b64: str = ""
    score: int = 0
    decision: str = ""
    summary: str = ""
    rejection_email: str = ""
    saved: str = ""


class ResumeScreeningFlow(Flow[ResumeState]):

    # 1. Reads the resume (pasted text, or a PDF sent as base64)
    @start()
    def load_resumes(self):
        text = self.state.resume_text
        if self.state.resume_pdf_b64:
            try:
                reader = PdfReader(io.BytesIO(base64.b64decode(self.state.resume_pdf_b64)))
                text = "\n".join(page.extract_text() or "" for page in reader.pages)
            except Exception as exc:
                raise UserError(f"Could not read the PDF for {self.state.candidate_name}: {exc}")
        text = text.strip()
        if not text:
            raise UserError(f"No readable text found in the resume for {self.state.candidate_name} "
                            "(scanned image PDFs are not supported).")
        self.state.resume_text = text[:MAX_RESUME_CHARS]
        return "Resume loaded"

    # 2. Direct LLM call, score 0 to 10
    @listen(load_resumes)
    def score_resume(self, _):
        prompt = f"""
        You are a recruiter. Score this resume against the job description
        from 0 to 10 (10 = perfect match). Judge only job-related skills and
        experience, never personal characteristics.

        Job Description:
        {self.state.job_description}

        Resume:
        {self.state.resume_text}

        Return ONLY the integer score, nothing else.
        """
        reply = safe_llm_call(prompt)
        match = re.search(r"\d+", reply)
        self.state.score = min(int(match.group()), 10) if match else 0
        return self.state.score

    # 3. Router: score 7 or more?
    @router(score_resume)
    def check_score(self, score):
        if score >= 7:
            self.state.decision = "shortlist"
            return "shortlist"
        self.state.decision = "reject"
        return "reject"

    # 4a. Shortlist -> Summary Crew (strengths and gaps)
    @listen("shortlist")
    def summary_crew(self):
        analyst = Agent(
            role="Resume Analyst",
            goal="Summarise a candidate's strengths and gaps for the job",
            backstory="You are an experienced recruiter who writes short, honest candidate summaries.",
            llm=make_llm(0.3), verbose=False, allow_delegation=False, max_iter=3, memory=False,
        )
        task = Task(
            description=f"""
            Job Description:
            {self.state.job_description}

            Resume:
            {self.state.resume_text}

            Write the candidate's key strengths and gaps for this job.
            """,
            expected_output="2-3 bullet points for Strengths and 2-3 bullet points for Gaps.",
            agent=analyst,
        )
        self.state.summary = run_crew(Crew(agents=[analyst], tasks=[task], verbose=False))
        return self.state.summary

    # 4b. Reject -> polite email
    @listen("reject")
    def draft_rejection(self):
        prompt = f"""
        Write a short, polite and encouraging rejection email (max 100 words)
        to a candidate named {self.state.candidate_name} for this role.
        Do not mention their score.

        Role: {self.state.job_description}
        """
        self.state.rejection_email = safe_llm_call(prompt)
        return self.state.rejection_email

    # 5. One label wins -> or_ -> save to results.csv
    @listen(or_(summary_crew, draft_rejection))
    def save_results(self, _):
        path = os.path.join(OUT_DIR, "results.csv")
        with CSV_LOCK:
            exists = os.path.exists(path)
            with open(path, "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                if not exists:
                    writer.writerow(["candidate", "score", "decision", "summary", "rejection_email"])
                writer.writerow([self.state.candidate_name, self.state.score, self.state.decision,
                                 self.state.summary, self.state.rejection_email])
        self.state.saved = "results.csv"
        return f"Saved {self.state.candidate_name} -> {self.state.decision} (score {self.state.score})"


def _resume_items(data: dict, text: str) -> tuple[str, list[dict]]:
    """Return (job_description, [resume dicts]) from JSON fields or labelled plain text."""
    job = as_text(data.get("job_description") or data.get("job"))
    items = []
    if isinstance(data.get("resumes"), list):
        for i, r in enumerate(data["resumes"], 1):
            if isinstance(r, dict):
                items.append({"name": as_text(r.get("candidate_name") or r.get("name")) or f"Candidate {i}",
                              "text": as_text(r.get("resume_text") or r.get("text")),
                              "pdf": as_text(r.get("resume_pdf_base64") or r.get("pdf_base64"))})
    elif data.get("resume_text") or data.get("resume_pdf_base64"):
        items.append({"name": as_text(data.get("candidate_name")) or "Candidate",
                      "text": as_text(data.get("resume_text")),
                      "pdf": as_text(data.get("resume_pdf_base64"))})
    elif not data:
        m = re.search(r"(?is)job\s*description\s*[:\-]\s*(.*?)\s*resume\s*[:\-]\s*(.+)$", text)
        if m:
            job = m.group(1).strip()
            items.append({"name": "Candidate", "text": m.group(2).strip(), "pdf": ""})
    return job, items


def run_resume_screening(data: dict, text: str) -> str:
    job, items = _resume_items(data, text)
    if not job or not items:
        return USAGE_6
    if len(items) > MAX_RESUMES:
        raise UserError(f"Please send at most {MAX_RESUMES} resumes at a time.")

    rows, details = [], []
    for n, item in enumerate(items):
        if n:
            time.sleep(3)    # small gap between resumes to avoid overload
        try:
            flow = ResumeScreeningFlow()
            flow.kickoff(inputs={"candidate_name": item["name"], "job_description": job,
                                 "resume_text": item["text"], "resume_pdf_b64": item["pdf"]})
            s = flow.state
            label = "Shortlist" if s.decision == "shortlist" else "Reject"
            rows.append(f"| {s.candidate_name} | {s.score}/10 | {label} |")
            if s.decision == "shortlist":
                details.append(f"### {s.candidate_name} - {s.score}/10 - Shortlisted\n\n{s.summary}")
            else:
                details.append(f"### {s.candidate_name} - {s.score}/10 - Not shortlisted\n\n"
                               f"**Draft rejection email**\n\n{s.rejection_email}")
        except (MissingKey, HTTPException):
            raise
        except Exception as exc:
            if _is_fatal(exc) and not isinstance(exc, UserError):
                raise
            msg = str(exc) if isinstance(exc, UserError) else friendly_error(exc)[1]
            rows.append(f"| {item['name']} | - | Failed |")
            details.append(f"### {item['name']} - could not be processed\n\n{msg}")

    return ("## Resume screening results\n\n"
            "| Candidate | Match score | Decision |\n|---|---|---|\n" + "\n".join(rows) +
            "\n\n" + "\n\n".join(details) +
            "\n\n_Router rule: score 7 or more is shortlisted, below 7 gets a polite rejection email. "
            "Results are also appended to results.csv on the server. "
            "AI suggestions only - a human should make the final hiring decision._")


# ============================================================================
# PROJECT 7 - Bug Triage Flow (router: bug / feature / question)
# ============================================================================
USAGE_7 = ("**Project 7 - Bug Triage Flow**\n\nSend an issue title and body, for example:\n\n"
           '`{"input": "{\\"title\\": \\"Export crashes\\", \\"body\\": \\"The app closes when I '
           'export to CSV.\\"}"}`\n\nOr plain text: first line = title, the rest = body.')

PRODUCT_DOCS = """
TaskMate App Documentation
- Reset password: Go to Settings > Account > Reset Password. A link is sent to your email.
- Export tasks: Open any project, click the three dots, choose Export, then CSV or PDF.
- Free plan: up to 3 projects and 50 tasks. Pro plan ($5/month): unlimited projects and tasks.
- Dark mode: Settings > Appearance > Dark.
- Supported platforms: Web, Android and iOS.
- Data is backed up automatically every 24 hours.
"""


class IssueState(BaseModel):
    title: str = ""
    body: str = ""
    issue_type: str = ""
    reply: str = ""


class BugTriageFlow(Flow[IssueState]):

    # 1. Reads the issue (title and body)
    @start()
    def read_issue(self):
        self.state.title = self.state.title.strip()
        self.state.body = self.state.body.strip()
        return "Issue read"

    # 2. Direct LLM call: bug, feature or question
    @listen(read_issue)
    def classify_issue(self, _):
        prompt = f"""
        Classify this issue from a software tracker into exactly one label:
        bug, feature, or question.

        - bug: something is broken or not working as expected
        - feature: a request for new functionality or an improvement
        - question: the user asks how to do something or wants information

        Title: {self.state.title}
        Body: {self.state.body}

        Return ONLY one word: bug, feature or question.
        """
        reply = safe_llm_call(prompt).lower()
        if "bug" in reply:
            label = "bug"
        elif "feature" in reply:
            label = "feature"
        else:
            label = "question"
        self.state.issue_type = label
        return label

    # 3. Router: bug, feature, question
    @router(classify_issue)
    def route_type(self, label):
        return label

    def _crew_reply(self, role, goal, backstory, description, expected):
        agent = Agent(role=role, goal=goal, backstory=backstory, llm=make_llm(0.3),
                      verbose=False, allow_delegation=False, max_iter=3, memory=False)
        task = Task(description=description, expected_output=expected, agent=agent)
        self.state.reply = run_crew(Crew(agents=[agent], tasks=[task], verbose=False))
        return self.state.reply

    # 4a. Bug Crew: severity and steps
    @listen("bug")
    def bug_crew(self):
        return self._crew_reply(
            "Bug Triage Engineer",
            "Assess how serious a bug is and list clear steps to reproduce it",
            "You are a senior QA engineer who triages bug reports quickly and clearly.",
            f"""
            Bug report:
            Title: {self.state.title}
            Body: {self.state.body}

            Decide the severity (Critical, High, Medium or Low) with a one-line reason,
            and write the steps to reproduce the bug.
            """,
            "Severity: <level> - <reason>\nSteps to reproduce:\n1. ...\n2. ...\n3. ...",
        )

    # 4b. Feature Crew: draft a user story
    @listen("feature")
    def feature_crew(self):
        return self._crew_reply(
            "Product Analyst",
            "Turn a feature request into a clear user story",
            "You are a product analyst who writes short, clear user stories.",
            f"""
            Feature request:
            Title: {self.state.title}
            Body: {self.state.body}

            Write a user story in the format "As a <user>, I want <goal>, so that <benefit>"
            and add 3 acceptance criteria.
            """,
            "User story: As a ..., I want ..., so that ...\nAcceptance criteria:\n- ...\n- ...\n- ...",
        )

    # 4c. Answer Crew: reply from the docs
    @listen("question")
    def answer_crew(self):
        return self._crew_reply(
            "Support Agent",
            "Answer the user's question using only the product documentation",
            "You are a friendly support agent who answers only from the docs and never makes things up.",
            f"""
            Documentation:
            {PRODUCT_DOCS}

            User question:
            Title: {self.state.title}
            Body: {self.state.body}

            Answer using only the documentation. If the answer is not in the docs,
            say you are not sure and that the team will follow up.
            """,
            "A short, friendly reply of 2-4 sentences.",
        )

    # 5. One label wins -> or_ -> post label and comment (logged to triage_log.csv)
    @listen(or_(bug_crew, feature_crew, answer_crew))
    def post_reply(self, _):
        path = os.path.join(OUT_DIR, "triage_log.csv")
        with CSV_LOCK:
            exists = os.path.exists(path)
            with open(path, "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                if not exists:
                    writer.writerow(["title", "label", "comment"])
                writer.writerow([self.state.title, self.state.issue_type, self.state.reply])
        return f"Posted label '{self.state.issue_type}'"


def run_bug_triage(data: dict, text: str) -> str:
    title = as_text(data.get("title"))
    body = as_text(data.get("body"))
    if not data and text:
        lines = text.splitlines()
        title = lines[0].strip()
        body = "\n".join(lines[1:]).strip()
    if not title:
        return USAGE_7
    body = body or title
    flow = BugTriageFlow()
    flow.kickoff(inputs={"title": title, "body": body})
    s = flow.state
    return (f"## Bug triage result\n\n**Issue:** {s.title}\n\n"
            f"**Label:** `{s.issue_type.upper()}`\n\n**Comment**\n\n{s.reply}")


# ============================================================================
# PROJECT 10 - Approval Report Flow (human feedback)
#
# The Colab notebook paused on input(). A web server cannot wait on a keyboard,
# so the "human review" step becomes the gap between two requests:
#   request 1 (topic + audience)          -> research, write, return DRAFT
#   request 2 (+ draft + feedback)        -> check_decision: approve or revise
# The loop back to review is simply the next request. Nothing is stored on the
# server; the page sends the draft back each time.
# ============================================================================
USAGE_10 = ("**Project 10 - Approval Report Flow**\n\nStep 1 - ask for a draft:\n\n"
            '`{"input": "{\\"topic\\": \\"AI in farming\\", \\"audience\\": \\"college students\\"}"}`\n\n'
            'Step 2 - review it: send the same topic and audience plus `"draft"` (the text you got '
            'back) and `"feedback"` (what to change, or `approve`).')

REVIEW_MARKER = "\n\n---\n**Human review needed.**"
APPROVE_PHRASES = {
    "approve", "approved", "i approve", "approve it", "yes", "ok", "okay", "looks good",
    "looks good to me", "lgtm", "publish", "publish it", "good", "all good", "fine",
}


def is_approval(feedback: str) -> bool:
    cleaned = re.sub(r"[^a-z ]", "", feedback.lower()).strip()
    return cleaned == "" or cleaned in APPROVE_PHRASES


class ReportState(BaseModel):
    topic: str = ""
    audience: str = ""
    research_notes: str = ""
    draft: str = ""
    feedback: str = ""
    revisions: int = 0
    published: bool = False


class ApprovalDraftFlow(Flow[ReportState]):
    """Request 1: collect_topic -> Research Crew -> Writing Crew -> review_draft."""

    @start()
    def collect_topic(self):
        self.state.topic = self.state.topic.strip()
        self.state.audience = self.state.audience.strip() or "general readers"
        return "Topic collected"

    # Research Crew: 3 agents, sources
    @listen(collect_topic)
    def research(self, _):
        llm = make_llm(0.3)
        researcher = Agent(
            role="Web Researcher", goal="Find recent, relevant information on the topic",
            backstory="You search the web and collect useful facts and links.",
            llm=llm, tools=[duckduckgo_search], verbose=False,
            allow_delegation=False, max_iter=5, memory=False,
        )
        fact_checker = Agent(
            role="Fact Checker", goal="Keep only claims that are supported by the research",
            backstory="You remove weak or unsupported claims and keep reliable ones.",
            llm=llm, verbose=False, allow_delegation=False, max_iter=3, memory=False,
        )
        curator = Agent(
            role="Source Curator", goal="List the sources behind the verified facts",
            backstory="You organise facts together with their source links.",
            llm=llm, verbose=False, allow_delegation=False, max_iter=3, memory=False,
        )
        t1 = Task(
            description=(f"Research the topic '{self.state.topic}' for this audience: "
                         f"{self.state.audience}. Search the web and collect key facts "
                         "with their source links."),
            expected_output="8-10 key facts, each with a source link.", agent=researcher,
        )
        t2 = Task(
            description="Check the facts from the research. Keep only the reliable ones and remove weak claims.",
            expected_output="A cleaned list of verified facts.", agent=fact_checker, context=[t1],
        )
        t3 = Task(
            description="Create the final research notes: the verified facts, then a 'Sources' list of links.",
            expected_output="Research notes with a Sources section.", agent=curator, context=[t1, t2],
        )
        crew = Crew(agents=[researcher, fact_checker, curator], tasks=[t1, t2, t3], verbose=False)
        self.state.research_notes = run_crew(crew)
        return self.state.research_notes

    # Writing Crew: drafts the report
    @listen(research)
    def writing_crew(self, _):
        writer = Agent(
            role="Report Writer", goal="Write a clear report from research notes",
            backstory="You write well-structured reports for a specific audience.",
            llm=make_llm(0.3), verbose=False, allow_delegation=False, max_iter=3, memory=False,
        )
        task = Task(
            description=f"""
            Write a report on '{self.state.topic}' for this audience: {self.state.audience}.
            Use ONLY these research notes:

            {self.state.research_notes}

            Structure: Title, Introduction, 3 main sections, Conclusion, Sources.
            """,
            expected_output="A complete report in markdown.", agent=writer,
        )
        self.state.draft = run_crew(Crew(agents=[writer], tasks=[task], verbose=False))
        return self.state.draft

    # review_draft: the human step (here: the end of this request)
    @listen(writing_crew)
    def review_draft(self, _):
        return self.state.draft


class ApprovalReviewFlow(Flow[ReportState]):
    """Request 2: check_decision -> approved (publish) or revise (Revision Crew)."""

    @start()
    def receive_feedback(self):
        self.state.feedback = self.state.feedback.strip()
        return self.state.feedback

    # router check_decision: approved or revise
    @router(receive_feedback)
    def check_decision(self, feedback):
        if is_approval(feedback):
            return "approved"
        if self.state.revisions >= MAX_REVISIONS:
            return "approved"    # same rule as the notebook: publish after 5 revisions
        return "revise"

    # Revision Crew, then back to review
    @listen("revise")
    def revision_crew(self):
        editor = Agent(
            role="Report Editor", goal="Revise a report exactly as the reviewer asks",
            backstory="You edit reports carefully and follow reviewer feedback.",
            llm=make_llm(0.3), verbose=False, allow_delegation=False, max_iter=3, memory=False,
        )
        task = Task(
            description=f"""
            Here is the current report:

            {self.state.draft}

            The reviewer's feedback:
            {self.state.feedback}

            Revise the report to apply the feedback. Keep everything else the same.
            """,
            expected_output="The full revised report in markdown.", agent=editor,
        )
        self.state.draft = run_crew(Crew(agents=[editor], tasks=[task], verbose=False))
        self.state.revisions += 1
        return self.state.draft

    # publish_report: saves final.md
    @listen("approved")
    def publish_report(self):
        run_dir = new_run_dir("report")
        with open(os.path.join(run_dir, "final.md"), "w", encoding="utf-8") as f:
            f.write(self.state.draft)
        self.state.published = True
        return "Published"


def run_approval_report(data: dict, text: str) -> str:
    topic = as_text(data.get("topic")) or (text if not data else "")
    audience = as_text(data.get("audience"))
    draft = as_text(data.get("draft"))
    if not topic:
        return USAGE_10

    # Request 2: a draft came back with the reviewer's feedback
    if draft:
        try:
            revisions = int(data.get("revisions") or 0)
        except (TypeError, ValueError):
            revisions = 0
        flow = ApprovalReviewFlow()
        flow.kickoff(inputs={"topic": topic, "audience": audience, "draft": draft,
                             "feedback": as_text(data.get("feedback")), "revisions": revisions})
        s = flow.state
        if s.published:
            note = ("" if s.revisions < MAX_REVISIONS or is_approval(s.feedback) else
                    f"\n\n_Reached {MAX_REVISIONS} revisions, so the latest version was published._")
            return (f"{s.draft}\n\n---\n**Published after {s.revisions} revision(s).** "
                    f"Saved as final.md on the server.{note}")
        return (f"{s.draft}{REVIEW_MARKER} Revision {s.revisions} of {MAX_REVISIONS} applied. "
                "Reply with more changes, or type `approve` to publish.")

    # Request 1: no draft yet -> research and write one
    flow = ApprovalDraftFlow()
    flow.kickoff(inputs={"topic": topic, "audience": audience})
    return (f"{flow.state.draft}{REVIEW_MARKER} Reply with what you want changed, "
            "or type `approve` to publish.")


# ============================================================================
# FastAPI app
# ============================================================================
app = FastAPI(
    title="CrewAI Multi-Agent Projects",
    description="Five CrewAI projects behind one API. POST {\"input\": \"...\"} -> {\"output\": \"...\"}.",
    version="1.0.0",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=False,
                   allow_methods=["*"], allow_headers=["*"])


class Query(BaseModel):
    input: str = Field(..., min_length=1, max_length=8_000_000,
                       description="Text input for the project")


def execute(fn, query: Query) -> dict:
    """Run one project: parse input, limit concurrency, turn failures into clear messages."""
    data, text = parse_input(query.input)
    if not RUN_SLOTS.acquire(timeout=QUEUE_WAIT_SECONDS):
        raise HTTPException(status_code=429,
                            detail="The server is busy with other runs. Please try again in a minute.")
    try:
        return {"output": fn(data, text)}
    except HTTPException:
        raise
    except UserError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except MissingKey as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        log.exception("Project run failed")
        code, message = friendly_error(exc)
        raise HTTPException(status_code=code, detail=message)
    finally:
        RUN_SLOTS.release()


@app.post("/agent1")
def agent1(query: Query):
    """Project 1 - Blog Post Crew."""
    return execute(run_blog_post, query)


@app.post("/agent2")
def agent2(query: Query):
    """Project 2 - Competitor Analysis Crew."""
    return execute(run_competitor_analysis, query)


@app.post("/agent6")
def agent6(query: Query):
    """Project 6 - Resume Screening Flow."""
    return execute(run_resume_screening, query)


@app.post("/agent7")
def agent7(query: Query):
    """Project 7 - Bug Triage Flow."""
    return execute(run_bug_triage, query)


@app.post("/agent10")
def agent10(query: Query):
    """Project 10 - Approval Report Flow."""
    return execute(run_approval_report, query)


@app.get("/health")
def health():
    return {"status": "ok", "gemini_key_configured": bool(
        (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()),
        "model": PRIMARY_MODEL.replace("gemini/", "")}


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def dashboard():
    return DASHBOARD_HTML


# ----------------------------------------------------------------------------
# Demo dashboard (served at "/")
# ----------------------------------------------------------------------------
DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CrewAI Multi-Agent Projects</title>
<style>
:root{--bg:#f6f7fb;--card:#fff;--text:#1b2233;--muted:#667085;--line:#e3e6ef;--accent:#4f46e5;--accent-soft:#eef0ff;--ok:#059669;--warn:#b45309;--err:#b42318;--code:#f1f3f9}
@media (prefers-color-scheme:dark){:root{--bg:#0f1220;--card:#181c2e;--text:#e8ebf5;--muted:#9aa3bd;--line:#2a3050;--accent:#8b87ff;--accent-soft:#232850;--ok:#34d399;--warn:#fbbf24;--err:#f87171;--code:#222744}}
*{box-sizing:border-box}
body{margin:0;font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;background:var(--bg);color:var(--text);line-height:1.55}
header{padding:28px 20px 8px;max-width:1100px;margin:0 auto}
h1{margin:0 0 4px;font-size:1.7rem}
.sub{color:var(--muted);margin:0}
.badges{display:flex;gap:8px;flex-wrap:wrap;margin-top:12px}
.badge{font-size:.78rem;padding:3px 10px;border-radius:999px;border:1px solid var(--line);background:var(--card);color:var(--muted)}
.badge.ok{color:var(--ok);border-color:var(--ok)}.badge.bad{color:var(--err);border-color:var(--err)}
.layout{max-width:1100px;margin:16px auto 60px;padding:0 20px;display:grid;grid-template-columns:260px 1fr;gap:18px}
@media(max-width:800px){.layout{grid-template-columns:1fr}}
nav{display:flex;flex-direction:column;gap:8px}
@media(max-width:800px){nav{flex-direction:row;overflow-x:auto;padding-bottom:4px}nav button{min-width:190px}}
nav button{text-align:left;background:var(--card);border:1px solid var(--line);border-radius:12px;padding:10px 12px;cursor:pointer;color:var(--text);font:inherit}
nav button.active{border-color:var(--accent);background:var(--accent-soft)}
nav .n{font-weight:700;color:var(--accent);margin-right:6px}
nav small{display:block;color:var(--muted)}
.panel{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:20px 22px}
.panel h2{margin:0 0 4px;font-size:1.3rem}
.pattern{display:inline-block;font-size:.75rem;padding:2px 9px;border-radius:999px;background:var(--accent-soft);color:var(--accent);font-weight:600}
.route{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:.82rem;color:var(--muted);margin-left:8px}
.problem{color:var(--muted);margin:10px 0}
.steps{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin:10px 0 16px}
.steps span{font-size:.78rem;background:var(--code);border-radius:8px;padding:3px 9px}
.steps i{color:var(--muted);font-style:normal}
label{display:block;font-weight:600;font-size:.88rem;margin:12px 0 4px}
input[type=text],textarea{width:100%;font:inherit;padding:9px 11px;border-radius:9px;border:1px solid var(--line);background:var(--bg);color:var(--text)}
textarea{min-height:96px;resize:vertical}
.hint{font-size:.78rem;color:var(--muted);margin-top:3px}
.row{display:flex;gap:10px;flex-wrap:wrap;margin-top:16px;align-items:center}
button.btn{font:inherit;font-weight:600;border-radius:9px;padding:9px 16px;cursor:pointer;border:1px solid var(--accent);background:var(--accent);color:#fff}
button.btn.ghost{background:transparent;color:var(--accent)}
button.btn:disabled{opacity:.55;cursor:not-allowed}
.status{margin-top:14px;font-size:.9rem;color:var(--muted)}
.spin{display:inline-block;width:14px;height:14px;border:2px solid var(--line);border-top-color:var(--accent);border-radius:50%;animation:s 1s linear infinite;vertical-align:-2px;margin-right:6px}
@keyframes s{to{transform:rotate(360deg)}}
.error{margin-top:14px;padding:10px 12px;border-radius:9px;border:1px solid var(--err);color:var(--err);background:transparent}
.out{margin-top:16px;border:1px solid var(--line);border-radius:12px;padding:6px 18px 14px;background:var(--bg);overflow-x:auto}
.out h1,.out h2,.out h3,.out h4{margin:1em 0 .4em}
.out table{border-collapse:collapse;margin:10px 0;font-size:.9rem}
.out th,.out td{border:1px solid var(--line);padding:5px 9px;text-align:left;vertical-align:top}
.out code{background:var(--code);padding:1px 5px;border-radius:5px;font-size:.88em}
.out pre{background:var(--code);padding:10px;border-radius:8px;overflow-x:auto}
.out blockquote{border-left:3px solid var(--line);margin:8px 0;padding:2px 12px;color:var(--muted)}
.out a{color:var(--accent)}
.review{margin-top:14px;border:1px dashed var(--warn);border-radius:12px;padding:12px 16px}
.review b{color:var(--warn)}
details{margin-top:14px;font-size:.85rem}
details pre{background:var(--code);padding:10px;border-radius:8px;overflow-x:auto;white-space:pre-wrap;word-break:break-word}
footer{max-width:1100px;margin:0 auto 40px;padding:0 20px;color:var(--muted);font-size:.82rem}
footer a{color:var(--accent)}
.mini{font-size:.8rem;padding:4px 10px}
</style>
</head>
<body>
<header>
  <h1>CrewAI Multi-Agent Projects</h1>
  <p class="sub">Pick a project, type an input, and watch the agents produce the output. Five projects, one backend.</p>
  <div class="badges"><span class="badge" id="b-api">checking API...</span><span class="badge" id="b-model"></span><span class="badge">Powered by Google Gemini + CrewAI</span></div>
</header>
<div class="layout">
  <nav id="nav"></nav>
  <main class="panel" id="panel"></main>
</div>
<footer>
  Runs can take 30 to 120 seconds because several AI agents work one after another. The first request after a quiet period may also be slower while the free server wakes up.
  API docs: <a href="/docs">/docs</a> &middot; Health: <a href="/health">/health</a>
</footer>

<script>
"use strict";
var PROJECTS = [
  {id:1, route:"/agent1", title:"Blog Post Crew", pattern:"Sequential Crew",
   problem:"Writing a well-researched blog post takes hours of searching, drafting and editing.",
   steps:["topic","Researcher (web search)","Writer (600 words)","Editor","blog_post.md"], file:"blog_post.md"},
  {id:2, route:"/agent2", title:"Competitor Analysis Crew", pattern:"Hierarchical Crew",
   problem:"Tracking what competitors ship, charge and say takes hours of manual browsing.",
   steps:["competitor URLs","Manager agent","Site Scraper + Pricing Analyst + News Analyst","Strategist (SWOT)","report.md"], file:"report.md"},
  {id:6, route:"/agent6", title:"Resume Screening Flow", pattern:"Router Flow",
   problem:"One job post brings hundreds of resumes, and reading each one takes days.",
   steps:["load_resumes","score_resume (0-10)","router: 7 or more?","Summary Crew / rejection email","results.csv"], file:"results.md"},
  {id:7, route:"/agent7", title:"Bug Triage Flow", pattern:"Router + Crews",
   problem:"Issues pile up unlabelled, so urgent bugs sit next to feature requests.",
   steps:["read_issue","classify_issue","router: bug / feature / question","Bug / Feature / Answer Crew","post_reply"], file:"triage.md"},
  {id:10, route:"/agent10", title:"Approval Report Flow", pattern:"Human Feedback Flow",
   problem:"Auto-generated reports are risky to publish unchecked, but reviewing by hand is slow.",
   steps:["topic + audience","Research Crew (3 agents)","Writing Crew","human review","router: approved / revise","final.md"], file:"final.md"}
];

var SAMPLE_JOB = "Junior Python developer. Required: Python, FastAPI or Flask, SQL, Git. Nice to have: Docker, cloud basics.";
var SAMPLE_RESUME = "Asha Rao\nB.Tech Information Technology, 2025\nProjects: built a REST API with FastAPI and PostgreSQL for a library system; deployed with Docker on Render.\nSkills: Python, FastAPI, SQL, Git, Docker, HTML/CSS.\nInternship: 3 months as a backend intern, wrote unit tests and fixed API bugs.";
var SAMPLE_RESUME_WEAK = "Ravi Kumar\nB.Com graduate\nExperience: 2 years in retail sales and customer service.\nSkills: MS Excel, communication, inventory handling.";

var state = {active:1, running:false, p10:{topic:"", audience:"", draft:"", revisions:0, done:false}, last:{}};
var $ = function(id){return document.getElementById(id);};

function esc(s){return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");}

/* ---------- tiny, safe markdown renderer (escapes HTML first) ---------- */
function inline(s){
  s = esc(s);
  s = s.replace(/`([^`]+)`/g,"<code>$1</code>");
  s = s.replace(/\*\*([^*]+)\*\*/g,"<strong>$1</strong>");
  s = s.replace(/(^|[^*\w])_([^_]+)_(?=[^*\w]|$)/g,"$1<em>$2</em>");
  s = s.replace(/(^|[^*])\*([^*\s][^*]*)\*/g,"$1<em>$2</em>");
  s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,'<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
  s = s.replace(/(^|[\s(])(https?:\/\/[^\s<)]+)/g,'$1<a href="$2" target="_blank" rel="noopener noreferrer">$2</a>');
  return s;
}
function mdToHtml(md){
  var lines = String(md).replace(/\r\n/g,"\n").split("\n"), out = [], i = 0;
  function isRow(l){return /^\s*\|.*\|\s*$/.test(l);}
  while(i < lines.length){
    var l = lines[i], m;
    if(/^\s*```/.test(l)){
      var buf = []; i++;
      while(i < lines.length && !/^\s*```/.test(lines[i])){buf.push(lines[i]); i++;}
      i++; out.push("<pre><code>" + esc(buf.join("\n")) + "</code></pre>"); continue;
    }
    if((m = l.match(/^(#{1,6})\s+(.*)$/))){out.push("<h"+m[1].length+">"+inline(m[2])+"</h"+m[1].length+">"); i++; continue;}
    if(/^\s*(---+|\*\*\*+)\s*$/.test(l)){out.push("<hr>"); i++; continue;}
    if(isRow(l) && i+1 < lines.length && /^\s*\|[\s:|-]+\|\s*$/.test(lines[i+1])){
      var cells = function(r){return r.trim().replace(/^\||\|$/g,"").split("|").map(function(c){return c.trim();});};
      var h = cells(l), t = "<table><thead><tr>" + h.map(function(c){return "<th>"+inline(c)+"</th>";}).join("") + "</tr></thead><tbody>";
      i += 2;
      while(i < lines.length && isRow(lines[i])){t += "<tr>" + cells(lines[i]).map(function(c){return "<td>"+inline(c)+"</td>";}).join("") + "</tr>"; i++;}
      out.push(t + "</tbody></table>"); continue;
    }
    if(/^\s*>\s?/.test(l)){
      var q = [];
      while(i < lines.length && /^\s*>\s?/.test(lines[i])){q.push(lines[i].replace(/^\s*>\s?/,"")); i++;}
      out.push("<blockquote>" + inline(q.join(" ")) + "</blockquote>"); continue;
    }
    if(/^\s*[-*\u2022]\s+/.test(l)){
      var u = [];
      while(i < lines.length && /^\s*[-*\u2022]\s+/.test(lines[i])){u.push("<li>"+inline(lines[i].replace(/^\s*[-*\u2022]\s+/,""))+"</li>"); i++;}
      out.push("<ul>"+u.join("")+"</ul>"); continue;
    }
    if(/^\s*\d+[.)]\s+/.test(l)){
      var o = [];
      while(i < lines.length && /^\s*\d+[.)]\s+/.test(lines[i])){o.push("<li>"+inline(lines[i].replace(/^\s*\d+[.)]\s+/,""))+"</li>"); i++;}
      out.push("<ol>"+o.join("")+"</ol>"); continue;
    }
    if(/^\s*$/.test(l)){i++; continue;}
    var p = [];
    while(i < lines.length && !/^\s*$/.test(lines[i]) && !/^(#{1,6}\s|\s*```|\s*[-*\u2022]\s+|\s*\d+[.)]\s+|\s*>|\s*---+\s*$)/.test(lines[i]) && !isRow(lines[i])){p.push(lines[i]); i++;}
    if(!p.length){p.push(lines[i]); i++;}
    out.push("<p>" + inline(p.join(" ")) + "</p>");
  }
  return out.join("\n");
}

/* ---------- navigation ---------- */
function renderNav(){
  $("nav").innerHTML = PROJECTS.map(function(p){
    return '<button data-id="'+p.id+'" class="'+(p.id===state.active?"active":"")+'"><span class="n">'+String(p.id).padStart(2,"0")+'</span><b>'+p.title+'</b><small>'+p.pattern+'</small></button>';
  }).join("");
  Array.prototype.forEach.call($("nav").querySelectorAll("button"), function(b){
    b.onclick = function(){ if(state.running) return; state.active = +b.getAttribute("data-id"); renderNav(); renderPanel(); };
  });
}

/* ---------- forms ---------- */
function formHtml(p){
  if(p.id === 1) return '<label for="f-topic">Blog topic</label><input type="text" id="f-topic" placeholder="e.g. AI in farming">';
  if(p.id === 2) return '<label for="f-urls">Competitor websites (1 to 5, one per line)</label><textarea id="f-urls" placeholder="https://www.notion.so&#10;https://www.asana.com&#10;https://trello.com"></textarea><div class="hint">Only public websites. Three URLs is a good demo size.</div>';
  if(p.id === 6) return '<label for="f-job">Job role and required skills</label><textarea id="f-job"></textarea>'+
    '<label for="f-name">Candidate name (for pasted text)</label><input type="text" id="f-name" placeholder="e.g. Asha Rao">'+
    '<label for="f-resume">Paste a resume</label><textarea id="f-resume" style="min-height:130px"></textarea>'+
    '<label for="f-files">...or upload resume files (PDF or TXT, up to 5, 4 MB each)</label><input type="file" id="f-files" multiple accept=".pdf,.txt,application/pdf,text/plain">';
  if(p.id === 7) return '<label for="f-title">Issue title</label><input type="text" id="f-title" placeholder="e.g. Export button crashes the app">'+
    '<label for="f-body">Issue body</label><textarea id="f-body"></textarea>'+
    '<div class="row"><span class="hint">Try an example:</span><button class="btn ghost mini" data-ex="bug">Bug</button><button class="btn ghost mini" data-ex="feature">Feature request</button><button class="btn ghost mini" data-ex="question">Question</button></div>';
  if(p.id === 10) return '<label for="f-topic">Report topic</label><input type="text" id="f-topic" placeholder="e.g. Renewable energy in India">'+
    '<label for="f-aud">Target audience</label><input type="text" id="f-aud" placeholder="e.g. college students">';
  return "";
}
function fillExample(p, which){
  var set = function(id,v){var e=$(id); if(e) e.value=v;};
  if(p.id===1) set("f-topic","AI in farming");
  if(p.id===2) set("f-urls","https://www.notion.so\nhttps://www.asana.com\nhttps://trello.com");
  if(p.id===6){set("f-job",SAMPLE_JOB); set("f-name",which==="weak"?"Ravi Kumar":"Asha Rao"); set("f-resume",which==="weak"?SAMPLE_RESUME_WEAK:SAMPLE_RESUME);}
  if(p.id===7){
    var ex = {bug:["Export button crashes the app","When I export a project to CSV the app closes immediately. It happens every time on Android."],
              feature:["Add a calendar view","It would be great to see my tasks on a monthly calendar so I can plan my week."],
              question:["How do I reset my password?","I forgot my password and cannot log in. What should I do?"]};
    var e = ex[which||"bug"]; set("f-title",e[0]); set("f-body",e[1]);
  }
  if(p.id===10){set("f-topic","Renewable energy in India"); set("f-aud","college students");}
}

function renderPanel(){
  var p = PROJECTS.filter(function(x){return x.id===state.active;})[0];
  var ex6 = p.id===6 ? '<button class="btn ghost" id="ex2">Weak resume example</button>' : "";
  $("panel").innerHTML =
    '<h2>'+p.title+'</h2><span class="pattern">'+p.pattern+'</span><span class="route">POST '+p.route+'</span>'+
    '<p class="problem">'+p.problem+'</p>'+
    '<div class="steps">'+p.steps.map(function(s){return "<span>"+esc(s)+"</span>";}).join("<i>&rarr;</i>")+'</div>'+
    '<div id="form">'+formHtml(p)+'</div>'+
    '<div class="row"><button class="btn" id="run">Run '+p.title+'</button><button class="btn ghost" id="ex">Use example</button>'+ex6+'</div>'+
    '<div id="status" class="status"></div><div id="err"></div><div id="result"></div>';
  $("run").onclick = function(){ run(p); };
  $("ex").onclick = function(){ fillExample(p, "good"); };
  if($("ex2")) $("ex2").onclick = function(){ fillExample(p, "weak"); };
  Array.prototype.forEach.call($("panel").querySelectorAll("[data-ex]"), function(b){ b.onclick = function(){ fillExample(p, b.getAttribute("data-ex")); }; });
  if(p.id===10 && state.p10.draft) showP10();
  else if(state.last[p.id]) showResult(p, state.last[p.id].output, state.last[p.id].req, state.last[p.id].raw);
}

/* ---------- calling the API ---------- */
var timer = null;
function setBusy(on, label){
  state.running = on;
  Array.prototype.forEach.call(document.querySelectorAll("button.btn, nav button"), function(b){ b.disabled = on; });
  var st = $("status");
  if(timer){ clearInterval(timer); timer = null; }
  if(!st) return;
  if(on){
    var t0 = Date.now();
    var tick = function(){ st.innerHTML = '<span class="spin"></span>'+label+" "+Math.round((Date.now()-t0)/1000)+"s"; };
    tick(); timer = setInterval(tick, 1000);
  } else st.innerHTML = "";
}
function callApi(route, inputText){
  var ctrl = new AbortController(), to = setTimeout(function(){ctrl.abort();}, 15*60*1000);
  return fetch(route, {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({input:inputText}), signal:ctrl.signal})
    .then(function(r){ return r.text().then(function(t){
      clearTimeout(to);
      var j = null; try{ j = JSON.parse(t); }catch(e){}
      if(!r.ok){
        var d = j && j.detail;
        if(Array.isArray(d)) d = d.map(function(x){return x.msg;}).join("; ");
        throw new Error(d || ("Server returned "+r.status+". "+t.slice(0,200)));
      }
      if(!j || typeof j.output !== "string") throw new Error("Unexpected response from the server.");
      return {output:j.output, raw:t};
    }); })
    .catch(function(e){ clearTimeout(to); throw (e.name==="AbortError" ? new Error("The request took too long and was stopped.") : e); });
}
function showError(msg){ $("err").innerHTML = '<div class="error"><b>Could not finish:</b> '+esc(msg)+'</div>'; }
function pretty(o){ try{ return JSON.stringify(o,null,2); }catch(e){ return String(o); } }

function showResult(p, output, req, raw){
  var shown = output;
  var html = '<div class="out">'+mdToHtml(shown)+'</div>'+
    '<div class="row"><button class="btn ghost mini" id="copy">Copy output</button><button class="btn ghost mini" id="dl">Download .md</button></div>'+
    '<details><summary>Show the API request and response</summary><p class="hint">Request: POST '+esc(p.route)+'</p><pre>'+esc(pretty({input:req}))+'</pre><p class="hint">Response:</p><pre>'+esc(raw.length>6000?raw.slice(0,6000)+"\n... (shortened)":raw)+'</pre></details>';
  $("result").innerHTML = html;
  $("copy").onclick = function(){ if(navigator.clipboard){ navigator.clipboard.writeText(output); $("copy").textContent="Copied"; } };
  $("dl").onclick = function(){
    var a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([output],{type:"text/markdown"}));
    a.download = p.file; a.click(); setTimeout(function(){URL.revokeObjectURL(a.href);},1000);
  };
}

function readFile(f){
  return new Promise(function(res, rej){
    if(f.size > 4*1024*1024) return rej(new Error(f.name+" is larger than 4 MB."));
    var r = new FileReader(), isPdf = /\.pdf$/i.test(f.name);
    r.onerror = function(){ rej(new Error("Could not read "+f.name)); };
    r.onload = function(){
      var name = f.name.replace(/\.[^.]+$/,"");
      if(isPdf) res({candidate_name:name, resume_pdf_base64:String(r.result).split(",")[1]});
      else res({candidate_name:name, resume_text:String(r.result)});
    };
    if(isPdf) r.readAsDataURL(f); else r.readAsText(f);
  });
}

function buildInput(p){
  var v = function(id){ var e=$(id); return e ? e.value.trim() : ""; };
  if(p.id===1){ if(!v("f-topic")) throw new Error("Please enter a blog topic."); return Promise.resolve(v("f-topic")); }
  if(p.id===2){ if(!v("f-urls")) throw new Error("Please enter at least one website URL."); return Promise.resolve(JSON.stringify({competitors:v("f-urls").split(/\n+/).map(function(s){return s.trim();}).filter(Boolean)})); }
  if(p.id===6){
    if(!v("f-job")) throw new Error("Please enter the job role and required skills.");
    var files = $("f-files").files, list = [];
    if(files.length > 5) throw new Error("Please choose at most 5 resume files.");
    return Promise.all(Array.prototype.map.call(files, readFile)).then(function(items){
      if(v("f-resume")) items.unshift({candidate_name:v("f-name")||"Candidate", resume_text:v("f-resume")});
      if(!items.length) throw new Error("Paste a resume or upload at least one file.");
      return JSON.stringify({job_description:v("f-job"), resumes:items});
    });
  }
  if(p.id===7){ if(!v("f-title")) throw new Error("Please enter an issue title."); return Promise.resolve(JSON.stringify({title:v("f-title"), body:v("f-body")})); }
  if(p.id===10){ if(!v("f-topic")) throw new Error("Please enter a report topic."); return Promise.resolve(JSON.stringify({topic:v("f-topic"), audience:v("f-aud")||"general readers"})); }
}

function run(p){
  $("err").innerHTML = ""; $("result").innerHTML = "";
  var built;
  try{ built = Promise.resolve(buildInput(p)); }catch(e){ return showError(e.message); }
  built.then(function(inputText){
    if(p.id===10){ state.p10 = {topic:v10("f-topic"), audience:v10("f-aud")||"general readers", draft:"", revisions:0, done:false}; }
    setBusy(true, p.id===10 ? "Researching and writing the draft..." : "Agents are working...");
    return callApi(p.route, inputText).then(function(r){
      setBusy(false);
      if(p.id===10){ handleP10(r.output); showP10(); }
      else { state.last[p.id] = {output:r.output, req:inputText, raw:r.raw}; showResult(p, r.output, inputText, r.raw); }
    });
  }).catch(function(e){ setBusy(false); showError(e.message); });
}
function v10(id){ var e=$(id); return e ? e.value.trim() : ""; }

/* ---------- Project 10: human review loop ---------- */
var MARK = "---\n**Human review needed.**";
function handleP10(output){
  var i = output.indexOf(MARK);
  if(i >= 0){ state.p10.draft = output.slice(0,i).trim(); state.p10.note = output.slice(i+MARK.length).trim(); state.p10.done = false; }
  else { state.p10.final = output; state.p10.done = true; }
}
function showP10(){
  var p = PROJECTS.filter(function(x){return x.id===10;})[0], s = state.p10;
  if(s.done){
    $("result").innerHTML = '<div class="out">'+mdToHtml(s.final)+'</div><div class="row"><button class="btn ghost mini" id="dl">Download final.md</button><button class="btn ghost mini" id="again">Start a new report</button></div>';
    $("dl").onclick = function(){ var a=document.createElement("a"); a.href=URL.createObjectURL(new Blob([s.final],{type:"text/markdown"})); a.download="final.md"; a.click(); };
    $("again").onclick = function(){ state.p10 = {topic:"",audience:"",draft:"",revisions:0,done:false}; renderPanel(); };
    return;
  }
  $("result").innerHTML = '<div class="out">'+mdToHtml(s.draft)+'</div>'+
    '<div class="review"><b>Your review.</b> '+esc(s.note || "")+
    '<label for="f-fb">What should change? (leave empty or type "approve" to publish)</label><textarea id="f-fb" placeholder="e.g. Make the introduction shorter and add a section on costs"></textarea>'+
    '<div class="row"><button class="btn" id="approve">Approve and publish</button><button class="btn ghost" id="revise">Request changes</button></div></div>';
  $("approve").onclick = function(){ sendReview(true); };
  $("revise").onclick = function(){ sendReview(false); };
}
function sendReview(approve){
  var fb = approve ? "approve" : $("f-fb").value.trim();
  if(!approve && !fb){ return showError('Type what you want changed, or press "Approve and publish".'); }
  $("err").innerHTML = "";
  var s = state.p10, body = JSON.stringify({topic:s.topic, audience:s.audience, draft:s.draft, feedback:fb, revisions:s.revisions});
  setBusy(true, approve ? "Publishing..." : "Revision Crew is applying your feedback...");
  callApi("/agent10", body).then(function(r){
    setBusy(false);
    if(!approve) s.revisions += 1;
    handleP10(r.output); showP10();
  }).catch(function(e){ setBusy(false); showError(e.message); });
}

/* ---------- startup ---------- */
fetch("/health").then(function(r){return r.json();}).then(function(h){
  var b = $("b-api"); b.textContent = h.gemini_key_configured ? "API ready" : "Gemini key missing on server";
  b.className = "badge " + (h.gemini_key_configured ? "ok" : "bad");
  $("b-model").textContent = "Model: " + h.model;
}).catch(function(){ var b=$("b-api"); b.textContent="API not reachable"; b.className="badge bad"; });
renderNav(); renderPanel();
</script>
</body>
</html>
"""
