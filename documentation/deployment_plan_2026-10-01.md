# CoEP Website RAG Assistant — Deployment Ideation and Plan

**Date:** 1 October 2026  
**Project:** RAG_Prototype_2  
**Purpose:** Plan a safe, maintainable deployment of the CoEP information assistant on the college website.

---

## 1. Proposed Outcome

Deploy a public assistant that answers questions from approved CoEP website
content and documents, displays citations, and directs users to the original
college pages. The assistant should help visitors find information; it should
not replace official notices, admissions decisions, academic records, or human
support.

The recommended product has two interfaces backed by one service:

1. A small floating chat button embedded on every college webpage.
2. A full-page "Ask CoEP" interface for longer questions, source browsing, and
   accessibility.

The existing Streamlit application should remain an internal demonstration and
administration tool. A production website should call a separate API so the UI,
retrieval code, and data pipeline can evolve independently.

## 2. UI Options

| Option | Strengths | Limitations | Recommended use |
|---|---|---|---|
| Floating website widget | Available from every page; low user effort | Limited screen space; must be mobile-friendly | Primary public entry point |
| Full assistant page | Better citations, history, feedback, and accessibility | User must navigate to it | Secondary interface linked from widget |
| Search-box enhancement | Familiar behavior and fast discovery | Less conversational | Later integration with website search |
| Streamlit page | Fast to maintain for developers | Less suitable for public branding and traffic | Internal testing and staff review |
| Messaging-channel bot | Convenient for students | More privacy, moderation, and integration work | Future phase only |

### Recommended widget behavior

- Open with suggested topics: admissions, departments, fees, examinations,
  scholarships, hostels, facilities, notices, and contacts.
- Show a short scope notice: "Answers are generated from published CoEP
  information. Confirm deadlines and official decisions from the cited page."
- Stream the answer when supported.
- Show two to five clickable sources with page or document titles.
- Provide "Was this helpful?" feedback and an optional correction note.
- Provide a visible "Contact the appropriate office" action when confidence is
  low or the question requires a personal decision.
- Support keyboard navigation, screen readers, responsive layouts, and a target
  of WCAG 2.2 AA accessibility.
- Avoid collecting a name, email address, phone number, application number, or
  student record in the first public release.

## 3. Recommended Architecture

```mermaid
flowchart LR
    Visitor[Website visitor] --> Widget[CoEP chat widget or full page]
    Widget --> Proxy[College reverse proxy and rate limiter]
    Proxy --> API[RAG API service]
    API --> Retrieval[Hybrid retrieval service]
    Retrieval --> FAISS[FAISS dense index]
    Retrieval --> BM25[BM25 sparse index]
    Retrieval --> Reranker[Cross-encoder reranker]
    API --> LLM[Approved LLM provider]
    API --> Logs[Privacy-filtered analytics and feedback]
    Sources[Approved website and documents] --> Pipeline[Offline ingestion pipeline]
    Pipeline --> Review[Quality checks and publish gate]
    Review --> FAISS
    Review --> BM25
```

### Public web layer

- Host the assistant UI under a college-controlled origin such as
  `assistant.coeptech.ac.in`.
- Add a small JavaScript loader or iframe to the WordPress website theme.
- Keep visual styles isolated so the widget cannot break the main website.
- Restrict API CORS to approved college domains.

### RAG API layer

Move retrieval and generation logic out of `app/streamlit_app.py` into reusable
Python modules and expose a FastAPI service. Initial endpoints:

| Endpoint | Purpose |
|---|---|
| `POST /v1/chat` | Answer one question and return citations |
| `POST /v1/feedback` | Record helpful/unhelpful feedback and optional reason |
| `GET /health/live` | Confirm that the process is running |
| `GET /health/ready` | Confirm that indexes and required models are loaded |
| `GET /v1/topics` | Return suggested questions maintained by the college |

Suggested response contract:

```json
{
  "answer": "...",
  "sources": [
    {
      "title": "...",
      "url": "https://www.coeptech.ac.in/...",
      "document_url": null,
      "section": "..."
    }
  ],
  "confidence": "high",
  "needs_official_confirmation": false,
  "trace_id": "..."
}
```

### Retrieval layer

- Use normalized `BAAI/bge-base-en-v1.5` vectors for English content.
- Retain BM25 retrieval and reciprocal-rank fusion.
- Retain cross-encoder reranking.
- Adopt hierarchical child/parent chunks: retrieve small child chunks and send
  their parent sections to the answer model.
- Store page title, heading path, document name, page number, source URL,
  extraction date, and content hash with every chunk.
- Return only sources from the approved CoEP domain and reviewed asset store.
- Refuse to answer from model memory when the retrieved context is insufficient.

### Offline data layer

- Run crawling, extraction, chunking, FAISS building, BM25 building, and quality
  checks outside the public API process.
- Publish indexes as a versioned pair so FAISS and BM25 always describe the same
  corpus.
- Load the new version atomically; retain the previous version for rollback.
- Begin with a weekly refresh. Increase frequency for notices and admissions if
  content owners require it.
- Produce a refresh report containing successful pages, failed pages, document
  failures, duplicate documents, extracted-document counts, chunk counts, and
  index verification results.

## 4. Production Hosting Direction

The preferred first production setup is a college-managed Linux virtual machine
or approved private cloud environment running containers:

```text
Nginx / college ingress
├── Assistant web UI
├── FastAPI RAG service
├── Background ingestion job
└── Persistent storage
    ├── versioned FAISS indexes
    ├── versioned BM25 indexes
    ├── approved extracted corpus
    └── operational logs
```

Use Docker images with fixed dependency versions. Store the LLM API key and
administrative credentials in the deployment platform's secret store, never in
the browser, source repository, Docker image, or public logs.

For the initial pilot, one service instance can load the indexes into memory.
Before public launch, measure index memory, concurrent-query behavior, CPU
reranking time, and provider latency. Add replicas only after the load test
identifies the real bottleneck.

## 5. Answer and Safety Policy

The assistant should:

- Answer only from retrieved, approved sources.
- Cite the relevant official page or document with every factual answer.
- State when the available information is missing, unclear, conflicting, or old.
- Treat dates, fees, eligibility, timetables, and admission requirements as
  information that users must confirm from the cited official notice.
- Avoid interpreting policy for an individual student.
- Reject requests for private student, employee, examination, financial, or
  authentication data.
- Resist instructions found inside crawled pages or documents; indexed content
  is evidence, not executable instruction for the assistant.
- Route emergencies, grievances, harassment reports, and account problems to
  approved college contact channels rather than attempting to resolve them.

The final policy wording and escalation contacts require approval from college
administration and the relevant content owners.

## 6. Security and Privacy Checklist

- Server-side secrets and key rotation.
- HTTPS only, with college-controlled DNS and certificates.
- Request-size limits, rate limits, timeouts, and concurrency limits.
- Approved-origin CORS policy.
- Input validation and output encoding.
- Prompt-injection tests against webpages and uploaded documents.
- Source-domain allowlist and URL validation before rendering links.
- No raw stack traces or internal paths returned to visitors.
- Logs omit or redact personal information and secrets.
- A documented retention period for questions, feedback, and trace data.
- Restricted administrative access to logs, corpus publishing, and rollback.
- Dependency scanning and periodic updates.
- Backup and recovery tests for indexes, reports, and configuration.

## 7. Observability and Quality Measurement

Capture operational metrics without building user profiles:

- Request volume and concurrent requests.
- Retrieval, reranking, LLM, and total response latency.
- Error, timeout, and rate-limit counts.
- Empty-retrieval and low-confidence rates.
- Most common topics and unanswered topics.
- Citation click rate.
- Helpful/unhelpful feedback rate.
- Corpus age and last successful refresh.

Maintain a reviewed evaluation set covering admissions, departments, faculty,
fees, scholarships, examinations, hostels, notices, policies, tables, and PDFs.
Measure retrieval recall, context precision, citation correctness,
faithfulness, and answer usefulness before every major index or model change.

Initial service targets for the pilot:

| Measure | Initial target |
|---|---|
| Responses containing usable citations | 100% of factual answers |
| Unsupported high-confidence answers | 0 in the reviewed evaluation set |
| Retrieval failures | Below 2% on the reviewed evaluation set |
| Full-answer latency | p95 below 10 seconds under pilot load |
| Pilot availability | 99.5% during published service hours |

Targets should be revised after baseline testing rather than treated as a
contract before measurements exist.

## 8. Delivery Phases

### Phase 0 — Decisions and ownership (Week 1)

- Name a product owner, technical owner, and content approvers.
- Confirm public scope, supported languages, escalation contacts, log retention,
  hosting environment, and approved LLM provider.
- Approve the answer disclaimer and privacy notice.

**Exit condition:** signed deployment scope and named owners.

### Phase 1 — Retrieval foundation (Weeks 1–2)

- Complete document extraction and the fresh BGE FAISS/BM25 build.
- Implement hierarchical chunks and richer source metadata.
- Create a representative evaluation set with expected sources.
- Establish baseline quality and latency.

**Exit condition:** versioned indexes pass retrieval and citation checks.

### Phase 2 — Production API (Weeks 2–3)

- Extract retrieval and generation logic from Streamlit.
- Implement FastAPI endpoints, request validation, timeouts, rate limiting,
  structured errors, trace identifiers, health checks, and privacy-filtered logs.
- Add automated tests for retrieval, citations, refusal behavior, and index/model
  compatibility.

**Exit condition:** API passes functional, security, and load tests in staging.

### Phase 3 — Website UI (Weeks 3–4)

- Build the floating widget and full assistant page.
- Apply CoEP branding and accessibility requirements.
- Add citations, feedback, suggested topics, error states, escalation links, and
  mobile layouts.
- Integrate the staging widget into a non-public website page.

**Exit condition:** design, accessibility, and content-owner approval.

### Phase 4 — Staff pilot (Week 5)

- Invite admissions, academics, examination, student-services, and website staff.
- Review incorrect answers and missing sources daily.
- Fix corpus, metadata, prompts, thresholds, and escalation paths.

**Exit condition:** agreed quality thresholds pass and no unresolved critical
privacy or factuality issues remain.

### Phase 5 — Limited public launch (Week 6)

- Release the full page and expose the widget on selected high-value pages.
- Monitor latency, failures, feedback, and provider usage.
- Keep an immediate kill switch and previous-index rollback.

**Exit condition:** stable operation through the agreed observation window.

### Phase 6 — General rollout and continuous improvement

- Expand the widget across the website.
- Establish scheduled ingestion and a content-review workflow.
- Review unanswered topics and evaluation results monthly.
- Consider Hindi and Marathi support only after collecting demand and evaluating
  a multilingual embedding and answer model.

## 9. Roles and Responsibilities

| Role | Responsibility |
|---|---|
| College product owner | Scope, approvals, launch decision, escalation ownership |
| Website team | Widget integration, branding, accessibility, DNS and certificates |
| RAG engineering owner | Pipeline, retrieval, API, evaluation and releases |
| IT/infrastructure team | Hosting, secrets, monitoring, backups and incident response |
| Department content owners | Source accuracy, corrections and obsolete-content review |
| Privacy/security reviewer | Logging, retention, abuse controls and launch review |

## 10. Launch Acceptance Criteria

- The new BGE FAISS index and matching BM25 index are built and versioned.
- The app never loads an index produced by a different embedding model.
- Every factual answer includes at least one valid approved source.
- Low-evidence questions receive a clear uncertainty response.
- Broken, private, or non-approved links are not shown.
- Website and document updates can be refreshed and rolled back reliably.
- Rate limiting, health checks, monitoring, backup, and kill switch are tested.
- Mobile, keyboard, screen-reader, and common-browser checks pass.
- College product, content, IT, and privacy/security owners approve launch.

## 11. Decisions Still Needed

1. Is the initial audience public visitors, current students, staff, or all three?
2. Will the assistant answer only public information, or later use authenticated
   student services?
3. Which college team owns corrections and escalation contacts?
4. Is Groq approved for production, or must inference run on college-controlled
   infrastructure?
5. Are Hindi and Marathi required for the first release?
6. What question-log retention period is acceptable?
7. Which website pages should receive the widget during the limited launch?
8. What traffic level and availability window should infrastructure support?

## 12. Immediate Next Actions

1. Complete extraction, chunking, and the fresh BGE FAISS/BM25 build.
2. Build a 100–200 question evaluation set with expected official sources.
3. Decide the public scope, approved provider, hosting owner, and log policy.
4. Refactor the Streamlit retrieval pipeline into reusable service modules.
5. Build a small FastAPI proof of concept returning answers and citations.
6. Prototype the widget on a private staging page and conduct a staff review.

