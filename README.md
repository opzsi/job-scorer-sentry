# Job Scorer with Sentry Agent Tracing

Demo for Sentry Agent Tracing Challenge. Synthetic postings, real runs.

Bug: "15+ years" parsed as null, Senior Architect scored 74 APPLY.
Fix: parse 15, score 54 skip. Tool calls 30 to 18, AI spans 32 to 20.

## Demo video
[Watch demo-video.mp4](demo-video.mp4) (88s, H.265)

![Overview](screenshots/01-overview-buggy-vs-fixed.png)
![Buggy](screenshots/02-buggy-trace-evidence.png)
![Fixed](screenshots/03-fixed-trace-evidence.png)

Images rendered from local trace mirror, no secrets, no dashboard IDs.

## Run
pip install -r requirements.txt
python agent.py --mode buggy
python agent.py --mode fixed

Optional env: SENTRY_DSN, LLM_API_KEY, LLM_MODEL. Never commit .env.
