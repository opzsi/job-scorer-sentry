# Job Scorer with Sentry Agent Tracing

Demo for Sentry Agent Tracing Challenge. Synthetic postings, real runs.

Bug: "15+ years" parsed as null, Senior Architect scored 74 APPLY.
Fix: parse 15, score 54 skip. Tool calls 30 to 18, AI spans 32 to 20.

## Demo video
[Watch demo-video-v2.mp4](demo-video-v2.mp4) (with voiceover, real Sentry dashboard)

![Overview](screenshots/real-overview.png)
![Buggy](screenshots/real-buggy-trace.png)
![Fixed](screenshots/real-fixed-trace.png)

Real Sentry dashboard screenshots, cropped and redacted: no email, DSN, keys, or trace/span IDs.

## Run
pip install -r requirements.txt
python agent.py --mode buggy
python agent.py --mode fixed

Optional env: SENTRY_DSN, LLM_API_KEY, LLM_MODEL. Never commit .env.
