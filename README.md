# Saksham AI

Resume chatbot: static chat page (`public/index.html`) + Flask API (`api/index.py`) that streams answers from Groq.

## Run locally
```bash
pip install -r requirements.txt
cp .env.example .env      # then put your real GROQ_API_KEY in .env
python api/index.py       # open http://localhost:5000
```

## Deploy on Vercel
1. Push this folder to a GitHub repo (`.env` is git-ignored, so your key stays private).
2. On vercel.com: **Add New > Project**, import the repo, leave the defaults.
3. Under **Environment Variables** add `GROQ_API_KEY` = your key.
4. Click **Deploy**.

Or with the CLI: `npm i -g vercel && vercel` then `vercel env add GROQ_API_KEY` and `vercel --prod`.

## Update the resume
Edit `resume.txt` and redeploy. The bot answers only from that file.
