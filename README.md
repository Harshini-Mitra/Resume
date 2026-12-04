# My interactive resume

Hi, I'm Harshini 👋 I'm a data and analytics person in Sydney, studying a Master of Data Science and Innovation at UTS. Most resumes are documents. I wanted mine to be something you can actually play with, so I rebuilt it as a dashboard, a database, a game and a chatbot.

**[Open it live →](https://harshini-mitra.github.io/Resume/)** · [Meet the animated me](https://harshini-mitra.github.io/Resume/avatar-illustrated.html) · [Game mode](https://harshini-mitra.github.io/Resume/harshini_mitra_rpg.html)

> 🚧 **Still in progress.** Everything here is live, and I keep adding to it.

![The resume dashboard](docs/screenshots/dashboard.webp)

## What's inside

### 📊 The dashboard (`index.html`)
My resume laid out as a dashboard: KPI tiles, charts, a career timeline and a countdown to graduation. Click a skill, a bar, a slice or a table row and the whole dashboard filters to match, so you can see exactly which parts of my experience use, say, Python. There's a "View as" switch for a Data & BI hiring manager or a recruiter, light and dark modes, and a **Download PDF** button that prints a clean one-page resume.

### 🗄️ Query me (`index.html#query`)
My resume is also a real SQLite database (12 tables) running in your browser with [sql.js](https://github.com/sql-js/sql.js). Pick a question from the library or write your own SQL, and the results turn into a chart automatically. Drop a table if you like: the Reset button puts me back together 😄

![Query me: SQL over my resume](docs/screenshots/query-me.webp)

### 💬 The chatbot (`chatbot/`)
A chatbot I'm training **from scratch** that answers questions about my experience, skills, projects and availability, by text or by voice. It's not an LLM like ChatGPT or Qwen: it's my own **intent classifier**, so it only ever gives answers I've written and approved, and it can't make things up.

How it works:
1. Your question is cleaned up and broken into single words, word pairs and three-letter chunks (so typos still work).
2. Those pieces are hashed into 2,048 numbers.
3. A softmax classifier, trained with NumPy and the Adam optimiser, scores 41 topics. If it's confident, you get my answer for that topic. If not, it says "Sorry! I'm still in training 🙈" and points you to my email.

It's trained on 784 example questions, which data augmentation (typos, filler words, dropped words) expands to about 4,400, and it currently gets **100% of 127 held-out test questions** right. The trained weights are shrunk to 8-bit numbers (about 125 KB) and the same maths runs in JavaScript in your browser, so there's no server or API key. There are even topics for silly and personal questions, so "how many gigglebytes do you have?" gets a joke instead of a confused answer.

![The chatbot, including a silly question](docs/screenshots/chatbot.webp)

More detail, and how to retrain it, in [`chatbot/README.md`](chatbot/README.md).

### 👋 The animated avatar (`avatar-illustrated.html`)
Built from my own illustrations. Her eyes follow your cursor, she blinks, thinks when you're idle, falls asleep if you leave her alone, gets cross if you poke her too much, and reacts while the chatbot is answering. Buttons open the chat, a short "About me" and my projects.

![The animated avatar](docs/screenshots/avatar.webp)

### 🎮 Game mode (`harshini_mitra_rpg.html`)
My resume as an RPG character sheet: skills as a skill tree, experience as a quest log, certifications as achievements. The blocky avatar turns to watch you, falls asleep with floating Z's, and gets grumpy after too many clicks. Try the Konami code 🕹️

![Game mode](docs/screenshots/game-mode.webp)

### 🧩 Data model (`index.html#model`)
My career drawn as a data model: roles, highlights, tools, skills, education and certifications as connected tables you can drag around and open.

## My other projects
![Projects page](docs/screenshots/projects.webp)

- **[Airbnb prices, mapped and modelled](https://github.com/Harshini-Mitra/Airbnb)**: a LightGBM price model on about 69,000 Australian listings, with SHAP explaining what drives the price. [Live demo](https://harshini-mitra.github.io/Airbnb/)
- **[Job Quest](https://github.com/Harshini-Mitra/Job-Finder)**: job hunting turned into a game. It reads your resume, estimates your ATS score and ranks live jobs from Australia, Europe and remote boards by fit, all in your browser. [Play it](https://harshini-mitra.github.io/Job-Finder/)

## Built with
JavaScript, HTML and CSS (no framework) · [Chart.js](https://www.chartjs.org/) · SQLite via sql.js · Python and NumPy for the chatbot model · the Web Speech API for voice questions · GitHub Pages. I build with AI coding assistants (Claude Code) and ship every change through a branch and pull request.

## Run it yourself
It's all static files, so any web server works:

```bash
python3 -m http.server 8000
```

Then open http://localhost:8000. To retrain the chatbot after editing `chatbot/intents.json`:

```bash
python3 chatbot/train.py
```

## Get in touch
📧 harshini.g.official@gmail.com · 💼 [LinkedIn](https://linkedin.com/in/harshini-girish-mitra-41402b280) · or just [ask my chatbot](https://harshini-mitra.github.io/Resume/avatar-illustrated.html#chat) 😄
