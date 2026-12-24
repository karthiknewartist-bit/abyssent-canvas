🎯NEXORA-AI-STUDIO
NEXORA-AI-STUDIO is an end-to-end, modular AI creative production studio designed for building stories, characters, manhwa/anime visuals, scripts, and videos with automated orchestration, persistent memory, and multi-provider AI routing.
✨ Key Features
Multi-Provider AI Routing (ai/): Seamless integration with Gemini and OpenAI, featuring fallback engines, retry logic, token management, and unified prompt engineering.
Core Orchestration (core/): Task orchestration, reasoning, planning, workflow scheduling, plugin management, and self-correction pipelines.
Creative & Visual Engines (engines/): Specialized engines for story, plot, character consistency, worldbuilding, dialogue, scriptwriting, manhwa panels, anime visuals, combat, and quality verification.
Long-Term Memory (memory/): Canon vault, character memory, timeline tracking, conversation memory, and automated summarization backed by a persistent database.
Artwork & Video Production (artwork/, video/, production/): Image generation, lighting/color/composition control, video importing/conversion, audio processing, subtitle generation, and export pipelines.
Security & Sandbox (security/): Secret management, input/URL validation, upload security, file sandboxing, and access control.
Interactive UI (ui/): Dedicated views for dashboard, projects, stories, characters, artwork, video, and analytics.
📁 Project Structure
NEXORA-AI-STUDIO/
├── app.py                  # Core application server & routes
├── main.py                 # Entry point, directory setup & logging bootstrap
├── config.py               # Centralized configuration & environment settings
├── requirements.txt        # Python dependencies
├── .env.example            # Template for environment variables
├── .gitignore              # Git ignore rules
├── core/                   # Orchestration, routing, planning & workflow engines
├── ai/                     # Gemini & OpenAI providers, prompts, retries & fallbacks
├── engines/                # Story, character, manhwa, anime & evaluation engines
├── memory/                 # Canon vault, timeline & project memory systems
├── artwork/                # Image generation, composition, lighting & style engines
├── video/                  # Video pipeline, audio, subtitles & exporter
├── production/             # Project, asset, storyboard & episode managers
├── security/               # Secrets, validation, sandboxing & access control
├── database/               # Database connection, models, repositories & migrations
├── integrations/           # External APIs and webhook management
├── ui/                     # Studio dashboard and feature UI modules
├── automation/             # Automated testing and workflow scheduling
├── utils/                  # Logger, exceptions, cache & file helpers
├── tests/                  # Unit and integration tests
├── storage/                # Runtime projects, characters, artwork, videos & exports
└── logs/                   # Persistent application logs
Getting Started
1. Prerequisites
Python 3.10+
FFmpeg (required for video/audio processing via moviepy and ffmpeg-python)
API keys for Google Gemini and/or OpenAI
2. Installation
git clone https://github.com/your-username/NEXORA-AI-STUDIO.git
cd NEXORA-AI-STUDIO

python -m venv venv
# Windows
venv\Scripts\activate
# Linux / macOS
source venv/bin/activate

pip install -r requirements.txt
3. Environment Configuration
Copy .env.example to .env and fill in your credentials:
cp .env.example .env
Key environment variables:
Variable Default Description
APP_NAME NEXORA-AI-STUDIO Application display name
APP_ENV development Runtime environment (development / production)
DEBUG true Enable debug mode and auto-reload
HOST 0.0.0.0 Server bind host
PORT 8000 Server port
GEMINI_API_KEY — Google Gemini API key
OPENAI_API_KEY — OpenAI API key
DEFAULT_AI_PROVIDER gemini Default AI provider (gemini or openai)
DEFAULT_TEXT_MODEL gemini-2.5-flash Default text generation model
DATABASE_URL sqlite:///storage/nexora.db Database connection URL
SECRET_KEY change-me-in-production App secret key (change in productin)
4. Running the Studio
Start the application using main.py:
python main.py
On startup, main.py automatically:
1. Verifies and creates required storage/ and logs/ directories.
2. Initializes console and file logging (logs/nexora_studio.log).
3. Loads .env and config.py settings.
4. Launches the application defined in app.py.
Running Tests
Run the test suite with pytest:
pytest
Security Notes
Never commit your .env file, API keys, or local databases to version control.
The included .gitignore already excludes .env, *.db, logs/*, and runtime storage/ contents while preserving directory structure via .gitkeep.
