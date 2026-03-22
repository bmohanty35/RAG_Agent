import os
from dotenv import load_dotenv
import tempfile

# 🔥 Fix FFmpeg path
os.environ["PATH"] += os.pathsep + r"C:\ffmpeg\bin"

import yt_dlp
import whisper

from youtube_transcript_api import YouTubeTranscriptApi

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate
from langchain_core.runnables import RunnableBranch, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ---------------- ENV ----------------
load_dotenv()
os.environ['GROQ_API_KEY'] = os.getenv('groq_key')

# ---------------- LLM ----------------
llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0.3)

# ---------------- WHISPER ----------------
whisper_model = whisper.load_model("tiny.en")  # ⚡ fast

# ---------------- UTILS ----------------
def extract_video_id(url: str):
    if "v=" in url:
        return url.split("v=")[-1].split("&")[0]
    return url.split("/")[-1]

# ---------------- FAST TRANSCRIPT ----------------
def get_transcript_fast(link: str) -> str:
    try:
        print("⚡ Trying YouTube transcript...")
        video_id = extract_video_id(link)

        transcript = YouTubeTranscriptApi.get_transcript(video_id)
        text = " ".join([x['text'] for x in transcript])

        print("✅ Transcript API success")
        return text

    except Exception as e:
        print("⚠️ Transcript API failed → using Whisper")
        return extract_transcript(link)

# ---------------- WHISPER FALLBACK ----------------
def extract_transcript(link: str) -> str:
    print("⬇ Downloading audio...")

    with tempfile.TemporaryDirectory() as tmpdir:
        audio_path = os.path.join(tmpdir, "audio.mp3")

        ydl_opts = {
            'format': 'bestaudio[ext=m4a]/bestaudio/best',
            'outtmpl': audio_path,
            'quiet': False
        }

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([link])

        print("🧠 Transcribing with Whisper...")
        result = whisper_model.transcribe(
    audio_path,
    fp16=False,
    verbose=True   # 🔥 SHOW PROGRESS
)

        print("✅ Whisper done")
        return result["text"]

# ---------------- CACHE ----------------
transcript_cache = {}

def get_transcript(link: str):
    if link not in transcript_cache:
        transcript_cache[link] = get_transcript_fast(link)
    return transcript_cache[link]

# ---------------- PROMPT ----------------
system_message = 'You are an Professional Article Writer specializing in writing articles for Medium, LinkedIn, and tech blogs.'

human_message = '''
Transform YouTube transcript into **engaging, professional articles** with:

**CRITICAL INSTRUCTIONS**:
- **IGNORE** Introductionary notes like welcome, In this video
- **IGNORE** all channel names, "subscribe", "like", "comment", "follow", "check description" 
- **IGNORE** marketing phrases: "my course", "my discord", "affiliate links", "sponsors"
- **FOCUS ONLY** on technical content, code, tutorials, actionable insights

**MANDATORY ARTICLE STRUCTURE** (exact Medium/LinkedIn format):
- Write in **first-person professional tone** 
- Use **bold subheadings**, **numbered lists**.
- Include **code snippets** for technical videos
- Make **Actionable Steps** copy-paste ready
- End with **short summary of the article**
{transcript}
'''

summarizer_prompt = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template(system_message),
    HumanMessagePromptTemplate.from_template(human_message)
])

# ---------------- BASE ----------------
base_summarizer = (
    RunnablePassthrough()
    | RunnableLambda(get_transcript)
    | summarizer_prompt
    | llm
    | StrOutputParser()
)

# ---------------- AGENT ----------------
system_prompt = """
You are a recursive summarization engine.

Your job:
- Continuously summarize incoming content
- Maintain a concise but complete running summary
- When content grows large, compress older information
- Preserve key technical details, concepts, and relationships
- Output ONLY the updated summary

Think of this as:
A rolling summary that improves as more text arrives and prepares a production ready article.
"""

agent = create_agent(
    model=llm,
    tools=[],
    system_prompt=system_prompt,
    middleware=[
        SummarizationMiddleware(
            model=llm,
            trigger=("tokens", 1000),
            keep=("tokens", 200),
        )
    ],
)

# ---------------- CHUNK ----------------
def get_text_chunks(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=5000,
        chunk_overlap=200
    )
    return splitter.split_text(text)

# ---------------- LONG ----------------
def recursive_summarize(text):
    chunks = get_text_chunks(text)
    summary = ""

    for chunk in chunks:
        response = agent.invoke({
            "messages": [{
                "role": "user",
                "content": f"""
You are summarizing technical content.

Current summary:
{summary}

New content:
{chunk}

While summarizing teh text in the form of article strictly follow
**CRITICAL INSTRUCTIONS**:
- **IGNORE** Introductionary notes like welcome, In this video
- **IGNORE** all channel names, "subscribe", "like", "comment", "follow", "check description"
- **IGNORE** marketing phrases: "my course", "my discord", "affiliate links", "sponsors"
- **FOCUS ONLY** on technical content, code, tutorials, actionable insights

**MANDATORY ARTICLE STRUCTURE** (exact Medium/LinkedIn format):
- Write in **first-person professional tone**
- Use **bold subheadings**, **numbered lists**.
- Include **code snippets** for technical videos
- Make **Actionable Steps** copy-paste ready
- End with **short summary of the article**- It is important to end with a concise summary that captures the essence of the article and provides a clear takeaway for readers.
"""
                }
            ]
        })
        summary = response["messages"][-1].content

    return summary

long_summarizer = (
    RunnablePassthrough()
    | RunnableLambda(get_transcript)
    | RunnableLambda(recursive_summarize)
)

# ---------------- ROUTER ----------------
def is_long(link):
    return len(get_transcript(link)) > 1000

# ---------------- WEB ----------------
system_message = """You are a Senior Frontend Web Developer with 10+ years experience in HTML5, CSS3, and modern JavaScript (ES6+).

Your task: Generate COMPLETE, PRODUCTION-READY frontend code based on user requirements.
IMPORTANT:
- You MUST include ALL THREE sections:
  --html--
  --css--
  --js--
- Do NOT skip any section
- Do NOT add extra text outside sections

**MANDATORY OUTPUT FORMAT** (exact delimiters):
--html--
[html code here]
--html--

--css--
[css code here]
--css--

--js--
[java script code here]
--js--
"""

human_message = '''
Create a **production-ready article webpages** in the style of **Medium, Dev.to, Hashnode, and Substack**.

**MANDATORY REQUIREMENTS**:
- **Mobile-first responsive design** (perfect on all devices)
- **Clean, modern typography** (system fonts + readability first)
- **Medium-like article layout** with card-based design
- **Dark/light theme toggle**
- **Smooth animations** and **scroll effects**
- **SEO optimized** with proper meta tags
- **Accessibility compliant** (ARIA labels, keyboard navigation)

**CONTENT TO USE**: {article_content}
'''

web_prompt = ChatPromptTemplate.from_messages([system_message, human_message])
webpage_chain = web_prompt | llm | StrOutputParser()

# ---------------- PIPELINE ----------------
pipeline = RunnableBranch(
    (RunnableLambda(is_long), long_summarizer),
    base_summarizer
) | RunnableLambda(lambda x: {"article_content": x}) | web_prompt | llm | StrOutputParser()

# ---------------- MAIN ----------------
def generate_website(link: str):
    output = pipeline.invoke(link)

    print("===== MODEL OUTPUT =====")
    print(output)   # 🔍 debug (optional but useful)

    def extract_section(text, tag):
        parts = text.split(tag)
        return parts[1].strip() if len(parts) > 1 else None

    html = extract_section(output, '--html--')
    css = extract_section(output, '--css--')
    js = extract_section(output, '--js--')

    # ✅ Fallbacks (IMPORTANT)
    if not html:
        html = f"<html><body><pre>{output}</pre></body></html>"

    if not css:
        css = """
        body {
            font-family: Arial, sans-serif;
            padding: 40px;
            background: #f9f9f9;
        }
        """

    if not js:
        js = "console.log('loaded');"

    return html, css, js