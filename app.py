import streamlit as st
import zipfile
from backend import generate_website

st.set_page_config(page_title="YouTube → Article → Website", layout="wide")

st.title("🎥 YouTube → Article → Website Generator")

# ---------------- SESSION STATE ----------------
if "generated" not in st.session_state:
    st.session_state.generated = False

if "html" not in st.session_state:
    st.session_state.html = ""
    st.session_state.css = ""
    st.session_state.js = ""

if "last_link" not in st.session_state:
    st.session_state.last_link = ""

# ---------------- INPUT ----------------
link = st.text_input("Enter YouTube URL")

# 🔥 Reset automatically if new URL entered
if link != st.session_state.last_link:
    st.session_state.generated = False
    st.session_state.last_link = link

# ---------------- GENERATE ----------------
if st.button("Generate"):
    if link:
        with st.spinner("Processing... (Whisper + AI 🚀)"):
            html, css, js = generate_website(link)

            # Save to session
            st.session_state.html = html
            st.session_state.css = css
            st.session_state.js = js
            st.session_state.generated = True

# ---------------- RESET BUTTON ----------------
if st.button("🔄 Reset"):
    st.session_state.generated = False
    st.session_state.html = ""
    st.session_state.css = ""
    st.session_state.js = ""

# ---------------- DISPLAY RESULT ----------------
if st.session_state.generated:

    html = st.session_state.html
    css = st.session_state.css
    js = st.session_state.js

    st.success("✅ Website Generated!")

    # ---------------- PREVIEW ----------------
    st.subheader("📄 Article Preview")

    preview_html = f"""
    <html>
    <head>
        <style>
        {css}
        html {{
            scroll-behavior: smooth;
        }}
        </style>
    </head>

    <body>

    {html}

    <script>
    // Prevent reload on links
    document.addEventListener("click", function(e) {{
        if (e.target.tagName === "A") {{
            const href = e.target.getAttribute("href");

            if (href && href.startsWith("#")) {{
                e.preventDefault();
                const target = document.querySelector(href);
                if (target) {{
                    target.scrollIntoView({{ behavior: "smooth" }});
                }}
            }} else {{
                e.preventDefault();
            }}
        }}
    }});

    {js}
    </script>

    </body>
    </html>
    """

    st.components.v1.html(preview_html, height=700, scrolling=True)

    # ---------------- SAVE FILES ----------------
    with open("index.html", "w") as f:
        f.write(html)

    with open("style.css", "w") as f:
        f.write(css)

    with open("script.js", "w") as f:
        f.write(js)

    with zipfile.ZipFile("website.zip", "w") as zipf:
        zipf.write("index.html")
        zipf.write("style.css")
        zipf.write("script.js")

    # ---------------- DOWNLOAD ----------------
    with open("website.zip", "rb") as f:
        st.download_button(
            "⬇ Download Website",
            f,
            file_name="website.zip"
        )

    # ---------------- DEBUG VIEW ----------------
    with st.expander("🔍 View Raw Code"):
        st.code(html, language="html")
        st.code(css, language="css")
        st.code(js, language="javascript")