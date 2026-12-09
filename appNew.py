import re

import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="PII Redactor",
    page_icon="🛡️",
    layout="wide",
)


# ============================================================
# DESIGN SYSTEM
# Ink + paper palette, with the "redaction bar" as the one
# signature element.
#   ink     #0F172A   text, sidebar, primary buttons
#   slate   #5B6B82   secondary text
#   mist    #EDF1F6   page background
#   line    #D8DFE9   borders and dividers
#   signal  #0E9F8E   safe / accent
#   alert   #D9480F   PII found
# ============================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700;12..96,800&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');

:root {
    --ink: #0F172A;
    --slate: #5B6B82;
    --mist: #EDF1F6;
    --paper: #FFFFFF;
    --line: #D8DFE9;
    --signal: #0E9F8E;
    --signal-soft: #E3F5F2;
    --alert: #D9480F;
    --alert-soft: #FDEEE6;
}

html, body, .stApp, [class*="css"] {
    font-family: 'IBM Plex Sans', system-ui, sans-serif;
}

.stApp {
    background: var(--mist);
    color: var(--ink);
}

/* Hide default Streamlit chrome */
#MainMenu, footer, [data-testid="stToolbar"] { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }

.block-container {
    padding-top: 2.2rem;
    padding-bottom: 3rem;
    max-width: 1120px;
}

/* ---------- Hero ---------- */

.hero {
    padding: 8px 0 28px 0;
}

.main-title {
    font-family: 'Bricolage Grotesque', sans-serif;
    font-size: clamp(40px, 6vw, 64px);
    font-weight: 800;
    letter-spacing: -0.03em;
    line-height: 1.02;
    color: var(--ink);
    margin: 0 0 14px 0;
}

.subtitle {
    font-size: 18px;
    line-height: 1.55;
    color: var(--slate);
    max-width: 560px;
    margin: 0 0 26px 0;
}

.demo-line {
    display: inline-block;
    background: var(--paper);
    border: 1px solid var(--line);
    border-radius: 10px;
    padding: 14px 18px;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 15px;
    line-height: 1.9;
    color: var(--ink);
    max-width: 100%;
}

.redact {
    background: var(--ink);
    color: var(--ink);
    border-radius: 3px;
    padding: 2px 6px;
    margin: 0 1px;
    position: relative;
    white-space: nowrap;
}

.redact::after {
    content: attr(data-tag);
    position: absolute;
    left: 6px;
    top: 50%;
    transform: translateY(-50%);
    color: #94A3B8;
    font-size: 11px;
}

/* ---------- Tabs ---------- */

.stTabs [data-baseweb="tab-list"] {
    gap: 28px;
    border-bottom: 1px solid var(--line);
}

.stTabs [data-baseweb="tab"] {
    height: 48px;
    padding: 0;
    background: transparent;
    font-weight: 500;
    color: var(--slate);
}

.stTabs [aria-selected="true"] {
    color: var(--ink);
    font-weight: 600;
}

.stTabs [data-baseweb="tab-highlight"] {
    background-color: var(--ink);
    height: 3px;
}

.stTabs [data-baseweb="tab-border"] { display: none; }

/* ---------- Section headings ---------- */

h3 {
    font-family: 'Bricolage Grotesque', sans-serif !important;
    font-weight: 700 !important;
    letter-spacing: -0.015em;
    color: var(--ink);
}

/* ---------- Inputs ---------- */

.stTextArea textarea {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 14px;
    line-height: 1.65;
    background: var(--paper);
    color: var(--ink);
    border: 1px solid var(--line);
    border-radius: 10px;
}

.stTextArea textarea:focus {
    border-color: var(--ink);
    box-shadow: 0 0 0 3px rgba(15, 23, 42, 0.12);
}

.stTextArea label p, .stFileUploader label p {
    font-weight: 500;
    color: var(--slate);
}

[data-testid="stFileUploaderDropzone"] {
    background: var(--paper);
    border: 1.5px dashed #AEB9CA;
    border-radius: 12px;
}

/* ---------- Buttons ---------- */

.stButton > button[kind="primary"],
.stButton > button[data-testid="stBaseButton-primary"] {
    background: var(--ink);
    color: #FFFFFF;
    border: 1px solid var(--ink);
    border-radius: 10px;
    padding: 0.7rem 1.2rem;
    font-weight: 600;
    transition: background 0.15s ease, transform 0.15s ease;
}

.stButton > button[kind="primary"]:hover,
.stButton > button[data-testid="stBaseButton-primary"]:hover {
    background: #1E2B4A;
    border-color: #1E2B4A;
    color: #FFFFFF;
}

.stButton > button[kind="primary"]:active,
.stButton > button[data-testid="stBaseButton-primary"]:active {
    transform: scale(0.99);
}

.stDownloadButton > button {
    background: var(--paper);
    color: var(--ink);
    border: 1px solid var(--ink);
    border-radius: 10px;
    padding: 0.65rem 1.2rem;
    font-weight: 600;
}

.stDownloadButton > button:hover {
    background: var(--ink);
    color: #FFFFFF;
    border-color: var(--ink);
}

button:focus-visible {
    outline: 3px solid var(--signal) !important;
    outline-offset: 2px;
}

/* ---------- Stats row ---------- */

.stats {
    display: flex;
    gap: 40px;
    flex-wrap: wrap;
    padding: 22px 0;
    margin: 26px 0 22px 0;
    border-top: 1px solid var(--line);
    border-bottom: 1px solid var(--line);
}

.stat-number {
    font-family: 'Bricolage Grotesque', sans-serif;
    font-size: 44px;
    font-weight: 800;
    letter-spacing: -0.03em;
    line-height: 1;
    color: var(--ink);
}

.stat-number.alert { color: var(--alert); }

.stat-label {
    margin-top: 6px;
    font-size: 14px;
    color: var(--slate);
}

/* ---------- Result banners ---------- */

.safe-box, .warning-box {
    padding: 16px 20px;
    border-radius: 10px;
    font-size: 15px;
    line-height: 1.55;
    margin-bottom: 18px;
}

.safe-box {
    background: var(--signal-soft);
    border-left: 4px solid var(--signal);
    color: #0B5F55;
}

.warning-box {
    background: var(--alert-soft);
    border-left: 4px solid var(--alert);
    color: #8A2E07;
}

.safe-box b, .warning-box b { font-weight: 600; }

/* ---------- Detected type chips ---------- */

.chips {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin: 6px 0 22px 0;
}

.chip {
    background: var(--ink);
    color: #E2E8F0;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 13px;
    padding: 5px 11px;
    border-radius: 4px;
}

.chip span { color: #7DD3C8; margin-left: 8px; }

/* ---------- Loaded status ---------- */

.status {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-size: 14px;
    color: var(--slate);
    margin-bottom: 18px;
}

.status i {
    width: 9px;
    height: 9px;
    border-radius: 50%;
    background: var(--signal);
    box-shadow: 0 0 0 4px rgba(14, 159, 142, 0.18);
}

/* ---------- Sidebar ---------- */

[data-testid="stSidebar"] {
    background: var(--ink);
}

[data-testid="stSidebar"] * {
    color: #CBD5E1;
}

[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #FFFFFF !important;
}

[data-testid="stSidebar"] hr {
    border-color: #26334F;
}

.side-brand {
    font-family: 'Bricolage Grotesque', sans-serif;
    font-size: 26px;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: #FFFFFF;
    margin-bottom: 4px;
}

.side-block {
    margin: 18px 0;
    font-size: 14px;
    line-height: 1.55;
}

.side-block .side-head {
    color: #FFFFFF;
    font-weight: 600;
    margin-bottom: 3px;
}

/* ---------- Footer ---------- */

.footer {
    text-align: center;
    color: var(--slate);
    font-size: 14px;
    padding: 36px 0 8px 0;
    line-height: 1.7;
}

.footer b { color: var(--ink); }

@media (max-width: 640px) {
    .stats { gap: 24px; }
    .stat-number { font-size: 36px; }
}

@media (prefers-reduced-motion: reduce) {
    * { transition: none !important; }
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# MODEL CONFIGURATION
# ============================================================

BASE_MODEL = "meta-llama/Llama-3.2-1B-Instruct"

# CHANGE THIS TO YOUR LOCAL ADAPTER PATH
ADAPTER_PATH = "./model"

MAX_INPUT_LENGTH = 512
MAX_NEW_TOKENS = 256


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():

    # 4-bit configuration
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        ADAPTER_PATH,
        use_fast=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.float16,
    )

    model = PeftModel.from_pretrained(
        base_model,
        ADAPTER_PATH,
    )

    model.eval()

    return tokenizer, model


# ============================================================
# SYSTEM PROMPT
# ============================================================

SYSTEM_PROMPT = (
    "You are a privacy-preserving PII detection and redaction assistant. "
    "Identify all personally identifiable information (PII) in the input "
    "and replace each PII value with its appropriate category in square "
    "brackets, such as [PERSON_NAME], [EMAIL], [PHONE_NUMBER], [ADDRESS], "
    "[USERNAME], etc. "
    "Keep all non-PII text unchanged. "
    "Return only the redacted text."
)


# ============================================================
# REDACTION FUNCTION
# ============================================================

def redact_pii(text, tokenizer, model):

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": (
                "Redact all PII from the following text:\n\n"
                + text
            ),
        },
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_INPUT_LENGTH,
    )

    device = next(model.parameters()).device

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    generated_tokens = outputs[0][
        inputs["input_ids"].shape[-1]:
    ]

    result = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True,
    )

    return result.strip()


# ============================================================
# SIMPLE PII COUNTER
# ============================================================

def count_redactions(text):

    pattern = r"\[([A-Z0-9_ -]+)\]"

    matches = re.findall(pattern, text)

    return matches


# ============================================================
# UI HELPERS (display only)
# ============================================================

def stats_row(items):
    """items: list of (value, label, is_alert)."""
    html = '<div class="stats">'
    for value, label, is_alert in items:
        cls = "stat-number alert" if is_alert else "stat-number"
        html += (
            f'<div><div class="{cls}">{value}</div>'
            f'<div class="stat-label">{label}</div></div>'
        )
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)


def type_chips(redactions):
    counts = {}
    for r in redactions:
        counts[r] = counts.get(r, 0) + 1
    html = '<div class="chips">'
    for pii_type in sorted(counts):
        html += (
            f'<div class="chip">[{pii_type}]'
            f'<span>×{counts[pii_type]}</span></div>'
        )
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="hero">'
    '<div class="main-title">PII Redactor</div>'
    '<div class="subtitle">Find and remove personal information from '
    'your text. Everything runs on your own machine.</div>'
    '<div class="demo-line">'
    'My name is <span class="redact" data-tag="PERSON_NAME">'
    'Meet Patel&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;</span>'
    ' and my email is <span class="redact" data-tag="EMAIL">'
    'meet@example.com&nbsp;&nbsp;</span>'
    '</div>'
    '</div>',
    unsafe_allow_html=True,
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        '<div class="side-brand">🛡️ PII Redactor</div>',
        unsafe_allow_html=True,
    )

    st.markdown("---")

    st.markdown(
        '<div class="side-block"><div class="side-head">🔐 Privacy</div>'
        'Your text is processed locally using your trained Llama model.'
        '</div>'
        '<div class="side-block"><div class="side-head">🤖 Model</div>'
        'Llama 3.2 1B Instruct + LoRA</div>'
        '<div class="side-block"><div class="side-head">⚡ Mode</div>'
        'Local / Offline inference</div>',
        unsafe_allow_html=True,
    )

    st.markdown("---")

    st.caption(
        "PII Redactor • Privacy by Design"
    )


# ============================================================
# LOAD MODEL
# ============================================================

try:

    with st.spinner("Loading PII model..."):

        tokenizer, model = load_model()

    st.markdown(
        '<div class="status"><i></i>PII model loaded and ready</div>',
        unsafe_allow_html=True,
    )

except Exception as e:

    st.error("Unable to load the PII model.")

    st.code(str(e))

    st.stop()


# ============================================================
# TABS
# ============================================================

tab1, tab2 = st.tabs([
    "✍️ Text Scanner",
    "📁 File Scanner"
])


# ============================================================
# TEXT SCANNER
# ============================================================

with tab1:

    st.markdown(
        "### 🔍 Scan Text for PII"
    )

    text = st.text_area(
        "Enter your text",
        height=220,
        placeholder=(
            "Example:\n\n"
            "My name is Meet Patel and my email is "
            "meet@example.com. My phone number is "
            "9876543210."
        ),
    )

    scan = st.button(
        "🛡️ Detect & Redact PII",
        type="primary",
        use_container_width=True,
    )

    if scan:

        if not text.strip():

            st.warning("Please enter some text.")

        else:

            with st.spinner(
                "AI is analyzing the text..."
            ):

                redacted = redact_pii(
                    text,
                    tokenizer,
                    model,
                )

            # ------------------------------------------------
            # FIND REDACTIONS
            # ------------------------------------------------

            redactions = count_redactions(
                redacted
            )

            unique_types = len(
                set(redactions)
            )

            total_pii = len(
                redactions
            )

            # ------------------------------------------------
            # METRICS
            # ------------------------------------------------

            stats_row([
                (total_pii, "PII detected", total_pii > 0),
                (unique_types, "PII types", False),
                (len(text.split()), "Words scanned", False),
            ])

            # ------------------------------------------------
            # RESULTS
            # ------------------------------------------------

            if total_pii == 0:

                st.markdown(
                    '<div class="safe-box">'
                    '<b>✅ No PII detected.</b><br>'
                    'The model did not identify any PII in the '
                    'supplied text.'
                    '</div>',
                    unsafe_allow_html=True
                )

            else:

                st.markdown(
                    f'<div class="warning-box">'
                    f'<b>⚠️ {total_pii} possible PII item(s) '
                    f'detected.</b>'
                    f'</div>',
                    unsafe_allow_html=True
                )

                left, right = st.columns(2, gap="large")

                with left:

                    st.markdown("### 🔎 Original Text")

                    st.text_area(
                        "Original",
                        text,
                        height=240,
                    )

                with right:

                    st.markdown("### 🛡️ Sanitized Text")

                    st.text_area(
                        "Redacted",
                        redacted,
                        height=240,
                    )

                # ------------------------------------------------
                # PII TYPES
                # ------------------------------------------------

                if redactions:

                    st.markdown(
                        "### 📋 Detected PII Types"
                    )

                    type_chips(redactions)

                # ------------------------------------------------
                # DOWNLOAD
                # ------------------------------------------------

                st.download_button(
                    label="⬇️ Download Sanitized Text",
                    data=redacted,
                    file_name="sanitized_text.txt",
                    mime="text/plain",
                    use_container_width=True,
                )


# ============================================================
# FILE SCANNER
# ============================================================

with tab2:

    st.markdown(
        "### 📁 Scan Text Files"
    )

    uploaded_file = st.file_uploader(
        "Upload a text file",
        type=[
            "txt",
            "md",
            "csv",
            "log",
        ],
    )

    if uploaded_file:

        file_bytes = uploaded_file.read()

        file_text = file_bytes.decode(
            "utf-8",
            errors="ignore",
        )

        st.success(
            f"📄 {uploaded_file.name} loaded"
        )

        if st.button(
            "🛡️ Scan File",
            type="primary",
            use_container_width=True,
        ):

            with st.spinner(
                "Scanning file..."
            ):

                sanitized = redact_pii(
                    file_text,
                    tokenizer,
                    model,
                )

            redactions = count_redactions(
                sanitized
            )

            stats_row([
                (len(redactions), "PII items detected", len(redactions) > 0),
                (len(set(redactions)), "PII types", False),
            ])

            st.markdown(
                "### 🛡️ Sanitized File"
            )

            st.text_area(
                "Sanitized content",
                sanitized,
                height=300,
            )

            st.download_button(
                "⬇️ Download Sanitized File",
                data=sanitized,
                file_name=(
                    "sanitized_"
                    + uploaded_file.name
                ),
                mime="text/plain",
                use_container_width=True,
            )


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    '<div class="footer">'
    '🛡️ <b>PII Redactor</b><br>'
    'Your data stays on your machine.'
    '</div>',
    unsafe_allow_html=True,
)
