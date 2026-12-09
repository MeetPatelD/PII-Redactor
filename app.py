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
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>

.stApp {
    background: #f7f9fc;
}

.main-title {
    font-size: 44px;
    font-weight: 800;
    color: #2563eb;
}

.subtitle {
    font-size: 17px;
    color: #64748b;
    margin-bottom: 30px;
}

.card {
    background: white;
    padding: 24px;
    border-radius: 16px;
    border: 1px solid #e5e7eb;
    box-shadow: 0 4px 15px rgba(0,0,0,0.04);
    margin-bottom: 20px;
}

.metric {
    background: white;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #e5e7eb;
    text-align: center;
}

.metric-number {
    font-size: 32px;
    font-weight: 800;
    color: #2563eb;
}

.metric-label {
    color: #64748b;
    font-size: 14px;
}

.pii-box {
    background: #fee2e2;
    border-left: 5px solid #dc2626;
    padding: 15px;
    border-radius: 10px;
}

.safe-box {
    background: #ecfdf5;
    border: 1px solid #a7f3d0;
    padding: 18px;
    border-radius: 12px;
    color: #065f46;
    font-weight: 600;
}

.warning-box {
    background: #fffbeb;
    border: 1px solid #fde68a;
    padding: 18px;
    border-radius: 12px;
    color: #92400e;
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

    import re

    pattern = r"\[([A-Z0-9_ -]+)\]"

    matches = re.findall(pattern, text)

    return matches


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="main-title">🛡️ PII Redactor</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Local AI-powered PII Detection & Redaction'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown("## 🛡️ PII Redactor")

    st.markdown("---")

    st.markdown("### 🔐 Privacy")

    st.write(
        "Your text is processed locally using "
        "your trained Llama model."
    )

    st.markdown("---")

    st.markdown("### 🤖 Model")

    st.write("Llama 3.2 1B Instruct + LoRA")

    st.markdown("---")

    st.markdown("### ⚡ Mode")

    st.write("Local / Offline inference")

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

    st.success("🟢 PII model loaded")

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

            col1, col2, col3 = st.columns(3)

            with col1:

                st.markdown(
                    f"""
                    <div class="metric">
                        <div class="metric-number">
                            {total_pii}
                        </div>
                        <div class="metric-label">
                            PII Detected
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            with col2:

                st.markdown(
                    f"""
                    <div class="metric">
                        <div class="metric-number">
                            {unique_types}
                        </div>
                        <div class="metric-label">
                            PII Types
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            with col3:

                st.markdown(
                    f"""
                    <div class="metric">
                        <div class="metric-number">
                            {len(text.split())}
                        </div>
                        <div class="metric-label">
                            Words Scanned
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            st.markdown("<br>", unsafe_allow_html=True)

            # ------------------------------------------------
            # RESULTS
            # ------------------------------------------------

            if total_pii == 0:

                st.markdown(
                    """
                    <div class="safe-box">
                    ✅ No PII detected.
                    <br><br>
                    The model did not identify any PII
                    in the supplied text.
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            else:

                st.markdown(
                    f"""
                    <div class="warning-box">
                    ⚠️ {total_pii} possible PII item(s)
                    detected.
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.markdown("### 🔎 Original Text")

                st.text_area(
                    "Original",
                    text,
                    height=200,
                )

                st.markdown("### 🛡️ Sanitized Text")

                st.text_area(
                    "Redacted",
                    redacted,
                    height=200,
                )

                # ------------------------------------------------
                # PII TYPES
                # ------------------------------------------------

                if redactions:

                    st.markdown(
                        "### 📋 Detected PII Types"
                    )

                    cols = st.columns(
                        min(4, len(set(redactions)))
                    )

                    for i, pii_type in enumerate(
                        sorted(set(redactions))
                    ):

                        with cols[
                            i % len(cols)
                        ]:

                            st.info(
                                f"[{pii_type}]"
                            )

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

            st.metric(
                "PII items detected",
                len(redactions),
            )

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
    """
    <br><br>
    <div style="text-align:center;color:#94a3b8;">
        🛡️ <b>PII Redactor</b><br>
        Your data stays on your machine.
    </div>
    """,
    unsafe_allow_html=True,
)