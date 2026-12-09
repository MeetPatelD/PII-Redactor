# 🛡️ PII Redactor

A local, privacy-preserving **Personally Identifiable Information (PII) Detection & Redaction** tool powered by a QLoRA fine-tuned **Llama 3.2 1B Instruct** model. All text and file scanning runs offline on your machine so sensitive data never leaves your environment.

---

## ✨ Features

- **100% Local Inference:** Processes text and files locally using 4-bit NF4 quantization (`bitsandbytes`) with a PEFT LoRA adapter on `meta-llama/Llama-3.2-1B-Instruct`.
- **Streamlit Web Interfaces (`appNew.py` & `app.py`):**
  - **Text Scanner:** Paste arbitrary text, detect and redact PII into category placeholders (e.g., `[NAME]`, `[EMAIL]`, `[PHONE_NUMBER]`), view summary metrics and detected entity chips, and download sanitized output.
  - **File Scanner:** Upload `.txt`, `.md`, `.csv`, or `.log` files, inspect redacted content, and download `sanitized_<filename>`.
- **Interactive CLI (`cli.py`):** Terminal-based menu ("PII Shield CLI") for multi-line text sanitization and `.txt` file redaction (`<filename>_sanitized.txt`).
- **End-to-End ML Pipeline:** Includes notebooks for exploratory data analysis, QLoRA fine-tuning, and 5,000-sample evaluation.

---

## 📂 Project Structure

```text
PII-Redactor/
├── appNew.py                              # Updated Streamlit web UI (ink & paper theme, side-by-side view, type chips)
├── app.py                                 # Original Streamlit web UI
├── cli.py                                 # Interactive terminal CLI ("PII Shield CLI")
├── requirements.txt                       # Python dependencies
├── Fine_Tune_Llama_3_2_1B_PII_FULL.ipynb  # QLoRA fine-tuning notebook (Colab / T4 GPU)
├── Professional_EDA_PII_Dataset.ipynb     # Dataset quality audit, statistics & template-aware split analysis
├── Testing_and_Evaluation.ipynb           # Evaluation on 5,000 test examples & error analysis
├── model/                                 # LoRA adapter config, tokenizer, and adapter weights (adapter_model.safetensors gitignored)
├── mo/                                    # Merged model config, generation config, and tokenizer (model.safetensors gitignored)
├── datasets/
│   ├── Arpan_PII_Redaction_Dataset.json   # 10,000 synthetic examples
│   ├── Jainil_PII_Redaction_Dataset.json  # 10,000 synthetic examples
│   ├── Meet_PII_Redaction_Dataset.json    # 10,000 synthetic examples
│   ├── Mehal_PII_Redaction_Dataset.json   # 10,000 synthetic examples
│   ├── Vish_PII_Redaction_Dataset.json    # 10,000 synthetic examples
│   └── Merged_Validated_Dataset/
│       ├── merged_all_5_datasets.json     # 49,803 combined examples
│       ├── merged_reduced_dataset.json    # 19,803 curated examples used for EDA & training
│       ├── pii_test_5000.json             # 5,000-example evaluation split
│       ├── find_duplicates.py             # Script to detect duplicate JSON records
│       ├── delete_duplicates.py           # Script to remove duplicate JSON records
│       └── Images/                        # Dataset validation screenshots
├── Evaluation_Results/
│   └── PII_Redactor_Evaluation_Results.json  # Stored predictions & ground truth for 5,000 test samples
├── PPT/
│   ├── PII_Redactor_Presentation.pptx
│   ├── PII_Redactor_Presentation.pdf
│   ├── WebApp1.png
│   └── WebApp2.png
├── MinorProject_PII-Redactor.docx         # Minor project report
└── MinorProject_PII-Redactor.pdf          # Minor project report (PDF)
```

---

## 🏷️ Supported PII Categories

The curated training dataset (`datasets/Merged_Validated_Dataset/merged_reduced_dataset.json`) covers **16 PII categories** across **53,833 annotated entities**:

| Category | Entity Count | Category | Entity Count |
|---|---:|---|---:|
| `NAME` | 7,921 | `POSTAL_CODE` | 2,807 |
| `EMAIL` | 4,688 | `USERNAME` | 2,743 |
| `PHONE` | 4,449 | `IP_ADDRESS` | 2,712 |
| `ADDRESS` | 3,613 | `DATE_OF_BIRTH` | 2,638 |
| `ORGANIZATION` | 3,569 | `CREDIT_CARD_NUMBER` | 2,554 |
| `LOCATION` | 2,990 | `URL` | 2,443 |
| `ACCOUNT_NUMBER` | 2,940 | `UPI_ID` | 2,428 |
| `GOVERNMENT_ID` | 2,911 | `ID_NUMBER` | 2,427 |

---

## ⚙️ Installation & Setup

### Prerequisites
- Python 3.10+
- CUDA-capable GPU (recommended for 4-bit `bitsandbytes` NF4 quantization)
- Hugging Face account with access granted to [`meta-llama/Llama-3.2-1B-Instruct`](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct)
- Trained LoRA adapter weights placed in `./model/` (`adapter_model.safetensors` is excluded via `.gitignore`; run `Fine_Tune_Llama_3_2_1B_PII_FULL.ipynb` or place your trained adapter weights into `./model/` before running inference)

### 1. Create a Virtual Environment & Install Dependencies

```bash
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

`requirements.txt` installs: `streamlit`, `torch`, `transformers`, `peft`, `accelerate`, `bitsandbytes`, and `sentencepiece`.

### 2. Authenticate with Hugging Face

Because `app.py`, `appNew.py`, and `cli.py` load the base model `meta-llama/Llama-3.2-1B-Instruct` from Hugging Face on startup (or from your local Hugging Face cache), ensure you are logged in:

```bash
huggingface-cli login
```

---

## 🚀 Usage

### Web App (Streamlit)

Run the updated Streamlit interface (`appNew.py`) or the classic interface (`app.py`):

```bash
streamlit run appNew.py
```

Or:

```bash
streamlit run app.py
```

Both apps provide:
1. **Text Scanner:** Enter text, click **Detect & Redact PII**, review detected entity counts/types, and download `sanitized_text.txt`.
2. **File Scanner:** Upload a `.txt`, `.md`, `.csv`, or `.log` file, click **Scan File**, and download the sanitized file.

> **Note:** Both apps configure `MAX_INPUT_LENGTH = 512` and `MAX_NEW_TOKENS = 256` with deterministic decoding (`do_sample=False`).

### Command-Line Interface (CLI)

```bash
python cli.py
```

From the interactive **PII Shield CLI** menu:
- **Option 1 (`Sanitize text`):** Enter multi-line text and type `END` on a new line to run redaction.
- **Option 2 (`Sanitize TXT file`):** Provide the path to a `.txt` file; outputs the redacted result to `<filename>_sanitized.txt` in the same directory.
- **Option 3 (`Exit`):** Quit the CLI.

---

## 📊 Dataset & Fine-Tuning Details

### Dataset (`Professional_EDA_PII_Dataset.ipynb`)
- **Source corpus:** 5 contributor datasets (10,000 examples each) merged into `merged_all_5_datasets.json` (49,803 examples) and reduced to `merged_reduced_dataset.json` (**19,803 examples**, **16 PII categories**, **1–10 entities per example**, mean **2.72**).
- **Schema:** Each JSON record contains `id`, `text`, `redacted_text`, `pii_entities` (`type`, `value`, `tag`), and `category_count`.
- **Integrity:** 0 missing values, 0 exact original-text duplicates, and **100.00%** exact reconstruction pass rate across all 19,803 records.

### Fine-Tuning (`Fine_Tune_Llama_3_2_1B_PII_FULL.ipynb`)
- **Base Model:** `meta-llama/Llama-3.2-1B-Instruct`
- **Method:** 4-bit QLoRA (`nf4`, double quantization, `float16` compute dtype) via `peft` + `trl.SFTTrainer`
- **LoRA Config (`model/adapter_config.json`):** `r=32`, `lora_alpha=64`, `lora_dropout=0.05`, target modules: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`
- **Training Split & Hyperparameters:** 17,822 train / 1,981 validation examples (90/10 split), 1 epoch (1,114 steps), per-device batch size 4, gradient accumulation 4 (effective batch size 16), learning rate `2e-4` (cosine schedule, 3% warmup), `max_length=512`, `paged_adamw_8bit` optimizer on an NVIDIA Tesla T4 GPU.

---

## 📈 Evaluation Results (`Testing_and_Evaluation.ipynb`)

Evaluated on **5,000 test examples** (`datasets/Merged_Validated_Dataset/pii_test_5000.json`) containing **13,476 ground-truth entities** (11,463 predicted entities; ~1.60 s/example):

- **Exact Sentence Redaction Accuracy:** **61.56%** (3,078 / 5,000 exact matches)
- **Entity-Level Evaluation (Strict Label Match):**
  - **Precision:** **92.58%** (10,613 TP / 850 FP)
  - **Recall:** **78.75%** (2,863 FN)
  - **F1 Score:** **85.11%**

Top-performing categories by F1 include `UPI_ID` (0.9831), `ADDRESS` (0.9818), `IP_ADDRESS` (0.9748), `URL` (0.9656), `CREDIT_CARD_NUMBER` (0.9620), and `ACCOUNT_NUMBER` (0.9431). Note that a portion of strict-label mismatches stems from prompt-induced tag variants (e.g., predicting `[EMAIL_ADDRESS]` or `[PHONE_NUMBER]` instead of the dataset labels `[EMAIL]` or `[PHONE]`).

---

## 🖼️ Web App Previews

Screenshots of the web application and slides are available in [`PPT/`](PPT/):
- [`PPT/WebApp1.png`](PPT/WebApp1.png)
- [`PPT/WebApp2.png`](PPT/WebApp2.png)
- [`PPT/PII_Redactor_Presentation.pdf`](PPT/PII_Redactor_Presentation.pdf)
- [`MinorProject_PII-Redactor.pdf`](MinorProject_PII-Redactor.pdf)
