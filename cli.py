import os
import re
import sys
import torch

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import PeftModel


# ============================================================
# CONFIGURATION
# ============================================================

BASE_MODEL = "meta-llama/Llama-3.2-1B-Instruct"
ADAPTER_PATH = "./model"

SYSTEM_PROMPT = (
    "You are a privacy-preserving PII detection and redaction assistant. "
    "Identify personally identifiable information and replace each PII value "
    "with its appropriate category in square brackets. "
    "Keep all non-PII text unchanged. "
    "Return only the redacted text."
)


# ============================================================
# COLORS
# ============================================================

RESET = "\033[0m"
BOLD = "\033[1m"
CYAN = "\033[96m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
BLUE = "\033[94m"
WHITE = "\033[97m"
GRAY = "\033[90m"


# ============================================================
# LOAD MODEL
# ============================================================

def load_model():
    print(f"{CYAN}Loading PII Shield model...{RESET}")
    print(f"{GRAY}This may take a few seconds...{RESET}\n")

    if not os.path.exists(ADAPTER_PATH):
        print(
            f"{RED}ERROR: Model folder not found:{RESET} "
            f"{ADAPTER_PATH}"
        )
        sys.exit(1)

    if not os.path.exists(
        os.path.join(ADAPTER_PATH, "adapter_config.json")
    ):
        print(
            f"{RED}ERROR: adapter_config.json not found in ./model{RESET}"
        )
        print(
            "Make sure you copied the LoRA adapter folder into ./model"
        )
        sys.exit(1)

    # 4-bit quantization
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            ADAPTER_PATH,
            use_fast=True,
        )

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

    except Exception as e:
        print(f"{RED}Failed to load model.{RESET}")
        print(f"\n{e}")
        sys.exit(1)

    print(f"{GREEN}✓ Model loaded successfully{RESET}\n")

    return tokenizer, model


# ============================================================
# REDACT TEXT
# ============================================================

def redact_text(text, tokenizer, model):
    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": text,
        },
    ]

    # Create the chat prompt first
    prompt = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=False,
    )

    # Tokenize the prompt
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
    )

    # Move tensors to the model's device
    inputs = {
        key: value.to(model.device)
        for key, value in inputs.items()
    }

    # Remember where the input ends
    input_length = inputs["input_ids"].shape[-1]

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    # Get only newly generated tokens
    generated_tokens = outputs[0][input_length:]

    result = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True,
    )

    return result.strip()


# ============================================================
# DETECT PII CATEGORIES
# ============================================================

def get_detected_categories(redacted_text):
    categories = re.findall(
        r"\[([A-Z0-9_ -]+)\]",
        redacted_text,
    )

    # Remove duplicates while keeping order
    unique_categories = []

    for category in categories:
        category = category.strip()

        if category not in unique_categories:
            unique_categories.append(category)

    return unique_categories


# ============================================================
# DISPLAY RESULT
# ============================================================

def display_result(original, sanitized):
    categories = get_detected_categories(sanitized)

    print("\n" + "=" * 65)
    print(f"{BOLD}{CYAN}SANITIZED TEXT{RESET}")
    print("=" * 65)

    print(f"\n{GREEN}{sanitized}{RESET}")

    print("\n" + "-" * 65)

    if categories:
        print(f"{BOLD}{YELLOW}DETECTED PII{RESET}")

        for category in categories:
            print(f"  {RED}•{RESET} {category}")

        print(
            f"\n{BOLD}Total PII categories:{RESET} "
            f"{len(categories)}"
        )

    else:
        print(
            f"{GREEN}✓ No PII detected{RESET}"
        )

    print("=" * 65)


# ============================================================
# OPTION 1 — TEXT INPUT
# ============================================================

def sanitize_text(tokenizer, model):
    print("\n" + "=" * 65)
    print(f"{BOLD}{CYAN}TEXT SANITIZER{RESET}")
    print("=" * 65)

    print(
        "\nEnter the text you want to sanitize."
    )
    print(
        f"{GRAY}Type END on a new line when finished.{RESET}\n"
    )

    lines = []

    while True:
        try:
            line = input()

            if line.strip() == "END":
                break

            lines.append(line)

        except KeyboardInterrupt:
            print("\n")
            return

    text = "\n".join(lines).strip()

    if not text:
        print(f"{YELLOW}No text entered.{RESET}")
        return

    print(f"\n{CYAN}Scanning for PII...{RESET}")

    sanitized = redact_text(
        text,
        tokenizer,
        model,
    )

    display_result(text, sanitized)


# ============================================================
# OPTION 2 — TXT FILE
# ============================================================

def sanitize_file(tokenizer, model):
    print("\n" + "=" * 65)
    print(f"{BOLD}{CYAN}FILE SANITIZER{RESET}")
    print("=" * 65)

    path = input(
        "\nEnter path to TXT file: "
    ).strip()

    # Remove quotes if user pasted a quoted path
    path = path.strip('"').strip("'")

    if not os.path.exists(path):
        print(
            f"{RED}ERROR: File not found.{RESET}"
        )
        return

    if not path.lower().endswith(".txt"):
        print(
            f"{YELLOW}Warning: This CLI currently supports "
            f"TXT files only.{RESET}"
        )
        return

    try:
        with open(
            path,
            "r",
            encoding="utf-8",
        ) as file:
            text = file.read()

    except Exception as e:
        print(
            f"{RED}Could not read file:{RESET} {e}"
        )
        return

    if not text.strip():
        print(
            f"{YELLOW}The file is empty.{RESET}"
        )
        return

    print(
        f"\n{CYAN}Scanning {os.path.basename(path)}...{RESET}"
    )

    sanitized = redact_text(
        text,
        tokenizer,
        model,
    )

    display_result(text, sanitized)

    # Save sanitized file
    directory = os.path.dirname(path)

    if not directory:
        directory = "."

    filename = os.path.basename(path)

    name, extension = os.path.splitext(filename)

    output_path = os.path.join(
        directory,
        f"{name}_sanitized{extension}",
    )

    try:
        with open(
            output_path,
            "w",
            encoding="utf-8",
        ) as file:
            file.write(sanitized)

        print(
            f"\n{GREEN}✓ Sanitized file saved:{RESET}"
        )
        print(
            f"{BLUE}{output_path}{RESET}"
        )

    except Exception as e:
        print(
            f"{RED}Could not save output file:{RESET} {e}"
        )


# ============================================================
# MAIN MENU
# ============================================================

def show_banner():
    print("\n")

    print(
        f"{CYAN}{BOLD}"
        "╔════════════════════════════════════════════════════════════╗"
        f"{RESET}"
    )

    print(
        f"{CYAN}{BOLD}"
        "║                    PII SHIELD CLI                         ║"
        f"{RESET}"
    )

    print(
        f"{CYAN}{BOLD}"
        "║          Local PII Detection & Redaction                  ║"
        f"{RESET}"
    )

    print(
        f"{CYAN}{BOLD}"
        "╚════════════════════════════════════════════════════════════╝"
        f"{RESET}"
    )

    print(
        f"\n{GRAY}"
        "Your text is processed locally using your fine-tuned model."
        f"{RESET}\n"
    )


def main():
    show_banner()

    tokenizer, model = load_model()

    while True:

        print("\n" + "=" * 65)
        print(f"{BOLD}MAIN MENU{RESET}")
        print("=" * 65)

        print(f"\n{GREEN}1.{RESET} Sanitize text")
        print(f"{GREEN}2.{RESET} Sanitize TXT file")
        print(f"{GREEN}3.{RESET} Exit")

        choice = input(
            f"\n{BOLD}Choose an option:{RESET} "
        ).strip()

        if choice == "1":
            sanitize_text(
                tokenizer,
                model,
            )

        elif choice == "2":
            sanitize_file(
                tokenizer,
                model,
            )

        elif choice == "3":
            print(
                f"\n{GREEN}Thank you for using PII Shield.{RESET}"
            )
            print(
                f"{GRAY}Goodbye!{RESET}\n"
            )
            break

        else:
            print(
                f"{YELLOW}Invalid option. "
                f"Please choose 1, 2, or 3.{RESET}"
            )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()

