import torch
import gradio as gr
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import pandas as pd

# Load language JSON
language_df = pd.read_json("language.json")

# Create mapping: Language → Code
lang_dict = dict(zip(language_df["Language"], language_df["FLORES-200 code"]))

# Model
model_name = "facebook/nllb-200-distilled-600M"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
)

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
model.eval()


# Translation function
def translate(text, src_lang_name, tgt_lang_name):
    src_code = lang_dict[src_lang_name]
    tgt_code = lang_dict[tgt_lang_name]

    tokenizer.src_lang = src_code

    inputs = tokenizer(text, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            forced_bos_token_id=tokenizer.convert_tokens_to_ids(tgt_code),
            max_length=200,
            num_beams=4
        )

    return tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]


# 🌐 Gradio UI
demo = gr.Interface(
    fn=translate,
    inputs=[
        gr.Textbox(label="Enter Text"),
        gr.Dropdown(choices=list(lang_dict.keys()), value="English", label="Source Language"),
        gr.Dropdown(choices=list(lang_dict.keys()), value="Hindi", label="Target Language"),
    ],
    outputs=gr.Textbox(label="Translated Text"),
    title="🌍 Multi-language Translator (NLLB-200)",
    description="Translate between 200+ languages using Meta NLLB Model"
)

# Run app
if __name__ == "__main__":
    demo.launch()