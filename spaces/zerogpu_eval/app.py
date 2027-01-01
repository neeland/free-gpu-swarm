import json
import os

import gradio as gr
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

import spaces

REPO = os.environ["SWARM_REPO"]
TOKEN = os.environ.get("HF_TOKEN")


def swarm_info():
    with open(hf_hub_download(REPO, "swarm.json", token=TOKEN, force_download=True)) as f:
        st = json.load(f)
    workers = ", ".join(f"{w['platform']}:{w['merges']}" for w in st["workers"].values())
    return f"version {st['version']} | {st['tokens']:,} tokens | merges by platform: {workers}"


def load():
    tok = AutoTokenizer.from_pretrained(REPO, subfolder="global", token=TOKEN)
    model = AutoModelForCausalLM.from_pretrained(REPO, subfolder="global", token=TOKEN,
                                                 torch_dtype=torch.float16, force_download=True)
    return tok, model.to("cuda")


@spaces.GPU(duration=60)
def generate(prompt, max_new_tokens):
    tok, model = load()  # always the newest global weights
    ids = tok(prompt, return_tensors="pt").to("cuda")
    out = model.generate(**ids, max_new_tokens=int(max_new_tokens), do_sample=True, top_p=0.9, temperature=0.8)
    return tok.decode(out[0], skip_special_tokens=True)


with gr.Blocks() as demo:
    gr.Markdown(f"# gpu-swarm: `{REPO}`")
    info = gr.Markdown(swarm_info())
    prompt = gr.Textbox(value="The history of the printing press", label="Prompt")
    n = gr.Slider(16, 256, value=96, step=16, label="New tokens")
    out = gr.Textbox(label="Sample", lines=8)
    gr.Button("Generate").click(generate, [prompt, n], out).then(swarm_info, None, info)

demo.launch()
