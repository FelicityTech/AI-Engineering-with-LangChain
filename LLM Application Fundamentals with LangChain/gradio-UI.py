# Your code goes here
from langchain.chat_models import init_chat_model
from langchain_core.prompts import PromptTemplate
# from dotenv import load_dotenv
# load_dotenv()
prompt_template_str = """Explain {concept} clearly and intuitively in under 100 words. Tailor the explanation to my background in AI/ML engineering and research and my interest in agentic AI. Personalize naturally, only where it helps understanding."""
prompt_template = PromptTemplate.from_template(prompt_template_str)




model = init_chat_model("gpt-4o-mini", model_provider="openai")

def generate_explanation(input):
  prompt = prompt_template.format(concept=input)
  response = model.invoke(prompt)

  return response.text

import gradio as gr
demo = gr.Interface(fn=generate_explanation, inputs=gr.Textbox(label="Input Text", lines=1), outputs=gr.Textbox(label="Response", lines=5), flagging_mode="never", title="LLM Demo", description="This is a demo of a simple LLM application")

demo.launch()
