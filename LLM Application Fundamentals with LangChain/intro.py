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

print(generate_explanation("Digital Twin"))

