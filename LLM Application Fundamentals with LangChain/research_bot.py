
from langchain.chat_models import init_chat_model
from langchain_core.prompts import PromptTemplate
import gradio as gr

# 1. Define the prompt template
prompt_template_str = """
Explain {concept} in the world of AI research
using a well-detailed and easy-to-understand explanation.

Cover the important principles, applications,
methodologies, challenges, and relevance.

Keep the explanation within 100 words.
"""

prompt_template = PromptTemplate.from_template(
    prompt_template_str
)

# 2. Initialize the OpenAI model
model = init_chat_model(
    "gpt-4o-mini",
    model_provider="openai"
)

# 3. Define the generation function
def generate_explanation(concept):

    prompt = prompt_template.format(
        concept=concept
    )

    response = model.invoke(prompt)

    return response.content


# 4. Build the Gradio interface
demo = gr.Interface(
    fn=generate_explanation,
    inputs=gr.Textbox(
        label="Input Concept",
        placeholder="Enter an AI research concept...",
        lines=1
    ),
    outputs=gr.Textbox(
        label="Generated Explanation",
        lines=5
    ),
    flagging_mode="never",
    title="AI Research Explanation Generator",
    description="Enter an AI concept to generate a concise explanation."
)

# 5. Launch the application
if __name__ == "__main__":
    demo.launch()
