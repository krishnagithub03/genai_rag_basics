from langchain_core.prompts import PromptTemplate
from langchain_core.load import dumps ,loads
template = PromptTemplate(
    template="""You are a helpful assistant that explains research papers in a {style} style and provides {length} responses. Explain the key concepts and contributions of the paper "{paper}" in a way that is easy to understand for someone new to the topic.
    """,
    input_variables=["style", "length", "paper"],
)
# Save
json_str = dumps(template)
with open("paper_summary_template.json", "w") as f:
    f.write(json_str)

# Load back
with open("paper_summary_template.json", "r") as f:
    loaded_template = loads(f.read())

print("Template saved and loaded successfully.")
print(loaded_template)
