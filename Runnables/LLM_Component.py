class myLLM:
    def __init__(self):
        print("LLM component initialized")
    
    def predict(self, query):
        return "This is a dummy response to the query: " + query
    
llm = myLLM()
response = llm.predict("What is the capital of France?")
print(response)


class myPromptTemplate:
    def __init__(self, template, input_variables):
        self.template = template
        self.input_variables = input_variables

    
    def format(self, **kwargs):
        return self.template.format(**kwargs)

template = myPromptTemplate(
    template = "What is the capital of {country}?",
    input_variables = ['country']
)

prompt = template.format(country="France")
print(prompt)