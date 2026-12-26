import json

from ragas.llms import llm_factory
from ragas.metrics.collections import ContextPrecision, ContextUtilization
from ragas.metrics import LLMContextPrecisionWithoutReference, LLMContextPrecisionWithReference, NonLLMContextPrecisionWithReference, IDBasedContextPrecision
from ragas import SingleTurnSample
# creating metric
scorer = ContextPrecision(llm=llm)
scorer_utlization = ContextUtilization(llm=llm)
scorer_llm_precision = LLMContextPrecisionWithoutReference(llm=llm)
scorer_llm_precision_ref = LLMContextPrecisionWithReference(llm=llm)
scorer_non_llm_precision_with_context = NonLLMContextPrecisionWithReference() # no llm required
scorer_id_precision = IDBasedContextPrecision()
#Evaluate

#ContextPrecision (with ref)
async def run_eval():
    result = await scorer.ascore(
        user_input="Where is the Eiffel Tower located?",
        reference="The Eiffel Tower is located in Paris.",
        retrieved_contexts={json.retrieved}
    )
    print("score:", result.value)
# ContextUtlization
async def run_utlization_eval():
    result1 = await scorer_utlization.ascore(
        user_input="Where is the Eiffel Tower located?",
        response="The Eiffel Tower is located in Paris.",
        retrieved_contexts=[
            "The Brandenburg Gate is located in Berlin.", # cuz the rank of irrelevant chunk is above than relevant so the utlization decreses
            "The Eiffel Tower is located in Paris."
        ]
    )
    print("score1:", result1.value)
# LLMContextPrecision (without ref)
sample = SingleTurnSample(
        user_input="Where is the Eiffel Tower located?",
        response="The Eiffel Tower is located in Paris.",
        retrieved_contexts=[
            "The Eiffel Tower is located in Paris.",
            "The Brandenburg Gate is located in Berlin." # cuz the rank of irrelevant chunk is above than relevant so the utlization decreses
        ])

# LLMContextPrecision (with ref)
sample_ref = SingleTurnSample(
        user_input="Where is the Eiffel Tower located?",
        reference="The Eiffel Tower is located in Delhi.",
        retrieved_contexts=[
            "The Eiffel Tower is located in Paris."
            # "The Eiffel Tower is located in Paris."
        ])
# NonLLMContextPrecision with ref
sample_non_llm = SingleTurnSample(
        reference_contexts= ["Paris is the capital of France.", "The Eiffel Tower is one of the most famous landmarks in Paris."],
        retrieved_contexts=["The Eiffel Tower is located in Paris."]
)

# ID based context precision for docs

sample_doc_ids = SingleTurnSample(
        reference_context_ids=["doc1", "doc2", "doc3"],
        retrieved_context_ids=["doc1", "doc4", "doc10"]
)

#Precision -> response vs ground_truth
# await run_eval()
# Utilization -> res vs context
# await run_utlization_eval()
# Precision without ref -> uses llm to compare each retrived_contexts with response
# await scorer_llm_precision.single_turn_ascore(sample)
# Precision with ref -> uses llm to compare each retrived_context with refrence
# await scorer_llm_precision_ref.single_turn_ascore(sample_ref) # this is hallucinating

#Non llm context precision with ref -> uses non llm apprach like manhattan dist and compare each retrieved context with refrence context
# await scorer_non_llm_precision_with_context.single_turn_ascore(sample_non_llm)

# ID based context precision -> compare retrieved ids and refrence ids (pdfs)
# await scorer_id_precision.single_turn_ascore(sample_doc_ids)
