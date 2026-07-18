from dotenv import load_dotenv
load_dotenv()

from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# Define the prompt template

prompt = ChatPromptTemplate.from_template(
    "Explain {topic} in simple terms."
)

# define model
model = ChatMistralAI(
    model = "mistral-small-2506"
)


# Define the output parser

parser = StrOutputParser()

# Define the sequence runnable

chain = prompt | model | parser

result = chain.invoke("Deep laerning")

print(result)