import os
from dotenv import load_dotenv
import getpass
import os
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate

load_dotenv()
if "GROQ_API_KEY" not in os.environ:
    os.environ["GROQ_API_KEY"] = getpass.getpass("Enter your Groq API key: ")


def get_llm_response(prompt_text,user_input):
    
    llm= ChatGroq( temperature=0, model_name ="openai/gpt-oss-20b")
    template= [
        ("system",prompt_text),
        ("human",user_input)
    ]
    llm_response= llm.invoke(template)
    return llm_response.content


if __name__ == "__main__":
    test_response = get_llm_response(
        "You are a car mechanic expert. Reply with a single word.", 
        "My car is blowing thick black smoke from the exhaust."
    )
    print(f"LLM Response: {test_response}")