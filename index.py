import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from langchain_classic.chains import LLMChain, LLMMathChain
from langchain_community.utilities.wikipedia import WikipediaAPIWrapper
from langchain_classic.agents.agent_types import AgentType
from langchain_classic.agents import Tool, initialize_agent
from langchain_community.callbacks import StreamlitCallbackHandler
import re


load_dotenv()

model = ChatGroq(model="llama-3.1-8b-instant")

st.title("Text to math problem solver")

wikipedia_wrapper = WikipediaAPIWrapper()

def wikipedia_tool_func(query):
    try:
        result = wikipedia_wrapper.run(query)
        return str(result) if result else "No information found."
    except Exception as e:
        return f"Unable to search Wikipedia: {str(e)}"

wikipedia_tool = Tool(
    name="Wikipedia",
    func=wikipedia_tool_func,
    description="Search Wikipedia for factual information. Use for: biographies, history, general knowledge, current events. DO NOT use for math questions."
)

match_chain = LLMMathChain.from_llm(llm=model, verbose=False)

def math_tool_func(question):
    try:
        math_expr = ''.join(re.findall(r'[\d\+\-\*\/\(\)\.\s]+', question))
        if not math_expr.strip():
            return match_chain.run(question)
        
        result = eval(math_expr)
        return f"Answer: {result}"
    except Exception as e:
        response = match_chain.run(question)
        answer_match = re.search(r'(?:Answer|Result|answer|result):\s*([0-9.]+)', response)
        if answer_match:
            return f"Answer: {answer_match.group(1)}"
        return response

calculator_tool = Tool(
    name="Calculator",
    func=math_tool_func,
    description="Solves math problems. Use ONLY when question contains numbers and math operations (+, -, *, /, parentheses). Example: '5*10', '100+50-20'. This is the primary tool for any mathematical calculation."
)

prompt = """
You are an agent that routes questions to the appropriate tool.

IMPORTANT ROUTING RULES:
1. If the question contains math expressions (numbers, +, -, *, /, parentheses), use ONLY Calculator tool
2. If the question asks for factual information, biography, history, or general knowledge, use Wikipedia tool
3. Only use Reasoning tool for logic puzzles or abstract reasoning that needs no external data

Question: {question}

Think step by step:
- Does it contain mathematical operations? -> Use Calculator
- Does it need factual/external information? -> Use Wikipedia  
- Does it need logical reasoning? -> Use Reasoning

Answer:
"""

prompt_template = PromptTemplate.from_template(prompt)

chain = LLMChain(llm=model, prompt=prompt_template)

Reasoning = Tool(
    name="Reasoning",
    func=chain.run,
    description="A tool used ONLY for complex reasoning problems and logical deduction that don't require factual knowledge. Do NOT use this for math or general knowledge questions."
)

# Build the agent with the tools
agent = initialize_agent(
    tools=[calculator_tool, wikipedia_tool, Reasoning],
    llm=model,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,    
    verbose=False,
    callbacks=[StreamlitCallbackHandler(st.container())],
    handle_parsing_errors=True,
    max_iterations=5,
    early_stopping_method="generate"
)

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "You are a helpful assistant that can solve mathematical problems."}
    ]

question = st.text_input("Ask a math question", key="input")

if st.button('Submit'):
    if question:
        try:
            with st.spinner("Thinking..."):
                st.session_state.messages.append({"role": "user", "content": question})
                st_cb = StreamlitCallbackHandler(st.container(), expand_new_thoughts=False)
                
                try:
                    response = agent.run(question, callbacks=[st_cb])
                except Exception as agent_error:
                    # If agent fails, try to extract useful info from error
                    response = f"I encountered an issue processing your question. Please try rephrasing it."
                    st.warning(f"Agent error: {str(agent_error)[:100]}")
                
                st.session_state.messages.append({"role": "assistant", "content": response})

        except Exception as e:
            st.error(f"An error occurred: {str(e)[:200]}")
    else:
        st.warning("Please enter a question before submitting.")

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])