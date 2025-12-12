import os
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

load_dotenv()

modelo= ChatAnthropic(
        model=os.getenv("ANTHROPIC_MODEL", "claude-3-5-haiku-latest"),
        temperature=0.7,  
        max_tokens=1024,
        max_retries=3,
    )

# Histórico da conversa
historico = [
    SystemMessage(content="Você é um professor de história. Responda em português."),
    HumanMessage(content="Quem descobriu o Brasil?"),
    AIMessage(content="O Brasil foi oficialmente descoberto por Pedro Álvares Cabral em 22 de abril de 1500."),
    HumanMessage(content="E em que cidade ele desembarcou?"),
]

# O modelo tem acesso a todo o histórico
resposta = modelo.invoke(historico)
print(resposta.content)
# Saída: Pedro Álvares Cabral desembarcou na região que hoje é Porto Seguro, na Bahia.