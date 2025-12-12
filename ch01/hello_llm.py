# hello_llm.py
import os
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage

# Carregar variáveis de ambiente do arquivo .env
load_dotenv()

# Criar instância do modelo
modelo = ChatAnthropic(
    model=os.getenv("ANTHROPIC_MODEL", "claude-3-5-haiku-latest"),
    temperature=0,  # 0 = determinístico, 1 = criativo
    max_tokens=1024,
    max_retries=3,
)

# Criar uma mensagem do usuário
while True:
    user_input = input("Digite sua pergunta (ou 'sair' para encerrar): ")
    if user_input.lower() == 'sair':
        break
    mensagem = HumanMessage(content=user_input)
    # Invocar o modelo
    resposta = modelo.invoke([mensagem])
    # Exibir a resposta
    print(f"Resposta do modelo: {resposta.content}")