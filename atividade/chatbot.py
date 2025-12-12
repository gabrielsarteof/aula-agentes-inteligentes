# /src/chatbot.py
# Gabriel ²: Gabriel Barboza Sarte & Gabriel Oliveira Natalli Augusto
# Estudo de caso: Chatbot CRUD de Produtos com LangGraph
# Pratica conceitos dos capítulos 1, 2, 3, 5 e 6 do tutorial LangChain/LangGraph

import os
import sqlite3
import operator
from typing import TypedDict, Annotated, Literal, Optional
from dotenv import load_dotenv

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage, AnyMessage
from langchain_core.tools import tool
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.runnables import RunnableConfig

load_dotenv()

# === CONFIGURAÇÃO DO BANCO DE DADOS ===

DB_PATH = os.path.join(os.path.dirname(__file__), "produtos.db")


def inicializar_banco():
    """Cria a tabela de produtos se não existir."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS produtos (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            nome TEXT NOT NULL,
            preco REAL NOT NULL,
            estoque INTEGER NOT NULL
        )
    """)
    conn.commit()
    conn.close()


def get_conexao():
    """Retorna uma conexão com o banco de dados."""
    return sqlite3.connect(DB_PATH)


# === SCHEMAS PYDANTIC PARA VALIDAÇÃO (Cap 3) ===

class ProdutoInput(BaseModel):
    nome: str = Field(description="Nome do produto")
    preco: float = Field(description="Preço do produto em reais")
    estoque: int = Field(description="Quantidade em estoque")


class AtualizarProdutoInput(BaseModel):
    id: int = Field(description="ID do produto a ser atualizado")
    nome: Optional[str] = Field(default=None, description="Novo nome (opcional)")
    preco: Optional[float] = Field(default=None, description="Novo preço (opcional)")
    estoque: Optional[int] = Field(default=None, description="Novo estoque (opcional)")


class AtualizarProdutoPorNomeInput(BaseModel):
    """Schema para atualizar produto pelo nome."""
    nome_atual: str = Field(description="Nome atual do produto a ser atualizado")
    novo_nome: Optional[str] = Field(default=None, description="Novo nome (opcional)")
    novo_preco: Optional[float] = Field(default=None, description="Novo preço (opcional)")
    novo_estoque: Optional[int] = Field(default=None, description="Novo estoque (opcional)")


class EstoqueBaixoInput(BaseModel):
    """Schema para consultar produtos com estoque baixo."""
    limite: int = Field(description="Quantidade limite de estoque", gt=0)


# === TOOLS PARA CRUD (Cap 3) ===

@tool(args_schema=ProdutoInput)
def criar_produto(nome: str, preco: float, estoque: int) -> str:
    """Cria um novo produto no cadastro.

    Use esta ferramenta quando o usuário quiser cadastrar, adicionar ou
    criar um novo produto no sistema.
    """
    try:
        conn = get_conexao()
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO produtos (nome, preco, estoque) VALUES (?, ?, ?)",
            (nome, preco, estoque)
        )
        conn.commit()
        produto_id = cursor.lastrowid
        conn.close()
        return f"Produto criado com sucesso! ID: {produto_id}, Nome: {nome}, Preço: R$ {preco:.2f}, Estoque: {estoque} unidades"
    except Exception as e:
        return f"Erro ao criar produto: {e}"


@tool
def listar_produtos(filtro_nome: Optional[str] = None) -> str:
    """Lista os produtos cadastrados.

    Use esta ferramenta quando o usuário quiser ver, listar, consultar ou
    buscar produtos. Pode filtrar por nome se especificado.

    Args:
        filtro_nome: Texto para filtrar produtos pelo nome (opcional)
    """
    try:
        conn = get_conexao()
        cursor = conn.cursor()

        if filtro_nome:
            cursor.execute(
                "SELECT id, nome, preco, estoque FROM produtos WHERE nome LIKE ?",
                (f"%{filtro_nome}%",)
            )
        else:
            cursor.execute("SELECT id, nome, preco, estoque FROM produtos")

        produtos = cursor.fetchall()
        conn.close()

        if not produtos:
            if filtro_nome:
                return f"Nenhum produto encontrado com '{filtro_nome}' no nome."
            return "Nenhum produto cadastrado."

        resultado = f"Encontrados {len(produtos)} produto(s):\n"
        for p in produtos:
            resultado += f"\n[{p[0]}] {p[1]} - R$ {p[2]:.2f} ({p[3]} em estoque)"

        return resultado
    except Exception as e:
        return f"Erro ao listar produtos: {e}"


@tool(args_schema=AtualizarProdutoInput)
def atualizar_produto(id: int, nome: Optional[str] = None, preco: Optional[float] = None, estoque: Optional[int] = None) -> str:
    """Atualiza os dados de um produto existente.

    Use esta ferramenta quando o usuário quiser modificar, alterar ou
    atualizar informações de um produto (nome, preço ou estoque).
    """
    try:
        conn = get_conexao()
        cursor = conn.cursor()

        # Verificar se produto existe
        cursor.execute("SELECT nome FROM produtos WHERE id = ?", (id,))
        produto = cursor.fetchone()
        if not produto:
            conn.close()
            return f"Produto com ID {id} não encontrado."

        # Construir query de atualização
        campos = []
        valores = []

        if nome is not None:
            campos.append("nome = ?")
            valores.append(nome)
        if preco is not None:
            campos.append("preco = ?")
            valores.append(preco)
        if estoque is not None:
            campos.append("estoque = ?")
            valores.append(estoque)

        if not campos:
            conn.close()
            return "Nenhum campo para atualizar foi informado."

        valores.append(id)
        query = f"UPDATE produtos SET {', '.join(campos)} WHERE id = ?"
        cursor.execute(query, valores)
        conn.commit()
        conn.close()

        atualizados = []
        if nome is not None:
            atualizados.append(f"nome='{nome}'")
        if preco is not None:
            atualizados.append(f"preço=R$ {preco:.2f}")
        if estoque is not None:
            atualizados.append(f"estoque={estoque}")

        return f"Produto ID {id} atualizado! Novos valores: {', '.join(atualizados)}"
    except Exception as e:
        return f"Erro ao atualizar produto: {e}"


@tool
def excluir_produto(id: int) -> str:
    """Exclui um produto do cadastro.

    Use esta ferramenta quando o usuário quiser remover, excluir ou
    deletar um produto do sistema.

    Args:
        id: ID do produto a ser excluído
    """
    try:
        conn = get_conexao()
        cursor = conn.cursor()

        # Verificar se produto existe
        cursor.execute("SELECT nome FROM produtos WHERE id = ?", (id,))
        produto = cursor.fetchone()
        if not produto:
            conn.close()
            return f"Produto com ID {id} não encontrado."

        nome_produto = produto[0]
        cursor.execute("DELETE FROM produtos WHERE id = ?", (id,))
        conn.commit()
        conn.close()

        return f"Produto '{nome_produto}' (ID {id}) excluído com sucesso!"
    except Exception as e:
        return f"Erro ao excluir produto: {e}"


# === NOVAS TOOLS - FUNCIONALIDADES ADICIONAIS ===

@tool(args_schema=AtualizarProdutoPorNomeInput)
def atualizar_produto_por_nome(
    nome_atual: str,
    novo_nome: Optional[str] = None,
    novo_preco: Optional[float] = None,
    novo_estoque: Optional[int] = None
) -> str:
    """Atualiza os dados de um produto usando o nome como identificador.

    Use esta ferramenta quando o usuário quiser atualizar um produto mas
    especificar o nome ao invés do ID. Útil quando o usuário não sabe o ID.

    Args:
        nome_atual: Nome atual do produto que será atualizado
        novo_nome: Novo nome para o produto (opcional)
        novo_preco: Novo preço para o produto (opcional)
        novo_estoque: Nova quantidade em estoque (opcional)
    """
    try:
        conn = get_conexao()
        cursor = conn.cursor()

        # Buscar produto pelo nome exato
        cursor.execute(
            "SELECT id, nome, preco, estoque FROM produtos WHERE LOWER(nome) = LOWER(?)",
            (nome_atual,)
        )
        produto = cursor.fetchone()

        if not produto:
            # Tentar busca parcial
            cursor.execute(
                "SELECT id, nome, preco, estoque FROM produtos WHERE LOWER(nome) LIKE LOWER(?)",
                (f"%{nome_atual}%",)
            )
            produtos_similares = cursor.fetchall()
            conn.close()

            if not produtos_similares:
                return f"Produto '{nome_atual}' não encontrado."
            elif len(produtos_similares) == 1:
                produto = produtos_similares[0]
                conn = get_conexao()
                cursor = conn.cursor()
            else:
                # Múltiplos produtos encontrados
                resultado = f"Múltiplos produtos encontrados com '{nome_atual}':\n"
                for p in produtos_similares:
                    resultado += f"\n[ID {p[0]}] {p[1]} - R$ {p[2]:.2f} ({p[3]} em estoque)"
                resultado += "\n\nPor favor, especifique o nome exato ou use o ID do produto."
                return resultado

        produto_id = produto[0]
        nome_original = produto[1]

        # Construir query de atualização
        campos = []
        valores = []

        if novo_nome is not None:
            campos.append("nome = ?")
            valores.append(novo_nome)
        if novo_preco is not None:
            campos.append("preco = ?")
            valores.append(novo_preco)
        if novo_estoque is not None:
            campos.append("estoque = ?")
            valores.append(novo_estoque)

        if not campos:
            conn.close()
            return "Nenhum campo para atualizar foi informado."

        valores.append(produto_id)
        query = f"UPDATE produtos SET {', '.join(campos)} WHERE id = ?"
        cursor.execute(query, valores)
        conn.commit()
        conn.close()

        # Construir mensagem de resposta
        atualizados = []
        if novo_nome is not None:
            atualizados.append(f"nome='{novo_nome}'")
        if novo_preco is not None:
            atualizados.append(f"preço=R$ {novo_preco:.2f}")
        if novo_estoque is not None:
            atualizados.append(f"estoque={novo_estoque}")

        return f"Produto '{nome_original}' (ID {produto_id}) atualizado! Novos valores: {', '.join(atualizados)}"

    except Exception as e:
        return f"Erro ao atualizar produto: {e}"


@tool(args_schema=EstoqueBaixoInput)
def listar_produtos_estoque_baixo(limite: int) -> str:
    """Lista produtos com estoque abaixo de um limite especificado.

    Use esta ferramenta quando o usuário quiser ver produtos com pouco
    estoque, produtos que precisam ser repostos, ou alertas de estoque baixo.

    Args:
        limite: Quantidade limite - produtos com estoque menor ou igual a este valor serão listados
    """
    try:
        if limite < 0:
            return "O limite de estoque deve ser um número positivo."

        conn = get_conexao()
        cursor = conn.cursor()

        # Verificar se existem produtos cadastrados no sistema
        cursor.execute("SELECT COUNT(*) FROM produtos")
        total_produtos = cursor.fetchone()[0]

        if total_produtos == 0:
            conn.close()
            return "Nenhum produto cadastrado no sistema. Cadastre produtos primeiro para monitorar o estoque."

        # Buscar produtos com estoque baixo
        cursor.execute(
            "SELECT id, nome, preco, estoque FROM produtos WHERE estoque <= ? ORDER BY estoque ASC",
            (limite,)
        )
        produtos = cursor.fetchall()
        conn.close()

        if not produtos:
            return f"✅ Ótimo! Nenhum produto com estoque abaixo ou igual a {limite} unidades. Todos os produtos estão bem abastecidos."

        # Categorizar por nível de urgência
        criticos = [p for p in produtos if p[3] == 0]
        urgentes = [p for p in produtos if 0 < p[3] <= max(1, limite // 2)]
        atenção = [p for p in produtos if max(1, limite // 2) < p[3] <= limite]

        resultado = f"⚠️  ALERTA DE ESTOQUE (limite: {limite} unidades)\n"
        resultado += f"Total de produtos: {len(produtos)}\n"

        if criticos:
            resultado += f"\n🔴 CRÍTICO - ESGOTADO ({len(criticos)} produto(s)):\n"
            for p in criticos:
                resultado += f"[{p[0]}] {p[1]} - R$ {p[2]:.2f} - ESTOQUE: {p[3]}\n"

        if urgentes:
            resultado += f"\n🟡 URGENTE - Estoque muito baixo ({len(urgentes)} produto(s)):\n"
            for p in urgentes:
                resultado += f"[{p[0]}] {p[1]} - R$ {p[2]:.2f} - Estoque: {p[3]}\n"

        if atenção:
            resultado += f"\n🟢 ATENÇÃO - Necessita reposição ({len(atenção)} produto(s)):\n"
            for p in atenção:
                resultado += f"[{p[0]}] {p[1]} - R$ {p[2]:.2f} - Estoque: {p[3]}\n"

        return resultado.strip()

    except Exception as e:
        return f"Erro ao listar produtos com estoque baixo: {e}"


# === CONFIGURAÇÃO DO AGENTE ===

ALL_TOOLS = [
    criar_produto,
    listar_produtos,
    atualizar_produto,
    excluir_produto,
    atualizar_produto_por_nome,
    listar_produtos_estoque_baixo
]
TOOLS_BY_NAME = {t.name: t for t in ALL_TOOLS}

SYSTEM_PROMPT = """Você é um assistente de gestão de estoque de produtos.

## Suas Capacidades
- Criar novos produtos (nome, preço, estoque)
- Listar produtos cadastrados (com filtro opcional por nome)
- Atualizar dados de produtos existentes (por ID ou nome)
- Excluir produtos do cadastro
- Verificar produtos com estoque baixo (alertas de reposição)

## Instruções
- Responda sempre em português brasileiro
- Seja amigável e prestativo
- Confirme as operações realizadas mostrando os detalhes
- Se o usuário não especificar todos os dados necessários, pergunte
- Para preços, use formato em reais (R$)
- Para estoque, use unidades inteiras
- Quando houver múltiplos produtos com nomes similares, liste as opções para o usuário escolher

## Exemplos de uso
- "Cadastre um notebook por R$ 2500 com 10 unidades"
- "Liste todos os produtos"
- "Busque produtos com 'celular' no nome"
- "Atualize o preço do produto 1 para R$ 1999"
- "Atualize o preço do notebook para R$ 2300" (busca por nome)
- "Mostre produtos com estoque abaixo de 5 unidades"
- "Quais produtos estão acabando?" (usa estoque baixo)
- "Exclua o produto 5"
"""


# === ESTADO DO AGENTE (Cap 6) ===

class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]


# === CONFIGURAR MODELO ===

modelo = ChatAnthropic(
    model=os.getenv("ANTHROPIC_MODEL", "claude-3-5-haiku-latest"),
    temperature=0
)
modelo_com_tools = modelo.bind_tools(ALL_TOOLS)


# === NÓS DO GRAFO (Cap 6) ===

def no_llm(state: AgentState) -> dict:
    """Nó que chama o LLM com as tools bindadas."""
    messages = state["messages"]

    # Adicionar system prompt se não existir
    if not messages or not isinstance(messages[0], SystemMessage):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages

    response = modelo_com_tools.invoke(messages)
    return {"messages": [response]}


def no_tools(state: AgentState) -> dict:
    """Nó que executa as ferramentas chamadas pelo LLM."""
    messages = state["messages"]
    last_message = messages[-1]
    tool_messages = []

    # Verificar se é AIMessage com tool_calls
    if not isinstance(last_message, AIMessage) or not last_message.tool_calls:
        return {"messages": []}

    for tool_call in last_message.tool_calls:
        try:
            result = TOOLS_BY_NAME[tool_call["name"]].invoke(tool_call["args"])
        except Exception as e:
            result = f"Erro ao executar {tool_call['name']}: {e}"

        tool_messages.append(ToolMessage(
            content=str(result),
            tool_call_id=tool_call["id"]
        ))

    return {"messages": tool_messages}


def rotear(state: AgentState) -> Literal["tools", "__end__"]:
    """Decide se deve executar tools ou finalizar."""
    messages = state["messages"]
    last_message = messages[-1]

    # Verificar se é AIMessage com tool_calls
    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        return "tools"

    return "__end__"


# === CONSTRUIR E COMPILAR O GRAFO (Cap 6) ===

def criar_agente():
    """Cria e retorna o agente compilado com checkpointer."""
    graph = StateGraph(AgentState)

    # Adicionar nós
    graph.add_node("llm", no_llm)
    graph.add_node("tools", no_tools)

    # Adicionar arestas
    graph.add_edge(START, "llm")
    graph.add_conditional_edges(
        "llm",
        rotear,
        {"tools": "tools", "__end__": END}
    )
    graph.add_edge("tools", "llm")

    # Compilar com checkpointer para persistência de sessão
    checkpointer = MemorySaver()
    return graph.compile(checkpointer=checkpointer)


# === LOOP PRINCIPAL ===

def main():
    # Inicializar banco de dados
    inicializar_banco()

    # Criar agente
    agente = criar_agente()

    # Configuração da thread para persistência
    config: RunnableConfig = {"configurable": {"thread_id": "sessao-produtos"}}

    print("=" * 50)
    print("  CHATBOT DE GESTÃO DE PRODUTOS")
    print("=" * 50)
    print("Comandos: 'sair' para encerrar, 'limpar' para nova sessão")
    print("-" * 50)

    while True:
        try:
            entrada = input("\nVocê: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\nEncerrando...")
            break

        if not entrada:
            continue

        if entrada.lower() == "sair":
            print("Até logo!")
            break

        if entrada.lower() == "limpar":
            # Criar nova sessão
            config: RunnableConfig = {"configurable": {"thread_id": f"sessao-{os.urandom(4).hex()}"}}
            print("Sessão limpa! Iniciando nova conversa.")
            continue

        # Invocar agente
        resultado = agente.invoke(
            {"messages": [HumanMessage(content=entrada)]},
            config=config
        )

        # Exibir resposta
        resposta = resultado["messages"][-1].content
        print(f"\nAssistente: {resposta}")


if __name__ == "__main__":
    main()