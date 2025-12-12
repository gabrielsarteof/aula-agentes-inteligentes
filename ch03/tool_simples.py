from langchain_core.tools import tool

@tool
def somar(a: int, b: int) -> int:
    """Soma dois números inteiros.

    Args:
        a: Primeiro número
        b: Segundo número

    Returns:
        A soma dos dois números
    """
    return a + b

# Inspecionar a tool
print(f"Nome: {somar.name}")
print(f"Descrição: {somar.description}")
print(f"Schema: {somar.args_schema.schema()}")