import pandas as pd

def carregar_dados_excel(caminho_arquivo: str) -> pd.DataFrame:
    """Carrega os dados de um arquivo Excel para um DataFrame do Pandas.

    Args:
        caminho_arquivo (str): O caminho para o arquivo Excel.

    Returns:
        pd.DataFrame: O DataFrame contendo os dados carregados.
    """
    dados = pd.read_excel(caminho_arquivo)
    return dados