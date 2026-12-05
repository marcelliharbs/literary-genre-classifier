from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple


@dataclass
class ConfiguracaoApp:
    caminho_csv: str
    coluna_texto: str = "text_final"
    coluna_bert: str = "summary"
    modelos: Tuple[str, ...] = ("bow", "tfidf")
    hibrido: Tuple[str, ...] = ("bow", "tfidf")
    rrf_k: int = 60
    nome_modelo_bert: str = "sentence-transformers/all-MiniLM-L6-v2"
    diretorio_cache: str = "model_cache"
    n_clusters: int = 8
    # --- LLM (RAG). A chave NUNCA fica aqui: vem da variável de ambiente do provedor.
    usar_llm: bool = True              # False desliga a LLM mesmo com chave definida
    provedor_llm: str = ""             # "anthropic" ou "openai"; vazio = o que tiver chave (ou LLM_PROVEDOR)
    modelo_llm: str = ""               # vazio = modelo padrão do provedor (ou LLM_MODELO)
    llm_timeout: float = 20.0          # segundos por chamada
    llm_max_tokens: int = 600          # teto da explicação gerada
    llm_temperatura: Optional[float] = None  # None = padrão do provedor
    chars_por_resumo: int = 600        # tamanho máximo de cada resumo enviado como fonte

    @classmethod
    def padrao(cls) -> "ConfiguracaoApp":
        raiz = Path(__file__).resolve().parent.parent
        return cls(caminho_csv=str(raiz / "gutenberg_books.csv"))
