"""Acesso a uma LLM via API (Claude, ChatGPT ou Gemini), isolado do resto do projeto.

Este módulo é a **única** parte do projeto que conhece um provedor de LLM. O resto
do código só enxerga a interface :class:`ClienteLLM` (um método, ``gerar``). Trocar de
Claude para ChatGPT (ou para um modelo local) é trocar a classe criada aqui.

Sem chave de API, :func:`criar_cliente` devolve ``None`` e o chatbot continua
funcionando só com as regras (regex + glossário), como antes.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Optional, Protocol, Tuple


class LLMErro(RuntimeError):
    """Qualquer falha ao falar com a LLM (rede, chave inválida, limite de uso, resposta vazia)."""


class ClienteLLM(Protocol):
    """Contrato mínimo que o restante do projeto exige de uma LLM."""

    provedor: str
    modelo: str

    def gerar(self, sistema: str, usuario: str, max_tokens: int = 600,
              temperatura: Optional[float] = None) -> str:
        """Envia uma instrução de sistema e uma mensagem do usuário; devolve o texto gerado."""
        ...


class ClienteAnthropic:
    """Claude, pelo SDK oficial ``anthropic`` (chave em ``ANTHROPIC_API_KEY``)."""

    provedor = "anthropic"
    MODELO_PADRAO = "claude-haiku-5-5"

    def __init__(self, modelo: str = "", timeout: float = 20.0) -> None:
        import anthropic  # importação tardia: o projeto roda sem o SDK instalado

        self.modelo = modelo or self.MODELO_PADRAO
        self._cliente = anthropic.Anthropic(timeout=timeout, max_retries=2)

    def gerar(self, sistema: str, usuario: str, max_tokens: int = 600,
              temperatura: Optional[float] = None) -> str:
        parametros = {
            "model": self.modelo,
            "max_tokens": max_tokens,
            "system": sistema,
            "messages": [{"role": "user", "content": usuario}],
        }
        if temperatura is not None:
            parametros["temperature"] = temperatura
        try:
            resposta = self._cliente.messages.create(**parametros)
        except Exception as erro:  # o SDK tem várias exceções; para o app todas significam "sem LLM agora"
            raise LLMErro(f"Falha na API da Anthropic: {erro}") from erro
        texto = "".join(b.text for b in resposta.content if getattr(b, "type", "") == "text").strip()
        if not texto:
            raise LLMErro("A LLM devolveu uma resposta vazia.")
        return texto


class ClienteOpenAI:
    """ChatGPT, pelo SDK oficial ``openai`` (chave em ``OPENAI_API_KEY``)."""

    provedor = "openai"
    MODELO_PADRAO = "gpt-4o-mini"  # confira na documentação da OpenAI qual modelo barato está vigente

    def __init__(self, modelo: str = "", timeout: float = 20.0) -> None:
        from openai import OpenAI  # importação tardia

        self.modelo = modelo or self.MODELO_PADRAO
        self._cliente = OpenAI(timeout=timeout, max_retries=2)

    def gerar(self, sistema: str, usuario: str, max_tokens: int = 600,
              temperatura: Optional[float] = None) -> str:
        parametros = {
            "model": self.modelo,
            "max_completion_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": sistema},
                {"role": "user", "content": usuario},
            ],
        }
        if temperatura is not None:
            parametros["temperature"] = temperatura
        try:
            resposta = self._cliente.chat.completions.create(**parametros)
        except Exception as erro:
            raise LLMErro(f"Falha na API da OpenAI: {erro}") from erro
        texto = (resposta.choices[0].message.content or "").strip()
        if not texto:
            raise LLMErro("A LLM devolveu uma resposta vazia.")
        return texto


class ClienteGemini:
    """Gemini (Google), pela API REST (chave em ``GEMINI_API_KEY`` ou ``GOOGLE_API_KEY``).

    Usa só a biblioteca padrão (``urllib``), então não exige instalar nenhum SDK.
    A chave vai no cabeçalho ``X-goog-api-key``, nunca na URL (URLs aparecem em logs).
    """

    provedor = "gemini"
    MODELO_PADRAO = "gemini-flash-latest"
    URL = "https://generativelanguage.googleapis.com/v1beta/models/{modelo}:generateContent"
    # Modelos Gemini recentes gastam parte do limite de saída "pensando"; sem folga a resposta
    # pode voltar vazia mesmo sendo curta.
    FOLGA_TOKENS = 1024
    CODIGOS_REPETIVEIS = (429, 500, 503)

    def __init__(self, modelo: str = "", timeout: float = 20.0,
                 api_key: Optional[str] = None) -> None:
        self.modelo = (modelo or self.MODELO_PADRAO).removeprefix("models/")
        self._timeout = timeout
        chave_ambiente = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
        self._chave = (api_key if api_key is not None else chave_ambiente).strip()
        if not self._chave:
            raise LLMErro("Chave do Gemini ausente (GEMINI_API_KEY).")

    def _post(self, corpo: dict) -> dict:
        requisicao = urllib.request.Request(
            self.URL.format(modelo=self.modelo),
            data=json.dumps(corpo).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-goog-api-key": self._chave},
            method="POST",
        )
        with urllib.request.urlopen(requisicao, timeout=self._timeout) as resposta:
            return json.loads(resposta.read().decode("utf-8"))

    def _corpo(self, sistema: str, usuario: str, max_tokens: int, temperatura: Optional[float],
               sem_raciocinio: bool) -> dict:
        configuracao = {"maxOutputTokens": max_tokens + self.FOLGA_TOKENS}
        if temperatura is not None:
            configuracao["temperature"] = temperatura
        if sem_raciocinio:
            # As tarefas do projeto são curtas (extrair JSON, redigir poucas frases): o "raciocínio"
            # interno do modelo só aumentaria a latência e o custo.
            configuracao["thinkingConfig"] = {"thinkingBudget": 0}
        return {
            "systemInstruction": {"parts": [{"text": sistema}]},
            "contents": [{"role": "user", "parts": [{"text": usuario}]}],
            "generationConfig": configuracao,
        }

    def gerar(self, sistema: str, usuario: str, max_tokens: int = 600,
              temperatura: Optional[float] = None) -> str:
        sem_raciocinio = True
        corpo = self._corpo(sistema, usuario, max_tokens, temperatura, sem_raciocinio)
        repeticoes = 0
        while True:
            try:
                dados = self._post(corpo)
                break
            except urllib.error.HTTPError as erro:
                detalhe = erro.read().decode("utf-8", "replace")[:300]
                if erro.code == 400 and sem_raciocinio:
                    # Alguns modelos não aceitam desligar o raciocínio: tenta de novo sem esse ajuste.
                    sem_raciocinio = False
                    corpo = self._corpo(sistema, usuario, max_tokens, temperatura, sem_raciocinio)
                    continue
                if erro.code in self.CODIGOS_REPETIVEIS and repeticoes < 2:
                    repeticoes += 1
                    time.sleep(1.5 * repeticoes)
                    continue
                raise LLMErro(f"Falha na API do Gemini: HTTP {erro.code} - {detalhe}") from erro
            except Exception as erro:
                raise LLMErro(f"Falha na API do Gemini: {erro}") from erro

        candidatos = (dados or {}).get("candidates") or []
        partes = (candidatos[0].get("content") or {}).get("parts") or [] if candidatos else []
        texto = "".join(p.get("text", "") for p in partes if not p.get("thought")).strip()
        if not texto:
            motivo = candidatos[0].get("finishReason") if candidatos else (dados or {}).get("promptFeedback")
            raise LLMErro(f"O Gemini devolveu uma resposta vazia ({motivo}).")
        return texto


# provedor -> (variáveis de ambiente aceitas para a chave, classe)
_PROVEDORES = {
    "anthropic": (("ANTHROPIC_API_KEY",), ClienteAnthropic),
    "openai": (("OPENAI_API_KEY",), ClienteOpenAI),
    "gemini": (("GEMINI_API_KEY", "GOOGLE_API_KEY"), ClienteGemini),
}


def _carregar_dotenv() -> None:
    """Lê um arquivo ``.env`` (se existir e se ``python-dotenv`` estiver instalado)."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv()


def criar_cliente(provedor: str = "", modelo: str = "",
                  timeout: float = 20.0) -> Tuple[Optional[ClienteLLM], str]:
    """Cria o cliente da LLM a partir da configuração e do ambiente.

    Devolve ``(cliente, mensagem)``. ``cliente`` é ``None`` quando não há chave ou o SDK
    não está instalado; ``mensagem`` explica o motivo (vai para o log e para ``/api/status``).

    Escolha do provedor, em ordem: argumento ``provedor`` → variável ``LLM_PROVEDOR`` →
    o primeiro que tiver chave definida (Anthropic antes de OpenAI).
    """
    _carregar_dotenv()
    try:
        timeout = float(os.getenv("LLM_TIMEOUT") or timeout)  # segundos por chamada; ex.: LLM_TIMEOUT=60
    except ValueError:
        pass
    escolhido = (provedor or os.getenv("LLM_PROVEDOR", "")).strip().lower()
    modelo = modelo or os.getenv("LLM_MODELO", "")

    if not escolhido:
        escolhido = next((nome for nome, (vars_, _) in _PROVEDORES.items() if any(os.getenv(v) for v in vars_)), "")
        if not escolhido:
            return None, "LLM desativada: nenhuma chave de API encontrada (ANTHROPIC_API_KEY, OPENAI_API_KEY ou GEMINI_API_KEY)."
    if escolhido not in _PROVEDORES:
        return None, f"LLM desativada: provedor desconhecido '{escolhido}'. Use: {', '.join(_PROVEDORES)}."

    variaveis, classe = _PROVEDORES[escolhido]
    if not any(os.getenv(v) for v in variaveis):
        return None, f"LLM desativada: defina a variável de ambiente {' ou '.join(variaveis)}."
    try:
        cliente = classe(modelo=modelo, timeout=timeout)
    except ImportError:
        return None, f"LLM desativada: instale o SDK do provedor (pip install {escolhido})."
    except LLMErro as erro:
        return None, f"LLM desativada: {erro}"
    return cliente, f"LLM ativa: {cliente.provedor} / {cliente.modelo}."
