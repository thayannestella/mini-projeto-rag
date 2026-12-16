"""Fluxo único do atendimento: classifica a intenção e responde com o RAG.

Execução, a partir da raiz do repositório, depois das atividades A e B:

    python -m src.solucao.demonstrar
"""

from __future__ import annotations

import json
import sys
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from src.config import (
    ARQUIVO_MENSAGENS,
    COLECAO_CHROMA,
    EVIDENCIA_SOLUCAO,
    MODELO_CLASSIFICADOR,
    MODELO_EMBEDDING,
    PASTA_CHROMA,
)
from src.finetune.treinar import carregar_classificador, classificar
from src.rag.pipeline import buscar, montar_resposta, obter_cliente

_MODELO = None
_TOKENIZER = None


def configurar_saida() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def desenhar_arquitetura(destino) -> None:
    fig, ax = plt.subplots(figsize=(11.2, 6.4))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7)
    ax.axis("off")
    fig.patch.set_facecolor("#f7f4ef")

    def caixa(x, y, largura, altura, titulo, corpo, cor):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                largura,
                altura,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                linewidth=0,
                facecolor=cor,
            )
        )
        ax.text(x + largura / 2, y + altura - 0.38, titulo, ha="center", va="top", fontsize=10, fontweight="bold")
        ax.text(x + 0.22, y + altura - 0.75, corpo, ha="left", va="top", fontsize=8.5, color="#243038")

    def seta(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14, linewidth=1.4, color="#3d4f5f"))

    caixa(0.3, 2.5, 2.5, 2.2, "Mensagem", "Texto livre do\npaciente ou da\nrecepção.", "#ffffff")
    caixa(3.5, 4.15, 3.3, 2.15, "1. Intenção", "DistilBERT em\nportuguês, ajustado\npara 7 classes.", "#d9e8f5")
    caixa(3.5, 0.7, 3.3, 2.15, "2. Recuperação", "Embedding multilíngue,\nChromaDB, top-5,\nlimiar de cosseno.", "#e7f0ea")
    caixa(7.6, 2.3, 4.0, 2.6, "3. Resposta", "Trechos literais da\nbase, com arquivo,\nnúmero do trecho e\nsimilaridade.", "#fff4e5")
    seta(2.8, 4.0, 3.5, 5.1)
    seta(2.8, 3.3, 3.5, 1.9)
    seta(6.8, 5.2, 7.6, 4.2)
    seta(6.8, 1.8, 7.6, 3.0)
    ax.set_title("Arquitetura do assistente da Clínica Sorriso Norte", fontsize=13, pad=8)
    fig.tight_layout()
    fig.savefig(destino, dpi=140)
    plt.close(fig)


def atender(mensagem: str) -> dict:
    global _MODELO, _TOKENIZER
    if _MODELO is None:
        _MODELO, _TOKENIZER = carregar_classificador()
    intencao = classificar(mensagem, _MODELO, _TOKENIZER)
    trechos = buscar(mensagem)
    montada = montar_resposta(mensagem, trechos)
    resposta = montada["resposta"]
    if intencao["intencao"] == "fora_de_escopo":
        aviso = (
            "A mensagem foi classificada como fora de escopo do atendimento odontológico "
            "(horários, convênios, preparo, cancelamento, valores e procedimentos)."
        )
        resposta = aviso + "\n" + resposta
    return {
        "mensagem": mensagem,
        "intencao": intencao["intencao"],
        "confianca": intencao["confianca"],
        "encontrou": montada["encontrou"],
        "geracao": montada["geracao"],
        "resposta": resposta,
        "fontes": montada["fontes"],
        "trechos_recuperados": trechos,
    }


def executar() -> None:
    configurar_saida()
    try:
        obter_cliente().get_collection(COLECAO_CHROMA)
    except Exception as erro:
        raise SystemExit(
            "Base vetorial não encontrada. Execute antes: python -m src.rag.pipeline"
        ) from erro
    if not PASTA_CHROMA.exists():
        raise SystemExit("Pasta do Chroma ausente. Execute antes: python -m src.rag.pipeline")

    EVIDENCIA_SOLUCAO.mkdir(parents=True, exist_ok=True)
    desenhar_arquitetura(EVIDENCIA_SOLUCAO / "arquitetura.png")
    mensagens = json.loads(ARQUIVO_MENSAGENS.read_text(encoding="utf-8"))
    saidas = [atender(mensagem) for mensagem in mensagens]

    (EVIDENCIA_SOLUCAO / "demonstracao.json").write_text(
        json.dumps(
            {
                "modelo_classificador": MODELO_CLASSIFICADOR,
                "modelo_embedding": MODELO_EMBEDDING,
                "saidas": saidas,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    linhas = ["# Demonstração da mini solução", ""]
    for indice, saida in enumerate(saidas, start=1):
        linhas.append(f"## Mensagem {indice}")
        linhas.append(saida["mensagem"])
        linhas.append(f"Intenção: {saida['intencao']} (confiança {saida['confianca']:.2f})")
        linhas.append("")
        linhas.append(saida["resposta"])
        linhas.append("")
        if saida["fontes"]:
            linhas.append("Fontes:")
            for fonte in saida["fontes"]:
                linhas.append(
                    f"- {fonte['arquivo']} trecho {fonte['trecho']} similaridade {fonte['similaridade']:.2f}"
                )
        else:
            linhas.append("Fontes: nenhuma.")
        linhas.append("")
    (EVIDENCIA_SOLUCAO / "demonstracao.md").write_text("\n".join(linhas), encoding="utf-8")

    for saida in saidas:
        print("=" * 60)
        print(textwrap.fill(saida["mensagem"], width=80))
        print(f"Intenção: {saida['intencao']} ({saida['confianca']:.2f})")
        print(saida["resposta"])
    print("Evidências em", EVIDENCIA_SOLUCAO)


if __name__ == "__main__":
    executar()
