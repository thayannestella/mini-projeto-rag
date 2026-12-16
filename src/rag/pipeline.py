"""Indexa a base da clínica e responde perguntas só com trechos recuperados.

Execução, a partir da raiz do repositório:

    python -m src.rag.pipeline
"""

from __future__ import annotations

import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import json
import re
import shutil
import sys
import textwrap
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path

import chromadb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from sentence_transformers import SentenceTransformer

from src.config import (
    ARQUIVO_PERGUNTAS,
    COLECAO_CHROMA,
    EVIDENCIA_RAG,
    LIMIAR_SIMILARIDADE,
    LIMIAR_SIMILARIDADE_ALTA,
    MIN_TERMOS_APOIO,
    MODELO_EMBEDDING,
    PASTA_CHROMA,
    PASTA_DOCUMENTOS,
    SOBREPOSICAO,
    TAMANHO_CHUNK,
    TOP_K,
)

# Palavras que aparecem em quase toda a base e não sustentam uma resposta.
STOP = {
    "clinica", "odontologica", "sorriso", "norte", "paciente", "pacientes",
    "atendimento", "consulta", "consultas", "voces", "voce", "para", "como",
    "qual", "quais", "quanto", "quando", "onde", "isso", "essa", "esse",
    "esta", "este", "pela", "pelo", "sobre", "entre", "ainda", "depois",
    "antes", "fazer", "feito", "unidade", "desta", "nesta", "nesse",
    "tambem", "pode", "podem", "quero", "queria", "gostaria", "tenho",
    "minha", "meu", "pela", "numa", "pelo", "seus", "suas", "com",
}

_MODELO: SentenceTransformer | None = None
_CLIENTE: chromadb.PersistentClient | None = None


def configurar_saida() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def obter_modelo() -> SentenceTransformer:
    global _MODELO
    if _MODELO is None:
        _MODELO = SentenceTransformer(MODELO_EMBEDDING)
    return _MODELO


def obter_cliente() -> chromadb.PersistentClient:
    global _CLIENTE
    if _CLIENTE is None:
        PASTA_CHROMA.mkdir(parents=True, exist_ok=True)
        _CLIENTE = chromadb.PersistentClient(path=str(PASTA_CHROMA))
    return _CLIENTE


def fatiar(texto: str, tamanho: int = TAMANHO_CHUNK, sobreposicao: int = SOBREPOSICAO) -> list[str]:
    """Corta um bloco longo no fim da frase e recomeça no limite da palavra."""
    texto = re.sub(r"\s+", " ", texto).strip()
    if not texto:
        return []
    if len(texto) <= tamanho:
        return [texto]

    fatias: list[str] = []
    inicio = 0
    while inicio < len(texto):
        fim = min(inicio + tamanho, len(texto))
        if fim < len(texto):
            corte = texto.rfind(". ", inicio + tamanho // 2, fim)
            if corte == -1:
                corte = texto.rfind(" ", inicio + tamanho // 2, fim)
            if corte != -1:
                fim = corte + 1
        fatia = texto[inicio:fim].strip()
        if fatia:
            fatias.append(fatia)
        if fim >= len(texto):
            break
        proximo = fim - sobreposicao
        if proximo <= inicio:
            proximo = fim
        else:
            espaco = texto.find(" ", proximo)
            if espaco != -1 and espaco < fim:
                proximo = espaco + 1
        inicio = proximo
    return fatias


def fatiar_documento(texto: str) -> list[str]:
    """Usa o parágrafo como unidade. Só fatia de novo quando ele excede o teto."""
    blocos = [bloco.strip() for bloco in re.split(r"\n\s*\n", texto) if bloco.strip()]
    fatias: list[str] = []
    for bloco in blocos:
        fatias.extend(fatiar(bloco))
    return fatias


def carregar_documentos() -> list[dict]:
    arquivos = sorted(PASTA_DOCUMENTOS.glob("*.txt"))
    if len(arquivos) < 5:
        raise SystemExit("A base precisa de pelo menos 5 documentos em data/documentos/.")
    documentos = []
    for arquivo in arquivos:
        texto = arquivo.read_text(encoding="utf-8").strip()
        documentos.append({"arquivo": arquivo.name, "texto": texto})
    return documentos


def indexar() -> dict:
    """Recria a coleção persistida a partir dos documentos atuais."""
    documentos = carregar_documentos()
    modelo = obter_modelo()
    registros = []
    for documento in documentos:
        for indice, fatia in enumerate(fatiar_documento(documento["texto"])):
            registros.append(
                {
                    "id": f"{documento['arquivo']}:::{indice}",
                    "arquivo": documento["arquivo"],
                    "trecho": indice + 1,
                    "texto": fatia,
                }
            )
    if not registros:
        raise SystemExit("Nenhum trecho foi gerado a partir dos documentos.")

    vetores = modelo.encode(
        [item["texto"] for item in registros],
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    cliente = obter_cliente()
    nomes = []
    for colecao in cliente.list_collections():
        nomes.append(colecao.name if hasattr(colecao, "name") else str(colecao))
    if COLECAO_CHROMA in nomes:
        cliente.delete_collection(COLECAO_CHROMA)
    colecao = cliente.create_collection(
        name=COLECAO_CHROMA,
        metadata={"hnsw:space": "cosine"},
    )
    colecao.add(
        ids=[item["id"] for item in registros],
        documents=[item["texto"] for item in registros],
        embeddings=vetores.tolist(),
        metadatas=[
            {"arquivo": item["arquivo"], "trecho": item["trecho"]} for item in registros
        ],
    )

    # Consulta o próprio primeiro trecho para conferir a escala da similaridade.
    checagem = colecao.query(query_embeddings=[vetores[0].tolist()], n_results=1)
    distancia = float(checagem["distances"][0][0])
    similaridade_identica = round(1.0 - distancia, 4)

    resumo = {
        "modelo_embedding": MODELO_EMBEDDING,
        "estrategia_chunk": "paragrafo com teto de caracteres e sobreposicao alinhada a palavra",
        "tamanho_chunk_caracteres": TAMANHO_CHUNK,
        "sobreposicao_caracteres": SOBREPOSICAO,
        "top_k": TOP_K,
        "limiar_similaridade": LIMIAR_SIMILARIDADE,
        "limiar_similaridade_alta": LIMIAR_SIMILARIDADE_ALTA,
        "min_termos_apoio": MIN_TERMOS_APOIO,
        "espaco": "cosseno",
        "documentos": len(documentos),
        "trechos": len(registros),
        "similaridade_trecho_identico": similaridade_identica,
        "arquivos": [documento["arquivo"] for documento in documentos],
        "tamanho_medio_trecho": round(sum(len(item["texto"]) for item in registros) / len(registros), 1),
    }
    return resumo


def buscar(pergunta: str, k: int = TOP_K) -> list[dict]:
    modelo = obter_modelo()
    vetor = modelo.encode([pergunta], normalize_embeddings=True, show_progress_bar=False)[0]
    colecao = obter_cliente().get_collection(COLECAO_CHROMA)
    resultado = colecao.query(query_embeddings=[vetor.tolist()], n_results=k)
    trechos = []
    for documento, metadado, distancia in zip(
        resultado["documents"][0],
        resultado["metadatas"][0],
        resultado["distances"][0],
    ):
        similaridade = round(1.0 - float(distancia), 4)
        trechos.append(
            {
                "arquivo": metadado["arquivo"],
                "trecho": int(metadado["trecho"]),
                "texto": documento,
                "distancia": round(float(distancia), 4),
                "similaridade": similaridade,
            }
        )
    trechos.sort(key=lambda item: item["similaridade"], reverse=True)
    return trechos


def _frases(texto: str) -> list[str]:
    partes = re.split(r"(?<=[.!?])\s+", texto.strip())
    return [parte.strip() for parte in partes if parte.strip()]


def termos_informativos(texto: str) -> set[str]:
    sem_acento = unicodedata.normalize("NFD", texto.lower())
    sem_acento = "".join(caractere for caractere in sem_acento if unicodedata.category(caractere) != "Mn")
    return {token for token in re.findall(r"[a-z]{4,}", sem_acento) if token not in STOP}


def recusa() -> dict:
    return {
        "encontrou": False,
        "geracao": "recusa_por_limiar",
        "resposta": (
            "Não encontrei essa informação na base interna da clínica. "
            "Os trechos recuperados não reuniram similaridade e termos em comum "
            "suficientes para sustentar uma resposta."
        ),
        "fontes": [],
    }


def ollama_disponivel() -> str | None:
    """Devolve o nome de um modelo local pequeno, se o servidor Ollama responder."""
    if shutil.which("ollama") is None:
        return None
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=1.5) as resposta:
            corpo = json.loads(resposta.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        return None
    nomes = [item.get("name", "") for item in corpo.get("models", []) if item.get("name")]
    return nomes[0] if nomes else None


def gerar_ollama(pergunta: str, trechos: list[dict], modelo: str) -> str:
    blocos = []
    for item in trechos:
        blocos.append(f"Arquivo: {item['arquivo']} | trecho {item['trecho']}\n{item['texto']}")
    prompt = (
        "Responda em português do Brasil usando somente os trechos abaixo. "
        "Não acrescente fato que não esteja escrito neles. "
        "Se os trechos não responderem à pergunta, diga apenas: "
        "Não encontrei essa informação na base interna da clínica.\n\n"
        + "\n\n".join(blocos)
        + f"\n\nPergunta: {pergunta}\nResposta:"
    )
    carga = json.dumps({"model": modelo, "prompt": prompt, "stream": False}).encode("utf-8")
    pedido = urllib.request.Request(
        "http://127.0.0.1:11434/api/generate",
        data=carga,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(pedido, timeout=90) as resposta:
        corpo = json.loads(resposta.read().decode("utf-8"))
    return corpo.get("response", "").strip()


def montar_resposta(pergunta: str, trechos: list[dict]) -> dict:
    """Monta a resposta citando arquivo e trecho. Não completa com conhecimento externo."""
    pergunta_termos = termos_informativos(pergunta)
    aproveitaveis = [item for item in trechos if item["similaridade"] >= LIMIAR_SIMILARIDADE]
    # O apoio é do trecho inteiro: os termos podem estar em frases vizinhas.
    sustentados = []
    for item in aproveitaveis:
        intersecao = termos_informativos(item["texto"]) & pergunta_termos
        forte = len(intersecao) >= 1 and item["similaridade"] >= LIMIAR_SIMILARIDADE_ALTA
        if len(intersecao) >= MIN_TERMOS_APOIO or forte:
            sustentados.append(item)
    if not sustentados:
        return recusa()

    candidatos = []
    for item in sustentados:
        for frase in _frases(item["texto"]):
            intersecao = termos_informativos(frase) & pergunta_termos
            if intersecao:
                candidatos.append((len(intersecao), item["similaridade"], frase, item, intersecao))
    candidatos.sort(key=lambda item: (item[0], item[1]), reverse=True)

    escolhidas = []
    cobertos: set[str] = set()
    for _, _, frase, item, intersecao in candidatos:
        if intersecao <= cobertos:
            continue
        escolhidas.append((frase, item))
        cobertos |= intersecao
        if len(escolhidas) == 3:
            break
    if not escolhidas:
        return recusa()

    linhas = [
        "Resposta fundamentada somente nos trechos recuperados da base interna da clínica:"
    ]
    fontes = []
    for frase, item in escolhidas:
        linhas.append(
            f"- Segundo {item['arquivo']} (trecho {item['trecho']}, "
            f"similaridade {item['similaridade']:.2f}): \"{frase}\""
        )
        fonte = {
            "arquivo": item["arquivo"],
            "trecho": item["trecho"],
            "similaridade": item["similaridade"],
            "citacao": frase,
        }
        if fonte not in fontes:
            fontes.append(fonte)

    geracao = "extrativa"
    modelo_ollama = ollama_disponivel()
    if modelo_ollama:
        try:
            texto_modelo = gerar_ollama(pergunta, aproveitaveis, modelo_ollama)
            if texto_modelo:
                linhas.append("")
                linhas.append(f"Redação auxiliar do Ollama ({modelo_ollama}), restrita aos trechos:")
                linhas.append(texto_modelo)
                geracao = f"ollama:{modelo_ollama}"
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
            geracao = "extrativa"

    return {"encontrou": True, "geracao": geracao, "resposta": "\n".join(linhas), "fontes": fontes}


def responder(pergunta: str, k: int = TOP_K) -> dict:
    trechos = buscar(pergunta, k=k)
    montada = montar_resposta(pergunta, trechos)
    return {"pergunta": pergunta, "trechos_recuperados": trechos, **montada}


def desenhar_exemplo(item: dict, destino: Path) -> None:
    """Figura com uma pergunta real, a resposta extrativa e as fontes."""
    fig, ax = plt.subplots(figsize=(11, 7.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("#f7f4ef")

    def caixa(y, altura, titulo, corpo, cor):
        patch = FancyBboxPatch(
            (0.04, y),
            0.92,
            altura,
            boxstyle="round,pad=0.012,rounding_size=0.015",
            linewidth=0,
            facecolor=cor,
            transform=ax.transAxes,
        )
        ax.add_patch(patch)
        ax.text(0.07, y + altura - 0.045, titulo, fontsize=11, fontweight="bold", color="#1f2933", va="top")
        ax.text(0.07, y + altura - 0.09, corpo, fontsize=9.5, color="#243038", va="top", wrap=True)

    pergunta = textwrap.fill(item["pergunta"], width=92)
    resposta = textwrap.fill(item["resposta"].replace("\n", " "), width=92)
    if item["fontes"]:
        fontes = "\n".join(
            f"{fonte['arquivo']} · trecho {fonte['trecho']} · similaridade {fonte['similaridade']:.2f}"
            for fonte in item["fontes"]
        )
    else:
        fontes = "Nenhuma fonte usada. A pergunta ficou abaixo do limiar."

    caixa(0.72, 0.22, "Pergunta de teste", pergunta, "#ffffff")
    caixa(0.30, 0.38, "Resposta (somente a base)", resposta, "#e7f0ea")
    caixa(0.05, 0.21, "Fontes", fontes, "#fff4e5")
    fig.tight_layout()
    fig.savefig(destino, dpi=140)
    plt.close(fig)


def executar() -> None:
    configurar_saida()
    EVIDENCIA_RAG.mkdir(parents=True, exist_ok=True)
    print("Indexando documentos...")
    resumo = indexar()
    print(json.dumps(resumo, ensure_ascii=False, indent=2))
    if resumo["similaridade_trecho_identico"] < 0.9:
        raise SystemExit(
            "A similaridade de um trecho com ele mesmo ficou baixa. "
            "A conversão distância→similaridade precisa ser revista."
        )

    perguntas = json.loads(ARQUIVO_PERGUNTAS.read_text(encoding="utf-8"))
    resultados = []
    for item in perguntas:
        print(f"\nPergunta {item['id']}: {item['pergunta']}")
        saida = responder(item["pergunta"])
        saida["id"] = item["id"]
        saida["espera_encontrar"] = item["espera_encontrar"]
        saida["acordo_com_esperado"] = saida["encontrou"] == item["espera_encontrar"]
        resultados.append(saida)
        print(saida["resposta"])
        print("Acordo com o esperado:", saida["acordo_com_esperado"])

    exemplo = next(item for item in resultados if item["id"] == "p1")
    desenhar_exemplo(exemplo, EVIDENCIA_RAG / "exemplo_pergunta.png")

    (EVIDENCIA_RAG / "indice.json").write_text(
        json.dumps(resumo, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (EVIDENCIA_RAG / "resultado.json").write_text(
        json.dumps(resultados, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    linhas = ["# Evidências do RAG", ""]
    linhas.append("## Índice")
    linhas.append("```json")
    linhas.append(json.dumps(resumo, ensure_ascii=False, indent=2))
    linhas.append("```")
    for item in resultados:
        linhas.append(f"## {item['id']} — {item['pergunta']}")
        linhas.append(f"Encontrou: {item['encontrou']} (esperado: {item['espera_encontrar']})")
        linhas.append("")
        linhas.append(item["resposta"])
        linhas.append("")
        linhas.append("Trechos recuperados:")
        for trecho in item["trechos_recuperados"]:
            linhas.append(
                f"- {trecho['arquivo']} trecho {trecho['trecho']} "
                f"similaridade {trecho['similaridade']:.4f}"
            )
            linhas.append(f"  {trecho['texto']}")
        linhas.append("")
    (EVIDENCIA_RAG / "resultado.md").write_text("\n".join(linhas), encoding="utf-8")
    print("\nEvidências em", EVIDENCIA_RAG)


if __name__ == "__main__":
    executar()
