"""Treina o baseline e o DistilBERT de intenção no mesmo split estratificado.

Execução, a partir da raiz do repositório:

    python -m src.finetune.treinar
"""

from __future__ import annotations

import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import json
import random
import sys
import time
from datetime import datetime

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, set_seed

from src.config import (
    ARQUIVO_BASELINE,
    ARQUIVO_DATASET,
    COMPRIMENTO_MAXIMO,
    EPOCAS,
    EVIDENCIA_FINETUNE,
    MODELO_CLASSIFICADOR,
    PASTA_CLASSIFICADOR,
    PASTA_DATASET,
    PESO_DECAIMENTO,
    PROPORCAO_TESTE,
    PROPORCAO_VALIDACAO,
    ROTULOS,
    SEMENTE,
    TAMANHO_LOTE,
    TAXA_APRENDIZADO,
)


class ConjuntoTextos(Dataset):
    def __init__(self, textos: list[str], rotulos: list[int], tokenizer, comprimento: int):
        self.codigos = tokenizer(
            textos,
            truncation=True,
            padding=True,
            max_length=comprimento,
        )
        self.rotulos = rotulos

    def __len__(self) -> int:
        return len(self.rotulos)

    def __getitem__(self, indice: int) -> dict:
        item = {chave: torch.tensor(valores[indice]) for chave, valores in self.codigos.items()}
        item["labels"] = torch.tensor(self.rotulos[indice])
        return item


def configurar_saida() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def fixar_semente(semente: int) -> None:
    random.seed(semente)
    np.random.seed(semente)
    torch.manual_seed(semente)
    set_seed(semente)


def carregar_tabela() -> pd.DataFrame:
    tabela = pd.read_csv(ARQUIVO_DATASET, encoding="utf-8")
    if list(tabela.columns) != ["texto", "intencao"]:
        raise SystemExit("O CSV precisa das colunas texto e intencao.")
    desconhecidos = sorted(set(tabela["intencao"]) - set(ROTULOS))
    if desconhecidos:
        raise SystemExit(f"Rótulos fora da lista prevista: {desconhecidos}")
    if tabela["texto"].duplicated().any():
        raise SystemExit("Há textos duplicados no dataset.")
    if len(tabela) < 30:
        raise SystemExit("O dataset precisa de pelo menos 30 exemplos.")
    return tabela


def dividir(tabela: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    treino_val, teste = train_test_split(
        tabela,
        test_size=PROPORCAO_TESTE,
        random_state=SEMENTE,
        stratify=tabela["intencao"],
    )
    validacao_ratio = PROPORCAO_VALIDACAO / (1.0 - PROPORCAO_TESTE)
    treino, validacao = train_test_split(
        treino_val,
        test_size=validacao_ratio,
        random_state=SEMENTE,
        stratify=treino_val["intencao"],
    )
    return (
        treino.reset_index(drop=True),
        validacao.reset_index(drop=True),
        teste.reset_index(drop=True),
    )


def contagem(serie: pd.Series) -> dict:
    return {str(rotulo): int(quantidade) for rotulo, quantidade in serie.value_counts().sort_index().items()}


def metricas_de(reais: list[str], previstos: list[str]) -> dict:
    return {
        "acuracia": round(float(accuracy_score(reais, previstos)), 4),
        "f1_macro": round(float(f1_score(reais, previstos, average="macro", labels=list(ROTULOS))), 4),
        "f1_por_classe": {
            rotulo: round(float(valor), 4)
            for rotulo, valor in zip(
                ROTULOS,
                f1_score(reais, previstos, average=None, labels=list(ROTULOS)),
            )
        },
        "matriz_confusao": confusion_matrix(reais, previstos, labels=list(ROTULOS)).tolist(),
        "relatorio": classification_report(
            reais,
            previstos,
            labels=list(ROTULOS),
            digits=4,
            zero_division=0,
        ),
    }


def desenhar_matrizes(matriz_modelo: np.ndarray, matriz_base: np.ndarray, destino) -> None:
    fig, eixos = plt.subplots(1, 2, figsize=(14, 6.2))
    for eixo, matriz, titulo in (
        (eixos[0], matriz_base, "Baseline TF-IDF + regressão logística"),
        (eixos[1], matriz_modelo, "DistilBERT ajustado"),
    ):
        imagem = eixo.imshow(matriz, cmap="Blues")
        eixo.set_title(titulo, fontsize=11)
        eixo.set_xticks(range(len(ROTULOS)), list(ROTULOS), rotation=40, ha="right", fontsize=8)
        eixo.set_yticks(range(len(ROTULOS)), list(ROTULOS), fontsize=8)
        eixo.set_xlabel("Previsto")
        eixo.set_ylabel("Real")
        limite = max(int(matriz.max()), 1)
        for i in range(matriz.shape[0]):
            for j in range(matriz.shape[1]):
                cor = "white" if matriz[i, j] > limite / 2 else "#1f2933"
                eixo.text(j, i, int(matriz[i, j]), ha="center", va="center", color=cor, fontsize=8)
        fig.colorbar(imagem, ax=eixo, fraction=0.046)
    fig.suptitle("Matriz de confusão no conjunto de teste", fontsize=13)
    fig.tight_layout()
    fig.savefig(destino, dpi=140)
    plt.close(fig)


def avaliar_modelo(modelo, tokenizer, textos: list[str]) -> list[str]:
    modelo.eval()
    previstos = []
    with torch.no_grad():
        for inicio in range(0, len(textos), TAMANHO_LOTE):
            lote = textos[inicio : inicio + TAMANHO_LOTE]
            codigos = tokenizer(
                lote,
                truncation=True,
                padding=True,
                max_length=COMPRIMENTO_MAXIMO,
                return_tensors="pt",
            )
            logits = modelo(**codigos).logits
            indices = logits.argmax(dim=-1).tolist()
            previstos.extend(ROTULOS[indice] for indice in indices)
    return previstos


def treinar_rede(treino: pd.DataFrame, validacao: pd.DataFrame, log) -> tuple[object, object, list[dict]]:
    tokenizer = AutoTokenizer.from_pretrained(MODELO_CLASSIFICADOR)
    modelo = AutoModelForSequenceClassification.from_pretrained(
        MODELO_CLASSIFICADOR,
        num_labels=len(ROTULOS),
        id2label={indice: rotulo for indice, rotulo in enumerate(ROTULOS)},
        label2id={rotulo: indice for indice, rotulo in enumerate(ROTULOS)},
    )
    mapa = {rotulo: indice for indice, rotulo in enumerate(ROTULOS)}
    gerador = torch.Generator()
    gerador.manual_seed(SEMENTE)
    loader = DataLoader(
        ConjuntoTextos(
            treino["texto"].tolist(),
            [mapa[rotulo] for rotulo in treino["intencao"]],
            tokenizer,
            COMPRIMENTO_MAXIMO,
        ),
        batch_size=TAMANHO_LOTE,
        shuffle=True,
        generator=gerador,
    )
    otimizador = torch.optim.AdamW(
        modelo.parameters(),
        lr=TAXA_APRENDIZADO,
        weight_decay=PESO_DECAIMENTO,
    )
    historico = []
    melhor_f1 = -1.0
    melhor_estado = None
    melhor_epoca = 0
    modelo.train()
    for epoca in range(1, EPOCAS + 1):
        inicio = time.perf_counter()
        perdas = []
        for lote in loader:
            otimizador.zero_grad()
            saida = modelo(**lote)
            saida.loss.backward()
            otimizador.step()
            perdas.append(float(saida.loss.item()))
        previstos_val = avaliar_modelo(modelo, tokenizer, validacao["texto"].tolist())
        f1_val = float(
            f1_score(
                validacao["intencao"],
                previstos_val,
                average="macro",
                labels=list(ROTULOS),
            )
        )
        acuracia_val = float(accuracy_score(validacao["intencao"], previstos_val))
        if f1_val > melhor_f1:
            melhor_f1 = f1_val
            melhor_epoca = epoca
            melhor_estado = {chave: valor.detach().cpu().clone() for chave, valor in modelo.state_dict().items()}
        registro = {
            "epoca": epoca,
            "perda_media_treino": round(sum(perdas) / len(perdas), 4),
            "acuracia_validacao": round(acuracia_val, 4),
            "f1_macro_validacao": round(f1_val, 4),
            "segundos": round(time.perf_counter() - inicio, 1),
            "selecionada": False,
        }
        historico.append(registro)
        linha = (
            f"Época {epoca}/{EPOCAS} perda={registro['perda_media_treino']:.4f} "
            f"acuracia_val={registro['acuracia_validacao']:.4f} "
            f"f1_macro_val={registro['f1_macro_validacao']:.4f} "
            f"tempo_s={registro['segundos']}"
        )
        print(linha)
        log.write(linha + "\n")
        log.flush()
        modelo.train()
    if melhor_estado is not None:
        modelo.load_state_dict(melhor_estado)
    for registro in historico:
        registro["selecionada"] = registro["epoca"] == melhor_epoca
    linha_escolha = f"epoca_selecionada={melhor_epoca} f1_macro_validacao={melhor_f1:.4f}"
    print(linha_escolha)
    log.write(linha_escolha + "\n")
    log.flush()
    return modelo, tokenizer, historico


def executar() -> None:
    configurar_saida()
    fixar_semente(SEMENTE)
    EVIDENCIA_FINETUNE.mkdir(parents=True, exist_ok=True)
    PASTA_CLASSIFICADOR.mkdir(parents=True, exist_ok=True)

    tabela = carregar_tabela()
    treino, validacao, teste = dividir(tabela)
    for nome, parte in ("treino", treino), ("validacao", validacao), ("teste", teste):
        parte.to_csv(PASTA_DATASET / f"{nome}.csv", index=False, encoding="utf-8")

    log_caminho = EVIDENCIA_FINETUNE / "log_treino.txt"
    with log_caminho.open("w", encoding="utf-8") as log:
        cabecalho = [
            f"inicio={datetime.now().isoformat(timespec='seconds')}",
            f"modelo={MODELO_CLASSIFICADOR}",
            f"epocas={EPOCAS}",
            f"taxa_aprendizado={TAXA_APRENDIZADO}",
            f"batch_size={TAMANHO_LOTE}",
            f"max_length={COMPRIMENTO_MAXIMO}",
            f"otimizador=AdamW",
            f"weight_decay={PESO_DECAIMENTO}",
            f"semente={SEMENTE}",
            f"dispositivo=cpu",
            f"treino={len(treino)} validacao={len(validacao)} teste={len(teste)}",
            "contagem_treino=" + json.dumps(contagem(treino["intencao"]), ensure_ascii=False),
            "contagem_validacao=" + json.dumps(contagem(validacao["intencao"]), ensure_ascii=False),
            "contagem_teste=" + json.dumps(contagem(teste["intencao"]), ensure_ascii=False),
        ]
        for linha in cabecalho:
            print(linha)
            log.write(linha + "\n")
        log.flush()

        inicio_baseline = time.perf_counter()
        baseline = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
                ("clf", LogisticRegression(max_iter=2000, random_state=SEMENTE)),
            ]
        )
        baseline.fit(treino["texto"], treino["intencao"])
        previstos_base = baseline.predict(teste["texto"]).tolist()
        metricas_base = metricas_de(teste["intencao"].tolist(), previstos_base)
        segundos_base = round(time.perf_counter() - inicio_baseline, 1)
        log.write(f"baseline_segundos={segundos_base}\n")
        log.write("baseline_relatorio=\n" + metricas_base["relatorio"] + "\n")
        log.flush()
        joblib.dump(baseline, ARQUIVO_BASELINE)

        inicio_rede = time.perf_counter()
        modelo, tokenizer, historico = treinar_rede(treino, validacao, log)
        previstos = avaliar_modelo(modelo, tokenizer, teste["texto"].tolist())
        metricas_modelo = metricas_de(teste["intencao"].tolist(), previstos)
        segundos_rede = round(time.perf_counter() - inicio_rede, 1)
        log.write(f"finetune_segundos={segundos_rede}\n")
        log.write("finetune_relatorio=\n" + metricas_modelo["relatorio"] + "\n")
        log.write(f"fim={datetime.now().isoformat(timespec='seconds')}\n")

        modelo.save_pretrained(PASTA_CLASSIFICADOR)
        tokenizer.save_pretrained(PASTA_CLASSIFICADOR)

    erros = []
    for texto, real, previsto_modelo, previsto_base in zip(
        teste["texto"], teste["intencao"], previstos, previstos_base
    ):
        if real != previsto_modelo or real != previsto_base:
            erros.append(
                {
                    "texto": texto,
                    "real": real,
                    "previsto_finetune": previsto_modelo,
                    "previsto_baseline": previsto_base,
                    "finetune_errou": real != previsto_modelo,
                    "baseline_errou": real != previsto_base,
                }
            )

    desenhar_matrizes(
        np.array(metricas_modelo["matriz_confusao"]),
        np.array(metricas_base["matriz_confusao"]),
        EVIDENCIA_FINETUNE / "matriz_confusao.png",
    )
    (EVIDENCIA_FINETUNE / "matriz_confusao_modelo.json").write_text(
        json.dumps(
            {"rotulos": list(ROTULOS), "matriz": metricas_modelo["matriz_confusao"]},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (EVIDENCIA_FINETUNE / "matriz_confusao_baseline.json").write_text(
        json.dumps(
            {"rotulos": list(ROTULOS), "matriz": metricas_base["matriz_confusao"]},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (EVIDENCIA_FINETUNE / "erros_teste.json").write_text(
        json.dumps(erros, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    pacote = {
        "semente": SEMENTE,
        "modelo": MODELO_CLASSIFICADOR,
        "hiperparametros": {
            "epocas": EPOCAS,
            "taxa_aprendizado": TAXA_APRENDIZADO,
            "batch_size": TAMANHO_LOTE,
            "max_length": COMPRIMENTO_MAXIMO,
            "otimizador": "AdamW",
            "weight_decay": PESO_DECAIMENTO,
            "proporcao_teste": PROPORCAO_TESTE,
            "proporcao_validacao_do_total": PROPORCAO_VALIDACAO,
        },
        "baseline": {
            "metodo": "TF-IDF (1-2 gramas, sublinear_tf) + LogisticRegression",
            "treino": "somente o conjunto de treino, o mesmo do DistilBERT",
        },
        "split": {
            "total": int(len(tabela)),
            "treino": int(len(treino)),
            "validacao": int(len(validacao)),
            "teste": int(len(teste)),
            "contagem_teste": contagem(teste["intencao"]),
        },
        "historico_validacao": historico,
        "segundos_baseline": segundos_base,
        "segundos_finetune": segundos_rede,
        "baseline_teste": {chave: valor for chave, valor in metricas_base.items() if chave != "relatorio"},
        "finetune_teste": {chave: valor for chave, valor in metricas_modelo.items() if chave != "relatorio"},
        "erros_finetune": [erro for erro in erros if erro["finetune_errou"]],
    }
    (EVIDENCIA_FINETUNE / "metricas.json").write_text(
        json.dumps(pacote, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"baseline": pacote["baseline_teste"], "finetune": pacote["finetune_teste"]}, ensure_ascii=False, indent=2))
    print("Evidências em", EVIDENCIA_FINETUNE)


def carregar_classificador():
    if not PASTA_CLASSIFICADOR.exists():
        raise SystemExit(
            "Classificador não encontrado. Execute antes: python -m src.finetune.treinar"
        )
    tokenizer = AutoTokenizer.from_pretrained(PASTA_CLASSIFICADOR)
    modelo = AutoModelForSequenceClassification.from_pretrained(PASTA_CLASSIFICADOR)
    modelo.eval()
    return modelo, tokenizer


def classificar(texto: str, modelo=None, tokenizer=None) -> dict:
    if modelo is None or tokenizer is None:
        modelo, tokenizer = carregar_classificador()
    codigos = tokenizer(
        texto,
        truncation=True,
        padding=True,
        max_length=COMPRIMENTO_MAXIMO,
        return_tensors="pt",
    )
    with torch.no_grad():
        probs = torch.softmax(modelo(**codigos).logits, dim=-1)[0]
    indice = int(probs.argmax())
    rotulos = modelo.config.id2label
    intencao = rotulos.get(indice, rotulos.get(str(indice)))
    return {
        "intencao": intencao,
        "confianca": round(float(probs[indice]), 4),
    }


if __name__ == "__main__":
    executar()
