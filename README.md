# Mini projeto de IA — assistente da Clínica Odontológica Sorriso Norte

Trabalho da unidade curricular de Inteligência Artificial (Faculdade Senac). As três atividades contam a mesma história: a mensagem de um paciente é classificada por um modelo ajustado e respondida com trechos da base interna da clínica, sempre com a fonte.

Ambiente testado: Python 3.11, CPU, sem GPU e sem API paga. Se o Ollama não estiver em execução, a resposta é montada só com os trechos recuperados e não completa fato ausente nos documentos.

## Instalação

Na raiz do repositório, com Python 3.11:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

O primeiro uso baixa o modelo de embeddings e o DistilBERT em português. É preciso acesso à internet nessa etapa.

## Como executar

Os comandos rodam na raiz do repositório, com o Python do ambiente virtual. A ordem importa: a atividade C usa o índice da A e o classificador da B.

```powershell
.\.venv\Scripts\python.exe -m src.rag.pipeline
.\.venv\Scripts\python.exe -m src.finetune.treinar
.\.venv\Scripts\python.exe -m src.solucao.demonstrar
```

| Atividade | Comando | O que grava |
| --- | --- | --- |
| A — RAG | `python -m src.rag.pipeline` | `evidencias/rag/` |
| B — Fine-tuning | `python -m src.finetune.treinar` | `evidencias/finetune/` |
| C — Mini solução | `python -m src.solucao.demonstrar` | `evidencias/solucao/` |

O relatório em PDF fica em `relatorio/`. Os números do relatório saem dos JSON dessa pasta de evidências.

## Onde está cada parte

- `data/documentos/` — seis normas internas da clínica (horários, convênios, procedimentos, cancelamento, preparo e valores).
- `data/dataset/intencoes.csv` — 112 mensagens rotuladas em sete intenções. O treino grava também `treino.csv`, `validacao.csv` e `teste.csv`.
- `data/perguntas_teste.json` — sete perguntas do RAG, incluindo uma cujo assunto não está na base.
- `src/rag/pipeline.py` — fatiamento, embeddings, ChromaDB, busca top-3 e resposta com citação.
- `src/finetune/treinar.py` — split estratificado (semente 42), baseline TF-IDF + regressão logística e ajuste do DistilBERT.
- `src/solucao/demonstrar.py` — classifica a intenção, recupera o contexto e devolve resposta e fontes.
- `src/config.py` — semente, tamanho de chunk, limiar, hiperparâmetros e caminhos.

Os pesos baixados e o índice vetorial ficam em `modelos/` e não entram no Git: o README reconstrói essa pasta ao rodar A e B.

O relatório está em `relatorio/Recuperacao_IA_Thayanne.pdf`. Para gerá-lo de novo, depois de A, B e C:

```powershell
.\.venv\Scripts\python.exe relatorio\gerar_pdf.py
```

## Resultados da execução usada no relatório

Números lidos de `evidencias/`, não estimados.

- RAG: 6 documentos, 38 trechos, 7 perguntas de teste. As sete ficaram de acordo com o esperado, inclusive a recusa do cardápio ausente da base. Registro em `evidencias/rag/resultado.json`.
- Fine-tuning: 112 exemplos, semente 42, teste com 23. DistilBERT ajustado (época 8): acurácia 0,8261 e F1 macro 0,827. Baseline TF-IDF + regressão logística: acurácia 0,4348 e F1 macro 0,4364. Registro em `evidencias/finetune/metricas.json`.
- Mini solução: quatro mensagens em `evidencias/solucao/demonstracao.json`, com intenção, resposta e fontes.
