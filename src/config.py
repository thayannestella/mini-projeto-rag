"""Caminhos, sementes e hiperparâmetros compartilhados pelas três atividades."""

from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]

PASTA_DOCUMENTOS = RAIZ / "data" / "documentos"
PASTA_DATASET = RAIZ / "data" / "dataset"
ARQUIVO_DATASET = PASTA_DATASET / "intencoes.csv"
ARQUIVO_PERGUNTAS = RAIZ / "data" / "perguntas_teste.json"
ARQUIVO_MENSAGENS = RAIZ / "data" / "mensagens_demonstracao.json"

PASTA_EVIDENCIAS = RAIZ / "evidencias"
EVIDENCIA_RAG = PASTA_EVIDENCIAS / "rag"
EVIDENCIA_FINETUNE = PASTA_EVIDENCIAS / "finetune"
EVIDENCIA_SOLUCAO = PASTA_EVIDENCIAS / "solucao"

PASTA_MODELOS = RAIZ / "modelos"
PASTA_CHROMA = PASTA_MODELOS / "chroma"
PASTA_CLASSIFICADOR = PASTA_MODELOS / "classificador"
ARQUIVO_BASELINE = PASTA_MODELOS / "baseline.joblib"

# Semente única para divisão do dataset, treino e baseline.
SEMENTE = 42

# Atividade A — RAG.
# Cada parágrafo da norma vira um trecho. Se passar de 450 caracteres, a sobra
# é fatiada com 80 caracteres de sobreposição (~18%), sempre no limite da palavra.
# O limiar de cosseno sozinho deixa passar vizinho fraco; a resposta também exige
# pelo menos dois termos informativos em comum com a pergunta.
MODELO_EMBEDDING = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
TAMANHO_CHUNK = 450
SOBREPOSICAO = 80
# Top-5: o embedding às vezes ranqueia um vizinho com o mesmo nome de procedimento
# acima do parágrafo que contém o termo raro. A frase citada é reordenada pelo
# apoio lexical, e a resposta mostra no máximo três frases.
TOP_K = 5
LIMIAR_SIMILARIDADE = 0.40
LIMIAR_SIMILARIDADE_ALTA = 0.65
MIN_TERMOS_APOIO = 2
COLECAO_CHROMA = "clinica_sorriso_norte"

# Atividade B — classificação. DistilBERT em português cabe em CPU.
MODELO_CLASSIFICADOR = "adalbertojunior/distilbert-portuguese-cased"
# 5e-5 e 12 épocas: com 72 exemplos, 2e-5 em 4 épocas quase não move a perda.
# O teste usa a época de maior F1 macro na validação, não a última.
EPOCAS = 12
TAXA_APRENDIZADO = 5e-5
TAMANHO_LOTE = 8
COMPRIMENTO_MAXIMO = 64
PESO_DECAIMENTO = 0.01
PROPORCAO_TESTE = 0.20
PROPORCAO_VALIDACAO = 0.15

ROTULOS = (
    "agendamento",
    "convenio",
    "preparo",
    "cancelamento",
    "valores",
    "procedimentos",
    "fora_de_escopo",
)
