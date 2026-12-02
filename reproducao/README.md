# Reprodução do experimento Suicide Watch

Pipeline reconstruído para executar de ponta a ponta o experimento do paper
*Concept-based explanations for neural language classifiers*. O repositório
original não traz os pesos do modelo, o código de treino, a conversão das
ativações nem a função `TCAV.interpret2` (de uma versão modificada do Captum).

**Comece pelo notebook [`pipeline_suicide.ipynb`](pipeline_suicide.ipynb)**: ele explica e conecta todas as etapas.

| Arquivo | Etapa | Substitui |
|---|---|---|
| `suicide_common.py` | caminhos, split 80/20 (seed 42), carregamento do modelo | trechos repetidos nos notebooks |
| `train_suicide.py` | 2. fine-tuning do classificador | — (não publicado) |
| `extract_activations.py` | 3. ativações da camada 11 por token | `B_suicide_bert_logging.ipynb` + conversão ausente |
| `cluster_concepts.py` | 4. conceitos via clustering aglomerativo | `C_heirarchical clustering.ipynb` |
| `tcav_scores.py` | 5. gradientes, CAVs, sensibilidades, TCAVq | `D_sensitivity_scores_svm.ipynb` |
| `inspect_posts.py` | 5b. inspeção de posts individuais + testes de sanidade do TCAV (Eq. 1, simetria) | — (novo) |
| `evaluate_concepts.py` | 6. ablação e injeção com top 10/30 conceitos e controles, comparadas à Tabela 1 do artigo | `E2_evaluating_explanations_perclass.ipynb` |
| `random_words.txt` | palavras aleatórias do controle de injeção | lista `random1` do notebook E2 |

## Como executar

```bash
pip install -r requirements.txt captum==0.8.0 wordcloud==1.9.6
python -c "import nltk; nltk.download('stopwords')"

# dataset: https://www.kaggle.com/datasets/nikhileswarkomati/suicide-watch
mkdir -p suicide && curl -L -o suicide/sw.zip \
  https://www.kaggle.com/api/v1/datasets/download/nikhileswarkomati/suicide-watch \
  && unzip suicide/sw.zip -d suicide && rm suicide/sw.zip

python reproducao/train_suicide.py      # ~1h40 numa RTX 4060 Ti → models/bert_suicide_BCELoss_27June.pt
jupyter lab reproducao/pipeline_suicide.ipynb   # passos 3–6 (cada um pode rodar sozinho via linha de comando)
```

Todas as saídas vão para `outputs/` na raiz do repositório, com os mesmos nomes de pasta usados nos notebooks originais.
O notebook salva cada resultado em CSV e, ao rodar de novo, carrega o que já existe. Uma etapa só é refeita se seus
arquivos faltarem, se estiverem mais velhos que aquilo de que dependem ou se `RECOMPUTE = True`. A inspeção dos 5 posts
fica em `outputs/inspection/`, e a checagem do classificador em `outputs/classifier/`.
Para um teste rápido (poucos dados, CPU, modelo qualquer):
`QUICK=1 SUICIDE_DEVICE=cpu SUICIDE_OUT=/tmp/teste jupyter nbconvert --execute --to notebook reproducao/pipeline_suicide.ipynb`.

Recursos: GPU com ≥ 12 GB para o treino; ~25 GB de RAM livre para o clustering (ligação média em 50 mil pontos).

## Diferenças em relação ao original

Referência: ElSayed & Abu-Elkheir, *Concept-based explanations for neural language classifiers*,
Procedia Computer Science 275 (2026) 47–55. O notebook marca com **[artigo]** o que vem do paper e com
**[código]** o que vem dos notebooks quando o paper não especifica (por exemplo, o uso do `[CLS]` e a camada 11).


* Hiperparâmetros de treino desconhecidos. Usamos os valores padrão de fine-tuning de BERT, mais um lr próprio para a cabeça (sem ele, o modelo fica preso em 50%).
* **Clustering sobre vetores centralizados** (padrão; `--no-center` volta ao método original). O fine-tuning deixa
  os tokens da camada 11 muito alinhados (cosseno médio 0,58 vs 0,29 no BERT pré-treinado), e com os vetores crus
  ~82% dos tokens caem num só cluster (no notebook C da autora, o maior tinha 5,6%). A centralização vale só para
  agrupar; CAVs, gradientes e TCAV usam as ativações originais.
* Stopwords do NLTK atual: 198 palavras (a autora usou uma versão com 179).
* Gradientes calculados diretamente. São equivalentes ao `interpret2`, porque só a posição `[CLS]` tem gradiente não nulo.
* O controle de injeção usa as mesmas 25 palavras nos dois braços. O E2 usava 20 no braço aleatório e tinha um bug que inseria caracteres em vez de palavras quando o post não tinha pontuação.
* A comparação com ConceptSHAP foi omitida (`suicide_concept_words.json` não foi publicado).

O split foi validado contra as saídas salvas no notebook C: os primeiros 64 posts geram os mesmos 11.913 tokens.
