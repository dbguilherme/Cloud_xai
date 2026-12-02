import sys
import nbformat as nbf

out = sys.argv[1]
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Explicações por conceitos para o classificador de ideação suicida — pipeline completo

Este notebook reproduz, de ponta a ponta, o experimento *Suicide Watch* do paper
**"Concept-based explanations for neural language classifiers"** (ElSayed & Abu-Elkheir,
*Procedia Computer Science* 275, 2026, pp. 47–55, ACLing 2025) e explica o que cada etapa gera.

Ao longo do texto, **[artigo]** marca o que vem do paper e **[código]** marca o que vem do
código/notebooks do repositório, quando o paper não especifica.

> ⚠️ **Aviso de conteúdo:** o dataset contém postagens do Reddit sobre crises de saúde mental e autolesão.
> Este é um trabalho de pesquisa em metodologia de explicabilidade, não uma ferramenta de triagem.

## Visão geral

```
 Suicide_Detection.csv
        │
 [1] split 80/20 (igual aos notebooks)
        │
 [2] fine-tuning BERT + cabeça de 4 camadas ─────────────► models/bert_suicide_BCELoss_27June.pt
        │
 [3] ativações da camada 11, um vetor de 768 por token ──► outputs/attribution_results/
        │
 [4] clustering aglomerativo dos tokens = CONCEITOS ─────► outputs/clustering_results/, word_clouds/
        │
 [5] TCAV: CAV por conceito, gradientes, sensibilidade ──► outputs/CAVs/, gradients/, sensitivity/, tcavscores/
        │
 [6] avaliação causal: ablação e injeção de conceitos ───► outputs/evaluation/
```

| Passo | Notebook original | Aqui | O que mudou |
|---|---|---|---|
| 2 | — (não publicado) | `train_suicide.py` | o código de treino e os pesos não estavam no repositório; foram reconstruídos |
| 3 | `B_suicide_bert_logging` | `extract_activations.py` | o B salvava JSON sem tokens; faltava a conversão para os CSVs que o C lê |
| 4 | `C_heirarchical clustering` | `cluster_concepts.py` | mesmo método; caminhos corrigidos |
| 5 | `D_sensitivity_scores_svm` | `tcav_scores.py` | o D usava `TCAV.interpret2`, que só existe numa versão modificada do Captum |
| 6 | `E2_evaluating_explanations_perclass` | `evaluate_concepts.py` | núcleo da ablação/injeção; ConceptSHAP omitido (arquivo não publicado) |

**Como usar:** todo resultado é salvo em CSV dentro de `outputs/`. Ao rodar de novo, cada etapa carrega
os arquivos existentes e só recalcula se eles faltarem, se ficaram mais velhos que aquilo de que dependem
(modelo, conceitos, CAVs), se a configuração do clustering mudou ou se `RECOMPUTE = True`.
O treino (≈1h40 numa RTX 4060 Ti) é feito fora do notebook:
`python reproducao/train_suicide.py`.
""")

md("## 0. Configuração")
code(r"""
import os, sys
from pathlib import Path

# o notebook mora em reproducao/; funciona também se aberto a partir da raiz do repositório
HERE = Path.cwd() if (Path.cwd() / "suicide_common.py").exists() else Path.cwd() / "reproducao"
sys.path.insert(0, str(HERE))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image, display

import suicide_common as sc
import extract_activations, cluster_concepts, tcav_scores, evaluate_concepts

RECOMPUTE = False                       # True: recalcula etapas mesmo se os arquivos existirem
QUICK = os.environ.get("QUICK") == "1"  # modo de teste rápido com poucos dados

P = dict(
    n_posts    = 64   if QUICK else 2000,   # posts por classe para extrair ativações (passo 3)
    max_tokens = 2000 if QUICK else 50000,  # tokens de conteúdo clusterizados (passo 4, como no notebook C)
    n_clusters = {"pos": 60, "neg": 40} if QUICK else {"pos": 600, "neg": 400},
    grad_n     = 32   if QUICK else 8500,   # amostras para gradientes (passo 5; notebook D usou 500..9000)
    n_test     = 64   if QUICK else None,   # posts de teste por classe na avaliação (None = todos)
    topcounts  = (2, 5) if QUICK else (10, 30),  # top-k conceitos na ablação/injeção (passo 6; artigo: 10 e 30)
    center     = True,  # centralizar os vetores antes do clustering (passo 4; False = método original)
)
def needed(path):
    return RECOMPUTE or not Path(path).exists()

def is_fresh(path, deps=()):
    # o arquivo existe e é mais novo que tudo de que depende (ex.: modelo, CAVs)
    path = Path(path)
    return (not RECOMPUTE and path.exists()
            and all(path.stat().st_mtime >= Path(d).stat().st_mtime for d in deps if Path(d).exists()))

def cached(path, compute, deps=(), **read_kw):
    # lê o CSV salvo se estiver atualizado; senão calcula, salva e devolve
    path = Path(path)
    if is_fresh(path, deps):
        print(f"(carregado de {path})")
        return pd.read_csv(path, **read_kw)
    df = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"(salvo em {path})")
    return df

# cores (paleta categórica validada: azul = suicídio/conceito, laranja = controle/não-suicídio)
C1, C2 = "#257de0", "#f47230"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e5e5e5", "axes.axisbelow": True})

print("raiz do repositório:", sc.ROOT)
print("saídas em:          ", sc.OUT)
print("modelo:             ", sc.MODEL_PT, "(existe)" if sc.MODEL_PT.exists() else "(NÃO EXISTE)")
print("dispositivo:        ", sc.device())
""")

md(r"""
## 1. Dados e divisão treino/teste

O dataset do Kaggle tem 232.074 posts, metade da classe `suicide` (r/SuicideWatch) e metade
`non-suicide`. Todos os notebooks originais usam a mesma divisão:
`train_test_split(test_size=0.2, stratify=y, random_state=42)`, e `sc.load_split()` faz exatamente isso.

**Rótulos:** `pos` = 1 = suicide, `neg` = 0 = non-suicide. Essa nomenclatura (`pos`/`neg`) aparece em
todos os arquivos de saída.

**[artigo]** 232.074 posts de r/SuicideWatch (positivo) e r/Teenagers (negativo), 116.037 por classe;
split 80/20; tokenizador do BERT com truncagem em 512 tokens.
**[código]** a semente (`random_state=42`) e a estratificação.

A divisão foi conferida contra as saídas salvas no notebook C da autora: os 64 primeiros posts de treino
da classe suicide geram exatamente **11.913 tokens**, o mesmo número que o notebook dela mostra.
""")
code(r"""
split = sc.load_split()
pd.DataFrame({
    "treino": [len(split["X_train_pos"]), len(split["X_train_neg"])],
    "teste":  [len(split["X_test_pos"]),  len(split["X_test_neg"])],
}, index=["suicide (pos)", "non-suicide (neg)"])
""")

md(r"""
## 2. O classificador

**[artigo]** "BERT-uncased from the Hugging Face transformers library with 4 fully connected layers added
on top" (seção 3.1). O artigo não dá mais detalhes; o resto vem de `sucideClassifier.TextClassificationModel`:

* **[código]** `bert-base-uncased`, do qual se usa o vetor do token `[CLS]` na saída da última camada (camada 11);
* **[código]** cabeça de 4 camadas lineares: 768 → 64 → 32 → 8 → 2, com **softmax** na saída;
* **[código]** treinado com **BCELoss** sobre rótulos one-hot (daí o nome `bert_suicide_BCELoss_27June.pt`).

Referência do artigo (Tabela 1): o modelo original tem **sensibilidade 0,986** em posts de suicide e
**especificidade 0,958** em posts de non-suicide.

Os pesos originais não foram publicados, nem os hiperparâmetros de treino. `train_suicide.py` reconstrói o treino com valores padrão
de fine-tuning de BERT (2 épocas, lr 2e-5, batch efetivo 32, warmup de 10%). Um detalhe foi necessário:
a cabeça é inicializada com desvio-padrão 0,02, então sua saída começa quase constante. Com o lr do BERT,
o modelo ficava preso em 50% de acurácia; por isso a cabeça usa um lr próprio (`--head-lr 1e-3`).

Nesta etapa conferimos o modelo treinado numa amostra do conjunto de teste.
""")
code(r"""
log = sc.ROOT / "logs" / "train_suicide.log"
if log.exists():  # métricas registradas durante o treino
    lines = log.read_text(errors="ignore").replace("\r", "\n").splitlines()
    print("\n".join(l for l in lines if l.startswith(("epoch", "done", "saved"))))

if not sc.MODEL_PT.exists():
    raise SystemExit("Modelo não encontrado: rode `python reproducao/train_suicide.py` primeiro.")

tokenizer = sc.load_tokenizer()
model = sc.load_model()
def classifier_check(n=64 if QUICK else 2000):
    return pd.DataFrame([{"classe": name, "posts de teste": n,
                          "acurácia": (sc.predict(model, tokenizer, split[f"X_test_{c}"][:n]) == (c == "pos")).mean()}
                         for c, name in sc.CLASSES.items()])

# um arquivo por modelo: trocar SUICIDE_MODEL_PT não reaproveita o resultado de outro checkpoint
cached(sc.OUT / "classifier" / f"test_accuracy_{sc.MODEL_PT.stem}.csv", classifier_check, deps=[sc.MODEL_PT])
""")

md(r"""
## 3. Ativações por token (notebook B)

Para descobrir conceitos, olhamos o que o modelo "vê" internamente. Cada post passa pelo BERT e
guardamos a saída da **camada 11** para **cada token**: um vetor de 768 números que representa aquele token
no contexto do post. **[artigo]** "the activations of the later layers of the model are logged for each token
from a random subset of the input data"; **[código]** o número da camada (11).

* Usamos posts de **treino**, separados por classe (`suicide11/` e `non-suicide11/`).
* Tokens de padding são descartados ("padding_removed"). `[CLS]` e `[SEP]` são mantidos para que o
  passo 4 saiba onde começa e termina cada post.
* Formato: um CSV por batch; cada linha é um token, com colunas `0`…`767` e `token`.

O notebook B usava 5.000 posts por classe, mas o notebook C só clusteriza os primeiros 50.000 tokens
de conteúdo. Cada post rende ~30 tokens de conteúdo, então 2.000 posts por classe (~60 mil) bastam e
reduzem o CSV de ~7 GB para ~2,9 GB por classe.
""")
code(r"""
first_batch = sc.ACT_DIR / f"suicide{sc.LAYER}" / "batch0.csv"
if needed(first_batch):
    extract_activations.run(n_posts=P["n_posts"], split=split, model=model, tokenizer=tokenizer)

for name in sc.CLASSES.values():
    files = list((sc.ACT_DIR / f"{name}{sc.LAYER}").glob("batch*.csv"))
    print(f"{name:12s}: {len(files)} arquivos de batch")
act = pd.read_csv(first_batch, keep_default_na=False)
print("batch0 de suicide:", act.shape, "→ linhas = tokens, colunas = 768 dimensões + token")
act[["token", "0", "1", "2", "767"]].head(8)
""")

md(r"""
## 4. Descoberta de conceitos por clustering (notebook C)

Um **conceito** aqui é um grupo de tokens cujas representações internas são parecidas. Se o modelo
representa "sad", "lonely" e "hopeless" de forma semelhante, eles caem no mesmo cluster.

**[artigo]** clustering aglomerativo, distância cosseno, ligação média; stopwords removidas; classes
clusterizadas separadamente; 600 conceitos positivos e 400 negativos, escolhidos por silhouette, Davies-Bouldin
e inspeção manual; clusters com menos de 10 tokens são descartados como outliers. Procedimento do notebook C:

1. remove tokens especiais (`[CLS]`), pedaços de palavra (`##ing`), tokens com caracteres fora de a–z
   e stopwords do NLTK;
2. pega os primeiros 50.000 tokens restantes;
3. aplica clustering **aglomerativo** com distância **cosseno** e ligação **média**: 600 clusters para
   suicide e 400 para non-suicide (os números que os notebooks D/E2 usam).

> **Divergência metodológica: centralização (`P["center"] = True`).** O fine-tuning faz os vetores dos tokens
> na camada 11 apontarem para direções parecidas: o cosseno médio entre tokens é 0,58, contra 0,29 no BERT
> pré-treinado. Com os vetores crus, a ligação média põe **~82% dos tokens num único cluster**, que engole
> justamente as palavras centrais (*want, feel, life…*). No notebook C da autora, o maior cluster tinha 5,6%.
> Subtrair o vetor médio antes de calcular o cosseno reduz o maior cluster para ~22%.
> A centralização é usada **só para agrupar**: o arquivo salvo guarda as ativações originais, então os CAVs, os
> gradientes e o TCAV (passo 5) continuam no espaço original da camada 11.
>
> Medições num teste com 10 mil tokens e 120 clusters (maior cluster): camada 9 = 65%, camada 10 = 83%,
> camada 11 = 87%, camada 11 centralizada = 22%, média das camadas 8–11 centralizada = 6,5%.

Cada linha do arquivo de saída é um token, com seu vetor, o post de origem (`sentence`) e o `cluster`.
As nuvens de palavras mostram o conteúdo de cada cluster.

*Diferenças conhecidas:* a lista de stopwords do NLTK atual tem 198 palavras (a da autora tinha 179).
A avaliação semântica com WordNet da seção 3.2.2 (MPS 0,435 pos / 0,129 neg) e as métricas usadas para
escolher 600/400 estão no notebook C e não são refeitas aqui.
""")
code(r"""
cluster_settings = {"center": P["center"], "n_clusters": P["n_clusters"], "max_tokens": P["max_tokens"]}
concepts_changed = (needed(sc.concepts_csv("pos", P["n_clusters"]["pos"])) or needed(sc.concepts_csv("neg", P["n_clusters"]["neg"]))
                    or cluster_concepts.clustering_meta() != cluster_settings)  # configuração mudou: refazer
if concepts_changed:
    cluster_concepts.run(n_clusters=P["n_clusters"], max_tokens=P["max_tokens"], center=P["center"])

# só token e cluster: ler as 768 colunas dos ~400 MB de cada arquivo é lento e não é preciso aqui
concepts = {c: pd.read_csv(sc.concepts_csv(c, P["n_clusters"][c]), usecols=["token", "cluster"], keep_default_na=False)
            for c in ("pos", "neg")}
for c, df in concepts.items():
    sizes = df["cluster"].value_counts()
    print(f"{c}: {len(df)} tokens em {df['cluster'].nunique()} clusters; "
          f"{(sizes > 10).sum()} têm mais de 10 tokens (só esses viram CAVs no passo 5)")

sizes = concepts["pos"]["cluster"].value_counts()
fig, ax = plt.subplots(figsize=(7, 3))
ax.hist(sizes, bins=np.logspace(0, np.log10(sizes.max() + 1), 30), color=C1, edgecolor="white", linewidth=1)
ax.set_xscale("log"); ax.set_xlabel("tokens no cluster (escala log)"); ax.set_ylabel("nº de clusters")
ax.set_title("Tamanho dos conceitos de suicide: poucos clusters grandes, muitos pequenos", loc="left", fontsize=10)
plt.show()
""")
code(r"""
def words_of(df, clus, k=12):
    return ", ".join(df.loc[df["cluster"] == clus, "token"].value_counts().index[:k])

top_clusters = concepts["pos"]["cluster"].value_counts().index[:8]
pd.DataFrame({"cluster": top_clusters,
              "tokens": [int((concepts["pos"]["cluster"] == c).sum()) for c in top_clusters],
              "palavras mais frequentes": [words_of(concepts["pos"], c) for c in top_clusters]})
""")

md(r"""
## 5. TCAV: quanto cada conceito influencia a decisão (notebook D)

TCAV (*Testing with Concept Activation Vectors*, Kim et al. 2018) mede se o modelo **usa** um conceito
para chegar à sua decisão. Há quatro ingredientes:

1. **CAV:** para cada conceito, um SVM linear separa os vetores dos tokens do conceito de um conjunto
   neutro aleatório. **[artigo]** o conjunto neutro vem de outros conceitos e das duas classes, com tamanho
   proporcional ao do conceito; **[código]** 2× o tamanho do conceito, depois balanceado. O vetor normal ao hiperplano do SVM é a
   *direção* do conceito no espaço de 768 dimensões → `CAVs/{pos,neg}/cav_rand_42.csv`.
2. **Gradiente:** para cada post, a derivada da probabilidade da classe-alvo em relação às ativações da
   camada 11. Ela indica para onde mover a representação para aumentar a confiança do modelo →
   `gradients/{pos,neg}_all_avg_gradients.csv`.
3. **Sensibilidade** = gradiente · CAV, a derivada direcional. Positiva significa que "mais desse
   conceito" aumenta a probabilidade da classe → `sensitivity/{dados}/..._{conceitos}_concepts_faster.csv`
   (linhas = posts, colunas = conceitos).
4. **TCAVq** = fração dos posts com sensibilidade acima de um limiar *t*. **[artigo]** os scores saíam muito
   polarizados (quase todos > 0,9 ou < 0,1) com *t* = 0, então a autora usou **t = 10⁻⁷** para ranquear os conceitos.
   As colunas `tcavq_pos`/`tcavq_neg` usam *t* = 0, e `tcavq_t-7` usa o limiar do artigo → `tcavscores/{pos,neg}/tcavscores_multi.csv`.

**[artigo]** "the gradient per sample was computed as the average layer gradient across its tokens".
**Sobre a reconstrução:** o notebook D obtinha os gradientes com `TCAV.interpret2`, uma função que só
existe na cópia modificada do Captum da autora. Aqui eles são calculados diretamente. Como a cabeça do
classificador só lê o `[CLS]`, o gradiente das outras 511 posições é exatamente zero, e a média sobre
512 posições do original equivale a `grad_CLS / 512`.
""")
code(r"""
tcav_file = sc.TCAV_DIR / "pos" / "tcavscores_multi.csv"
grads_exist = all((sc.GRAD_DIR / f"{c}_all_avg_gradients.csv").exists() for c in ("pos", "neg"))
tcav_changed = needed(tcav_file) or concepts_changed
if tcav_changed:
    # os gradientes não dependem dos conceitos: se já existem, são reaproveitados
    tcav_scores.run(grad_n=P["grad_n"], n_clusters=P["n_clusters"], reuse_gradients=grads_exist and not RECOMPUTE,
                    split=split, model=model, tokenizer=tokenizer)

grads = pd.read_csv(sc.GRAD_DIR / "pos_all_avg_gradients.csv")
cavs = pd.read_csv(sc.CAV_DIR / "pos" / "cav_rand_42.csv", header=None)
sens = pd.read_csv(sc.SENS_DIR / "pos" / "sensitivity_scores_pos_data_pos_concepts_faster.csv", header=None)
print(f"gradientes (posts suicide × 768):          {grads.shape}")
print(f"CAVs de conceitos suicide (conceitos × 1+768): {cavs.shape}")
print(f"sensibilidades (posts × conceitos):        {sens.shape}")

tcav = {c: pd.read_csv(sc.TCAV_DIR / c / "tcavscores_multi.csv") for c in ("pos", "neg")}
print("acurácia média dos CAVs (separação conceito vs aleatório):",
      {c: round(t["cav_accuracy"].mean(), 3) for c, t in tcav.items()})
""")

md(r"""
Um bom sinal de sanidade: conceitos **de suicide** devem ter TCAVq alto nos posts de suicide (empurram
a decisão para "suicide"), e conceitos **de non-suicide** devem ter TCAVq baixo nesses mesmos posts.
""")
code(r"""
fig, ax = plt.subplots(figsize=(7, 3))
bins = np.linspace(0, 1, 21)
ax.hist(tcav["pos"]["tcavq_pos"], bins=bins, color=C1, alpha=.85, label="conceitos de suicide", edgecolor="white")
ax.hist(tcav["neg"]["tcavq_pos"], bins=bins, color=C2, alpha=.85, label="conceitos de non-suicide", edgecolor="white")
ax.set_xlabel("TCAVq nos posts de suicide"); ax.set_ylabel("nº de conceitos")
ax.set_title("Quais conceitos empurram a decisão para \"suicide\"", loc="left", fontsize=10)
ax.legend(frameon=False)
plt.show()

ranking = evaluate_concepts.rank_concepts()
ranking["palavras"] = [words_of(concepts["pos"], c, 10) for c in ranking["Concept"]]
print("Conceitos de suicide mais influentes (TCAVq com limiar 1e-7, critério do notebook E2):")
ranking[["Concept", "concept_size", "tcavq_t-7", "tcavq_pos", "tcavq_neg", "palavras"]].head(15)
""")
code(r"""
# nuvens de palavras dos 6 conceitos mais influentes
wc_dir = sc.WORDCLOUD_DIR / "pos" / "cosine" / "average" / str(P["n_clusters"]["pos"]) / "white"
for c in ranking["Concept"][:6]:
    f = wc_dir / f"clus_{c}.png"
    if f.exists():
        display(Image(filename=str(f), width=420))
""")

md(r"""
## 5b. Inspeção de 5 posts: os conceitos fazem sentido e o TCAV está funcionando?

Os passos anteriores trabalham com milhares de posts. Aqui isolamos **5 posts de teste**, 3 de suicide e 2 de
non-suicide, curtos para facilitar a leitura e não vistos no treino. Para cada um verificamos:

1. **Quais conceitos aparecem no post:** cada token de conteúdo é ligado ao conceito de centróide mais próximo
   (similaridade cosseno das ativações da camada 11).
2. **Sensibilidade por conceito:** S = gradiente de p(suicide) · CAV (Eq. 1 do artigo), calculada para o post.
3. **Testes de sanidade do TCAV:**
   * *simetria:* como p(non-suicide) = 1 − p(suicide), as sensibilidades das duas classes devem ser opostas
     (S_suicide + S_non-suicide = 0);
   * *derivada direcional (Eq. 1):* empurrar as ativações da camada 11 por ε na direção do CAV deve mudar
     p(suicide) em ≈ ε × (gradiente · CAV); comparamos a diferença finita numérica com o valor analítico;
   * *coerência:* em posts de suicide, os conceitos de suicide (`pos_*`) devem ter mais S > 0 que os de non-suicide (`neg_*`).
4. **Ablação no post:** removemos as palavras dos 3 conceitos com maior S presentes no post e vemos quanto
   p(suicide) cai, comparando com a remoção do mesmo número de outras palavras do post, escolhidas ao acaso
   ("—" quando todas as palavras de conteúdo do post já estão nos 3 conceitos).
""")
code(r"""
import random
import inspect_posts as ip

def pick(texts, n, seed):  # posts de teste curtos (20–120 palavras), sorteados com semente fixa
    order = np.random.RandomState(seed).permutation(len(texts))
    return [texts[i] for i in order if 20 <= len(str(texts[i]).split()) <= 120][:n]

_tbl = None
def concepts_table():  # centróides e CAVs; só é montado (lento) se algo precisar ser recalculado
    global _tbl
    if _tbl is None:
        _tbl = ip.load_concepts(P["n_clusters"])
    return _tbl

INSPECT_DIR = sc.OUT / "inspection"
FILES_5B = {k: INSPECT_DIR / f"{k}.csv" for k in ("posts", "post_tokens", "post_sensitivities")}
DEPS_5B = [sc.MODEL_PT, *(sc.concepts_csv(c, P["n_clusters"][c]) for c in ("pos", "neg")),
           *(sc.CAV_DIR / c / "cav_rand_42.csv" for c in ("pos", "neg"))]

if not all(is_fresh(f, DEPS_5B) for f in FILES_5B.values()):
    tbl = concepts_table()
    texts = pick(split["X_test_pos"], 3, 1) + pick(split["X_test_neg"], 2, 2)
    rows_p, rows_t, rows_s = [], [], []
    for i, (cls, t) in enumerate(zip(["suicide"] * 3 + ["non-suicide"] * 2, texts)):
        a, name = ip.analyse_post(t, model, tokenizer, tbl), f"post {i + 1}"
        rows_p.append({"post": name, "classe": cls, "p(suicide)": a["p_suicide"], "texto": t})
        rows_t.append(a["tokens"].assign(post=name))
        rows_s.append(pd.DataFrame({"post": name, "concept": tbl["concept"], "class": tbl["class"],
                                    "sens_suicide": a["sens_suicide"], "sens_non_suicide": a["sens_non_suicide"]}))
    INSPECT_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat(rows_t).to_csv(FILES_5B["post_tokens"], index=False)
    pd.concat(rows_s).to_csv(FILES_5B["post_sensitivities"], index=False)
    pd.DataFrame(rows_p).to_csv(FILES_5B["posts"], index=False)
    print(f"(salvo em {INSPECT_DIR})")
else:
    print(f"(carregado de {INSPECT_DIR})")

posts = pd.read_csv(FILES_5B["posts"], keep_default_na=False).set_index("post")
post_tokens = pd.read_csv(FILES_5B["post_tokens"], keep_default_na=False)  # "null", "nan" são palavras
post_sens = pd.read_csv(FILES_5B["post_sensitivities"])
pd.set_option("display.max_colwidth", 400)
posts[["classe", "p(suicide)", "texto"]].style.format({"p(suicide)": "{:.3f}"}).set_properties(
    subset=["texto"], **{"white-space": "normal", "text-align": "left"})
""")
md(r"""
### Conceitos presentes em cada post

Para cada post, os conceitos a que seus tokens foram ligados, ordenados pela sensibilidade S de p(suicide).
`S > 0` significa que mais desse conceito aumentaria a probabilidade de suicide nesse post. As colunas
`palavras do conceito` (as mais frequentes no cluster) e `tokens no post` permitem julgar se a ligação faz sentido.
""")
code(r"""
for name in posts.index:
    t = post_tokens[post_tokens["post"] == name]
    print(f"\n{name} ({posts.loc[name, 'classe']}), p(suicide) = {posts.loc[name, 'p(suicide)']:.3f}, {len(t)} tokens de conteúdo")
    if t.empty:
        continue
    g = (t.groupby(["concept", "concept_words", "sensitivity_suicide"])
           .agg(**{"tokens no post": ("token", lambda x: ", ".join(dict.fromkeys(x))),
                   "similaridade média": ("similarity", "mean")})
           .reset_index().sort_values("sensitivity_suicide", ascending=False)
           .rename(columns={"concept": "conceito", "concept_words": "palavras do conceito", "sensitivity_suicide": "S"}))
    display(g.head(6).style.format({"S": "{:.2e}", "similaridade média": "{:.2f}"}).hide(axis="index"))
""")
code(r"""
def sanity_checks():
    cav_of = concepts_table().set_index("concept")["cav"]
    rows = []
    for name, p in posts.iterrows():
        s = post_sens[post_sens["post"] == name]
        is_pos = (s["class"] == "pos").to_numpy()
        S = s["sens_suicide"].to_numpy()
        concept = s["concept"].iloc[int(np.argmax(np.abs(S)))]  # conceito com maior |S| no post
        fd = ip.finite_difference_check(p["texto"], model, tokenizer, cav_of[concept], eps=0.5)
        rows.append({
            "post": name, "classe": p["classe"], "p(suicide)": p["p(suicide)"],
            "% conceitos pos com S>0": (S[is_pos] > 0).mean(),
            "% conceitos neg com S>0": (S[~is_pos] > 0).mean(),
            "simetria: max|S_s+S_n|": np.abs(S + s["sens_non_suicide"].to_numpy()).max(),
            "conceito testado": concept,
            "Eq.1 numérica": fd["numeric_derivative"], "Eq.1 analítica": fd["analytic_grad_dot_cav"],
        })
    return pd.DataFrame(rows)

checks = cached(INSPECT_DIR / "sanity_checks.csv", sanity_checks, deps=[FILES_5B["posts"]]).set_index("post")
checks["erro relativo"] = (checks["Eq.1 numérica"] - checks["Eq.1 analítica"]).abs() / checks["Eq.1 analítica"].abs().clip(lower=1e-12)
checks.style.format({"p(suicide)": "{:.3f}", "% conceitos pos com S>0": "{:.0%}", "% conceitos neg com S>0": "{:.0%}",
                     "simetria: max|S_s+S_n|": "{:.1e}", "Eq.1 numérica": "{:.3e}", "Eq.1 analítica": "{:.3e}",
                     "erro relativo": "{:.1%}"})
""")
md(r"""
**Como ler:**
* `simetria` próximo de 0 (≈ 10⁻¹², o limite da precisão float32) confirma que os gradientes das duas classes estão corretos.
* `Eq.1 numérica` ≈ `Eq.1 analítica` (erro relativo pequeno) confirma que a sensibilidade TCAV é de fato a
  derivada direcional da saída na direção do conceito. Quando o modelo está muito confiante (p ≈ 0 ou 1), o
  softmax satura: as derivadas ficam minúsculas e o erro relativo pode crescer. Isso também explica por que o
  artigo precisou de um limiar tão pequeno (t = 10⁻⁷).
* Em posts de suicide espera-se `% conceitos pos com S>0` alto e `% conceitos neg com S>0` baixo. Se o padrão for
  100% / 0% em **todos** os posts, inclusive nos de non-suicide, o sinal de S depende do conceito e não do post.
  É a **polarização** descrita na seção 3.3 do artigo (TCAVq quase sempre > 0,9 ou < 0,1), que motivou o limiar
  t = 10⁻⁷: com t = 0, o TCAVq só diz de que classe o conceito veio; o limiar ranqueia pela **magnitude** de S.
""")
code(r"""
def post_ablation():
    rng = random.Random(0)
    rows = []
    for name, p in posts.iterrows():
        tk = post_tokens[post_tokens["post"] == name]
        if tk.empty:
            continue
        top3 = tk.groupby("concept")["sensitivity_suicide"].first().sort_values(ascending=False).index[:3]
        words = set(tk.loc[tk["concept"].isin(top3), "token"])
        others = sorted(set(tk["token"]) - words)
        control = set(rng.sample(others, min(len(words), len(others))))
        _, p_top = ip.ablate_post(p["texto"], words, model, tokenizer)
        p_ctrl = ip.ablate_post(p["texto"], control, model, tokenizer)[1] if control else np.nan  # sem palavras de fora dos 3 conceitos
        rows.append({"post": name, "classe": p["classe"], "p(suicide) original": p["p(suicide)"],
                     "sem palavras dos 3 conceitos de maior S": p_top, "palavras removidas": ", ".join(sorted(words)),
                     "sem palavras aleatórias (controle)": p_ctrl, "palavras do controle": ", ".join(sorted(control))})
    return pd.DataFrame(rows)

ablation = cached(INSPECT_DIR / "post_ablation.csv", post_ablation, deps=[FILES_5B["posts"]])
ablation.fillna({"palavras removidas": "", "palavras do controle": ""}).set_index("post").style.format(
    {c: "{:.3f}" for c in ["p(suicide) original", "sem palavras dos 3 conceitos de maior S", "sem palavras aleatórias (controle)"]},
    na_rep="—")
""")

md(r"""
## 6. As explicações são fiéis? Ablação e injeção (notebook E2)

TCAV diz quais conceitos o modelo **parece** usar. Para testar se isso é causal, mexemos no texto:

Seguindo a seção 3.4 do artigo, com *k* = 10 e 30:

* **Ablação:** removemos dos posts de suicide (teste) as palavras dos *top-k* conceitos e medimos a
  **sensibilidade** TP/(TP+FN). Se os conceitos sustentam a decisão, ela deve **cair**. Controles: remover as
  palavras dos *k* conceitos **menos** influentes e remover um conjunto de palavras aleatórias.
* **Injeção:** inserimos 25 palavras dos *top-k* conceitos em posts de non-suicide e medimos a
  **especificidade** TN/(TN+FP). Se os conceitos são causais, o modelo deve passar a errar. Controle: inserir
  25 palavras aleatórias (a lista do notebook E2, já que `random_text.csv` não foi publicado).

A explicação é considerada fiel quando o efeito dos conceitos é claramente maior que o dos controles.
A coluna `paper` traz os valores da Tabela 1 do artigo. A comparação com ConceptSHAP não é refeita,
porque `suicide_concept_words.json` não foi publicado.
""")
code(r"""
eval_file = sc.EVAL_DIR / "results.csv"
if needed(eval_file) or tcav_changed:
    evaluate_concepts.run(topcounts=P["topcounts"], n_test=P["n_test"], n_clusters_pos=P["n_clusters"]["pos"], split=split, model=model, tokenizer=tokenizer)
results = pd.read_csv(eval_file)
show = results.assign(diferença=results["value"] - results["paper"])
show.style.format({"value": "{:.3f}", "paper": "{:.3f}", "diferença": "{:+.3f}", "avg_words_changed": "{:.1f}", "k": "{:.0f}"}, na_rep="—")
""")
code(r"""
from matplotlib.ticker import PercentFormatter
LABEL = {"unchanged": "original", "top concepts": "top {k} conceitos", "bottom concepts (control)": "últimos {k} conceitos\n(controle)",
         "random words (control)": "palavras aleatórias\n(controle)"}

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharex=True)
for ax, (exp, metric, title) in zip(axes, [("ablation", "sensitivity", "Ablação: sensibilidade em posts de suicide"),
                                           ("injection", "specificity", "Injeção: especificidade em posts de non-suicide")]):
    sub = results[(results["metric"] == metric) & results["experiment"].isin(["baseline", exp])]
    y = np.arange(len(sub))[::-1]
    colors = ["#9c9c9c" if c == "unchanged" else C2 if "control" in c else C1 for c in sub["condition"]]
    ax.barh(y, sub["value"], color=colors, height=.6)
    has_paper = sub["paper"].notna()
    ax.scatter(sub["paper"][has_paper], y[has_paper.to_numpy()], marker="|", s=220, color="#191919", zorder=3,
               label="valor no artigo (Tabela 1)")
    ax.set_yticks(y, [LABEL[c].format(k="" if pd.isna(k) else int(k)) for c, k in zip(sub["condition"], sub["k"])], fontsize=8)
    for yi, v in zip(y, sub["value"]):
        ax.text(v + .01, yi, f"{v:.1%}", va="center", fontsize=8)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlim(0, 1.12); ax.set_title(title, loc="left", fontsize=10); ax.grid(axis="y", visible=False)
axes[1].legend(frameon=False, fontsize=8, loc="lower right")
plt.tight_layout(); plt.show()
""")

md(r"""
## 7. Resumo e mapa dos arquivos

| Arquivo | Conteúdo |
|---|---|
| `models/bert_suicide_BCELoss_27June.pt` | pesos do classificador (passo 2) |
| `outputs/attribution_results/padding_removed/{suicide,non-suicide}11/batch*.csv` | ativações da camada 11 por token (passo 3) |
| `outputs/clustering_results/{pos_concepts_600,neg_concepts_400}.csv` | tokens com cluster/conceito (passo 4) |
| `outputs/word_clouds/{pos,neg}/cosine/average/N/white/` | nuvem de palavras por conceito (passo 4) |
| `outputs/CAVs/{pos,neg}/cav_rand_42.csv` | um vetor de conceito (CAV) por cluster (passo 5) |
| `outputs/gradients/{pos,neg}_all_avg_gradients.csv` | gradiente médio por post (passo 5) |
| `outputs/sensitivity/{dados}/sensitivity_scores_*_faster.csv` | sensibilidade post × conceito (passo 5) |
| `outputs/tcavscores/{pos,neg}/tcavscores_multi.csv` | TCAVq por conceito (passo 5) |
| `outputs/evaluation/{results,concept_ranking}.csv` | ablação/injeção e ranking (passo 6) |
| `reproducao/inspect_posts.py` | inspeção de posts individuais e testes de sanidade do TCAV (passo 5b) |

**Diferenças em relação ao paper**, ou seja, por que os números podem não ser idênticos:
* pesos originais e hiperparâmetros de treino não publicados (aqui: valores padrão e lr separado para a cabeça);
* o artigo não diz qual camada nem quantos posts foram usados; seguimos os notebooks (camada 11; 2.000 posts por
  classe, dos quais se usam os primeiros 50.000 tokens de conteúdo);
* **clustering sobre vetores centralizados** (seção 4): sem isso, ~82% dos tokens caem num único cluster;
* lista de stopwords do NLTK diferente (198 vs 179 palavras);
* gradientes calculados diretamente, sem o `interpret2` modificado (matematicamente equivalentes);
* comparação com ConceptSHAP omitida (`suicide_concept_words.json` não foi publicado);
* `random_text.csv` não foi publicado; os controles aleatórios usam a lista `random1` do notebook E2;
* avaliação semântica com WordNet (seção 3.2.2) não refeita aqui (está no notebook C).
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
nbf.write(nb, out)
print("wrote", out)
