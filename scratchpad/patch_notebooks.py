"""Apply reproducibility fixes to the Suicide notebooks (B, C, D, E2).

Each patch is (cell_index, old, new); every `old` must occur exactly once in
that cell or the script aborts without writing anything.
"""
import json
import sys

REPO = sys.argv[1]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def src(text):
    return text.splitlines(keepends=True)


PATCHES = {
    "B_suicide_bert_logging.ipynb": {
        "note": "> **Reproduction note:** `extract_activations.py` does this notebook's job and also writes the "
                "`padding_removed` CSVs that notebook C reads (this notebook only writes JSON without tokens). "
                "Fixes applied here: missing model import, layer 10 -> 11 (C uses layer 11), removed the "
                "`batch_idx<150` skip left over from an interrupted run.\n",
        "edits": [
            (0, "import torchtext\nfrom torchtext.datasets import IMDB\n", ""),
            (0, "from captum.attr._core.layer.layer_activation import LayerActivation ",
                "from captum.attr._core.layer.layer_activation import LayerActivation \n"
                "from sucideClassifier import TextClassificationModel"),
            (24, "layer_num = 10", "layer_num = 11"),
            (25, "    if batch_idx<150:\n        continue\n", ""),
        ],
    },
    "C_heirarchical clustering.ipynb": {
        "note": "> **Reproduction note:** `cluster_concepts.py` produces the concept files and word clouds used by "
                "D/E2 (`clustering_results/{pos_concepts_600,neg_concepts_400}.csv`). Fixes applied here: "
                "Windows cache path, `os.listdir()` that listed the working directory instead of the "
                "activation folder, output folders created up front.\n",
        "edits": [
            (2, 'classification = "pos"',
                'classification = "pos"\n'
                'for _d in ["agg_models", "agg_cache", "clustering_results", "word_clouds"]:\n'
                '    os.makedirs(_d, exist_ok=True)'),
            (7, 'memory="D:/salma/_MSc/Lab/ConceptExplanations/agg_cache"', 'memory="agg_cache"'),
            (9, '    for i, f in enumerate(os.listdir()):\n        if i>0:\n            act_df=pd.concat([act_df, pd.read_csv(f"attribution_results/padding_removed/suicide11/batch{i}.csv")]',
                '    for i, f in enumerate(os.listdir("attribution_results/padding_removed/suicide11")):\n        if i>0:\n            act_df=pd.concat([act_df, pd.read_csv(f"attribution_results/padding_removed/suicide11/batch{i}.csv")]'),
            (9, '    for i, f in enumerate(os.listdir()):\n        if i>0:\n            act_df=pd.concat([act_df, pd.read_csv(f"attribution_results/padding_removed/non-suicide11/batch{i}.csv")]',
                '    for i, f in enumerate(os.listdir("attribution_results/padding_removed/non-suicide11")):\n        if i>0:\n            act_df=pd.concat([act_df, pd.read_csv(f"attribution_results/padding_removed/non-suicide11/batch{i}.csv")]'),
        ],
    },
    "D_sensitivity_scores_svm.ipynb": {
        "note": "> **Reproduction note:** the gradient cells called `TCAV.interpret2`, which exists only in the "
                "authors' modified Captum. `tcav_scores.py` computes the gradients, CAVs, sensitivities and "
                "`tcavscores_multi.csv`; run it first. The cells below that need them now read its outputs.\n",
        "edits": [
            (0, "from holoviews.operation import threshold\nfrom numba.scripts.generate_lower_listing import description\n", ""),
            (2, 'files_dir = "../Suicide_files"', 'files_dir = "."'),
            (6, "clustering_results/pos_concepts.csv", "clustering_results/pos_concepts_600.csv"),
            (20, None, "# Gradients are computed by tcav_scores.py (TCAV.interpret2 is not part of Captum).\n"
                       "# Output: gradients/{pos,neg}_all_avg_gradients.csv\n"),
            (28, None, "# See tcav_scores.py (replaces the interpret2 gradient loop).\n"),
            (30, None, "# Per-batch gradient .pt files are not used; tcav_scores.py writes the averaged gradients directly.\n"),
            (34, None,
                'data_class = "neg"\nconcept_class = "pos"\n'
                '# averaged gradients and CAVs come from tcav_scores.py\n'
                'all_cavs_df = pd.read_csv(os.path.join(CAVS_DIR,concept_class ,"cav_rand_42.csv"), header=None)\n'
                'all_cavs = np.array(all_cavs_df.drop(0, axis=1).values)\n'
                'del all_cavs_df\n\n'
                'all_grads = pd.read_csv(os.path.join(GRADIENTS_DIR, f"{data_class}_all_avg_gradients.csv")).values\n'
                'print(f"grads shape: {all_grads.shape}  cavs shape: {all_cavs.shape}")\n'),
            (37, 'sensitivity_scores_pos_data_neg_concepts.csv"), header=None)\nsensitivity_scores_df.set_index(0, inplace=True)',
                 'sensitivity_scores_pos_data_neg_concepts_faster.csv"), header=None)'),
        ],
    },
    "E2_evaluating_explanations_perclass.ipynb": {
        "note": "> **Reproduction note:** run `train_suicide.py`, `extract_activations.py`, `cluster_concepts.py` "
                "and `tcav_scores.py` first. The ConceptSHAP comparison at the end needs "
                "`suicide_concept_words.json`, which was not published; those cells are skipped if it is missing.\n",
        "edits": [
            (0, "from Suicide_Experiment.D_sensitivity_scores_svm import threshold\n", ""),
            (1, 'files_dir = "../Suicide_files"', 'files_dir = "."'),
            (1, 'device = torch.device("cuda" if torch.cuda.is_available() else "cpu")',
                'device = torch.device("cuda" if torch.cuda.is_available() else "cpu")\n'
                'for _d in ["ablation_results", "injection_results"]:\n'
                '    os.makedirs(_d, exist_ok=True)'),
            (13, "word_clouds/cosine/average/600/clus_", "word_clouds/pos/cosine/average/600/white/clus_"),
            (14, "word_clouds/cosine/average/600/clus_", "word_clouds/pos/cosine/average/600/white/clus_"),
            (27, "clustering_results/pos_concepts.csv", "clustering_results/pos_concepts_600.csv"),
            (33, "out = clf(b_input_ids.cuda(), b_input_mask.cuda())", "out = clf(b_input_ids, b_input_mask)"),
            (59, 'random2 = pd.read_csv("random_text.csv", header=None)\nrandom2.head()\nrandom2 = [x.replace("\\"", "").replace(" ", "") for x in list(random2[0])]',
                 '# random_text.csv was not published; fall back to the random1 word list above.\n'
                 'if os.path.exists("random_text.csv"):\n'
                 '    random2 = pd.read_csv("random_text.csv", header=None)\n'
                 '    random2 = [x.replace("\\"", "").replace(" ", "") for x in list(random2[0])]\n'
                 'else:\n'
                 '    random2 = list(random1)'),
            (60, "E_Experiment results/ablation_results/", "ablation_results/"),
            (74, None, "# neg_predictions_random_10.csv is never written in this notebook (the neg branch is commented out).\n"
                       "if os.path.exists('ablation_results/neg_predictions_random_10.csv'):\n"
                       "    print(np.loadtxt('ablation_results/neg_predictions_random_10.csv',delimiter=',').sum())\n"),
            (87, "with open(os.path.join(files_dir,'suicide_concept_words.json'), 'r') as f:",
                 "# ConceptSHAP baseline: suicide_concept_words.json was not published with the repository.\n"
                 "if not os.path.exists(os.path.join(files_dir,'suicide_concept_words.json')):\n"
                 "    raise SystemExit('suicide_concept_words.json missing: skipping the ConceptSHAP comparison (rest of notebook).')\n"
                 "with open(os.path.join(files_dir,'suicide_concept_words.json'), 'r') as f:"),
        ],
    },
}


def main():
    staged = {}
    for name, spec in PATCHES.items():
        path = f"{REPO}/{name}"
        nb = json.load(open(path))
        for idx, old, new in spec["edits"]:
            cell = nb["cells"][idx]
            assert cell["cell_type"] == "code", (name, idx)
            text = "".join(cell["source"])
            if old is None:
                text = new
            else:
                n = text.count(old)
                assert n == 1, f"{name} cell {idx}: expected 1 match, found {n}: {old[:60]!r}"
                text = text.replace(old, new)
            cell["source"] = src(text)
        nb["cells"].insert(0, md(spec["note"]))
        staged[path] = nb
    for path, nb in staged.items():
        with open(path, "w") as f:
            json.dump(nb, f, indent=1, ensure_ascii=False)
            f.write("\n")
        print("patched", path)


if __name__ == "__main__":
    main()
