from beir import LoggingHandler
from beir.retrieval.evaluation import EvaluateRetrieval

from multiprocessing import Pool, cpu_count
from IPython.utils import io
from tqdm.autonotebook import tqdm
import json
import logging
import os

import torch
import torch.nn as nn
import torch.utils.data as data
import numpy as np
import warnings
from pprint import pprint

from utils import eval_full_score_mat, score_mat_2_rank_mat

warnings.filterwarnings('ignore')
warnings.simplefilter('ignore')

gpu_num = 0

os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"]=str(gpu_num)
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

os.environ["TOKENIZERS_PARALLELISM"] = "false"



#### Just some code to print debug information to stdout
logging.basicConfig(format='%(asctime)s - %(message)s',
                    datefmt='%Y-%m-%d %H:%M:%S',
                    level=logging.INFO,
                    handlers=[LoggingHandler()])
#### /print debug information to stdout

#### Data load
# Define the directory path
load_dir = "data/ChemLit-QA"

# Load the dictionaries from JSON files
with open(os.path.join(load_dir, "corpus_dict.json"), "r", encoding="utf-8") as f:
    corpus = json.load(f)

with open(os.path.join(load_dir, "query_dict.json"), "r", encoding="utf-8") as f:
    queries = json.load(f)

with open(os.path.join(load_dir, "qrels_dict.json"), "r", encoding="utf-8") as f:
    qrels = json.load(f)

print(f"Loaded dictionaries from {load_dir}")
print(f"- corpus: {len(corpus)} entries")
print(f"- queries: {len(queries)} entries")
print(f"- qrels: {len(qrels)} entries")

corpus_key = sorted(list(corpus.keys()))
qrels_key = sorted(list(qrels.keys()))
query_key = sorted(list(queries.keys()))

# Define the directory containing the files
aspect_dir = load_dir+ '/aspect'

# Load corpus_pairs_init.json
corpus_pairs_path = os.path.join(aspect_dir, 'corpus_pairs_final.json')
# corpus_pairs_path = os.path.join(aspect_dir, 'corpus_pairs_init_Qwen.json')
with open(corpus_pairs_path, 'r', encoding='utf-8') as f:
    corpus_pairs = json.load(f)

# Load corpus_pairs_init.json
query_pairs_path = os.path.join(aspect_dir, 'query_pairs_final.json')
with open(query_pairs_path, 'r', encoding='utf-8') as f:
    query_pairs = json.load(f)

# Load aspect_merge_dict_20.json
aspect_merge_dict_20_path = os.path.join(aspect_dir, 'aspect_merge_dict_final.json')
with open(aspect_merge_dict_20_path, 'r', encoding='utf-8') as f:
    aspect_merge_dict = json.load(f)

# Load entity_merge_dict_5.json
entity_merge_dict_5_path = os.path.join(aspect_dir, 'entity_merge_dict_final.json')
with open(entity_merge_dict_5_path, 'r', encoding='utf-8') as f:
    entity_merge_dict = json.load(f)

print(f"Loaded {len(corpus_pairs)} corpus pairs")
print(f"Loaded {len(query_pairs)} query pairs")
print(f"Loaded {len(entity_merge_dict), len(set(entity_merge_dict.values()))} entity merges")
print(f"Loaded {len(aspect_merge_dict), len(set(aspect_merge_dict.values()))} aspect merges")

entity_list = sorted(list(set(entity_merge_dict.values())))
aspect_list = sorted(list(set(aspect_merge_dict.values())))

save_dir = load_dir + '/emb'
backbone = "allenai/specter2_base" # "allenai/specter2_base" 'facebook/contriever-msmarco' "Qwen/Qwen3-Embedding-8B" #  

corpus_embeddings = torch.load(save_dir + f'/corpus_emb_{backbone.split("/")[-1]}.pt')
query_embeddings = torch.load(save_dir+ f'/query_emb_{backbone.split("/")[-1]}.pt')

entity_embeddings = torch.load(save_dir + f'/entity_emb_{backbone.split("/")[-1]}_final.pt') # _inst
aspect_embeddings = torch.load(save_dir + f'/aspect_emb_{backbone.split("/")[-1]}_final.pt') # _inst


#### Entity predictor
if "Qwen" in backbone:
    class Entity_predictor(nn.Module):
        def __init__(self, entity_emb):
            super(Entity_predictor, self).__init__()

            self.entity_emb = nn.Parameter(entity_emb, requires_grad=False)
            self.mlp = nn.Sequential(nn.Linear(4096, 4096), nn.ReLU(), nn.Linear(4096, 4096), nn.ReLU(), nn.Linear(4096, 4096), nn.ReLU(), nn.Linear(4096, 4096), nn.ReLU(), nn.Linear(4096, 4096)) #, nn.ReLU()

        def forward(self, batch_X):
            output = torch.mm(self.mlp(batch_X), self.entity_emb.T)
            return output

else:
    class Entity_predictor(nn.Module):
        def __init__(self, entity_emb):
            super(Entity_predictor, self).__init__()

            self.entity_emb = nn.Parameter(entity_emb, requires_grad=False)
            self.mlp = nn.Sequential(nn.Linear(768, 768), nn.ReLU(), nn.Linear(768, 768))

        def forward(self, batch_X):
            output = torch.mm(self.mlp(batch_X), self.entity_emb.T)
            return output

## Load concept extractor
save_dir = load_dir + '/emb'
CLF_test = Entity_predictor(torch.FloatTensor(entity_embeddings.to(torch.float32))).to(f'cuda:{gpu_num}')

CLF_test.load_state_dict(torch.load(save_dir + "/entity_predictor_specter2_base", weights_only=True, map_location=f'cuda:{gpu_num}')) #
CLF_test = CLF_test.eval()

class CLF_dataset(data.Dataset):
    def __init__(self, X, Y):

        super(CLF_dataset, self).__init__()
        self.X = X
        self.Y = Y

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return idx, self.X[idx]

    def get_labels(self, batch_indices):
        return self.Y[batch_indices]


#### corpus prob
train_X = torch.FloatTensor(corpus_embeddings.to(torch.float32))
CLF_test_dataset = CLF_dataset(train_X, None)
CLF_test_loader = data.DataLoader(CLF_test_dataset, batch_size=1024, shuffle=False)

with torch.no_grad():
    c_topic_prob = []
    for _, mini_batch in enumerate(CLF_test_loader):

        batch_indices, batch_X = mini_batch
        batch_X = batch_X.to(f'cuda:{gpu_num}')
        output = CLF_test(batch_X)
        c_topic_prob.extend(output) #.cpu()

corpus_entity_prob = torch.sigmoid(torch.stack(c_topic_prob, dim=0)) #.cpu()

#### query prob
train_X = torch.FloatTensor(query_embeddings.to(torch.float32))
CLF_test_dataset = CLF_dataset(train_X, None)
CLF_test_loader = data.DataLoader(CLF_test_dataset, batch_size=1, shuffle=False)

with torch.no_grad():
    c_topic_prob = []
    for _, mini_batch in enumerate(CLF_test_loader):
    
        batch_indices, batch_X = mini_batch
        batch_X = batch_X.to(f'cuda:{gpu_num}')
        output = CLF_test(batch_X)
        
        c_topic_prob.extend(output)
        
query_entity_prob = torch.sigmoid(torch.stack(c_topic_prob, dim=0))


#### PairSem score
scores_dense = query_embeddings.to(f'cuda:{gpu_num}') @ corpus_embeddings.to(f'cuda:{gpu_num}').T
scores_entity = query_entity_prob @ torch.log(corpus_entity_prob + 1e-12).T

aspect_embeddings = aspect_embeddings.to(f'cuda:{gpu_num}')
with torch.no_grad():
    aspect_aspect_sim = torch.matmul(aspect_embeddings, aspect_embeddings.T).cpu().numpy()

aspect2idx = {aspect: idx for idx, aspect in enumerate(aspect_list)}
chem2idx = {chem: idx for idx, chem in enumerate(entity_list)}

# --- Convert to index-based pairs (safe for empty/single cases) ---
def to_index_pairs(pairs):
    if len(pairs) == 0:
        return np.zeros((0, 2), dtype=np.int32)
    arr = np.array([(chem2idx[c], aspect2idx[a]) for c, a in pairs], dtype=np.int32)
    if arr.ndim == 1:  # single pair → ensure 2D
        arr = arr.reshape(1, 2)
    return arr

query_pairs_idx = {qid: to_index_pairs(pairs) for qid, pairs in query_pairs.items()}
corpus_pairs_idx = {did: to_index_pairs(pairs) for did, pairs in corpus_pairs.items()}

# --- Define efficient scoring function ---
def compute_query_scores(qid):
    target_pairs = query_pairs_idx[qid]
    q_scores = np.zeros(len(corpus_key), dtype=np.float32)

    if target_pairs.shape[0] == 0:
        return q_scores  # skip empty query

    for didx, did in enumerate(corpus_key):
        doc_pairs = corpus_pairs_idx[did]
        if doc_pairs.shape[0] == 0:
            continue

        score_for_chems = []

        # for each query (chem, aspect)
        for chem_idx, aspect_idx in target_pairs:
            doc_mask = doc_pairs[:, 0] == chem_idx
            if not np.any(doc_mask):
                score_for_chems.append(0.0)
                continue

            doc_aspects = doc_pairs[doc_mask][:, 1]
            sim_scores = aspect_aspect_sim[aspect_idx, doc_aspects]
            score_for_chems.append(sim_scores.max())

        q_scores[didx] = np.mean(score_for_chems) if score_for_chems else 0.0

    return q_scores


# --- Parallel execution ---
if __name__ == "__main__":
    nproc = min(cpu_count(), 8)
    with Pool(processes=nproc) as pool:
        all_scores = list(tqdm(pool.imap(compute_query_scores, query_key), total=len(query_key)))

    scores_pair = np.stack(all_scores)

#### Final score
scores_dense_rank = score_mat_2_rank_mat(scores_dense).cpu().numpy()
scores_entity_rank = score_mat_2_rank_mat(scores_entity).cpu().numpy()
scores_pair_rank = score_mat_2_rank_mat(torch.from_numpy(scores_pair)).cpu().numpy()

scores_ensemble_z = scores_dense_rank + 0.5*scores_entity_rank + 0.5*scores_pair_rank # Specter

#### Evaluation
scores_ensemble_dict = eval_full_score_mat(scores_ensemble_z, query_key, corpus_key)
k_values = [5, 10, 20, 50, 100]
ndcg, _map, recall, precision = EvaluateRetrieval.evaluate(qrels, scores_ensemble_dict, k_values=k_values)