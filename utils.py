# from openicl import PromptTemplate
import numpy as np
import torch
from tqdm.autonotebook import tqdm

def extract_pairs_from_xml(xml_content: str) -> list[tuple[str, str]]:
    entity_pattern = re.compile(
        r"<pair>\s*<entity>(.*?)</entity>\s*<aspect>(.*?)</aspect>\s*</pair>",
        re.DOTALL
    )
    return [
        (entity.strip(), aspect.strip())
        for entity, aspect in entity_pattern.findall(xml_content)
    ]

def eval_full_score_mat(
    score_mat: 'np.ndarray',
    q_id_list: list,
    c_id_list: list
) -> dict:
    results_dict = {}
    for row in tqdm(range(score_mat.shape[0])):
        q_id = q_id_list[row]
        if q_id not in results_dict: results_dict[q_id] = {}
        for col in range(score_mat.shape[1]):
            c_id = c_id_list[col]
            results_dict[q_id][c_id] = float(score_mat[row][col])
    return results_dict

def filtering(score_mat: torch.Tensor, quantile: float = 0.1) -> torch.Tensor:
    num_cols = score_mat.size(1)
    k = max(1, int(quantile * num_cols))

    # Get top-k indices
    _, topk_indices = torch.topk(score_mat, k, dim=1)

    # Build mask efficiently
    mask = torch.zeros_like(score_mat, dtype=torch.bool)
    mask.scatter_(1, topk_indices, True)

    # Apply mask
    return score_mat * mask

# For RRF
def score_mat_2_rank_mat(score_mat: torch.Tensor, weight: float = 0.05, top_k = None) -> torch.Tensor:
    sorted_indices = torch.argsort(score_mat, dim=-1, descending=True)
    rank_mat = torch.zeros_like(score_mat, dtype=torch.long)
    rank_mat.scatter_(-1, sorted_indices, torch.arange(score_mat.size(-1), device=score_mat.device).expand_as(sorted_indices))
    rank_score_mat = (1.0 / (rank_mat + 1).float()) ** weight

    if top_k is not None:
        mask = rank_mat >= top_k
        rank_score_mat = rank_score_mat.masked_fill(mask, -999)

    return rank_score_mat