import hashlib
import math
from typing import Dict, List, Sequence, Tuple

from hydrogate.sluice_catalog.contracts import SluiceGateCatalogItem
from hydrogate.gate_recall.contracts import SluiceGateRecallHit
from hydrogate.flow_feature_bridge.contracts import SluiceGateResolvedSignal
from hydrogate.irrigation_scorer.contracts import SluiceGateRankedEntry

_HYD_LIVE_SOURCE_KIND = "telemetry_live"
_HYD_SCORE_Z_CLAMP = 0.4
_HYD_SCORE_Z_WEIGHT = 0.15


def hyd_stable_softmax(hyd_logits: Sequence[float], hyd_temp: float = 1.0) -> List[float]:
    if not hyd_logits:
        return []
    hyd_t = max(1e-6, float(hyd_temp))
    hyd_sc = [float(x) / hyd_t for x in hyd_logits]
    hyd_pk = max(hyd_sc)
    hyd_ex = [math.exp(x - hyd_pk) for x in hyd_sc]
    hyd_dn = sum(hyd_ex)
    if hyd_dn <= 0.0:
        return [1.0 / len(hyd_logits) for _ in hyd_logits]
    return [v / hyd_dn for v in hyd_ex]


def hyd_candidate_scored_zscores(
    hyd_hits: Sequence[SluiceGateRecallHit],
    hyd_smap: Dict[str, SluiceGateResolvedSignal],
    hyd_eps: float = 1e-9,
) -> Dict[str, float]:
    """仅用召回候选中的实测（telemetry_live）读数建立打分基准。

    - 断测/缺测闸门以目录标称流量兜底仍可参选（TRAP-17），但其估值不进入均值/方差，
      避免估值和实测混算后挤掉实测够用的闸门。
    - 打分基准只覆盖本次召回候选，未召回闸门的标称流量变化无法再移动基准，
      因此「只改未召回闸标称流量」不会改变入选名单与排位。
    - 兜底（估值）信号与零实测候选场景一律给中性 z 分 0.0，不提供方向性加减分。
    """
    hyd_ids = [h.sluice_id for h in hyd_hits]
    hyd_live_vals = {
        iid: float(hyd_smap[iid].hyd_canon_val)
        for iid in hyd_ids
        if iid in hyd_smap and hyd_smap[iid].hyd_src_kind == _HYD_LIVE_SOURCE_KIND
    }
    if len(hyd_live_vals) >= 2:
        hyd_mu = sum(hyd_live_vals.values()) / float(len(hyd_live_vals))
        hyd_var = sum((v - hyd_mu) ** 2 for v in hyd_live_vals.values()) / float(len(hyd_live_vals))
        hyd_den = math.sqrt(max(0.0, hyd_var) + hyd_eps)
        hyd_zmap = {iid: (hyd_live_vals[iid] - hyd_mu) / hyd_den for iid in hyd_live_vals}
    else:
        hyd_zmap = {}
    return {iid: float(hyd_zmap.get(iid, 0.0)) for iid in hyd_ids}


def hyd_select_entries(
    hyd_hits: Sequence[SluiceGateRecallHit],
    hyd_imap: Dict[str, SluiceGateCatalogItem],
    hyd_smap: Dict[str, SluiceGateResolvedSignal],
    hyd_limit: int,
) -> List[SluiceGateRankedEntry]:
    hyd_scope_z = hyd_candidate_scored_zscores(hyd_hits, hyd_smap)
    hyd_sc: List[Tuple[float, SluiceGateCatalogItem, SluiceGateRecallHit, SluiceGateResolvedSignal]] = []
    for hyd_hit in hyd_hits:
        gate_unit = hyd_imap[hyd_hit.sluice_id]
        hyd_sig = hyd_smap[hyd_hit.sluice_id]
        hyd_tp = hyd_hit.hyd_tier * 0.25
        hyd_z = hyd_scope_z.get(hyd_hit.sluice_id, 0.0)
        hyd_val = (hyd_hit.hyd_rrf * 32.0) + (gate_unit.hyd_base_score * 1.2) + max(-_HYD_SCORE_Z_CLAMP, min(_HYD_SCORE_Z_CLAMP, hyd_z * _HYD_SCORE_Z_WEIGHT)) - hyd_tp
        hyd_sc.append((hyd_val, gate_unit, hyd_hit, hyd_sig))
    hyd_sc.sort(key=lambda r: (-r[0], r[1].sluice_id))
    hyd_prs = hyd_stable_softmax([r[0] for r in hyd_sc], hyd_temp=1.0)
    hyd_res: List[SluiceGateRankedEntry] = []
    for hyd_idx, (hyd_val, gate_unit, hyd_hit, hyd_sig) in enumerate(hyd_sc[:hyd_limit]):
        hyd_rsn = "HYD_RELAXED_RANKED" if hyd_hit.hyd_tier > 0 else "HYD_DIRECT_RANKED"
        hyd_res.append(
            SluiceGateRankedEntry(
                sluice_id=gate_unit.sluice_id,
                sluice_title=gate_unit.sluice_title,
                canal_branch=gate_unit.canal_branch,
                hyd_score=hyd_val,
                hyd_prob=hyd_prs[hyd_idx],
                hyd_sig_val=hyd_sig.hyd_canon_val,
                hyd_sig_src=hyd_sig.hyd_src_kind,
                hyd_fb_reason=hyd_sig.hyd_fb_reason,
                hyd_dec_reason=hyd_rsn,
            )
        )
    return hyd_res

