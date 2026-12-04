import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Sequence

from hydrogate.dispatch_voucher.contracts import (
    SluiceGateEditionVector,
    SluiceGateFeatureLock,
    SluiceGateReceiptCheck,
)


def hyd_compute_edition_digest(
    hyd_editions: SluiceGateEditionVector,
    hyd_iids: Sequence[str],
    hyd_outc: str,
    hyd_locks: Sequence[SluiceGateFeatureLock] = (),
) -> str:
    hyd_body = json.dumps(
        {
            "editions": hyd_editions.serialize_hyd_editions(),
            "items": list(hyd_iids),
            "outcome": hyd_outc,
            "locks": [lk.serialize_hyd_lock() for lk in hyd_locks],
            "pkg": "hydrogate",
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(hyd_body.encode("utf-8")).hexdigest()[:24]


def hyd_build_receipt_id(hyd_at: str, sluice_query: str, hyd_dig: str) -> str:
    hyd_seed = f"{hyd_at}|{sluice_query}|{hyd_dig}|WTR"
    return "WTR-" + hashlib.sha256(hyd_seed.encode("utf-8")).hexdigest()[:12].upper()


def hyd_compare_editions(
    hyd_receipt_id: str,
    hyd_bound: SluiceGateEditionVector,
    hyd_live: SluiceGateEditionVector,
) -> SluiceGateReceiptCheck:
    hyd_bm = hyd_bound.serialize_hyd_editions()
    hyd_lm = hyd_live.serialize_hyd_editions()
    hyd_diffs: List[str] = [sl for sl in ("lexicon", "restriction", "telemetry") if hyd_bm[sl] != hyd_lm[sl]]
    if hyd_diffs:
        return SluiceGateReceiptCheck(
            hyd_receipt_id=hyd_receipt_id,
            hyd_valid=False,
            hyd_block_reason="HYD_STALE_EDITION_MISMATCH",
            hyd_mismatched=tuple(hyd_diffs),
            hyd_bound_ed=hyd_bm,
            hyd_live_ed=hyd_lm,
        )
    return SluiceGateReceiptCheck(
        hyd_receipt_id=hyd_receipt_id,
        hyd_valid=True,
        hyd_block_reason="HYD_RECEIPT_VALID",
        hyd_mismatched=(),
        hyd_bound_ed=hyd_bm,
        hyd_live_ed=hyd_lm,
    )


def hyd_check_feature_locks(
    hyd_locks: Sequence[SluiceGateFeatureLock],
    hyd_live_nominal: Dict[str, float],
) -> List[str]:
    """按细粒度特征锁核验目录：仅依赖旧标称值的凭据在标称流量换版后失效。

    - 入选闸被删除/回滚消失：凭据失去签发依据，判失效。
    - 仅当回执打分时走了标称兜底（used_nominal_fallback=True）且在线标称值已变：判失效。
    - 当时有实测读数的闸，其标称流量更新不影响该凭据，照常通过。
    """
    hyd_drift: List[str] = []
    for hyd_lock in hyd_locks:
        if hyd_lock.sluice_id not in hyd_live_nominal:
            hyd_drift.append(hyd_lock.sluice_id)
            continue
        if hyd_lock.hyd_used_nominal and float(hyd_live_nominal[hyd_lock.sluice_id]) != float(hyd_lock.hyd_nominal_m3h):
            hyd_drift.append(hyd_lock.sluice_id)
    return hyd_drift


def hyd_atomic_write_json(hyd_dst: Path, hyd_payload: Dict[str, object]) -> Path:
    hyd_dst.parent.mkdir(parents=True, exist_ok=True)
    hyd_tmp = hyd_dst.with_suffix(hyd_dst.suffix + ".tmp")
    hyd_tmp.write_text(json.dumps(hyd_payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(hyd_tmp, hyd_dst)
    return hyd_dst
