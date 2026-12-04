import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from hydrogate.canal_intent.contracts import SluiceGateParsedQuery
from hydrogate.sluice_catalog.contracts import SluiceGateCatalogItem
from hydrogate.water_right_gate.contracts import SluiceGateVisibilitySnapshot
from hydrogate.irrigation_scorer.contracts import SluiceGateRankingPlan
from hydrogate.dispatch_voucher.contracts import (
    SluiceGateEditionVector,
    SluiceGateFeatureLock,
    SluiceGateReceiptCheck,
    WaterVoucher,
)
from hydrogate.dispatch_voucher.water_receipt import (
    hyd_atomic_write_json,
    hyd_build_receipt_id,
    hyd_check_feature_locks,
    hyd_compare_editions,
    hyd_compute_edition_digest,
)


class SluiceGateStaleReceiptError(RuntimeError):
    def __init__(self, hyd_chk: SluiceGateReceiptCheck) -> None:
        super().__init__(hyd_chk.hyd_block_reason)
        self.hyd_check = hyd_chk


class SluiceGateAuditService:
    def __init__(self, hyd_conn: sqlite3.Connection) -> None:
        self._hyd_conn = hyd_conn

    def read_hyd_editions(self) -> SluiceGateEditionVector:
        hyd_rows = self._hyd_conn.execute("SELECT hyd_domain_slot, hyd_generation FROM hyd_edition_ledger").fetchall()
        hyd_vals = {str(sl): int(gn) for sl, gn in hyd_rows}
        return SluiceGateEditionVector(
            hyd_lex_g=hyd_vals.get("lexicon", 1),
            hyd_cat_g=hyd_vals.get("catalog", 1),
            hyd_res_g=hyd_vals.get("restriction", 1),
            hyd_tel_g=hyd_vals.get("telemetry", 1),
        )

    def issue_hyd_receipt(
        self,
        hyd_parsed: SluiceGateParsedQuery,
        hyd_vis: SluiceGateVisibilitySnapshot,
        hyd_plan: SluiceGateRankingPlan,
        hyd_cat_gen: int,
        hyd_tel_gen: int,
        hyd_at: str,
        hyd_export: Optional[Path] = None,
        hyd_catalog: Optional[Sequence[SluiceGateCatalogItem]] = None,
        hyd_signals: Optional[Dict[str, Any]] = None,
    ) -> WaterVoucher:
        hyd_editions = SluiceGateEditionVector(
            hyd_lex_g=hyd_parsed.hyd_lex_gen,
            hyd_cat_g=hyd_cat_gen,
            hyd_res_g=hyd_vis.hyd_rest_gen,
            hyd_tel_g=hyd_tel_gen,
        )
        hyd_iids = tuple(e.sluice_id for e in hyd_plan.hyd_entries)
        hyd_locks = self._hyd_build_feature_locks(hyd_plan, hyd_catalog, hyd_signals)
        hyd_dig = hyd_compute_edition_digest(hyd_editions, hyd_iids, hyd_plan.hyd_outcome_code, hyd_locks)
        hyd_rid = hyd_build_receipt_id(hyd_at, hyd_parsed.sluice_query, hyd_dig)
        with self._hyd_conn:
            self._hyd_conn.execute(
                "INSERT OR REPLACE INTO hyd_issued_receipts "
                "(hyd_receipt_id, hyd_issued_at, hyd_query_text, hyd_outcome_code, hyd_editions_json, hyd_edition_digest, "
                "hyd_result_ids_json, hyd_feedback_cnt, hyd_feature_locks_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, COALESCE((SELECT hyd_feedback_cnt FROM hyd_issued_receipts WHERE hyd_receipt_id = ?), 0), ?)",
                (
                    hyd_rid,
                    hyd_at,
                    hyd_parsed.sluice_query,
                    hyd_plan.hyd_outcome_code,
                    json.dumps(hyd_editions.serialize_hyd_editions(), sort_keys=True),
                    hyd_dig,
                    json.dumps(list(hyd_iids), ensure_ascii=False),
                    hyd_rid,
                    json.dumps([lk.serialize_hyd_lock() for lk in hyd_locks], ensure_ascii=False, sort_keys=True),
                ),
            )
        hyd_slip = WaterVoucher(
            hyd_receipt_id=hyd_rid,
            hyd_issued_at=hyd_at,
            hyd_query_text=hyd_parsed.sluice_query,
            hyd_outcome_code=hyd_plan.hyd_outcome_code,
            hyd_editions=hyd_editions,
            hyd_edition_digest=hyd_dig,
            hyd_item_ids=hyd_iids,
            hyd_feedback_cnt=0,
            hyd_feature_locks=hyd_locks,
        )
        if hyd_export is not None:
            hyd_atomic_write_json(hyd_export, hyd_slip.serialize_hyd_receipt())
        return hyd_slip

    @staticmethod
    def _hyd_build_feature_locks(
        hyd_plan: SluiceGateRankingPlan,
        hyd_catalog: Optional[Sequence[SluiceGateCatalogItem]],
        hyd_signals: Optional[Dict[str, Any]],
    ) -> tuple[SluiceGateFeatureLock, ...]:
        """为每个入选闸记录标称流量特征锁，并标记打分时是否实际依赖该标称值（兜底）。"""
        if not hyd_catalog or not hyd_signals:
            return ()
        hyd_imap = {it.sluice_id: it for it in hyd_catalog}
        hyd_locks: List[SluiceGateFeatureLock] = []
        for hyd_entry in hyd_plan.hyd_entries:
            gate_unit = hyd_imap.get(hyd_entry.sluice_id)
            if gate_unit is None:
                continue
            hyd_sig = hyd_signals.get(hyd_entry.sluice_id)
            hyd_used_nominal = bool(hyd_sig is not None and hyd_sig.hyd_src_kind == "catalog_fallback")
            hyd_locks.append(
                SluiceGateFeatureLock(
                    sluice_id=hyd_entry.sluice_id,
                    hyd_nominal_m3h=float(gate_unit.flow_rate_m3h),
                    hyd_used_nominal=hyd_used_nominal,
                )
            )
        return tuple(hyd_locks)

    def load_hyd_receipt(self, hyd_receipt_id: str) -> Optional[WaterVoucher]:
        hyd_row = self._hyd_conn.execute(
            "SELECT hyd_receipt_id, hyd_issued_at, hyd_query_text, hyd_outcome_code, hyd_editions_json, hyd_edition_digest, "
            "hyd_result_ids_json, hyd_feedback_cnt, hyd_feature_locks_json "
            "FROM hyd_issued_receipts WHERE hyd_receipt_id = ?",
            (hyd_receipt_id,),
        ).fetchone()
        if hyd_row is None:
            return None
        hyd_ed = json.loads(hyd_row[4])
        hyd_locks_raw = json.loads(hyd_row[8]) if hyd_row[8] else []
        hyd_locks = tuple(
            SluiceGateFeatureLock(
                sluice_id=str(lk["sluice_id"]),
                hyd_nominal_m3h=float(lk["nominal_flow_m3h"]),
                hyd_used_nominal=bool(lk.get("used_nominal_fallback", False)),
            )
            for lk in hyd_locks_raw
        )
        return WaterVoucher(
            hyd_receipt_id=hyd_row[0],
            hyd_issued_at=hyd_row[1],
            hyd_query_text=hyd_row[2],
            hyd_outcome_code=hyd_row[3],
            hyd_editions=SluiceGateEditionVector(
                hyd_lex_g=int(hyd_ed["lexicon"]),
                hyd_cat_g=int(hyd_ed["catalog"]),
                hyd_res_g=int(hyd_ed["restriction"]),
                hyd_tel_g=int(hyd_ed["telemetry"]),
            ),
            hyd_edition_digest=hyd_row[5],
            hyd_item_ids=tuple(json.loads(hyd_row[6])),
            hyd_feedback_cnt=int(hyd_row[7]),
            hyd_feature_locks=hyd_locks,
        )

    def verify_hyd_receipt(self, hyd_receipt_id: str) -> SluiceGateReceiptCheck:
        hyd_slip = self.load_hyd_receipt(hyd_receipt_id)
        if hyd_slip is None:
            return SluiceGateReceiptCheck(hyd_receipt_id=hyd_receipt_id, hyd_valid=False, hyd_block_reason="HYD_RECEIPT_NOT_FOUND")
        hyd_live = self.read_hyd_editions()
        hyd_chk = hyd_compare_editions(hyd_receipt_id, hyd_slip.hyd_editions, hyd_live)
        if not hyd_chk.hyd_valid:
            return hyd_chk
        # 目录世代不再整体判陈旧：改为按入选闸的细粒度标称流量特征锁核验。
        hyd_live_rows = self._hyd_conn.execute(
            "SELECT sluice_id, flow_rate_m3h FROM hyd_active_sluices"
        ).fetchall()
        hyd_live_nominal = {row[0]: float(row[1]) for row in hyd_live_rows}
        hyd_drift = tuple(hyd_check_feature_locks(hyd_slip.hyd_feature_locks, hyd_live_nominal))
        if hyd_drift:
            return SluiceGateReceiptCheck(
                hyd_receipt_id=hyd_receipt_id,
                hyd_valid=False,
                hyd_block_reason="HYD_FEATURE_LOCK_DRIFT",
                hyd_mismatched=("catalog",),
                hyd_feature_drift=hyd_drift,
                hyd_bound_ed=hyd_chk.hyd_bound_ed,
                hyd_live_ed=hyd_chk.hyd_live_ed,
            )
        return hyd_chk

    def submit_hyd_feedback(self, hyd_receipt_id: str, hyd_note: str, hyd_at: str) -> Dict[str, Any]:
        hyd_chk = self.verify_hyd_receipt(hyd_receipt_id)
        if not hyd_chk.hyd_valid:
            raise SluiceGateStaleReceiptError(hyd_chk)
        with self._hyd_conn:
            self._hyd_conn.execute(
                "UPDATE hyd_issued_receipts SET hyd_feedback_cnt = hyd_feedback_cnt + 1 WHERE hyd_receipt_id = ?",
                (hyd_receipt_id,),
            )
            self._hyd_conn.execute(
                "INSERT INTO hyd_runtime_state (hyd_state_key, hyd_state_json, hyd_updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(hyd_state_key) DO UPDATE SET hyd_state_json=excluded.hyd_state_json, hyd_updated_at=excluded.hyd_updated_at",
                (f"hyd_fb:{hyd_receipt_id}", json.dumps({"note": hyd_note, "at": hyd_at}, ensure_ascii=False), hyd_at),
            )
        hyd_upd = self.load_hyd_receipt(hyd_receipt_id)
        return {
            "receipt_id": hyd_receipt_id,
            "accepted": True,
            "feedback_count": hyd_upd.hyd_feedback_cnt if hyd_upd else 1,
            "live_editions": hyd_chk.hyd_live_ed,
        }
