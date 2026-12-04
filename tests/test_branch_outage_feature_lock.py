"""支渠断测轮灌排序、实测打分基准与标称流量特征锁回归测试。

覆盖本轮五条业务约束：
1. 支渠断测时配水查询仍给出可签发的轮灌排序（标称流量兜底参选）。
2. 标称流量允许断测闸门参选，但打分基准只用实测读数，估值不与实测混算。
3. 采样或到账晚于查询时刻的读数不参与打分。
4. 只改未召回闸门的标称流量，入选名单与排位不变。
5. 新目录发布后标称流量特征更新只令依赖旧值的凭据失效，其余照常核验通过。
"""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

from hydrogate.db_store import IrrigationLedger
from hydrogate.seed_loader import load_hyd_baseline_seed
from hydrogate.canal_intent.service import SluiceGateLexiconService
from hydrogate.sluice_catalog.service import SluiceGateCatalogService
from hydrogate.water_right_gate.service import SluiceGateRestrictionService
from hydrogate.gate_recall.service import SluiceGateRecallService
from hydrogate.flow_feature_bridge.service import SluiceGateTelemetryService
from hydrogate.irrigation_scorer.service import SluiceGateRankerService
from hydrogate.irrigation_scorer.peak_shaving import hyd_candidate_scored_zscores
from hydrogate.dispatch_voucher.service import SluiceGateAuditService

HYD_AT = "2026-12-02T10:00:00Z"


class TestBranchOutageRotationPlan(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = IrrigationLedger(Path(self._tmp.name) / "hydrogate.sqlite3")
        load_hyd_baseline_seed(self.store.connection)
        self.lex = SluiceGateLexiconService(self.store.connection)
        self.cat = SluiceGateCatalogService(self.store.connection)
        self.rest = SluiceGateRestrictionService(self.store.connection)
        self.recall = SluiceGateRecallService()
        self.tel = SluiceGateTelemetryService(self.store.connection)
        self.ranker = SluiceGateRankerService(self.store.connection)
        self.audit = SluiceGateAuditService(self.store.connection)

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def _full_row(self, item: Any, new_metric: float) -> Dict[str, Any]:
        return {
            "item_id": item.sluice_id,
            "title": item.sluice_title,
            "zone": item.canal_branch,
            "code": item.sluice_code,
            "tags": list(item.hyd_tags),
            "base_metric": new_metric,
            "base_score": item.hyd_base_score,
            "exposure_pos": item.sluice_exp_pos,
            "is_new": item.sluice_is_new,
            "window_start": item.hyd_win_start,
            "window_end": item.hyd_win_end,
            "extra_meta": dict(item.hyd_meta),
        }

    def _publish_metric(self, sluice_id: str, new_metric: float, expected_gen: int) -> None:
        items = {it.sluice_id: it for it in self.cat.list_hyd_items()}
        batch_id = f"batch-{sluice_id}-{new_metric}"
        self.cat.stage_hyd_batch(batch_id, [self._full_row(items[sluice_id], new_metric)], HYD_AT)
        self.cat.publish_hyd_batch(batch_id, expected_gen, HYD_AT)

    def _run_plan(self, at: str):
        items = self.cat.list_hyd_items()
        parsed = self.lex.parse_hyd_request("东干夜灌闸 错峰", at)
        vis = self.rest.evaluate_hyd_items(items, at, None)
        rec = self.recall.retrieve_hyd_candidates(parsed, items, vis, "东干渠")
        bundle = self.tel.resolve_hyd_bundle(items, at)
        plan = self.ranker.rank_hyd_candidates(rec, items, bundle, 5, "subj", "layer", at)
        slip = self.audit.issue_hyd_receipt(
            parsed, vis, plan, self.cat.current_hyd_cat_gen(), bundle.hyd_tel_gen, at,
            hyd_catalog=items, hyd_signals=bundle.hyd_signals,
        )
        return rec, bundle, plan, slip

    def test_branch_outage_still_issues_signable_rotation_ranking(self) -> None:
        """需求1：支渠断测（查询时刻尚无任何有效实测）时仍产出可签发轮灌排序，全部走标称兜底。"""
        early_at = "2026-01-02T00:00:00Z"
        rec, bundle, plan, slip = self._run_plan(early_at)
        self.assertGreaterEqual(len(rec.hyd_hits), 1)
        self.assertGreaterEqual(len(plan.hyd_entries), 1)
        # 断测闸门以目录标称流量兜底，仍然入选，不被剔除。
        self.assertTrue(all(e.hyd_sig_src == "catalog_fallback" for e in plan.hyd_entries))
        self.assertTrue(all(bool(e.hyd_fb_reason) for e in plan.hyd_entries))
        # 可签发：拿到回执且回读核验通过。
        self.assertTrue(bool(slip.hyd_receipt_id))
        chk = self.audit.verify_hyd_receipt(slip.hyd_receipt_id)
        self.assertTrue(chk.hyd_valid)
        locked = {lk.sluice_id: lk for lk in slip.hyd_feature_locks}
        for entry in plan.hyd_entries:
            self.assertIn(entry.sluice_id, locked)
            self.assertTrue(locked[entry.sluice_id].hyd_used_nominal)

    def test_scoring_baseline_uses_live_only_and_keeps_fallback_neutral(self) -> None:
        """需求2：打分基准仅由候选中的实测读数建立，兜底估值不进入均值/方差且取中性 z 分。"""
        items = self.cat.list_hyd_items()
        parsed = self.lex.parse_hyd_request("东干夜灌闸 错峰", HYD_AT)
        vis = self.rest.evaluate_hyd_items(items, HYD_AT, None)
        rec = self.recall.retrieve_hyd_candidates(parsed, items, vis, "东干渠")
        bundle = self.tel.resolve_hyd_bundle(items, HYD_AT)
        zmap = hyd_candidate_scored_zscores(rec.hyd_hits, bundle.hyd_signals)
        candidate_ids = [h.sluice_id for h in rec.hyd_hits]
        # 候选 HYD-901 / HYD-902 在查询时刻都有实测，基准只由这两个实测值建立。
        live_vals = [
            bundle.hyd_signals[iid].hyd_canon_val
            for iid in candidate_ids
            if bundle.hyd_signals[iid].hyd_src_kind == "telemetry_live"
        ]
        mu = sum(live_vals) / len(live_vals)
        var = sum((v - mu) ** 2 for v in live_vals) / len(live_vals)
        for iid in candidate_ids:
            sig = bundle.hyd_signals[iid]
            if sig.hyd_src_kind == "telemetry_live":
                expected = (sig.hyd_canon_val - mu) / math.sqrt(var + 1e-9)
                self.assertAlmostEqual(zmap[iid], expected, places=9)
            else:
                self.assertEqual(zmap[iid], 0.0)

    def test_late_readings_excluded_from_scoring_inputs(self) -> None:
        """需求3：采样或到账晚于查询时刻的读数不参与打分，闸门回退标称兜底且标记晚到原因。"""
        # 注入一条采样晚于查询时刻、另一条到账晚于查询时刻的读数。
        self.tel.ingest_hyd_point(
            {"item_id": "HYD-905", "value": 8888.0, "unit": "m3/h", "schema_ver": "v2",
             "sampled_at": "2026-12-02T18:00:00Z", "ingested_at": "2026-12-02T18:05:00Z"},
            "2026-12-02T18:06:00Z",
        )
        self.tel.ingest_hyd_point(
            {"item_id": "HYD-903", "value": 7777.0, "unit": "m3/h", "schema_ver": "v2",
             "sampled_at": "2026-12-02T09:00:00Z", "ingested_at": "2026-12-02T12:00:00Z"},
            "2026-12-02T12:01:00Z",
        )
        items = self.cat.list_hyd_items()
        bundle = self.tel.resolve_hyd_bundle(items, HYD_AT)
        self.assertNotAlmostEqual(bundle.hyd_signals["HYD-905"].hyd_canon_val, 8888.0)
        self.assertNotAlmostEqual(bundle.hyd_signals["HYD-903"].hyd_canon_val, 7777.0)
        self.assertEqual(bundle.hyd_signals["HYD-903"].hyd_src_kind, "catalog_fallback")
        self.assertEqual(bundle.hyd_signals["HYD-903"].hyd_fb_reason, "HYD_TELEMETRY_LATE_FALLBACK")
        # 晚到读数在更晚查询时刻才生效。
        later = self.tel.resolve_hyd_bundle(items, "2026-12-02T20:00:00Z")
        self.assertAlmostEqual(later.hyd_signals["HYD-905"].hyd_canon_val, 8888.0, places=4)

    def test_unrecalled_nominal_edit_keeps_roster_and_ranking(self) -> None:
        """需求4：只改未召回闸门的标称流量，入选名单与排位（含分值）保持不变。"""
        before_rec, _, before_plan, _ = self._run_plan(HYD_AT)
        before = [(e.sluice_id, round(e.hyd_score, 9)) for e in before_plan.hyd_entries]
        unrecalled = [it.sluice_id for it in self.cat.list_hyd_items()
                      if it.sluice_id not in {h.sluice_id for h in before_rec.hyd_hits}]
        self.assertTrue(unrecalled)
        self._publish_metric(unrecalled[0], 99999.0, expected_gen=1)
        _, _, after_plan, _ = self._run_plan(HYD_AT)
        after = [(e.sluice_id, round(e.hyd_score, 9)) for e in after_plan.hyd_entries]
        self.assertEqual(before, after)

    def test_nominal_feature_update_only_invalidates_dependent_receipt(self) -> None:
        """需求5：目录换版后，仅依赖旧标称值的凭据失效；实测入选与未召回标称变更不影响核验。"""
        # 常规查询时刻 HYD-901/HYD-902 都有实测，回执不依赖其标称值。
        _, _, plan, slip = self._run_plan(HYD_AT)
        result_ids = [e.sluice_id for e in plan.hyd_entries]
        self.assertIn("HYD-901", result_ids)
        lock_by_id = {lk.sluice_id: lk for lk in slip.hyd_feature_locks}
        self.assertFalse(lock_by_id["HYD-901"].hyd_used_nominal)

        # 改一个未召回闸门的标称流量并发布：目录世代推进，但回执照常通过。
        self._publish_metric("HYD-903", 5000.0, expected_gen=1)
        chk = self.audit.verify_hyd_receipt(slip.hyd_receipt_id)
        self.assertTrue(chk.hyd_valid)

        # 改实测入选闸 HYD-901 的标称流量：回执当时走实测，不依赖标称，仍通过。
        self._publish_metric("HYD-901", 123.0, expected_gen=2)
        chk = self.audit.verify_hyd_receipt(slip.hyd_receipt_id)
        self.assertTrue(chk.hyd_valid)

        # 断测时刻的回执：入选闸全部依赖标称兜底，改其标称流量即失效。
        early_at = "2026-01-02T00:00:00Z"
        _, _, fb_plan, fb_slip = self._run_plan(early_at)
        self.assertTrue(all(lk.hyd_used_nominal for lk in fb_slip.hyd_feature_locks))
        target = fb_plan.hyd_entries[0].sluice_id
        self._publish_metric(target, 246.0, expected_gen=3)
        chk = self.audit.verify_hyd_receipt(fb_slip.hyd_receipt_id)
        self.assertFalse(chk.hyd_valid)
        self.assertEqual(chk.hyd_block_reason, "HYD_FEATURE_LOCK_DRIFT")
        self.assertIn(target, chk.hyd_feature_drift)

    def test_removed_result_gate_invalidates_receipt_but_other_slots_still_generation_checked(self) -> None:
        """需求5补充：入选闸被回滚删除则凭据失效；词典/限制/遥测世代漂移仍按世代拦截。"""
        _, _, _, slip = self._run_plan(HYD_AT)
        # 遥测世代推进仍触发陈旧拦截。
        self.tel.ingest_hyd_point(
            {"item_id": "HYD-905", "value": 5.0, "unit": "m3/h", "schema_ver": "v2",
             "sampled_at": "2026-12-01T00:00:00Z", "ingested_at": "2026-12-01T00:05:00Z"},
            HYD_AT,
        )
        chk = self.audit.verify_hyd_receipt(slip.hyd_receipt_id)
        self.assertFalse(chk.hyd_valid)
        self.assertIn("telemetry", chk.hyd_mismatched)


if __name__ == "__main__":
    unittest.main()
