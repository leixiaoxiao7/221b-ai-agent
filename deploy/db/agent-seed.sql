-- ============================================================================
-- 221b Agent Database 种子数据 v2.1
-- 软关联 Business DB 的 case-demo-002，不写 Business 表。
-- ============================================================================

INSERT INTO investigation_sessions (
    session_id, case_id, status, current_step, steps_completed, findings
) VALUES
('sess-demo-001', 'case-demo-002', 'active', '补充KYC信息',
 ARRAY['分析Alert', '识别缺失数据'],
 '[{"type": "missing_kyc", "subject": "张伟", "action": "call_bank_adapter", "status": "completed"}]'::jsonb);

INSERT INTO task_records (
    task_id, case_id, task_type, status, input_params, output_result,
    started_at, completed_at
) VALUES
('task-demo-001', 'case-demo-002', 'supplement_evidence', 'completed',
 '{"action": "call_bank_adapter", "account_no": "6222****1234"}'::jsonb,
 '{"evidence_id": "ev-demo-001", "status": "success"}'::jsonb,
 NOW() - INTERVAL '1 day',
 NOW() - INTERVAL '23 hours');

INSERT INTO entity_merge_suggestions (
    suggestion_id, case_id, node_ids, merged_display_name,
    reason, confidence, review_status
) VALUES
('merge-demo-001', 'case-demo-002',
 ARRAY['node-subj-001', 'node-subj-002'],
 '张伟',
 '音译匹配：张伟(zh) ↔ CHEUNG WAI(en)，证件号一致',
 0.95,
 'pending');
