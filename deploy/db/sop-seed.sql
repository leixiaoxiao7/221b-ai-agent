-- Demo SOP seed (M6). Canonical copy; same as agent-sop-seed.sql.
-- Request params resolve {{params.*}} at execution time (services/sop_schema.py).

INSERT INTO sop_templates (
    sop_id, domain_id, sop_name, sop_steps, version, is_active
) VALUES (
    'sop-fund-trace-basic',
    'aml-hk',
    '基础资金追踪 SOP',
    '[
      {
        "skill": "get_case_brief",
        "params": {},
        "stop_on_error": true
      },
      {
        "skill": "radix_search",
        "params": {
          "kinds": ["litigation"],
          "name": "{{params.name}}"
        },
        "stop_on_error": true,
        "depends_on": [0]
      },
      {
        "skill": "expand_neighborhood",
        "params": {
          "max_hops": 2
        },
        "stop_on_error": true,
        "depends_on": [0]
      },
      {
        "skill": "trace_funds",
        "params": {
          "from_account": "{{params.from_account}}",
          "since": "{{params.since}}",
          "until": "{{params.until}}",
          "max_hops": 4,
          "max_paths": 10
        },
        "stop_on_error": true,
        "depends_on": [0, 2]
      }
    ]'::jsonb,
    1,
    true
)
ON CONFLICT (sop_id) DO UPDATE SET
    domain_id = EXCLUDED.domain_id,
    sop_name = EXCLUDED.sop_name,
    sop_steps = EXCLUDED.sop_steps,
    version = EXCLUDED.version,
    is_active = EXCLUDED.is_active,
    updated_at = now();