-- Additive, idempotent migration. Existing profiles remain on the old policy.
BEGIN;
ALTER TABLE twin_profiles ADD COLUMN IF NOT EXISTS fading_policy_json TEXT;
ALTER TABLE client_onboarding ADD COLUMN IF NOT EXISTS consented_fading_policy_json TEXT;
ALTER TABLE outbox ADD COLUMN IF NOT EXISTS twin_id INTEGER REFERENCES twin_profiles(id) ON DELETE SET NULL;
ALTER TABLE outbox ADD COLUMN IF NOT EXISTS is_crisis BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE outbox ADD COLUMN IF NOT EXISTS profile_bound BOOLEAN NOT NULL DEFAULT FALSE;
COMMIT;
