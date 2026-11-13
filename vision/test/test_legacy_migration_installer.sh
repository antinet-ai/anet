#!/bin/bash
set -euo pipefail

repo="$(cd "$(dirname "$0")/.." && pwd -P)"
root="$(mktemp -d)"
trap 'rm -rf -- "$root"' EXIT

payload="$root/payload"
active="$root/opt/anet/vision"
mkdir -p "$payload/scripts" "$payload/bin" "$payload/files/Interface" \
    "$payload/web" "$active/resource/models" "$active/bin"
cp "$repo/scripts/legacy_migration_install.sh" "$payload/scripts/install.sh"
cp "$repo/scripts/system-log-cleanup.sh" "$repo/scripts/anet-vision-log-cleanup.service" \
    "$repo/scripts/system-log-retention.py" "$repo/scripts/runtime_supervisor.py" "$payload/scripts/"
printf 'new\n' >"$payload/bin/anet-vision"
printf '#!/bin/sh\ntouch "$ANET_VISION_MIGRATION_TEST_ROOT/stop.called"\n' >"$payload/scripts/stop.sh"
printf '#!/bin/sh\n' >"$payload/scripts/start.sh"
printf '#!/bin/sh\n' >"$payload/scripts/inte_run_start.sh"
chmod +x "$payload/scripts/"*.sh
printf 'http\n' >"$payload/files/Interface/ai-box-interface_v1.0.html"
printf 'mqtt\n' >"$payload/files/Interface/mqtt_v1.0.html"
printf 'old\n' >"$active/bin/anet-vision"
printf 'existing-model\n' >"$active/resource/models/model.nn"
printf 'preserved\n' >"$active/resource/device-local.conf"
mkdir -p "$root/etc/rsyslog.d" "$root/etc/logrotate.d"
printf '$IncludeConfig /etc/rsyslog.d/*.conf\n' >"$root/etc/rsyslog.conf"
printf '*.*;auth,authpriv.none -/var/log/syslog\nkern.* -/var/log/kern.log\n' \
    >"$root/etc/rsyslog.d/50-default.conf"
printf '/var/log/syslog\n/var/log/kern.log\n{\n weekly\n rotate 4\n}\n' \
    >"$root/etc/logrotate.d/rsyslog"

ANET_VISION_MIGRATION_TEST_ROOT="$root" \
    sh "$payload/scripts/install.sh" "$root/install.log"

grep -Fxq new "$active/bin/anet-vision"
grep -Fxq existing-model "$active/resource/models/model.nn"
grep -Fxq preserved "$active/resource/device-local.conf"
test ! -e "$root/appfs/antinet/.anet-vision-migration-backup"
test -f "$root/stop.called"
test ! -e "$active/scripts/install.sh"
test -d "$active/bin/nginx_conf/logs"
test -L "$active/web/staticfile/httpInterface.html"
test -L "$active/web/staticfile/mqttInterface.html"
test -f "$root/data/anet/vision/mqttUpgradeApp"
service="$root/etc/systemd/system/anet_vision.service"
test -f "$service"
grep -Fxq 'ExecStart=/opt/anet/vision/scripts/inte_run_start.sh' "$service"
grep -Fxq 'EnvironmentFile=-/opt/anet/vision/share/anet_vision/runtime-paths.env' "$service"
grep -Fxq 'Restart=on-failure' "$service"
grep -Fxq 'RestartSec=10' "$service"
grep -Fxq 'KillMode=mixed' "$service"
grep -Fxq 'TimeoutStopSec=35' "$service"
test -L "$root/etc/systemd/system/multi-user.target.wants/anet_vision.service"
cleanup_service="$root/etc/systemd/system/anet-vision-log-cleanup.service"
cmp "$repo/scripts/anet-vision-log-cleanup.service" "$cleanup_service"
test -L "$root/etc/systemd/system/multi-user.target.wants/anet-vision-log-cleanup.service"
test -x "$active/scripts/system-log-cleanup.sh"
grep -Fxq 'Before=anet_vision.service' "$cleanup_service"
grep -Fxq 'RemainAfterExit=yes' "$cleanup_service"
test -x "$root/usr/local/lib/anet_vision/system-log-retention.py"
grep -Fxq 'SystemMaxUse=128M' "$root/etc/systemd/journald.conf.d/90-anet-vision-log-retention.conf"
grep -Fq 'anet_vision_log_syslog,/var/log/syslog,33554432,' "$root/etc/rsyslog.d/50-default.conf"
test ! -s "$root/etc/logrotate.d/rsyslog"
test ! -e "$root/var/lib/anet-vision-log-retention/pending"

# The same permanent MD5 lifecycle must remain valid after the first bridge
# from main; a later package uses the same installer contract.
printf 'newer\n' >"$payload/bin/anet-vision"
printf 'stale unit\n' >"$cleanup_service"
sed -i.bak 's#/opt/anet/vision#/appfs/minivision/mv_data#' "$service"
rm -f -- "${service}.bak"
ANET_VISION_MIGRATION_TEST_ROOT="$root" \
    sh "$payload/scripts/install.sh" "$root/install-again.log"
grep -Fxq newer "$active/bin/anet-vision"
cmp "$repo/scripts/anet-vision-log-cleanup.service" "$cleanup_service"
grep -Fxq existing-model "$active/resource/models/model.nn"
grep -Fxq 'ExecStart=/opt/anet/vision/scripts/inte_run_start.sh' "$service"

rm -rf -- "$payload" "$active"
mkdir -p "$payload/scripts" "$payload/bin" "$payload/resource/models" "$active/resource/models"
cp "$repo/scripts/legacy_migration_install.sh" "$payload/scripts/install.sh"
cp "$repo/scripts/system-log-cleanup.sh" "$repo/scripts/anet-vision-log-cleanup.service" \
    "$repo/scripts/system-log-retention.py" "$repo/scripts/runtime_supervisor.py" "$payload/scripts/"
printf 'new\n' >"$payload/bin/anet-vision"
printf '#!/bin/sh\n' >"$payload/scripts/stop.sh"
printf '#!/bin/sh\n' >"$payload/scripts/start.sh"
printf '#!/bin/sh\n' >"$payload/scripts/inte_run_start.sh"
chmod +x "$payload/scripts/"*.sh
printf 'packaged-model\n' >"$payload/resource/models/model.nn"
printf 'existing-model\n' >"$active/resource/models/model.nn"
printf 'preserved\n' >"$active/resource/device-local.conf"

ANET_VISION_MIGRATION_TEST_ROOT="$root" \
    sh "$payload/scripts/install.sh" "$root/install.log"

grep -Fxq packaged-model "$active/resource/models/model.nn"
grep -Fxq preserved "$active/resource/device-local.conf"

printf 'stale\n' >"$active/resource/stale.conf"
ANET_VISION_MIGRATION_TEST_ROOT="$root" CLEAN_RESOURCE=1 \
    sh "$payload/scripts/install.sh" "$root/install-clean.log"
test ! -e "$active/resource/stale.conf"
grep -Fxq packaged-model "$active/resource/models/model.nn"

# Rockchip packages place mutable state below /userdata while retaining the
# shared /appfs application root.
rk_root="${root}/rk-case"
rk_payload="${rk_root}/payload"
rk_active="${rk_root}/opt/anet/vision"
rk_legacy_data="${rk_root}/data/anet/vision"
rk_target_data="${rk_root}/userdata/anet/vision"
mkdir -p "$rk_payload/scripts" "$rk_payload/bin" "$rk_payload/files/Interface" \
    "$rk_payload/web" "$rk_payload/share/anet_vision" \
    "$rk_legacy_data/conf" "$rk_legacy_data/confb" "$rk_legacy_data/db" \
    "$rk_legacy_data/db2" "$rk_legacy_data/camera" \
    "$rk_legacy_data/resource/models" "$rk_legacy_data/weblibPic/personPicture" \
    "$rk_legacy_data/event/2026/08/21" "$rk_legacy_data/upload/sessions/in-flight" \
    "$rk_legacy_data/upgrade" "$rk_legacy_data/tmp" "$rk_legacy_data/log" \
    "$rk_legacy_data/vision" "$rk_legacy_data/runtime" "$rk_legacy_data/web"
cp "$repo/scripts/legacy_migration_install.sh" "$rk_payload/scripts/install.sh"
cp "$repo/scripts/system-log-cleanup.sh" "$repo/scripts/anet-vision-log-cleanup.service" \
    "$repo/scripts/system-log-retention.py" "$repo/scripts/runtime_supervisor.py" "$rk_payload/scripts/"
printf 'new\n' >"$rk_payload/bin/anet-vision"
printf '#!/bin/sh\n' >"$rk_payload/scripts/stop.sh"
printf '#!/bin/sh\n' >"$rk_payload/scripts/start.sh"
printf '#!/bin/sh\n' >"$rk_payload/scripts/inte_run_start.sh"
chmod +x "$rk_payload/scripts/"*.sh
printf 'http\n' >"$rk_payload/files/Interface/ai-box-interface_v1.0.html"
printf 'mqtt\n' >"$rk_payload/files/Interface/mqtt_v1.0.html"
printf '%s\n' \
    'ANET_VISION_PACKAGE_DATA_DIR=/userdata/anet/vision' \
    'ANET_VISION_PACKAGE_APP_DATA_DIR=/opt/anet/vision' \
    >"$rk_payload/share/anet_vision/runtime-paths.env"
printf 'configuration\n' >"$rk_legacy_data/conf/device.json"
printf 'backup-configuration\n' >"$rk_legacy_data/confb/device.json"
printf 'database\n' >"$rk_legacy_data/db/anet_vision.db"
printf 'database-backup\n' >"$rk_legacy_data/db2/anet_vision.db"
printf 'camera\n' >"$rk_legacy_data/camera/camera.json"
printf 'user-model\n' >"$rk_legacy_data/resource/models/model.nn"
printf 'person\n' >"$rk_legacy_data/weblibPic/personPicture/person.jpg"
printf 'event\n' >"$rk_legacy_data/event/2026/08/21/event.json"
printf 'session\n' >"$rk_legacy_data/upload/sessions/in-flight/chunk.bin"
printf 'archive\n' >"$rk_legacy_data/upgrade/anet_vision.tar.gz"
printf 'temporary\n' >"$rk_legacy_data/tmp/file"
printf 'log\n' >"$rk_legacy_data/log/file"
printf 'runtime\n' >"$rk_legacy_data/vision/file"
printf 'runtime\n' >"$rk_legacy_data/runtime/file"
printf 'web\n' >"$rk_legacy_data/web/file"

ANET_VISION_MIGRATION_TEST_ROOT="$rk_root" \
    sh "$rk_payload/scripts/install.sh" "$rk_root/install.log"

test -f "$rk_root/userdata/anet/vision/mqttUpgradeApp"
test ! -e "$rk_root/data/anet/vision/mqttUpgradeApp"
grep -Fxq configuration "$rk_target_data/conf/device.json"
grep -Fxq backup-configuration "$rk_target_data/confb/device.json"
grep -Fxq database "$rk_target_data/db/anet_vision.db"
grep -Fxq database-backup "$rk_target_data/db2/anet_vision.db"
grep -Fxq camera "$rk_target_data/camera/camera.json"
grep -Fxq user-model "$rk_target_data/resource/models/model.nn"
grep -Fxq person "$rk_target_data/weblibPic/personPicture/person.jpg"
grep -Fxq event "$rk_target_data/event/2026/08/21/event.json"
test ! -e "$rk_target_data/upload"
test ! -e "$rk_target_data/upgrade"
test ! -e "$rk_target_data/tmp"
test ! -e "$rk_target_data/log"
test ! -e "$rk_target_data/vision"
test ! -e "$rk_target_data/runtime"
test ! -e "$rk_target_data/web"
test -f "$rk_target_data/.anet-vision-data-root-migration-v1"
grep -Fxq 'schema=1' "$rk_target_data/.anet-vision-data-root-migration-v1"
grep -Fxq 'source=/data/anet/vision' "$rk_target_data/.anet-vision-data-root-migration-v1"
grep -Fxq 'target=/userdata/anet/vision' "$rk_target_data/.anet-vision-data-root-migration-v1"
grep -Fxq 'source_retained=true' "$rk_target_data/.anet-vision-data-root-migration-v1"
marker_mode="$(stat -c '%a' "$rk_target_data/.anet-vision-data-root-migration-v1" 2>/dev/null || \
    stat -f '%Lp' "$rk_target_data/.anet-vision-data-root-migration-v1")"
test "$marker_mode" = 600
test -f "$rk_legacy_data/db/anet_vision.db"
test -f "$rk_legacy_data/upload/sessions/in-flight/chunk.bin"
grep -Fq 'Persistent data root migrated; legacy source retained' "$rk_root/install.log"
test -f "$rk_active/share/anet_vision/runtime-paths.env"
grep -Fxq 'EnvironmentFile=-/opt/anet/vision/share/anet_vision/runtime-paths.env' \
    "$rk_root/etc/systemd/system/anet_vision.service"

# A completed migration is idempotent. The retained legacy source must not
# overwrite newer state already written below /userdata.
printf 'authoritative-target\n' >"$rk_target_data/db/anet_vision.db"
printf 'stale-legacy\n' >"$rk_legacy_data/db/anet_vision.db"
printf 'newer\n' >"$rk_payload/bin/anet-vision"
ANET_VISION_MIGRATION_TEST_ROOT="$rk_root" \
    sh "$rk_payload/scripts/install.sh" "$rk_root/install-again.log"
grep -Fxq authoritative-target "$rk_target_data/db/anet_vision.db"
grep -Fq 'Data root migration already completed' "$rk_root/install-again.log"

# If both roots contain state and the installed application does not already
# declare /userdata authoritative, fail before stopping or replacing anything.
conflict_root="${root}/rk-conflict"
conflict_payload="${conflict_root}/payload"
mkdir -p "$conflict_root/data/anet/vision/conf" \
    "$conflict_root/userdata/anet/vision/conf" \
    "$conflict_root/opt/anet/vision/bin"
cp -R "$rk_payload" "$conflict_payload"
printf '#!/bin/sh\ntouch "$ANET_VISION_MIGRATION_TEST_ROOT/stop.called"\n' \
    >"$conflict_payload/scripts/stop.sh"
chmod +x "$conflict_payload/scripts/stop.sh"
printf 'legacy\n' >"$conflict_root/data/anet/vision/conf/device.json"
printf 'target\n' >"$conflict_root/userdata/anet/vision/conf/device.json"
printf 'old\n' >"$conflict_root/opt/anet/vision/bin/anet-vision"
if ANET_VISION_MIGRATION_TEST_ROOT="$conflict_root" \
    sh "$conflict_payload/scripts/install.sh" "$conflict_root/install.log" \
    2>"$conflict_root/install.stderr"; then
    echo "ambiguous data roots must fail" >&2
    exit 1
fi
test ! -e "$conflict_root/stop.called"
grep -Fxq old "$conflict_root/opt/anet/vision/bin/anet-vision"
grep -Fq 'refusing an ambiguous merge' "$conflict_root/install.stderr"

# A pre-release Rockchip installation that already declares /userdata remains
# authoritative even when a stale /data tree is still present.
already_root="${root}/rk-already-active"
already_payload="${already_root}/payload"
already_active="${already_root}/opt/anet/vision"
mkdir -p "$already_root/data/anet/vision/db" \
    "$already_root/userdata/anet/vision/db" "$already_active/share/anet_vision" \
    "$already_active/bin"
cp -R "$rk_payload" "$already_payload"
printf '%s\n' \
    'ANET_VISION_PACKAGE_DATA_DIR=/userdata/anet/vision' \
    'ANET_VISION_PACKAGE_APP_DATA_DIR=/opt/anet/vision' \
    >"$already_active/share/anet_vision/runtime-paths.env"
printf 'stale-legacy\n' >"$already_root/data/anet/vision/db/anet_vision.db"
printf 'current-target\n' >"$already_root/userdata/anet/vision/db/anet_vision.db"
printf 'old-engine\n' >"$already_active/bin/anet-vision"
ANET_VISION_MIGRATION_TEST_ROOT="$already_root" \
    sh "$already_payload/scripts/install.sh" "$already_root/install.log"
grep -Fxq current-target "$already_root/userdata/anet/vision/db/anet_vision.db"
grep -Fxq stale-legacy "$already_root/data/anet/vision/db/anet_vision.db"
grep -Fq 'Installed runtime already uses /userdata/anet/vision' \
    "$already_root/install.log"

# An earlier broken bridge may have created only an upgrade marker and logs in
# /userdata. Those transient entries must not hide durable legacy state.
transient_root="${root}/rk-transient-target"
transient_payload="${transient_root}/payload"
transient_active="${transient_root}/opt/anet/vision"
mkdir -p "$transient_root/data/anet/vision/db" \
    "$transient_root/userdata/anet/vision/log" \
    "$transient_active/share/anet_vision" "$transient_active/bin"
cp -R "$rk_payload" "$transient_payload"
printf '%s\n' \
    'ANET_VISION_PACKAGE_DATA_DIR=/userdata/anet/vision' \
    'ANET_VISION_PACKAGE_APP_DATA_DIR=/opt/anet/vision' \
    >"$transient_active/share/anet_vision/runtime-paths.env"
printf 'legacy-durable\n' >"$transient_root/data/anet/vision/db/anet_vision.db"
printf 'old-marker\n' >"$transient_root/userdata/anet/vision/mqttUpgradeApp"
printf 'old-log\n' >"$transient_root/userdata/anet/vision/log/start.log"
printf 'old-engine\n' >"$transient_active/bin/anet-vision"
ANET_VISION_MIGRATION_TEST_ROOT="$transient_root" \
    sh "$transient_payload/scripts/install.sh" "$transient_root/install.log"
grep -Fxq legacy-durable "$transient_root/userdata/anet/vision/db/anet_vision.db"
test ! -e "$transient_root/userdata/anet/vision/log"
test -f "$transient_root/userdata/anet/vision/.anet-vision-data-root-migration-v1"
grep -Fq 'Persistent data root migrated' "$transient_root/install.log"

# runtime-paths.env is parsed as data rather than sourced as shell code.
unsafe_root="${root}/unsafe-runtime-paths"
unsafe_payload="${unsafe_root}/payload"
unsafe_marker="${unsafe_root}/runtime-paths-executed"
mkdir -p "$unsafe_root"
cp -R "$rk_payload" "$unsafe_payload"
printf 'ANET_VISION_PACKAGE_DATA_DIR=$(touch %s)\n%s\n' \
    "$unsafe_marker" \
    'ANET_VISION_PACKAGE_APP_DATA_DIR=/opt/anet/vision' \
    >"$unsafe_payload/share/anet_vision/runtime-paths.env"
if ANET_VISION_MIGRATION_TEST_ROOT="$unsafe_root" \
    sh "$unsafe_payload/scripts/install.sh" "$unsafe_root/install.log" \
    2>"$unsafe_root/install.stderr"; then
    echo "unsafe runtime paths must fail" >&2
    exit 1
fi
test ! -e "$unsafe_marker"
grep -Fq 'package data directory is unsupported' "$unsafe_root/install.stderr"

# A failure after activation restores both the previous application and the
# pre-migration data-root state. A retry can therefore recopy a consistent DB.
rollback_root="${root}/rk-rollback"
rollback_payload="${rollback_root}/payload"
mkdir -p "$rollback_root/data/anet/vision/db" \
    "$rollback_root/opt/anet/vision/bin"
cp -R "$rk_payload" "$rollback_payload"
printf 'legacy-database\n' >"$rollback_root/data/anet/vision/db/anet_vision.db"
printf 'old-engine\n' >"$rollback_root/opt/anet/vision/bin/anet-vision"
if ANET_VISION_MIGRATION_TEST_ROOT="$rollback_root" \
    ANET_VISION_MIGRATION_TEST_FAIL_AFTER_ACTIVATION=1 \
    sh "$rollback_payload/scripts/install.sh" "$rollback_root/install.log"; then
    echo "injected post-activation failure must fail" >&2
    exit 1
fi
grep -Fxq old-engine "$rollback_root/opt/anet/vision/bin/anet-vision"
grep -Fxq legacy-database "$rollback_root/data/anet/vision/db/anet_vision.db"
test ! -e "$rollback_root/userdata/anet/vision"
test ! -e "$rollback_root/appfs/antinet/.anet-vision-migration-backup"
test -z "$(find "$rollback_root/appfs/antinet" -maxdepth 1 \
    -name '.anet-vision-migration-staging.*' -print -quit)"

# An application-install failure after policy application also restores the
# previous system logging configuration, not just the application files.
policy_root="${root}/policy-rollback"
policy_payload="${policy_root}/payload"
mkdir -p "$policy_root/opt/anet/vision/bin" \
    "$policy_root/etc/systemd/journald.conf.d"
cp -R "$rk_payload" "$policy_payload"
printf 'old-engine\n' >"$policy_root/opt/anet/vision/bin/anet-vision"
printf '[Journal]\nSystemMaxUse=256M\n' \
    >"$policy_root/etc/systemd/journald.conf.d/90-anet-vision-log-retention.conf"
if ANET_VISION_MIGRATION_TEST_ROOT="$policy_root" \
    ANET_VISION_MIGRATION_TEST_FAIL_AFTER_LOG_POLICY=1 \
    sh "$policy_payload/scripts/install.sh" "$policy_root/install.log"; then
    echo 'injected post-policy failure must fail' >&2
    exit 1
fi
grep -Fxq old-engine "$policy_root/opt/anet/vision/bin/anet-vision"
grep -Fxq 'SystemMaxUse=256M' "$policy_root/etc/systemd/journald.conf.d/90-anet-vision-log-retention.conf"
test ! -e "$policy_root/usr/local/lib/anet_vision/system-log-retention.py"
test ! -e "$policy_root/var/lib/anet-vision-log-retention/pending"

# Check actual model inode reuse, package updates and rollback isolation.
# This behavioral check covers the staging order without requiring the old
# full-copy implementation, which has been replaced by hard-link reuse.
python3 "$repo/test/test_upgrade_model_storage.py"
installer="$repo/scripts/legacy_migration_install.sh"
if grep -Fq '.packaged-resource' "$installer"; then
    exit 1
fi
echo "legacy migration installer tests passed"
