// Entry for the bundled chain migrations (see bundle-migrations.mjs).
import { currentMigration, migrate } from '../../src/common/migrations';

globalThis.chainnerMigrate = (version, json, migration) =>
    JSON.stringify(migrate(version, JSON.parse(json), migration ?? undefined));
globalThis.chainnerCurrentMigration = currentMigration;
