// Least-privilege MongoDB initialization script for MedVision AI containerized deployment.
// Executed automatically by mongo:8.0 ONLY on fresh database initialization (never alters existing volumes).

const dbName = process.env.MONGODB_DATABASE || "medvision_ai";
const appUser = process.env.MONGO_APP_USER;
const appPassword = process.env.MONGO_APP_PASSWORD;

if (!appUser || !appPassword) {
  throw new Error("MONGO_APP_USER and MONGO_APP_PASSWORD must be provided in container environment.");
}

const targetDb = db.getSiblingDB(dbName);
const existingUser = targetDb.getUser(appUser);
if (!existingUser) {
  targetDb.createUser({
    user: appUser,
    pwd: appPassword,
    roles: [{ role: "readWrite", db: dbName }],
  });
}
