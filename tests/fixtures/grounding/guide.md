# Scheduling contract

The scheduling contract runs `worker_step` once per request.
Workers never start a second step while one is already running.
