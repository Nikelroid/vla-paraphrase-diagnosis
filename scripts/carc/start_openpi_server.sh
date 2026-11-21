# Start the openpi policy server for pi0.5 (pi05_libero) in the background of the current job and wait until it
# answers. Source it from a job script after env.sh:   source scripts/carc/start_openpi_server.sh
# It sets OPENPI_PORT and stops the server when the job script exits. Not yet run on CARC.
# The server uses the environment built by `setup_envs.sh openpi` as it is (--frozen --no-sync), so several jobs can
# share it and none of them tries to rebuild it or needs the network for it.

OPENPI_PORT="${OPENPI_PORT:-$((20000 + RANDOM % 20000))}"
export OPENPI_PORT
OPENPI_LOG="${OPENPI_LOG:-$PWD/slurm-openpi-server-${SLURM_JOB_ID:-$$}-${SLURM_ARRAY_TASK_ID:-0}.out}"
(
  cd "$OPENPI_ROOT" || exit 1
  exec uv run --frozen --no-sync scripts/serve_policy.py --env LIBERO --port "$OPENPI_PORT"
) > "$OPENPI_LOG" 2>&1 &
OPENPI_SERVER_PID=$!
trap 'kill "$OPENPI_SERVER_PID" 2>/dev/null || true' EXIT
echo "openpi server starting (pid $OPENPI_SERVER_PID, port $OPENPI_PORT, log $OPENPI_LOG)"

for _ in $(seq 1 180); do
  if ! kill -0 "$OPENPI_SERVER_PID" 2>/dev/null; then
    echo "openpi server stopped during startup. Last lines of its log:"; tail -n 30 "$OPENPI_LOG"; exit 1
  fi
  if (exec 3<>"/dev/tcp/127.0.0.1/$OPENPI_PORT") 2>/dev/null; then
    echo "openpi server is listening on port $OPENPI_PORT"; break
  fi
  sleep 10
done
