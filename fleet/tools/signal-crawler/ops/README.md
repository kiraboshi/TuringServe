# Social collector database recovery

A running collector can catch a database error and sleep until the next cycle.
Check completed writes on each source before reporting recovery.

This user unit is for the existing Linux fleet layout. It requires a provisioned
PostgreSQL 17 cluster, pg_textsearch, a private socket directory at
`~/.local/pg17/run`, and the existing local role and schema. It never initializes
or overwrites a database. Inspect PGDATA and ensure no other supervisor owns
that cluster before enabling. Keep the database bound to loopback on port 55433.
Run these commands from this directory.

```sh
install -Dm644 signal-postgres.service ~/.config/systemd/user/signal-postgres.service
systemctl --user daemon-reload
systemctl --user enable --now signal-postgres.service
systemctl --user status signal-postgres.service signal-social-live.service
~/.local/pg17/bin/psql -X -v ON_ERROR_STOP=1 -h ~/.local/pg17/run -p 55433 -d signal_crawler -f freshness.sql
```

The unit starts at user login before the social collector when both are in
the same startup transaction. It restarts on failure. PostgreSQL receives
SIGINT for fast shutdown when the service stops. The collector retries on
its existing five-minute loop. A scan can take longer than that interval.

The read-only query checks both expected sources. Allow a complete scan
after recovery. A stale result means there has been no completed scan in
15 minutes. Investigate inactive, missing or degraded sources individually.
A fresh scan can legitimately add zero records. Check downstream ranking,
deduplication and source coverage separately.

To remove this supervisor during a maintenance window, stop dependent
collectors first. Run `systemctl --user disable --now signal-postgres.service`,
remove the installed unit and run `systemctl --user daemon-reload`. Keep
the data directory intact and restore the prior supervisor before restarting
collectors.
