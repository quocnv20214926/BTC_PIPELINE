import argparse
import asyncio
import json
import logging
from pathlib import Path

from .storage import connect, init_schema
from .kafka_io import init_topics
from .core import INTERVALS


def report():
    # The report is read directly from the main state tables so it reflects the
    # amount of data received, features built, messages awaiting publish, and errors.
    with connect() as db:
        return {
            'observations': db.execute('SELECT timeframe,kind,count(*) AS count,min(period_start_ms) AS first_start_ms,max(period_end_ms) AS last_end_ms FROM observations GROUP BY timeframe,kind ORDER BY timeframe,kind').fetchall(),
            'feature_sets': db.execute('SELECT timeframe,count(*) AS count,min(window_end_ms) AS first_end_ms,max(window_end_ms) AS last_end_ms FROM feature_sets GROUP BY timeframe ORDER BY timeframe').fetchall(),
            'outbox': db.execute('SELECT count(*) AS total,count(*) FILTER(WHERE published_at IS NULL) AS pending FROM outbox').fetchone(),
            'issues': db.execute('SELECT kind,count(*) AS count FROM data_issues GROUP BY kind').fetchall(),
            'services': db.execute('SELECT * FROM service_heartbeats ORDER BY service').fetchall(),
            'latest_signals': db.execute("SELECT source,timeframe,event_time_ms,payload->'decision' AS decision FROM latest_signals ORDER BY source").fetchall(),
            'telegram': db.execute("SELECT kind,count(*) AS count,max(sent_at) AS last_sent FROM telegram_messages GROUP BY kind ORDER BY kind").fetchall(),
            'strategy_state': db.execute('SELECT * FROM strategy_state ORDER BY source').fetchall(),
            'strategy_trades': db.execute('''SELECT source,status,count(*) AS count,round(sum(r_net)::numeric,3) AS sum_r_net
                FROM strategy_trades GROUP BY source,status ORDER BY source,status''').fetchall(),
        }


def export():
    # Create small JSON files for quick checks outside the database, or for use
    # as artifacts in the automated pipeline environment.
    folder = Path('artifacts')
    folder.mkdir(exist_ok=True)
    (folder/'status.json').write_text(json.dumps(report(),indent=2,default=str),encoding='utf-8')
    with connect() as db:
        for tf in INTERVALS:
            # Export only the latest feature per timeframe so the artifact file
            # does not grow with the whole data history.
            row = db.execute('SELECT * FROM feature_sets WHERE timeframe=%s ORDER BY window_end_ms DESC LIMIT 1',(tf,)).fetchone()
            if row:
                (folder/f'feature_set_{tf}.json').write_text(json.dumps(row,indent=2,default=str),encoding='utf-8')
    print('Exported artifacts/status.json and latest feature_set JSON per timeframe')


def main():
    # The CLI is the single entry point for `python -m pipeline`. Importing workers
    # inside each branch lets the status/export commands avoid loading every
    # collector or Kafka dependency up front.
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(name)s %(message)s')
    # httpx logs the full URL at INFO level; the Telegram URL contains the bot token -> do not log it.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser()
    parser.add_argument('command',choices=['init','collect','backfill','write','publish','strategy-h1',
                                           'check-positioning','public-site','telegram','telegram-setup','status','export'])
    parser.add_argument('--day', help='check-positioning: date YYYY-MM-DD (default: 2 days ago)')
    args = parser.parse_args()
    if args.command == 'init':
        # Initialize the PostgreSQL schema first, then create the required Kafka topics.
        init_schema()
        init_topics()
    elif args.command in ('collect','backfill'):
        # collect runs REST and WebSocket continuously; backfill runs a single
        # REST cycle and exits, which suits periodic jobs or manual checks.
        from .collector import run,poll_loop
        asyncio.run(run() if args.command=='collect' else poll_loop(once=True))
    elif args.command == 'write':
        # The writer reads raw events from Kafka and writes them transactionally to PostgreSQL.
        from .workers import writer
        writer()
    elif args.command == 'publish':
        # The publisher emits notifications already written to the outbox after the feature
        # set has been committed successfully in the database.
        from .workers import publish
        publish()
    elif args.command == 'strategy-h1':
        # H1 strategy (touch + Direction): hourly signal + paper order executor (strategy_trades).
        from .strategy_live import strategy_worker
        strategy_worker()
    elif args.command == 'check-positioning':
        # Compare REST timestamps of the positioning data with data.binance.vision (the convention used for training).
        from .strategy_live import check_positioning
        check_positioning(args.day)
    elif args.command == 'public-site':
        # Public site (% of account): writes artifacts/public and pushes to GitHub if configured.
        from .public_site import public_worker
        public_worker()
    elif args.command == 'telegram':
        # Telegram bot notifications for strategy-h1 paper orders (open / close / skip).
        from .telegram_bot import telegram_worker
        telegram_worker()
    elif args.command == 'telegram-setup':
        # Check the token, print the chat id, send a test message.
        from .telegram_bot import telegram_setup
        telegram_setup()
    elif args.command == 'status':
        # Print the same content as report() to stdout, suitable for shell/monitoring.
        print(json.dumps(report(),indent=2,default=str))
    elif args.command == 'export':
        export()


if __name__ == '__main__':
    main()
