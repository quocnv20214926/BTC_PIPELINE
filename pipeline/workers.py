import json
import logging
import os
import time
from decimal import InvalidOperation

from confluent_kafka import Consumer
from psycopg.types.json import Jsonb

from .core import RAW, DLQ, INSTRUMENT, validate
from .kafka_io import Sender, bootstrap
from .storage import connect, save_event, build_windows, heartbeat, issue

log = logging.getLogger(__name__)


def writer(stop_after=None):
    # The writer is the only consumer responsible for turning raw Kafka events into
    # validated PostgreSQL data and creating new feature windows.
    consumer = Consumer({'bootstrap.servers':bootstrap(),'group.id':'market-writer',
        'auto.offset.reset':'earliest','enable.auto.commit':False,'max.poll.interval.ms':300000})
    consumer.subscribe([RAW])
    started = time.monotonic()
    try:
        with connect() as db:
            while stop_after is None or time.monotonic() - started < stop_after:
                # Consuming in batches reduces transaction overhead while still
                # limiting the number of messages so processing time does not exceed the poll interval.
                messages = consumer.consume(num_messages=200,timeout=1)
                if not messages:
                    # An idle heartbeat distinguishes a live worker from one
                    # that is hung while Kafka temporarily has no messages.
                    heartbeat(db,'writer',{'state':'idle'})
                    continue
                for m in messages:
                    if m.error():
                        # A Kafka transport error should not be treated as bad
                        # data; raise an exception so the process stops and is restarted.
                        raise RuntimeError(str(m.error()))
                inserted = 0
                with db.transaction():
                    for m in messages:
                        # The offset is recorded before processing to prevent duplicate processing when the
                        # consumer restarts or the offset commit has not finished.
                        offset_key = (m.topic(),m.partition(),m.offset())
                        fresh = db.execute('INSERT INTO processed_offsets(topic,partition_id,offset_id) VALUES(%s,%s,%s) ON CONFLICT DO NOTHING RETURNING offset_id', offset_key).fetchone()
                        if not fresh:
                            continue
                        try:
                            # Parse and validate before touching the business tables;
                            # a corrupt message is turned into an issue and sent to the DLQ.
                            e = json.loads(m.value())
                            validate(e)
                        except (ValueError,KeyError,TypeError,InvalidOperation) as exc:
                            # The DLQ keeps enough payload/error to investigate without
                            # breaking the rest of the valid batch.
                            key = ':'.join(map(str,offset_key))
                            details = {'source_topic':m.topic(),'partition':m.partition(),'offset':m.offset(),
                                       'error':str(exc),'raw':m.value().decode('utf-8',errors='replace')}
                            issue(db,key,'invalid_message',details)
                            db.execute('INSERT INTO outbox(topic,message_key,dedup_key,payload) VALUES(%s,%s,%s,%s) ON CONFLICT DO NOTHING',
                                       (DLQ,INSTRUMENT,'dlq:'+key,Jsonb(details)))
                            continue
                        inserted += save_event(db,e)
                    # Only rebuild windows when the batch has new observations; this
                    # avoids rescanning all data when the batch contains only duplicates.
                    windows = build_windows(db,int(os.getenv('LOOKBACK','60'))) if inserted else 0
                    heartbeat(db,'writer',{'state':'ok','batch':len(messages),'inserted':inserted,'feature_sets_created':windows})
                # The DB transaction succeeded; if a crash happens before the offset commit, the
                # batch will replay but processed_offsets/save_event are idempotent.
                consumer.commit(asynchronous=False)
                log.info('writer messages=%s inserted=%s windows=%s',len(messages),inserted,windows)
    finally:
        consumer.close()


def publish(once=False):
    # The publisher reads the transactional outbox instead of sending directly in the writer.
    # This boundary lets the DB commit and the Kafka publish be retried independently.
    sender = Sender()
    with connect() as db:
        while True:
            with db.transaction():
                # SKIP LOCKED lets several publishers run together without waiting
                # on each other for rows already locked by another worker.
                rows = db.execute('SELECT * FROM outbox WHERE published_at IS NULL ORDER BY id LIMIT 100 FOR UPDATE SKIP LOCKED').fetchall()
                for row in rows:
                    sender.send(row['topic'],row['message_key'],row['payload'])
                sender.flush()
                for row in rows:
                    # Only mark as published after a successful flush; if the flush fails the
                    # transaction rolls back and the next run will retry.
                    db.execute('UPDATE outbox SET published_at=now() WHERE id=%s',(row['id'],))
                heartbeat(db,'publisher',{'state':'ok','published_batch':len(rows)})
            if rows:
                log.info('published %s outbox messages',len(rows))
            if once and not rows:
                # Once mode ends when the queue is empty, suitable for batch jobs.
                return
            # Short poll to reduce latency without creating a busy loop when the outbox is empty.
            time.sleep(1)
